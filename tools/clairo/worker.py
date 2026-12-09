"""Clairo's side of a match, run by Clairo's own Python: ``python -I worker.py --repo CLONE``.

The worker never sees our game. Per game it holds Clairo's ``cppanatron.mirror.Mirror`` (the
author's "seat at a table hosted elsewhere"): the driver sends every action the referee
executed with what that seat may see (a roll's total, a robbery's card, the card Clairo itself
drew, never the card the other seat drew), and asks ``Bot.choose`` for Clairo's move on a copy
of the mirror's game, as Clairo's own web driver does. Requests and replies are JSON lines on
stdin and stdout; whatever Clairo prints goes to stderr.

The weights are read with ``torch.load(weights_only=True)`` (tensors only, no pickled code)
and handed to ``Bot`` as state dicts.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import traceback
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True, help="a clone of github.com/jho925/clairo")
    parser.add_argument("--mode", default="full", choices=["full", "fast", "none"],
                        help="Clairo's own presets: Full, Fast, Instant (no search)")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--torch-threads", type=int, default=2)
    parser.add_argument("--search-threads", type=int, default=4, help="the preset's threads=4")
    parser.add_argument("--official-rules", type=int, default=0,
                        help="Clairo's official_rules flag for the mirror (0: Catanatron's rules, as our engine plays)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    out = sys.stdout
    sys.stdout = sys.stderr
    sys.path.insert(0, str(Path(__file__).resolve().parent))  # keys.py
    repo = Path(args.repo).resolve()
    sys.path.insert(1, str(repo))  # catanbot

    import torch

    torch.set_num_threads(max(1, args.torch_threads))
    import cppanatron as cpp
    import keys
    from catanbot.player import Bot
    from catanbot.web import server as web
    from catanbot.web.game import parse_opening
    from cppanatron.mirror import Mirror

    search = {"full": web.V53_SEARCH, "fast": web.V53_FAST_SEARCH, "none": "none"}[args.mode]
    if "threads=4" in search:
        search = search.replace("threads=4", f"threads={max(1, args.search_threads)}")
    opening = parse_opening(web.DEFAULT_OPENING if args.mode != "none" else "")
    weights = repo / "weights"
    main_state = torch.load(weights / "ema_12000.pt", map_location="cpu", weights_only=True)
    opener_state = torch.load(weights / "ema_opener_12000.pt", map_location="cpu", weights_only=True)
    bot = Bot(main_state, search=search, opening=opening, device=args.device, seed=args.seed, opener=opener_state)

    rules = dict(vps_to_win=15, discard_limit=9, friendly_robber=True, balanced_dice=True,
                 official_rules=bool(args.official_rules))
    resources = cpp.Resource.__members__
    cards = cpp.DevelopmentCard.__members__
    mirrors: dict[str, tuple[Mirror, int]] = {}

    def send(reply: dict) -> None:
        out.write(json.dumps(reply) + "\n")
        out.flush()

    def new(msg: dict) -> None:
        land = {tuple(c): (resources[r] if r else None, n) for c, r, n in msg["land"]}
        ports = {tuple(c): (resources[r] if r else None) for c, r in msg["ports"]}
        seat = int(msg["seat"])
        mirrors[msg["gid"]] = (Mirror(land, ports, seat, seed=int(msg["seed"]), **rules), seat)

    plays = {"PLAY_KNIGHT_CARD": "KNIGHT", "PLAY_YEAR_OF_PLENTY": "YEAR_OF_PLENTY", "PLAY_MONOPOLY": "MONOPOLY",
             "PLAY_ROAD_BUILDING": "ROAD_BUILDING"}

    def apply(mirror: Mirror, seat: int, event: dict) -> None:
        actor, kind, _ = event["key"]
        if kind in plays and actor != seat:
            # The other seat plays a card the mirror's guess may not hold: Mirror.play corrects the
            # guess, but the action must exist to be handed to it, so correct the guess first.
            mirror._reveal(cards[plays[kind]])
        legal = keys.legal_keys(mirror.game)
        key = keys.dumps(event["key"])
        action = legal.get(key)
        if action is None:
            raise ValueError(f"the referee's {key} is not legal in Clairo's mirror "
                             f"(prompt {mirror.game.current_prompt.name}, {len(legal)} legal: {sorted(legal)[:12]})")
        name = action.action_type.name
        if name == "MOVE_ROBBER" and action.value[1] is not None and not event.get("stolen"):
            mirror.game.execute(action)  # a victim without cards: nothing moves
            return
        mirror.play(action, dice=event.get("dice"),
                    drawn=cards[event["drawn"]] if event.get("drawn") else None,
                    stolen=resources[event["stolen"]] if event.get("stolen") else None)

    def step(msg: dict) -> dict:
        mirror, seat = mirrors[msg["gid"]]
        for i, event in enumerate(msg.get("events", ())):
            try:
                apply(mirror, seat, event)
            except Exception as error:  # noqa: BLE001 (the mirror left the referee's game)
                return {"ok": False, "error": f"event {i}: {type(error).__name__}: {error}"}
        reply: dict = {"ok": True}
        game = mirror.game
        if msg.get("view"):
            reply["view"] = keys.state_view(cpp, game, seat, list(game.dice_deck["left"]))
        if msg.get("choose"):
            start = time.perf_counter()
            try:
                action, info = bot.choose(game.copy())
                win = float(info.get("win", math.nan))
                reply.update(key=keys.action_key(action, list(game.colors)), how=str(info.get("how")),
                             win=win if math.isfinite(win) else None)
            except Exception as error:  # noqa: BLE001
                reply["choose_error"] = f"{type(error).__name__}: {error}"
                traceback.print_exc()
            reply["secs"] = time.perf_counter() - start
        return reply

    send({"ready": True, "mode": args.mode, "search": search, "opening": list(opening) if opening else None,
          "device": args.device, "torch": torch.__version__, "rules": {k: int(v) for k, v in rules.items()}})
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
            op = msg.get("op")
            if op == "quit":
                send({"ok": True})
                return
            if op == "new":
                new(msg)
                send({"ok": True})
            elif op == "end":
                mirrors.pop(msg["gid"], None)
                send({"ok": True})
            elif op == "step":
                send(step(msg))
            else:
                send({"ok": False, "error": f"unknown op {op!r}"})
        except Exception as error:  # noqa: BLE001
            traceback.print_exc()
            send({"ok": False, "error": f"{type(error).__name__}: {error}"})


if __name__ == "__main__":
    main()

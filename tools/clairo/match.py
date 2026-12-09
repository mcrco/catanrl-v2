#!/usr/bin/env python3
"""One of our agents against Clairo (github.com/jho925/clairo) on the heldout 1v1 boards.

    .venv/bin/python tools/clairo/match.py --name NAME --boards 200 [--ours SPEC] [--clairo-mode full]

The referee is our engine on ``heldout-2p-fr`` (15 points, discard above 9, the friendly robber,
balanced dice): each board is played twice, once per seat order, like an eval row. Our agent is
called the way the eval harness calls it (``agent.act`` on rows, masks, per-decision seeds,
copies of the games, its seat's hand tracker, streams and first flags, so a search keeps its
tree), every live game's decision in one batch. Clairo runs in processes of its own Python
(``worker.py``: its simulator is another build of ``cppanatron`` and cannot share ours); it is
sent each action the referee executed with only what its seat may see and answers through its
own ``Bot.choose``. A move with one legal action is played for either side without asking.

Counted per game and in the summary, so a rule mismatch between the two engines cannot pass
unseen: ``void`` (Clairo's mirror refused an action of the referee: the game is dropped, not
scored), ``illegal`` (Clairo chose a move the referee does not offer: END_TURN or the first
legal move is played instead), ``errors`` (Clairo's search raised: the same fallback) and, with
``--parity``, every difference between the referee's state as Clairo's seat sees it and the
mirror's at Clairo's decisions (hands, pieces, bank, robber, dice deck, legal moves).

Output in ``--out`` (default ``runs/clairo-match/NAME``): ``games.jsonl`` (a row per game, slot 0
ours and slot 1 Clairo, as eval rows name them), ``summary.json`` and the workers' logs. A rerun
with the same ``--out`` plays only the games not in ``games.jsonl``. The run is mirrored to W&B
unless ``--no-wandb``.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import signal
import subprocess
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import keys

BEST = "az-2p-graph-m-uniform/main+900@e1800#313282dc2c53"  # 2p-graph-m-3
DEFAULT_OURS = f"MCTS:ckpt={BEST}:sims=1024:dets=1:pending=64:reuse=true:transpositions=true:kernels=fused16:groups=2"
CACHE = Path.home() / ".cache" / "catanrl-clairo"
WANDB = {"project": "catanrl-v2", "entity": "myang2-california-institute-of-technology-caltech"}
EXAMPLES = 12


def wilson(wins: float, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = wins / n
    centre = p + z * z / (2 * n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((centre - half) / (1 + z * z / n), (centre + half) / (1 + z * z / n))


def clone_commit(repo: Path) -> str | None:
    """The clone's HEAD commit, read from its files (git is not run inside a third-party clone)."""
    try:
        head = (repo / ".git" / "HEAD").read_text().strip()
        if not head.startswith("ref:"):
            return head
        ref = head.split(None, 1)[1]
        path = repo / ".git" / ref
        if path.exists():
            return path.read_text().strip()
        for line in (repo / ".git" / "packed-refs").read_text().splitlines():
            if line.endswith(" " + ref):
                return line.split()[0]
    except OSError:
        pass
    return None


class Worker:
    """One Clairo process; a lock serialises its requests."""

    def __init__(self, index: int, args: argparse.Namespace, out: Path) -> None:
        self.index = index
        env = {k: os.environ[k] for k in ("PATH", "LANG", "LC_ALL", "LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES")
               if k in os.environ}  # no API key of ours reaches third-party code
        env["OMP_NUM_THREADS"] = str(args.torch_threads)
        if args.clairo_device == "cpu":
            env["CUDA_VISIBLE_DEVICES"] = ""
        cwd = out / "worker-cwd"
        cwd.mkdir(parents=True, exist_ok=True)
        env["HOME"] = str(cwd)
        self.log = open(out / f"worker{index}.log", "ab")
        command = [str(args.clairo_python), "-I", str(HERE / "worker.py"), "--repo", str(args.clairo_repo),
                   "--mode", args.clairo_mode, "--device", args.clairo_device,
                   "--torch-threads", str(args.torch_threads), "--search-threads", str(args.search_threads),
                   "--official-rules", str(int(args.official_rules)), "--seed", str(1000 * (index + 1))]
        self.proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log,
                                     cwd=cwd, env=env, text=True, bufsize=1)
        self.lock = threading.Lock()
        self.hello = self._read()

    def _read(self) -> dict:
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError(f"Clairo worker {self.index} exited; see {self.log.name}")
        return json.loads(line)

    def call(self, msg: dict) -> dict:
        with self.lock:
            self.proc.stdin.write(json.dumps(msg) + "\n")
            self.proc.stdin.flush()
            return self._read()

    def close(self) -> None:
        """Ask the process to quit; kill it when it is in the middle of a search or does not answer."""
        if self.lock.acquire(timeout=1):
            try:
                self.proc.stdin.write(json.dumps({"op": "quit"}) + "\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=20)
            except (OSError, subprocess.TimeoutExpired):
                self.proc.kill()
            finally:
                self.lock.release()
        else:
            self.proc.kill()
        self.log.close()


@dataclasses.dataclass
class Live:
    slot: int
    sched: Any
    game: Any
    ours: int
    theirs: int
    tracker: Any
    worker: Worker
    gid: str
    started: float
    decisions: list[int] = dataclasses.field(default_factory=lambda: [0, 0])
    events: list[dict] = dataclasses.field(default_factory=list)
    void: str | None = None
    stats: dict = dataclasses.field(default_factory=lambda: {
        "forced": 0, "ours_decisions": 0, "ours_secs": 0.0, "clairo_decisions": 0, "clairo_secs": 0.0,
        "how": Counter(), "illegal": 0, "errors": 0, "parity_checks": 0, "parity_diffs": 0, "examples": []})


def board_layout(game: Any) -> tuple[list, list]:
    land, ports = [], []
    for coordinate, tile in game.board.map.tiles.items():
        c = [int(n) for n in coordinate]
        resource = tile.resource.name if tile.resource is not None else None
        if tile.kind.name == "LAND":
            land.append([c, resource, int(tile.number) if tile.number else None])
        elif tile.kind.name == "PORT":
            ports.append([c, resource])
    return land, ports


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--name", required=True, help="names the output folder and the W&B run")
    parser.add_argument("--ours", default=DEFAULT_OURS, help="our agent's spec (default: 2p-graph-m-3's standard search)")
    parser.add_argument("--suite", default="heldout-2p-fr")
    parser.add_argument("--boards", type=int, default=200, help="boards; each is played in both seat orders")
    parser.add_argument("--first-board", type=int, default=0)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--device", default="auto", help="our agent's device")
    parser.add_argument("--infer-rows", type=int, default=512)
    parser.add_argument("--clairo-python", type=Path, default=CACHE / "venv" / "bin" / "python")
    parser.add_argument("--clairo-repo", type=Path, default=CACHE / "repo")
    parser.add_argument("--clairo-mode", default="full", choices=["full", "fast", "none"])
    parser.add_argument("--clairo-device", default="cpu")
    parser.add_argument("--workers", type=int, default=4, help="Clairo processes; as many games run at once")
    parser.add_argument("--games-per-worker", type=int, default=1)
    parser.add_argument("--torch-threads", type=int, default=2)
    parser.add_argument("--search-threads", type=int, default=4)
    parser.add_argument("--official-rules", type=int, default=0, choices=[0, 1])
    parser.add_argument("--parity", action="store_true", help="compare the mirror with the referee at every Clairo decision")
    parser.add_argument("--no-wandb", action="store_true")
    args = parser.parse_args()

    import cppanatron as cpp
    import torch

    from catanrl.agents.native import make_native_agent
    from catanrl.agents.spec import resolve_agent
    from catanrl.envs.encoding import dims_for
    from catanrl.eval.suites import load_suite
    from catanrl.seeding import derive_seed

    out = args.out or REPO / "runs" / "clairo-match" / args.name
    out.mkdir(parents=True, exist_ok=True)
    suite = load_suite(args.suite)
    suite = dataclasses.replace(suite, boards=args.first_board + args.boards)
    configs = suite.games()
    if len(configs) != 1 or configs[0].num_players != 2 or configs[0].dice_mode != "balanced":
        raise SystemExit("the match plays one two-player scenario with balanced dice")
    config = configs[0]
    if (config.victory_points_to_win, config.discard_limit, config.friendly_robber) != (15, 9, True):
        raise SystemExit("Clairo plays 15 points, discard above 9 and the friendly robber")
    schedule = [g for g in suite.schedule(2) if g.board >= args.first_board]

    games_path = out / "games.jsonl"
    rows: list[dict] = []
    if games_path.exists():
        rows = [json.loads(line) for line in games_path.read_text().splitlines() if line.strip()]
    played = {row["game_id"] for row in rows}
    todo = [g for g in schedule if g.game_id not in played]
    print(f"{args.name}: {len(schedule)} games scheduled, {len(played & {g.game_id for g in schedule})} on file, "
          f"{len(todo)} to play", flush=True)

    device = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    resolved = resolve_agent(args.ours, harness="native", games=configs)
    agent = make_native_agent(resolved, device=device, infer_rows=args.infer_rows, mode=suite.determinism)
    dims = dims_for(configs)
    agent.bind(dims)
    offset, (size,) = agent.encoder.layout()["action_mask"]
    max_players = int(dims["max_players"])
    remembers = bool(getattr(agent, "needs_memory", False))
    card_names = list(cpp.DevelopmentCard.__members__)
    resource_names = list(cpp.Resource.__members__)

    workers = [Worker(i, args, out) for i in range(max(1, args.workers))]
    hello = workers[0].hello
    print(f"ours: {resolved.label} on {device}\nClairo: {hello}", flush=True)
    commit = clone_commit(args.clairo_repo)
    meta = {"name": args.name, "ours": resolved.canonical, "ours_label": resolved.label, "suite": args.suite,
            "boards": args.boards, "first_board": args.first_board, "turn_limit": suite.turn_limit,
            "clairo": {"commit": commit, "mode": hello["mode"], "search": hello["search"], "opening": hello["opening"],
                       "device": hello["device"], "official_rules": int(args.official_rules), "workers": len(workers),
                       "search_threads": args.search_threads, "torch_threads": args.torch_threads}}

    run = None
    if not args.no_wandb:
        import wandb

        id_path = out / "wandb_id.txt"
        run_id = id_path.read_text().strip() if id_path.exists() else wandb.util.generate_id()
        id_path.write_text(run_id + "\n")
        run = wandb.init(id=run_id, resume="allow", name=f"clairo-match-{args.name}", job_type="eval",
                         config=meta, tags=["clairo", "eval"], **WANDB)

    def summary() -> dict:
        scored = [r for r in rows if r["void"] is None and not r["truncated"]]
        wins = sum(1 for r in scored if r["winner"] == 0)
        lo, hi = wilson(wins, len(scored))
        first = [r for r in scored if r["seats"][0] == 0]
        second = [r for r in scored if r["seats"][0] == 1]
        by_board: dict[int, list[int]] = {}
        for r in scored:
            by_board.setdefault(r["board"], []).append(int(r["winner"] == 0))
        pairs = Counter(sum(v) for v in by_board.values() if len(v) == 2)
        clairo: Counter = Counter()
        how: Counter = Counter()
        examples: list[str] = []
        for r in rows:
            for k in ("forced", "ours_decisions", "ours_secs", "clairo_decisions", "clairo_secs", "illegal", "errors",
                      "parity_checks", "parity_diffs"):
                clairo[k] += r["stats"][k]
            how.update(r["stats"]["how"])
            examples.extend(r["stats"]["examples"])
        return {
            **meta, "games": len(rows), "scored": len(scored), "void": sum(1 for r in rows if r["void"] is not None),
            "truncated": sum(1 for r in rows if r["truncated"]),
            "ours_wins": wins, "clairo_wins": len(scored) - wins,
            "ours_rate": wins / len(scored) if scored else None, "wilson": [lo, hi],
            "ours_first": [sum(1 for r in first if r["winner"] == 0), len(first)],
            "ours_second": [sum(1 for r in second if r["winner"] == 0), len(second)],
            "boards_paired": {"ours_both": pairs[2], "split": pairs[1], "clairo_both": pairs[0]},
            "mean_turns": float(np.mean([r["turns"] for r in scored])) if scored else None,
            "ours_secs_per_decision": clairo["ours_secs"] / max(1, clairo["ours_decisions"]),
            "clairo_secs_per_decision": clairo["clairo_secs"] / max(1, clairo["clairo_decisions"]),
            "totals": dict(clairo), "clairo_how": dict(how), "examples": examples[:EXAMPLES],
        }

    def write_summary() -> dict:
        s = summary()
        (out / "summary.json").write_text(json.dumps(s, indent=1) + "\n")
        return s

    started = time.time()
    done_now = 0
    last_print = [0.0]

    def finish(lg: Live) -> None:
        nonlocal done_now
        game = lg.game
        over = game.winning_color is not None
        seat = int(game.winning_player_index) if over and lg.void is None else None
        slots = [int(s) for s in lg.sched.seats]
        stats = dict(lg.stats)
        stats["how"] = dict(stats["how"])
        row = {"game_id": lg.sched.game_id, "board": int(lg.sched.board), "rotation": int(lg.sched.rotation),
               "seats": slots, "winner": None if seat is None else slots[seat], "winner_seat": seat,
               "turns": int(game.num_turns), "truncated": lg.void is None and not over, "void": lg.void,
               "points": [int(game.player(i).actual_victory_points) for i in range(2)],
               "decisions": list(lg.decisions), "secs": time.time() - lg.started, "stats": stats}
        rows.append(row)
        with open(games_path, "a") as handle:
            handle.write(json.dumps(row) + "\n")
        try:
            lg.worker.call({"op": "end", "gid": lg.gid})
        except (OSError, RuntimeError):
            pass
        done_now += 1
        s = write_summary()
        if run is not None:
            run.log({"games": s["games"], "scored": s["scored"], "ours_wins": s["ours_wins"],
                     "ours_rate": s["ours_rate"], "wilson_lo": s["wilson"][0], "wilson_hi": s["wilson"][1],
                     "void": s["void"], "illegal": s["totals"]["illegal"], "errors": s["totals"]["errors"],
                     "clairo_secs_per_decision": s["clairo_secs_per_decision"],
                     "ours_secs_per_decision": s["ours_secs_per_decision"]})
        now = time.time()
        if now - last_print[0] >= 30 or not (queue or live_count()):
            last_print[0] = now
            rate = done_now / max(1e-9, now - started) * 60
            left = len(todo) - done_now
            eta = left / rate / 60 if rate > 0 else float("inf")
            pct = f"{100 * s['ours_rate']:.1f}%" if s["scored"] else "n/a"
            print(f"{args.name}: {s['games']}/{len(schedule)} games, ours {s['ours_wins']}/{s['scored']} ({pct}), "
                  f"void {s['void']}, illegal {s['totals']['illegal']}, errors {s['totals']['errors']}, "
                  f"{rate:.2f} games/min, ETA {eta:.1f} h", flush=True)

    def apply(lg: Live, action: Any) -> None:
        game = lg.game
        colors = list(game.colors)
        seat = colors.index(action.color)
        name = action.action_type.name
        event: dict = {"key": keys.action_key(action, colors)}
        before = game.copy()
        game.execute(action)
        if name == "ROLL":
            event["dice"] = int(game.balanced_dice.recent[-1])
        elif name == "BUY_DEVELOPMENT_CARD" and seat == lg.theirs:  # our own draws stay with us
            b, a = before.player(seat).development_cards, game.player(seat).development_cards
            event["drawn"] = next(card_names[i] for i in range(5) if a[i] > b[i])
        elif name == "MOVE_ROBBER" and action.value[1] is not None:
            victim = colors.index(action.value[1])
            b, a = before.player(victim).resources, game.player(victim).resources
            lost = [resource_names[i] for i in range(5) if a[i] < b[i]]
            if lost:
                event["stolen"] = lost[0]
        if lg.tracker is not None:
            lg.tracker.observe(before, action, game)
        lg.events.append(event)

    def decide_ours(batch: list[Live]) -> None:
        start = time.perf_counter()
        rows_ = np.stack([agent.encode(lg.game, lg.ours) for lg in batch])
        masks = rows_[:, offset:offset + size]
        seeds, first = [], []
        for lg in batch:
            seeds.append(derive_seed(int(lg.sched.game_seed), "decide", int(lg.sched.rotation), lg.ours,
                                     lg.decisions[lg.ours]))
            first.append(lg.decisions[lg.ours] == 0)
            lg.decisions[lg.ours] += 1
        memory = {}
        if remembers:
            memory = {"streams": np.array([lg.slot * max_players + lg.ours for lg in batch], dtype=np.int64),
                      "first": np.array(first, dtype=bool)}
        choices = agent.act(rows_, masks, np.array(seeds, dtype=np.uint64),
                            games=[lg.game.copy() for lg in batch] if agent.needs_games else None,
                            trackers=[lg.tracker for lg in batch] if agent.needs_trackers else None, **memory)
        spent = (time.perf_counter() - start) / len(batch)
        for lg, choice in zip(batch, choices):
            colors = list(lg.game.colors)
            chosen = keys.dumps(keys.action_key(agent.action_space.decode(lg.game, int(choice)), colors))
            action = keys.legal_keys(lg.game)[chosen]
            lg.stats["ours_decisions"] += 1
            lg.stats["ours_secs"] += spent
            apply(lg, action)

    def ask_clairo(lg: Live) -> Any:
        """Clairo's move for the game (a thread per game; the game is not touched meanwhile)."""
        events, lg.events = lg.events, []
        reply = lg.worker.call({"op": "step", "gid": lg.gid, "events": events, "choose": True, "view": args.parity})
        if not reply.get("ok"):
            lg.void = str(reply.get("error"))
            return None
        game = lg.game
        if args.parity:
            lg.stats["parity_checks"] += 1
            mine = keys.state_view(cpp, game, lg.theirs, list(game.balanced_dice.counts))
            difference = keys.first_difference(mine, reply["view"])
            if difference:
                lg.stats["parity_diffs"] += 1
                if len(lg.stats["examples"]) < 3:
                    lg.stats["examples"].append(f"{lg.gid} turn {game.num_turns}: parity {difference}")
        legal = keys.legal_keys(game)
        lg.stats["clairo_decisions"] += 1
        lg.stats["clairo_secs"] += float(reply.get("secs", 0.0))
        lg.decisions[lg.theirs] += 1
        action = None
        if "choose_error" in reply:
            lg.stats["errors"] += 1
            if len(lg.stats["examples"]) < 3:
                lg.stats["examples"].append(f"{lg.gid} turn {game.num_turns}: error {reply['choose_error']}")
        else:
            lg.stats["how"][reply.get("how") or "?"] += 1
            action = legal.get(keys.dumps(reply["key"]))
            if action is None:
                lg.stats["illegal"] += 1
                if len(lg.stats["examples"]) < 3:
                    lg.stats["examples"].append(f"{lg.gid} turn {game.num_turns}: illegal {keys.dumps(reply['key'])}")
        if action is None:  # END_TURN when it is offered, else the first legal move
            action = next((a for a in legal.values() if a.action_type.name == "END_TURN"), next(iter(legal.values())))
        return action

    def stop(*_: Any) -> None:  # a kill ends the workers too (the finally below)
        raise SystemExit(143)

    signal.signal(signal.SIGTERM, stop)
    live: dict[int, Live] = {}
    capacity = len(workers) * max(1, args.games_per_worker)
    free = list(range(capacity - 1, -1, -1))
    queue = list(reversed(todo))

    def live_count() -> int:
        return len(live)

    def start() -> None:
        slot, sched = free.pop(), queue.pop()
        game = config.cppanatron_game(int(sched.map_seed), int(sched.game_seed))
        ours = list(sched.seats).index(0)
        tracker = cpp.HandTracker(game, ours, agent.tracker_mode) if agent.needs_trackers else None
        worker = workers[slot % len(workers)]
        land, ports = board_layout(game)
        gid = f"{args.name}/{sched.game_id}"
        reply = worker.call({"op": "new", "gid": gid, "land": land, "ports": ports, "seat": 1 - ours,
                             "seed": int(sched.game_seed) % (2 ** 31)})
        lg = Live(slot=slot, sched=sched, game=game, ours=ours, theirs=1 - ours, tracker=tracker, worker=worker,
                  gid=gid, started=time.time())
        if not reply.get("ok"):
            lg.void = f"new: {reply.get('error')}"
        live[slot] = lg

    try:
        with ThreadPoolExecutor(max_workers=capacity) as pool:
            while queue or live:
                while queue and free:
                    start()
                for lg in list(live.values()):  # forced moves and endings
                    while True:
                        game = lg.game
                        if lg.void is not None or game.winning_color is not None or game.num_turns >= suite.turn_limit:
                            finish(lg)
                            del live[lg.slot]
                            free.append(lg.slot)
                            break
                        actions = list(game.playable_actions)
                        if len(actions) != 1:
                            break
                        lg.stats["forced"] += 1
                        apply(lg, actions[0])
                if not live:
                    continue
                ours = [lg for lg in live.values() if int(lg.game.current_player_index) == lg.ours]
                theirs = [lg for lg in live.values() if int(lg.game.current_player_index) == lg.theirs]
                futures = [(lg, pool.submit(ask_clairo, lg)) for lg in theirs]
                if ours:
                    decide_ours(ours)
                for lg, future in futures:
                    action = future.result()
                    if action is not None:
                        apply(lg, action)
    finally:
        for worker in workers:
            worker.close()
        s = write_summary()
        print(json.dumps({k: s[k] for k in ("games", "scored", "void", "truncated", "ours_wins", "clairo_wins",
                                            "ours_rate", "wilson", "ours_first", "ours_second", "boards_paired",
                                            "ours_secs_per_decision", "clairo_secs_per_decision", "totals",
                                            "clairo_how", "examples")}, indent=1), flush=True)
        if run is not None:
            run.summary.update({k: v for k, v in s.items() if k not in ("examples",)})
            run.finish()


if __name__ == "__main__":
    main()

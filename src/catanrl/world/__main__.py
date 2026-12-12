"""``python -m catanrl.world``: record games, train the world model on them, measure it.

    # 2,000 self-play games of the best 1v1 net, every step logged (<runs>/_world/logs/2p-m3)
    uv run python -m catanrl.world record --game base-2p-fr --name 2p-m3 --games 2000 \\
        --teacher az-2p-graph-m-uniform/main+900@e1800 --device cuda
    uv run python -m catanrl.world info 2p-m3

    # train on them (<runs>/_world/runs/2p-m; a relaunch resumes)
    uv run python -m catanrl.world train configs/world/2p-m.yaml --device cuda

    # every held-out game through the trained model (prints a table, writes eval.json)
    uv run python -m catanrl.world eval 2p-m --device cuda

    # the same games through the engine's hand tracker: what a perfect card counter knows
    uv run python -m catanrl.world tracker 2p-m3

    # the model in a seat: 100 boards from both seats against the engine's F
    uv run python -m catanrl.world play 2p-m --against heuristic --boards 100
"""

from __future__ import annotations

import argparse
import functools
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np


def _record(args: argparse.Namespace) -> int:
    import cppanatron as cpp

    from catanrl import games
    from catanrl.envs.encoding import dims_for
    from catanrl.world.gamelog import GameLog, HeuristicPolicy, NetworkPolicy, record_games
    from catanrl.world.train import world_root

    config = games.load_game(args.game)
    dims = dims_for([config])
    if args.teacher == "heuristic":
        policy = HeuristicPolicy(cpp.GraphActionSpace(cpp.EncoderDims(**dims)), epsilon=args.epsilon)
    else:
        import catanrl

        checkpoint = catanrl.load_checkpoint(args.teacher)
        model = checkpoint.model("all", args.device, dims=dims if checkpoint.dims_agnostic else None)
        policy = NetworkPolicy(model, device=args.device, temperature=args.temperature, epsilon=args.epsilon,
                               ref=str(checkpoint.ref))
    out = Path(args.out) if args.out else world_root() / "logs" / args.name
    shards = -(-args.games // args.shard)
    started = time.time()
    for shard in range(shards):
        path = out / f"shard-{shard:05d}.npz"
        indices = range(shard * args.shard, min((shard + 1) * args.shard, args.games))
        if path.exists():
            existing = GameLog.load(path)
            if len(existing) != len(indices) or existing.meta["seed"] != args.seed:
                raise SystemExit(f"{path} holds other games; pick another --name or remove it")
            print(f"{path.name}: kept ({len(existing)} games)")
            continue
        log = record_games(config, policy, indices, seed=args.seed, turn_limit=args.turn_limit,
                           in_flight=args.in_flight, dims=dims)
        log.save(path)
        decided = float((~log.arrays["forced"]).mean())
        print(f"{path.name}: {len(log)} games, {log.total_steps} steps ({decided:.0%} decisions), "
              f"{(log.arrays['winner'] < 0).sum()} stopped at the turn limit; {time.time() - started:.0f}s",
              flush=True)
    return 0


def _info(args: argparse.Namespace) -> int:
    from catanrl.world.gamelog import LogSet
    from catanrl.world.train import logs_path

    logs = LogSet.load(logs_path(args.logs))
    steps = np.array([logs[i].steps for i in range(len(logs))])
    winners = np.concatenate([log.arrays["winner"] for log in logs.logs])
    forced = np.concatenate([log.arrays["forced"] for log in logs.logs])
    print(json.dumps({
        "games": len(logs), "steps": int(steps.sum()), "steps_per_game": float(steps.mean()),
        "decisions": float((~forced).mean()), "turn_limit": int((winners < 0).sum()),
        "wins_by_seat": np.bincount(winners[winners >= 0], minlength=logs.config.num_players).tolist(),
        "game": logs.meta["game"]["name"], "dims": logs.meta["dims"], "policy": logs.meta["policy"],
        "seed": logs.meta["seed"], "engine": logs.meta["engine"]["git_sha"],
    }, indent=2))
    return 0


def _value(text: str) -> Any:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def _train(args: argparse.Namespace) -> int:
    from catanrl.world.train import load_config, train

    overrides = {}
    for item in args.set or ():
        key, _, value = item.partition("=")
        overrides[key] = _value(value)
    config = load_config(args.config, overrides)
    train(config, args.name or Path(args.config).stem, device=args.device, log=functools.partial(print, flush=True))
    return 0


def _eval(args: argparse.Namespace) -> int:
    import torch

    from catanrl.world.data import split_games
    from catanrl.world.evaluate import report
    from catanrl.world.gamelog import LogSet
    from catanrl.world.losses import Tables
    from catanrl.world.train import evaluate, load_model, logs_path, summarize, world_root

    run = Path(args.run) if Path(args.run).exists() else world_root() / "runs" / args.run
    path = run / "state.pt" if args.step is None else run / "checkpoints" / f"step{args.step:07d}.pt"
    model, target, header = load_model(path, args.device)
    config = header["config"]
    logs_dir = logs_path(args.logs or config["data"]["logs"])
    logs = LogSet.load(logs_dir)
    if args.logs:
        games = np.arange(len(logs))
    else:
        _, games = split_games(len(logs), config["data"]["heldout"])
    if args.games:
        games = games[: args.games]
    tables = Tables(model, logs.config, torch.device(args.device))
    options = {**config["loss"], "horizon": args.horizon or config["loss"]["horizon"]}
    amp = bool(config["train"]["amp"]) and torch.device(args.device).type == "cuda"
    stats = evaluate(model, target, tables, logs_dir, games, loss=options, streams=args.streams,
                     length=args.length, batches=None, workers=args.workers, device=args.device, amp=amp,
                     obs=config["obs"])
    means = summarize(stats)
    result = {"run": run.name, "step": header["step"], "logs": str(logs_dir), "games": len(games),
              "states": float(stats["value"][1]), "horizon": options["horizon"],
              "parameters": header["parameters"], "metrics": means}
    out = Path(args.out) if args.out else run / ("eval.json" if not args.logs else f"eval-{Path(logs_dir).name}.json")
    out.write_text(json.dumps(result, indent=2, sort_keys=True))
    print(report(result))
    print(f"\nwrote {out}")
    return 0


def _play(args: argparse.Namespace) -> int:
    import cppanatron as cpp

    from catanrl import games
    from catanrl.world.gamelog import HeuristicPolicy, NetworkPolicy
    from catanrl.world.play import WorldPlayer, play_match
    from catanrl.world.train import load_model, world_root

    run = Path(args.run) if Path(args.run).exists() else world_root() / "runs" / args.run
    path = run / "state.pt" if args.step is None else run / "checkpoints" / f"step{args.step:07d}.pt"
    model, _, header = load_model(path, args.device)
    config = games.GameConfig.from_dict(header["game"])
    world = WorldPlayer(model, config, device=args.device, temperature=args.temperature,
                        name=f"{run.name}@{header['step']}")
    if args.against == "heuristic":
        other = HeuristicPolicy(cpp.GraphActionSpace(cpp.EncoderDims(**model.dims)))
    else:
        import catanrl

        checkpoint = catanrl.load_checkpoint(args.against)
        other = NetworkPolicy(checkpoint.model("all", args.device), device=args.device,
                              temperature=args.temperature, ref=str(checkpoint.ref))
    started = time.time()
    log, score = play_match(config, [world, *[other] * (config.num_players - 1)], boards=args.boards,
                            seed=args.seed, in_flight=args.in_flight)
    name = "heuristic" if args.against == "heuristic" else args.against.split("#")[0].replace("/", "_").replace("@", "_")
    out = run / "play" / f"step{header['step']:07d}-{name}"
    out.parent.mkdir(parents=True, exist_ok=True)
    log.save(out.with_suffix(".npz"))
    result = {"run": run.name, "step": header["step"], "against": other.describe(), "seed": args.seed,
              "temperature": args.temperature, "seconds": time.time() - started, **score}
    out.with_suffix(".json").write_text(json.dumps(result, indent=2, sort_keys=True))
    low, high = score["interval"]
    print(f"{world.name} against {args.against}: {score['wins']} of {score['games']} games, "
          f"{100 * score['share']:.1f}% ({100 * low:.1f}-{100 * high:.1f}; {100 * score['expected']:.0f}% is level), "
          f"by seat {score['wins_by_seat']}, {score['turn_limit']} cut at the turn limit, "
          f"{score['mean_steps']:.0f} steps a game; {result['seconds']:.0f}s; wrote {out.with_suffix('.json')}")
    return 0


def _tracker(args: argparse.Namespace) -> int:
    from catanrl.world.data import split_games
    from catanrl.world.evaluate import tracker_statistics
    from catanrl.world.gamelog import LogSet
    from catanrl.world.train import logs_path, summarize

    logs = LogSet.load(logs_path(args.logs))
    _, games = split_games(len(logs), args.heldout)
    if args.games:
        games = games[: args.games]
    result = {"logs": args.logs, "games": len(games)}
    for mode in ("exact", "pool"):
        result[mode] = summarize(tracker_statistics(logs, games, mode=mode))
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m catanrl.world", description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)

    record = commands.add_parser("record", help="play games and log every step")
    record.add_argument("--game", required=True, help="a game config (configs/games)")
    record.add_argument("--teacher", required=True, help="a checkpoint ref (its raw policy plays), or 'heuristic'")
    record.add_argument("--name", help="the log directory's name under <runs>/_world/logs")
    record.add_argument("--out", help="the log directory, instead of --name")
    record.add_argument("--games", type=int, default=1000)
    record.add_argument("--shard", type=int, default=500, help="games per file")
    record.add_argument("--seed", type=int, default=0)
    record.add_argument("--turn-limit", type=int, default=1000)
    record.add_argument("--in-flight", type=int, default=256)
    record.add_argument("--temperature", type=float, default=1.0)
    record.add_argument("--epsilon", type=float, default=0.0, help="share of decisions played uniformly at random")
    record.add_argument("--device", default="cpu")
    record.set_defaults(func=_record)

    info = commands.add_parser("info", help="what a log directory holds")
    info.add_argument("logs")
    info.set_defaults(func=_info)

    train = commands.add_parser("train", help="train a world model on logged games")
    train.add_argument("config", help="a run's YAML (configs/world)")
    train.add_argument("--name", help="the run's name (default: the YAML's stem)")
    train.add_argument("--set", action="append", metavar="SECTION.KEY=VALUE")
    train.add_argument("--device", default="cuda")
    train.set_defaults(func=_train)

    evaluate = commands.add_parser("eval", help="measure a trained model on held-out games")
    evaluate.add_argument("run", help="a run's name or directory")
    evaluate.add_argument("--step", type=int, help="a checkpoint's step (default: the latest state)")
    evaluate.add_argument("--logs", help="other logs than the run's held-out games (all of their games)")
    evaluate.add_argument("--games", type=int, help="at most this many games")
    evaluate.add_argument("--horizon", type=int, help="steps the predictor is rolled ahead (default: the run's)")
    evaluate.add_argument("--streams", type=int, default=16)
    evaluate.add_argument("--length", type=int, default=64)
    evaluate.add_argument("--workers", type=int, default=2)
    evaluate.add_argument("--out")
    evaluate.add_argument("--device", default="cuda")
    evaluate.set_defaults(func=_eval)

    play = commands.add_parser("play", help="seat a trained model against another policy in real games")
    play.add_argument("run", help="a run's name or directory")
    play.add_argument("--step", type=int, help="a checkpoint's step (default: the latest state)")
    play.add_argument("--against", default="heuristic", help="'heuristic' (the engine's F) or a checkpoint ref")
    play.add_argument("--boards", type=int, default=100, help="each board is played from every seat")
    play.add_argument("--temperature", type=float, default=0.0, help="0: both sides play their top action")
    play.add_argument("--seed", type=int, default=1)
    play.add_argument("--in-flight", type=int, default=64)
    play.add_argument("--device", default="cpu")
    play.set_defaults(func=_play)

    tracker = commands.add_parser("tracker", help="the engine's hand tracker as the belief: the yardstick")
    tracker.add_argument("logs")
    tracker.add_argument("--heldout", type=float, default=0.05, help="the share of games held out (the last ones)")
    tracker.add_argument("--games", type=int, help="at most this many of them")
    tracker.set_defaults(func=_tracker)

    args = parser.parse_args(argv)
    if args.command == "record" and not (args.name or args.out):
        parser.error("record needs --name or --out")
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())

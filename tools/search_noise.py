"""Seed agreement and depth of an MCTS agent's searches on positions its network plays.

Is a search limited by its sampling (dice and card draws sampled at chance nodes,
one sampled hidden world) or by its network? Two searches of one position that
differ only in their seed answer the first half: where they choose different
moves, the choice was the seed's.

Positions: ``--net`` plays ``--game`` as ``BELIEF:ckpt=<net>:worlds=16`` against
``--opponent`` on boards drawn from ``--position-seed`` (a ``dev`` suite of its
own, so no held-out or select board; one game per board, the net's seat
alternating by board), and ``--per-game`` of the net's decisions with two or
more legal actions are kept from every game, uniformly at random (a reservoir
seeded from the game), with the game and the seat's hand tracker as they stood.
Uniform over decisions: the mix of openings, middles and endgames is the one the
search meets. A position's rank (a hash of its decision seed) orders them, and a
budget of ``n`` positions takes the first ``n`` by rank, so a smaller budget's
positions are a subset of a larger one's.

Searches: every ``--budget SIMS:POSITIONS`` searches its positions twice, with
the search seeds ``--seeds A B`` (each search's seed is derived from one of them
and the position's decision seed), as ``MCTS:ckpt=<net>:<--search options>``
does a fresh decision: a new tree, no reuse, no deadline. A row's outputs do not
depend on its batch (strict evaluator), so the results do not depend on
``--in-flight``, ``--groups`` or ``--threads``: they only set how many searches
share a round and how the rounds take turns on the device
(:mod:`catanrl.search.pipeline`).

Per budget, over all positions and by phase (initial placement, main game), with
Wilson 95% intervals:

- ``agree``: P(A's move = B's move).
- ``overrule``: P(A's move != the net's), the net's move being the argmax of the
  root's priors in that same search (a full-level network reads the sampled
  world, so ``prior_differs`` counts how often that argmax differs between A and
  B).
- among the positions where A overrules the net: P(B plays A's move), P(B plays
  the net's move as A saw it) and P(B plays a third move).
- ``visit_share``: the chosen move's share of the root's visits.
- ``q_noise``: the sd of ``q_A(m) - q_B(m)`` / sqrt(2) for A's move ``m`` where
  both searches visited it (one search's error in that root value), beside
  ``q_gap``, the median gap between the root values of the two most visited
  moves: noise of the gap's size cannot rank them.
- depth, over every simulation of every search: the share of simulations with 0,
  1, 2, 3, 4 and 5+ dice-roll chance nodes between the root and the leaf, and
  their mean; the same in decision plies (decisions made on the way, forced ones
  included) and in choices (plies with two or more actions). They need the
  engine's ``SearchStats.roll_depth`` (cppanatron ``v2-search-diag``); without
  it the depth block holds only the engine's mean and max node depth.

One JSON (``--out``): the arguments, a row per position (game seed, board, seat,
turn, phase, legal actions and both searches of every budget) and the summary,
which is also printed as a table. ``--out`` is rewritten as the run goes
(``"partial": true`` until the end); ``--resume`` takes the searches a partial
file of the same arguments holds instead of running them again. Every stage
prints a counter with its rate and ETA.

    uv run python tools/search_noise.py \\
        --net 'az-2p-kata/main+1500@e1800#7c44ec80540a' \\
        --opponent 'BELIEF:ckpt=ppo-2p-fr3/full@e4350#43eca7ffdd41:worlds=16' \\
        --search 'dets=1:pending=64:transpositions=true:kernels=fused' \\
        --position-seed 20261115 --budget 1024:4000 --budget 131072:1000 \\
        --device cuda --out search-noise.json

A smoke (a minute on a GPU): ``--budget 64:8`` with the same arguments.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import itertools
import json
import math
import os
import statistics
import sys
import time
from contextlib import suppress
from pathlib import Path

PHASES = ("all", "initial", "main")
DEPTHS = ("roll_depth", "ply_depth", "choice_depth")  # SearchStats histograms, each with a ``_sum``


class Progress:
    """A counter with rate and ETA, printed at most every ``every`` seconds."""

    def __init__(self, stage: str, total: int, unit: str, *, every: float = 10.0) -> None:
        self.stage, self.total, self.unit, self.every = stage, total, unit, every
        self.start = self.last = time.monotonic()
        self.done = 0

    def update(self, done: int, extra: str = "", *, force: bool = False) -> None:
        self.done = done
        now = time.monotonic()
        if not force and now - self.last < self.every and done < self.total:
            return
        self.last = now
        elapsed = now - self.start
        rate = done / elapsed if elapsed > 0 else 0.0
        eta = (self.total - done) / rate if rate > 0 else float("inf")
        print(f"[{self.stage}] {done}/{self.total} {self.unit}  {rate:.2f} {self.unit}/s  "
              f"elapsed {_clock(elapsed)}  eta {_clock(eta)}{'  ' + extra if extra else ''}", flush=True)


def _clock(seconds: float) -> str:
    if not math.isfinite(seconds):
        return "?"
    seconds = int(seconds)
    return f"{seconds // 3600}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


def _resident() -> int:
    """This process's resident memory, in bytes."""
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) * 1024
    return 0


def _memory() -> str:
    """This process's resident memory and the box's available memory, in GB."""
    available = 0
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            available = int(line.split()[1])
    return f"rss {_resident() / 2**30:.1f} GB, available {available / 2**20:.1f} GB"


def _trim() -> None:
    """Hand the freed trees' memory back to the system. A tree is millions of small blocks
    freed on the engine's threads; glibc keeps them in those threads' arenas, where the next
    chunk's threads do not find them (16 searches of 131,072 simulations went from 15 GB to
    17 GB resident in five chunks)."""
    with suppress(OSError, AttributeError):
        ctypes.CDLL("libc.so.6").malloc_trim(0)


# ------------------------------------------------------------------ positions


def collect_positions(args) -> list[dict]:
    """The net's kept decisions, by rank: dicts with the game, the tracker and the row's
    public fields (``row``)."""
    import numpy as np

    from catanrl.agents import resolve_agent
    from catanrl.eval.harness import play_schedule
    from catanrl.eval.suites import Suite
    from catanrl.seeding import derive_seed

    wanted = max(n for _, n in args.budget)
    boards = math.ceil(wanted / args.per_game) + args.spare_boards
    suite = Suite(name="search-noise", purpose="dev", seed=args.position_seed, boards=boards,
                  scenarios=({"game": args.game},), turn_limit=args.turn_limit)
    # One game per board, the net's seat alternating: a board's two rotations share its dice.
    games = [g for g in suite.schedule(2) if g.rotation == g.board % 2]
    by_first = {}
    for g in games:
        seat = g.seats.index(0)
        by_first[derive_seed(g.game_seed, "decide", g.rotation, seat, 0)] = (g, seat)

    specs = [f"BELIEF:ckpt={args.net}:worlds={args.worlds}", args.opponent]
    resolved = [resolve_agent(spec, games=suite.games()) for spec in specs]
    agents = [r.native(device=args.device, infer_rows=args.infer_rows) for r in resolved]
    net = agents[0]
    kept: list[dict] = []
    live: dict[int, dict] = {}  # stream -> the game's reservoir

    def flush(stream: int) -> None:
        state = live.pop(stream, None)
        if state is None:
            return
        scheduled, seat = by_first[state["first"]]
        for entry in state["keep"]:
            entry["row"].update(game_id=scheduled.game_id, board=scheduled.board, game_seed=scheduled.game_seed,
                                map_seed=scheduled.map_seed, seat=seat, eligible=state["eligible"])
            kept.append(entry)

    inner = net.act

    def act(rows, masks, decision_seeds, *, games=None, trackers=None, streams=None, first=None):
        for i, stream in enumerate(streams):
            stream, seed = int(stream), int(decision_seeds[i])
            if first[i]:
                flush(stream)
                live[stream] = {"first": seed, "decisions": 0, "eligible": 0, "keep": [],
                                "rng": np.random.default_rng(derive_seed(args.position_seed, "reservoir", seed))}
            state = live[stream]
            state["decisions"] += 1
            legal = int((masks[i] > 0).sum())
            if legal < 2:
                continue
            state["eligible"] += 1
            slot = len(state["keep"]) if len(state["keep"]) < args.per_game else int(state["rng"].integers(state["eligible"]))
            if slot >= args.per_game:
                continue
            game = games[i]
            entry = {"game": game, "tracker": trackers[i],
                     "row": {"decision_seed": seed, "rank": derive_seed(args.position_seed, "rank", seed),
                             "decision": state["decisions"] - 1, "turn": int(game.num_turns),
                             "phase": "initial" if game.is_initial_build_phase else "main", "legal": legal}}
            if slot == len(state["keep"]):
                state["keep"].append(entry)
            else:
                state["keep"][slot] = entry
        return inner(rows, masks, decision_seeds, games=games, trackers=trackers)

    # The harness hands streams and first flags only to an agent with memory.
    net.act, net.needs_memory = act, True
    progress = Progress("positions", len(games), "games")
    finished = [0]

    def on_game(_row: dict) -> None:
        finished[0] += 1
        progress.update(finished[0])

    play_schedule(agents, games, suite=suite, on_game=on_game, device=args.device, num_envs=args.num_envs,
                  threads=args.threads, infer_rows=args.infer_rows)
    for stream in list(live):
        flush(stream)
    progress.update(finished[0], f"{len(kept)} positions kept", force=True)
    if len(kept) < wanted:
        raise SystemExit(f"{len(kept)} positions from {len(games)} games, {wanted} wanted: raise --spare-boards")
    kept.sort(key=lambda entry: entry["row"]["rank"])
    return kept[:wanted]


# ------------------------------------------------------------------- searches


def _number(value: float) -> float | None:
    value = float(value)
    return value if math.isfinite(value) else None


def read_search(pool, sid: int) -> tuple[dict, object, object]:
    """One finished search as a JSON row, with its root visits and values."""
    import numpy as np

    visits = np.asarray(pool.visits(sid))
    q = np.asarray(pool.q(sid))
    priors = np.asarray(pool.root_priors(sid)).mean(axis=0)
    move, net = int(pool.select(sid, 0.0)), int(priors.argmax())
    total = int(visits.sum())
    order = np.argsort(-visits.astype(np.int64), kind="stable")[:3]
    top = [[int(a), int(visits[a]), _number(q[a]), float(priors[a])] for a in order if visits[a] > 0]
    stats = pool.stats(sid)
    row = {"move": move, "net": net, "visit_share": int(visits[move]) / max(total, 1), "q_move": _number(q[move]),
           "q_net": _number(q[net]), "prior_move": float(priors[move]), "prior_net": float(priors[net]),
           "value": float(np.asarray(pool.value(sid))[0]), "visited": int((visits > 0).sum()), "top": top,
           "q_gap": abs(top[0][2] - top[1][2]) if len(top) > 1 and None not in (top[0][2], top[1][2]) else None,
           "visits_sha": hashlib.sha256(visits.astype("<u4").tobytes()).hexdigest()[:16],
           "simulations": int(stats.simulations), "evaluations": int(stats.evaluations), "nodes": int(stats.nodes),
           "chance_nodes": int(stats.chance_nodes), "mean_depth": float(stats.mean_depth),
           "max_depth": int(stats.max_depth)}
    for name in DEPTHS:
        if hasattr(stats, name):
            row[name] = [int(v) for v in getattr(stats, name)]
            row[name + "_sum"] = int(getattr(stats, name + "_sum"))
    return row, visits, q


def run_budget(agent, pools: list, pipeline, positions: list[dict], sims: int, args, done: dict, save) -> dict:
    """Both seeds' searches of ``positions`` at ``sims``: ``{decision seed: {"A": .., "B": .., "cross": ..}}``.

    A chunk's positions are dealt over ``pools``, one pipeline group each (the device evaluates
    one group's leaves while the engine collects the next's)."""
    from catanrl.search.pipeline import Group, run_groups
    from catanrl.seeding import derive_seed

    pending = agent.config.max_pending
    _trim()
    room = args.memory_gb * 2**30 - _resident()  # the positions and the earlier budgets' rows are held too
    in_flight = args.in_flight or max(2, min(args.max_in_flight, int(room / (sims * args.bytes_per_sim))))
    chunk = max(1, in_flight // 2)
    todo = [p for p in positions if str(p["row"]["decision_seed"]) not in done]
    print(f"[sims={sims}] {len(positions)} positions, {len(positions) - len(todo)} resumed, "
          f"{2 * chunk} searches in flight", flush=True)
    progress = Progress(f"sims={sims}", len(positions), "positions")
    finished, saved = len(positions) - len(todo), time.monotonic()
    for start in range(0, len(todo), chunk):
        batch = todo[start : start + chunk]
        ids = []
        try:
            for i, position in enumerate(batch):
                pool = pools[i % len(pools)]
                ids.append([pool.add(position["game"], seed=derive_seed(root, "search", position["row"]["decision_seed"]),
                                     tracker=position["tracker"], deal=agent.tracker_mode, simulations=sims)
                            for root in args.seeds])
            run_groups([Group([pool], [len(pool) * pending]) for pool in pools if len(pool)], pipeline)
            memory = _memory()  # with the trees still held
            for i, position in enumerate(batch):
                pool = pools[i % len(pools)]
                (a, visits_a, q_a), (b, visits_b, q_b) = (read_search(pool, sid) for sid in ids[i])
                cross = {"q_b_at_a_move": _number(q_b[a["move"]]), "visits_b_at_a_move": int(visits_b[a["move"]]),
                         "q_a_at_b_move": _number(q_a[b["move"]]), "visits_a_at_b_move": int(visits_a[b["move"]])}
                done[str(position["row"]["decision_seed"])] = {"A": a, "B": b, "cross": cross}
        finally:
            for pool in pools:
                if pool.pending:
                    pool.cancel()
                for sid in list(pool.ids):
                    pool.remove(sid)
            _trim()
        finished += len(batch)
        progress.update(finished, memory)
        if time.monotonic() - saved > args.save_every:
            save()
            saved = time.monotonic()
    progress.update(finished, force=True)
    return done


# -------------------------------------------------------------------- summary


def _rate(successes: int, trials: int) -> dict:
    from catanrl.eval.stats import wilson_interval

    low, high = wilson_interval(successes, trials)
    return {"k": successes, "n": trials, "rate": successes / trials if trials else None, "low": low, "high": high}


def _shares(histogram: list[int], total: int) -> list[float]:
    return [count / total if total else 0.0 for count in histogram]


def summarize(rows: list[dict], sims: int) -> dict:
    """The summary of one budget over ``rows`` (positions holding that budget's searches)."""
    out = {}
    for phase in PHASES:
        cells = [r["searches"][str(sims)] for r in rows if phase in ("all", r["phase"])]
        n = len(cells)
        if n == 0:
            out[phase] = {"n": 0}
            continue
        overruled = [c for c in cells if c["A"]["move"] != c["A"]["net"]]
        summary = {
            "n": n,
            "agree": _rate(sum(c["A"]["move"] == c["B"]["move"] for c in cells), n),
            "overrule_a": _rate(len(overruled), n),
            "overrule_b": _rate(sum(c["B"]["move"] != c["B"]["net"] for c in cells), n),
            "prior_differs": _rate(sum(c["A"]["net"] != c["B"]["net"] for c in cells), n),
            "overruled": {
                "n": len(overruled),
                "b_plays_a_move": _rate(sum(c["B"]["move"] == c["A"]["move"] for c in overruled), len(overruled)),
                "b_plays_net_move": _rate(sum(c["B"]["move"] == c["A"]["net"] for c in overruled), len(overruled)),
                "b_plays_third": _rate(sum(c["B"]["move"] not in (c["A"]["move"], c["A"]["net"]) for c in overruled),
                                       len(overruled)),
            },
        }
        shares = [c[s]["visit_share"] for c in cells for s in "AB"]
        summary["visit_share"] = {"mean": statistics.fmean(shares), "median": statistics.median(shares)}
        diffs = [c["A"]["q_move"] - c["cross"]["q_b_at_a_move"] for c in cells
                 if c["A"]["q_move"] is not None and c["cross"]["q_b_at_a_move"] is not None]
        gaps = [c[s]["q_gap"] for c in cells for s in "AB" if c[s]["q_gap"] is not None]
        if len(diffs) > 1:
            centre = statistics.median(diffs)
            mad = statistics.median(abs(d - centre) for d in diffs)
            summary["q_noise"] = {"n": len(diffs), "sd": statistics.stdev(diffs) / math.sqrt(2),
                                  "robust_sd": 1.4826 * mad / math.sqrt(2),
                                  "median_abs_diff": statistics.median(abs(d) for d in diffs)}
        if gaps:
            ordered = sorted(gaps)
            summary["q_gap"] = {"n": len(gaps), "median": statistics.median(gaps),
                                "q25": ordered[len(ordered) // 4], "q75": ordered[3 * len(ordered) // 4]}
        searches = [c[s] for c in cells for s in "AB"]
        simulations = sum(s["simulations"] for s in searches)
        depth = {"searches": len(searches), "simulations": simulations,
                 "evaluations_per_search": sum(s["evaluations"] for s in searches) / len(searches),
                 "nodes_per_search": sum(s["nodes"] for s in searches) / len(searches),
                 "mean_node_depth": sum(s["mean_depth"] * s["simulations"] for s in searches) / max(simulations, 1),
                 "max_node_depth": max(s["max_depth"] for s in searches)}
        for name in DEPTHS:
            if all(name in s for s in searches):
                histogram = [sum(s[name][i] for s in searches) for i in range(len(searches[0][name]))]
                depth[name] = {"mean": sum(s[name + "_sum"] for s in searches) / max(simulations, 1),
                               "shares": _shares(histogram, simulations)}
                # A search's own mean, so that deep and shallow searches can be told apart.
                means = sorted(s[name + "_sum"] / max(s["simulations"], 1) for s in searches)
                depth[name]["per_search_mean_quartiles"] = [means[len(means) // 4], means[len(means) // 2],
                                                            means[3 * len(means) // 4]]
        summary["depth"] = depth
        out[phase] = summary
    return out


def _pct(rate: dict) -> str:
    if not rate["n"]:
        return "-"
    return f"{100 * rate['rate']:5.1f}% [{100 * rate['low']:4.1f}, {100 * rate['high']:4.1f}] ({rate['k']}/{rate['n']})"


def _bucket_labels(n: int, edges: tuple[int, ...] | None) -> list[str]:
    if edges is None:
        return [str(i) for i in range(n - 1)] + [f"{n - 1}+"]
    return [str(lo) if hi == lo + 1 else f"{lo}-{hi - 1}" for lo, hi in itertools.pairwise(edges)] + [f"{edges[-1]}+"]


def print_summary(summary: dict, ply_edges: tuple[int, ...] | None) -> None:
    for sims, phases in summary.items():
        print(f"\n== {sims} simulations ==")
        for phase in PHASES:
            s = phases[phase]
            if not s["n"]:
                continue
            print(f"-- {phase}: n = {s['n']}")
            print(f"  A = B                          {_pct(s['agree'])}")
            print(f"  A != net                       {_pct(s['overrule_a'])}")
            print(f"  B != net                       {_pct(s['overrule_b'])}")
            print(f"  net's move differs, A vs B     {_pct(s['prior_differs'])}")
            o = s["overruled"]
            print(f"  where A overrules (n = {o['n']}):")
            print(f"    B plays A's move             {_pct(o['b_plays_a_move'])}")
            print(f"    B plays the net's move       {_pct(o['b_plays_net_move'])}")
            print(f"    B plays a third move         {_pct(o['b_plays_third'])}")
            print(f"  visit share of the move        mean {s['visit_share']['mean']:.3f}, median {s['visit_share']['median']:.3f}")
            if "q_noise" in s and "q_gap" in s:
                print(f"  root value of the move, A vs B sd/sqrt2 {s['q_noise']['sd']:.4f}, robust {s['q_noise']['robust_sd']:.4f} "
                      f"(n = {s['q_noise']['n']}); gap of the two most visited: median {s['q_gap']['median']:.4f} "
                      f"[q25 {s['q_gap']['q25']:.4f}, q75 {s['q_gap']['q75']:.4f}]")
            d = s["depth"]
            print(f"  per search: {d['evaluations_per_search']:.0f} evaluations, {d['nodes_per_search']:.0f} nodes; "
                  f"node depth mean {d['mean_node_depth']:.2f}, max {d['max_node_depth']}")
            for name, title, edges in (("roll_depth", "dice rolls", None), ("ply_depth", "decision plies", ply_edges),
                                       ("choice_depth", "choices", ply_edges)):
                if name in d:
                    labels = _bucket_labels(len(d[name]["shares"]), edges)
                    cells = "  ".join(f"{label}: {100 * share:.1f}%" for label, share in zip(labels, d[name]["shares"]))
                    q = d[name]["per_search_mean_quartiles"]
                    print(f"  {title:15s} mean {d[name]['mean']:.2f} (per search q25 {q[0]:.2f}, median {q[1]:.2f}, "
                          f"q75 {q[2]:.2f})\n      {cells}")


# ----------------------------------------------------------------------- main


def _budget(text: str) -> tuple[int, int]:
    sims, positions = text.split(":")
    return int(sims), int(positions)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--net", required=True, help="the checkpoint ref the positions and the searches use")
    parser.add_argument("--opponent", required=True, help="the other seat's spec in the position games")
    parser.add_argument("--search", default="dets=1:pending=64:transpositions=true:kernels=fused",
                        help="the MCTS spec's options after the checkpoint (no sims, reuse or deadline)")
    parser.add_argument("--game", default="base-2p-fr")
    parser.add_argument("--turn-limit", type=int, default=500)
    parser.add_argument("--worlds", type=int, default=16, help="worlds of the net's BELIEF policy in the position games")
    parser.add_argument("--position-seed", type=int, default=20261115)
    parser.add_argument("--per-game", type=int, default=2)
    parser.add_argument("--spare-boards", type=int, default=0)
    parser.add_argument("--budget", type=_budget, action="append", required=True, metavar="SIMS:POSITIONS")
    parser.add_argument("--seeds", type=int, nargs=2, default=(1, 2), metavar=("A", "B"))
    parser.add_argument("--in-flight", type=int, default=0, help="searches in flight (0: from --memory-gb)")
    parser.add_argument("--max-in-flight", type=int, default=256)
    parser.add_argument("--memory-gb", type=float, default=13.0,
                        help="resident memory the process may take: the searches in flight are sized to what is left of it")
    parser.add_argument("--bytes-per-sim", type=float, default=5800.0,
                        help="tree memory per simulation (740 MB a search of 131,072)")
    parser.add_argument("--groups", type=int, default=2,
                        help="pipeline groups the searches in flight are dealt over (1: one round at a time)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num-envs", type=int, default=256)
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--infer-rows", type=int, default=512)
    parser.add_argument("--save-every", type=float, default=300.0, help="seconds between partial saves")
    parser.add_argument("--resume", action="store_true", help="take the searches --out already holds")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if any(key in args.search for key in ("sims=", "reuse=", "deadline=")):
        parser.error("--search takes no sims, reuse or deadline: every search is a fresh tree at its budget")
    args.budget = sorted(args.budget)

    import cppanatron as cpp
    import torch

    from catanrl import games as game_configs
    from catanrl.agents import resolve_agent
    from catanrl.envs.encoding import dims_for
    from catanrl.search.pipeline import Pipeline
    from catanrl.search.pool import make_pool

    header = {key: (str(value) if isinstance(value, Path) else value) for key, value in vars(args).items()
              if key in ("net", "opponent", "search", "game", "turn_limit", "worlds", "position_seed", "per_game",
                         "spare_boards", "seeds")}
    header["seeds"] = list(args.seeds)
    done: dict[str, dict] = {str(sims): {} for sims, _ in args.budget}
    if args.resume and args.out.exists():
        previous = json.loads(args.out.read_text())
        if previous["arguments"] != header:
            raise SystemExit(f"{args.out} was written with other arguments; it cannot be resumed")
        for row in previous["positions"]:
            for sims, cell in row["searches"].items():
                done.setdefault(sims, {})[str(row["decision_seed"])] = cell

    start = time.monotonic()
    walls = {}
    positions = collect_positions(args)
    walls["positions"] = time.monotonic() - start
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    # dedup=false: execution only (the outputs are the same bits), and without the wrapper the
    # pipeline queues the forwards; hashing the rows cost more here than the forwards it saved.
    execution = "" if "dedup=" in args.search else ":dedup=false"
    resolved = resolve_agent(f"MCTS:ckpt={args.net}:sims={args.budget[0][0]}:{args.search}{execution}",
                             games=[game_configs.load_game(args.game)])
    agent = resolved.native(device=args.device, infer_rows=args.infer_rows)
    agent.bind(dims_for([game_configs.load_game(args.game)]))
    agent.config.threads = args.threads
    pools = [make_pool(agent.dims, agent.level, agent.config, critic_level=agent._levels["critic_level"])
             for _ in range(args.groups)]
    pipeline = Pipeline(agent.evaluator)

    ply_edges = getattr(cpp.SearchStats, "ply_depth_edges", None)
    ply_edges = None if ply_edges is None else [int(edge) for edge in ply_edges]

    def report(partial: bool) -> dict:
        rows = []
        for position in positions:
            key = str(position["row"]["decision_seed"])
            searches = {sims: cells[key] for sims, cells in done.items() if key in cells}
            rows.append({**position["row"], "searches": searches})
        summary = {}
        for sims, count in args.budget:
            held = [r for r in rows[:count] if str(sims) in r["searches"]]
            if held:
                summary[str(sims)] = summarize(held, sims)
        return {"arguments": header, "spec": resolved.canonical, "partial": partial,
                "depth_counters": any("roll_depth" in c["A"] for cells in done.values() for c in cells.values()),
                # Lower edges of the ply_depth and choice_depth buckets (the last is open); roll_depth's
                # are 0, 1, ... and its last is open too.
                "ply_depth_edges": ply_edges,
                "wall_s": {**walls, "total": time.monotonic() - start}, "summary": summary, "positions": rows}

    def save(partial: bool = True) -> dict:
        data = report(partial)
        scratch = args.out.with_suffix(args.out.suffix + ".tmp")
        scratch.write_text(json.dumps(data, indent=1) + "\n")
        os.replace(scratch, args.out)
        return data

    for sims, count in args.budget:
        began = time.monotonic()
        run_budget(agent, pools, pipeline, positions[:count], sims, args, done[str(sims)], save)
        walls[f"sims={sims}"] = time.monotonic() - began
        save()
    data = save(partial=False)
    print_summary(data["summary"], ply_edges)
    print(f"\nwall: {', '.join(f'{name} {_clock(seconds)}' for name, seconds in data['wall_s'].items())}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    sys.exit(main())

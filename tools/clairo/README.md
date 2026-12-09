# Our bot against Clairo

A match between one of our agents and Clairo (github.com/jho925/clairo, GPL-3.0, commit
`7e42894`), refereed by our engine on `heldout-2p-fr`. Written 2026-12-08; no real match has
been played yet.

## Files

- `match.py`: the driver. Runs in this repository's environment, plays the games, calls our
  agent the way the eval harness does, writes `games.jsonl` and `summary.json`, mirrors to W&B.
- `worker.py`: Clairo's side. Runs under Clairo's own Python and holds Clairo's own
  `cppanatron.mirror.Mirror` per game; it is told each move with only what Clairo's seat may see.
- `keys.py`: engine-neutral names for actions and states, used by both.
- `setup.sh`: clones Clairo at the pinned commit into `~/.cache/catanrl-clairo`, checks the
  weights' checksums and builds its simulator in a virtual environment of its own.

Nothing of Clairo is copied into this repository (its `simulator/src/fast` is ported from a
repository without a licence).

## Run

```sh
sh tools/clairo/setup.sh        # TORCH_INDEX=... picks the torch build (default cu130)
.venv/bin/python tools/clairo/match.py --name m3-1024 --boards 200 \
    --clairo-mode full --clairo-device cpu --workers 4
```

- `--ours SPEC` is our agent (default: `2p-graph-m-3` in the standard 1,024-sim search with
  `kernels=fused16:groups=2`). On a card without fast half precision (yang's GTX 1080) pass a
  spec with `kernels=fused`.
- The checkpoint the spec names must be under `runs/` on the machine
  (`runs/az-2p-graph-m-uniform/main+900/checkpoints/e001800.pt` for `2p-graph-m-3`).
- `--clairo-mode full|fast|none` are Clairo's own presets (Full, Fast, Instant).
- `--workers N` Clairo processes, one game each at a time; each search uses `--search-threads`
  (4) threads, so size N to the cores.
- A rerun with the same `--name` plays only the games missing from `games.jsonl`.
- `--parity` compares Clairo's mirror with the referee at every Clairo decision.
- 200 boards are 400 games: a 95% interval of about ±4.9 points; 500 boards about ±3.1.

## What has been checked, and what has not

Checked (yin, CPU, 2026-12-08): 40 games of our raw policy against Clairo's raw network
(`--clairo-mode none --parity`): no game dropped, no illegal move, no error, and 4,843 state
comparisons (hands, pieces, bank, robber, dice deck, legal moves) without one difference, with
Clairo's `official_rules` flag off (its Catanatron rule set, which is what our engine plays).
That score (16 of 40 for our raw policy) is too small to mean anything.

Not checked yet:

- our search agent through this driver (only the raw policy ran; the calls copy the eval
  harness's, tree reuse included, but no search game has been played);
- Clairo's full search end to end: two CPU games beside a training run had not finished after
  12 minutes, so expect several seconds a move on a CPU; time one board (`--boards 1`) first;
- Clairo on a GPU (`--clairo-device cuda` turns on its bfloat16 path);
- the last edits (a killed driver now stops its workers) were compiled, not run.

Read `summary.json`'s `void`, `totals.illegal`, `totals.errors` and `examples` before
trusting a score: they count every case where the two engines disagreed.

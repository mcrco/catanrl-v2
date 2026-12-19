"""What ``train.widen_from_parent`` would do to a checkpoint, without a run: the network widened
in memory, and how far the wide network's outputs are from the checkpoint's on a trainer
state's replay.

The checkpoint (a ref, or a file) is loaded whole, and the replay is read from a run's
``trainer_state.pt`` through a memory map (nothing but the sampled rows is read): the 8,192
positions evenly spaced over it (``--rows``) that a fork's first launch would use
(:func:`catanrl.train.revive.sample`). The wide network has the checkpoint's spec at the given
widths (``--hidden``, ``--global-hidden``, ``--head-hidden``; one left out stays) and the
weights of :func:`catanrl.train.widen.widened_state`, drawn from ``--seed`` (a run draws them
from its own seed). Printed:

* the parameters before and after;
* per output (masked policy logits, value logits of the seated slots, the outcome head's
  outputs, the soft policy head's logits) the largest difference between the two networks on
  the sample in float32, and in float64 with the split weights before their rounding (over the
  output's scale), with the bounds a launch refuses above, and the share of the positions where
  both prefer the same action;
* the units that never fire on the sample, before and after (``units/dead_*``,
  :func:`catanrl.train.revive.dead_units`): the copies of a dead unit are dead;
* with ``--device cuda``, self-play's half-precision kernels (``kernels: fused16``) on the wide
  network against its module, and the same for the checkpoint's network beside it: the largest
  difference of the legal logits and of the values, the share of the positions with the same
  best move, and the chunks of ``--infer-rows`` rows the evaluator had to run again in float32
  (a half overflowed);
* the time each stage took (stderr), and the whole.

Nothing trains and nothing is written, unless ``--save PATH`` asks for the wide network as a
checkpoint file of its own (the checkpoint's header with the wide spec, no run; never under the
runs directory).

    uv run python tools/widen_check.py az-2p-graph-m-uniform/main+900@e1800 \\
        runs/az-2p-graph-m-uniform/main+900/trainer_state.pt \\
        --hidden 384 --global-hidden 192 --head-hidden 512 --device cuda
"""

from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from catanrl import checkpoint
from catanrl.checkpoint import Checkpoint
from catanrl.runs import load_checkpoint, runs_root
from catanrl.train import revive, widen
from catanrl.train.puffer import build_policy_model


def note(message: str) -> None:
    """A stage line on stderr, with the wall-clock time since the tool started."""
    print(f"[{time.time() - START:6.1f} s] {message}", file=sys.stderr, flush=True)


START = time.time()


def find_replay(state: Any) -> dict[str, Any]:
    """The replay of a trainer state: its value that holds the rows (``obs``) and their count."""
    for value in state.values() if isinstance(state, dict) else ():
        if isinstance(value, dict) and "obs" in value and "size" in value:
            return value
    raise SystemExit("no replay (a dict with obs and size) in this trainer state")


def table(header: tuple[str, ...], rows: list[tuple[Any, ...]]) -> str:
    cells = [header, *[tuple(str(cell) for cell in row) for row in rows]]
    widths = [max(len(row[i]) for row in cells) for i in range(len(header))]
    return "\n".join("  ".join(cell.ljust(width) if i == 0 else cell.rjust(width)
                               for i, (cell, width) in enumerate(zip(row, widths))).rstrip() for row in cells)


def kernels_gap(model: torch.nn.Module, rows: np.ndarray, device: torch.device, infer_rows: int) -> dict[str, Any]:
    """``kernels: fused16`` (as self-play runs it) against the module on ``rows``: the largest
    difference of the legal logits (and their scale) and of the values, the share of the rows
    with the same best move, and the chunks run again in float32."""
    from catanrl.search.evaluator import BatchEvaluator

    out = []
    for kernels, mode in (("torch", "strict"), ("fused16", "fast")):
        evaluator = BatchEvaluator(model, device=device, infer_rows=infer_rows, mode=mode, kernels=kernels)
        out.append((*evaluator(rows), int(evaluator.exact_forwards)))
        del evaluator
        gc.collect()
        torch.cuda.empty_cache()
    (want, want_values, _), (got, got_values, again) = out
    legal = rows[:, model.mask_offset : model.mask_offset + model.num_actions] > 0
    best = lambda logits: np.where(legal, logits, -np.inf).argmax(1)
    return {"logits": float(np.abs(got - want)[legal].max()), "scale": float(np.abs(want[legal]).max()),
            "values": float(np.abs(got_values - want_values).max()),
            "same": float((best(got) == best(want)).mean()), "again": again,
            "chunks": -(-len(rows) // infer_rows)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", help="a checkpoint ref (run@eN) or a checkpoint file")
    parser.add_argument("state", type=Path, help="the trainer_state.pt whose replay is sampled")
    parser.add_argument("--hidden", type=int, default=None, help="the wide trunk (a whole multiple of the old)")
    parser.add_argument("--global-hidden", type=int, default=None, help="the wide global state")
    parser.add_argument("--head-hidden", type=int, default=None, help="the wide heads")
    parser.add_argument("--rows", type=int, default=revive.SAMPLE_ROWS, help="replay positions sampled (8192)")
    parser.add_argument("--seed", type=int, default=0, help="seed of the split weights (0)")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--infer-rows", type=int, default=512, help="rows per forward of the kernels' check (512)")
    parser.add_argument("--save", type=Path, default=None, help="write the wide network as a checkpoint file")
    args = parser.parse_args(argv)

    if args.save is not None:
        if args.save.resolve().is_relative_to(runs_root().resolve()):
            raise SystemExit(f"--save {args.save}: not under the runs directory ({runs_root()})")
        if args.save.exists():
            raise SystemExit(f"--save {args.save}: exists")
    device = torch.device(args.device)
    path = Path(args.checkpoint)
    ckpt = Checkpoint.load(path) if path.is_file() else load_checkpoint(args.checkpoint)
    narrow = ckpt.model(part="all", device=args.device).eval()
    try:
        widen._check_model(narrow, "checkpoint's")
        old = widen.widths(narrow)
        new = {key: int(value) if value is not None else old[key] for key, value in
               zip(widen.WIDTHS, (args.hidden, args.global_hidden, args.head_hidden))}
        widen.check_widths({**narrow.spec["args"], **old}, {**narrow.spec["args"], **new})
    except ValueError as error:
        raise SystemExit(f"{ckpt.ref}: {error}") from None
    state = torch.load(args.state, map_location="cpu", mmap=True, weights_only=False)
    replay = find_replay(state)
    obs = revive.sample(replay["obs"], int(replay["size"]), args.rows)
    obs = obs.clone() if isinstance(obs, torch.Tensor) else np.array(obs)
    print(f"{ckpt.ref}: {type(narrow).__name__}, " + ", ".join(f"{key} {old[key]}" for key in widen.WIDTHS))
    print(f"{args.state}: epoch {state.get('epoch', '?')}, {len(obs):,} of {int(replay['size']):,} replay positions")
    del state, replay

    note("widening")
    spec = {**narrow.spec, "args": {**narrow.spec["args"], **new}}
    wide = build_policy_model({"model": spec, "obs": dict(narrow.levels)}, narrow.dims).to(device).eval()
    started = time.time()
    precise = widen.widened_state(narrow, wide, seed=args.seed)
    reference = wide.state_dict()
    wide.load_state_dict({name: value.to(reference[name]) for name, value in precise.items()})
    widened = time.time() - started
    note(f"comparing the two networks on {len(obs):,} positions (float32 and float64)")
    started = time.time()
    result = widen.compare(narrow, wide, precise, obs)
    compared = time.time() - started
    del precise
    note("counting the dead units")
    before, after = revive.dead_units(narrow, obs), revive.dead_units(wide, obs)
    gaps: dict[str, dict[str, Any]] = {}
    if device.type == "cuda":
        rows = np.ascontiguousarray(obs.numpy() if isinstance(obs, torch.Tensor) else obs, dtype=np.float32)
        for name, model in (("checkpoint", narrow), ("wide", wide)):
            note(f"kernels: fused16 against the module, the {name} network")
            gaps[name] = kernels_gap(model, rows, device, args.infer_rows)
    note("done")

    print()
    print(table(("width", "before", "after"),
                [(key, result.before[key], result.after[key]) for key in widen.WIDTHS]
                + [("parameters", f"{result.params_before:,}", f"{result.params_after:,}")]))
    print()
    print(table(("output", "float32 diff", "float64 diff / scale"),
                [(name, f"{result.diffs[name]:.1e}", f"{result.precise[name]:.1e}") for name in result.diffs]
                + [("all", f"{result.max_diff:.1e}", f"{result.max_precise:.1e}"),
                   ("a launch's limit", f"{widen.TOLERANCE:.0e}", f"{widen.PRECISE_TOLERANCE:.0e}")]))
    print(f"the same best move on {result.same_move:.4%} of {result.positions:,} positions")
    print()
    print(table(("never firing", "before", "after"),
                [(key.removeprefix("units/dead_"), int(before[key]), int(after[key])) for key in before]))
    if gaps:
        print()
        print(table(("fused16 vs module", "logits", "logit scale", "values", "same best move", "float32 chunks"),
                    [(name, f"{gap['logits']:.1e}", f"{gap['scale']:.1f}", f"{gap['values']:.1e}",
                      f"{gap['same']:.4%}", f"{gap['again']} of {gap['chunks']}") for name, gap in gaps.items()]))
    else:
        print("\nkernels: fused16 not compared (--device cuda runs them)")
    print()
    try:
        result.check()
        print(result.summary())
    except RuntimeError as error:
        print(f"a launch would refuse this widening: {error}")
        return 1
    if args.save is not None:
        header = ckpt.header
        ref = checkpoint.save(args.save, wide, run=None, epoch=header["epoch"], agent_steps=header["agent_steps"],
                              config={**header["config"], "model": dict(wide.spec)} if header.get("config") else None,
                              code=header.get("code"))
        Checkpoint.load(args.save).model(part="all", device="cpu")  # the self-test
        print(f"saved the wide network: {args.save}#{ref.weights_sha256[:12]}")
    print(f"widening {widened:.1f} s, the comparison {compared:.1f} s, in all {time.time() - START:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""What ``train.revive_dead_units`` would do to a checkpoint, without doing it: the dead ReLU
units of the network on a trainer state's replay, per site, and a check that reviving them in
memory changes no output and lets them learn.

The checkpoint (a ref, or a file) is loaded whole, and the replay is read from a run's
``trainer_state.pt`` through a memory map (nothing but the sampled rows is read): the 8,192
positions evenly spaced over it (``--rows``) that a fork's first launch would use
(:func:`catanrl.train.revive.sample`). Per site (:func:`catanrl.train.revive.sites`: a hidden
layer of a head, a head's robber block or an input projection of the trunk) the table gives its
units, the units no valid entity of any sampled position fires (``dead``), how many of those a
revival restarts (``revive``: all of them, unless the sample holds no entity of the site), the
share of entities they are started on (``share``: the median of the site's live units, kept
within 5% and 50%) and the units firing afterwards. Then the largest difference of each output
on the sample, before and after (the trainer refuses a revival over 1e-5), and the message
passing layers' dead units, which a revival leaves alone.

The revival runs on a copy in memory, with the state's optimizer when the state holds the
checkpoint's weights (so the reset of the moments runs on the real ones); its new rows are drawn
from ``--seed`` (a run draws them from its own seed: which units are dead does not depend on
it). On that copy one gradient is then taken, of a loss of every head against random targets on
``--batch`` of the sampled positions (cross-entropy of the policy and the soft policy on random
distributions over the legal actions, of the value logits on random win probabilities, squared
error of the outcome outputs on random numbers): per site, the revived units whose outgoing
weights get a gradient (the reader starts listening to them at the first update), and those
whose own weights get one (none: theirs passes through the outgoing weights, 0 until then).

Nothing is saved, nothing trains and nothing is written under the runs directory. CPU by
default: about 2 minutes for a graph-m network on 8,192 positions.

    CUDA_VISIBLE_DEVICES= uv run python tools/revive_check.py az-2p-graph-m-uniform/main+900@e1800 \\
        runs/az-2p-graph-m-uniform/main+900/trainer_state.pt
"""

from __future__ import annotations

import argparse
import copy
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from catanrl.checkpoint import Checkpoint
from catanrl.models.rows import MASKED_LOGIT
from catanrl.runs import load_checkpoint
from catanrl.train import revive
from catanrl.train.alphazero import load_optimizer_state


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


def same_weights(model: torch.nn.Module, weights: Any) -> bool:
    own = model.state_dict()
    return isinstance(weights, dict) and set(weights) == set(own) and all(
        torch.equal(own[key].cpu(), value.cpu()) for key, value in weights.items())


def table(header: tuple[str, ...], rows: list[tuple[Any, ...]]) -> str:
    cells = [header, *[tuple(str(cell) for cell in row) for row in rows]]
    widths = [max(len(row[i]) for row in cells) for i in range(len(header))]
    return "\n".join("  ".join(cell.ljust(width) if i == 0 else cell.rjust(width)
                               for i, (cell, width) in enumerate(zip(row, widths))).rstrip() for row in cells)


def gradients(model: torch.nn.Module, obs: torch.Tensor, seed: int) -> None:
    """Leave in ``model``'s parameters the gradient of every head's loss against random targets
    on ``obs`` (float32 rows): the module doc."""
    generator = torch.Generator().manual_seed(seed)

    def uniform(like: torch.Tensor) -> torch.Tensor:
        return torch.rand(like.shape, generator=generator).to(like.device)

    model.zero_grad(set_to_none=True)
    out, seated = revive._outputs(model, obs)
    loss = obs.new_zeros(())
    for name in ("policy", "soft_policy"):
        if name in out:
            legal = out[name] > MASKED_LOGIT / 2
            target = uniform(out[name]) * legal
            target = target / target.sum(dim=1, keepdim=True).clamp_min(1e-9)
            loss = loss - (target * F.log_softmax(out[name], dim=1) * legal).sum(dim=1).mean()
    loss = loss + (F.binary_cross_entropy_with_logits(out["value"], uniform(out["value"]), reduction="none")
                   * seated).sum() / seated.sum().clamp_min(1)
    if "outcome" in out:
        valid = torch.cat((seated, torch.ones_like(seated[:, :1])), dim=1)
        loss = loss + (((out["outcome"] - uniform(out["outcome"])) ** 2) * valid).sum() / valid.sum()
    loss.backward()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", help="a checkpoint ref (run@eN) or a checkpoint file")
    parser.add_argument("state", type=Path, help="the trainer_state.pt whose replay is sampled")
    parser.add_argument("--rows", type=int, default=revive.SAMPLE_ROWS, help="replay positions sampled (8192)")
    parser.add_argument("--batch", type=int, default=2048, help="positions of the gradient check (2048)")
    parser.add_argument("--seed", type=int, default=0, help="seed of the new rows and of the random targets (0)")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)

    path = Path(args.checkpoint)
    ckpt = Checkpoint.load(path) if path.is_file() else load_checkpoint(args.checkpoint)
    model = ckpt.model(part="all", device=args.device).eval()
    if not revive.is_graph(model):
        raise SystemExit(f"{ckpt.ref}: not a graph network ({type(model).__name__}); there is nothing to revive")
    state = torch.load(args.state, map_location="cpu", mmap=True, weights_only=False)
    replay = find_replay(state)
    obs = revive.sample(replay["obs"], int(replay["size"]), args.rows)
    obs = obs.clone() if isinstance(obs, torch.Tensor) else np.array(obs)
    theirs = same_weights(model, state.get("model"))
    print(f"{ckpt.ref}: {type(model).__name__}, {sum(p.numel() for p in model.parameters()):,} weights")
    print(f"{args.state}: epoch {state.get('epoch', '?')}, {len(obs):,} of {int(replay['size']):,} replay positions; "
          f"{'holds' if theirs else 'does not hold'} the checkpoint's weights")

    revived = copy.deepcopy(model)
    optimizer = None
    if theirs and "optimizer" in state:
        optimizer = torch.optim.AdamW(revived.parameters())
        load_optimizer_state(optimizer, state["optimizer"], revived)  # either grouping of the state
    del state, replay
    note("counting the dead units")
    before = revive.dead_units(model, obs)
    note("reviving them in a copy")
    revival = revive.revive(revived, optimizer, obs, seed=args.seed)
    note("counting again")
    after = revive.dead_units(revived, obs)

    found = {site.name: site for site in revive.sites(revived)}
    note(f"one gradient on {min(args.batch, len(obs)):,} positions")
    picked = torch.randperm(len(obs), generator=torch.Generator().manual_seed(args.seed))[: args.batch].sort().values
    rows = obs[picked] if isinstance(obs, torch.Tensor) else torch.from_numpy(obs[picked.numpy()])
    gradients(revived, rows.to(device=args.device, dtype=torch.float32), args.seed)
    learning: dict[str, tuple[int, int]] = {}
    for name, index in revival.index.items():
        site, index = found[name], index.to(args.device)
        outgoing = (site.outgoing.weight.grad[:, index] != 0).any(dim=0)
        incoming = torch.stack([(linear.weight.grad[index] != 0).any(dim=1) for linear in site.incoming]).any(dim=0)
        incoming |= site.incoming[0].bias.grad[index] != 0
        learning[name] = (int(outgoing.sum()), int(incoming.sum()))
    note("done")

    print()
    print(table(("site", "units", "dead", "revive", "share", "firing after", "outgoing grad", "own grad"),
                [(row["name"], row["units"], row["dead"], row["revived"],
                  f"{row['share']:.3f}" if row["revived"] else "-", row["firing"],
                  *(learning.get(row["name"]) or ("-", "-"))) for row in revival.rows]))
    print()
    groups = [group for group in revive.GROUPS if f"revive/{group}" in revival.logs()]
    totals = {group: [sum(row[key] for row in revival.rows if row["group"] == group) for key in ("units", "dead", "revived")]
              for group in groups}
    heard = {group: sum(learning[row["name"]][0] for row in revival.rows if row["group"] == group and row["revived"])
             for group in groups}
    print(table(("group", "units", "dead", "revive", "dead before", "dead after", "outgoing grad", "share"),
                [(group, *totals[group], before[f"units/dead_{group}"], after[f"units/dead_{group}"], heard[group],
                  f"{heard[group] / totals[group][2]:.1%}" if totals[group][2] else "-") for group in groups]
                + [("all", *[sum(totals[group][i] for group in groups) for i in range(3)],
                    sum(before[f"units/dead_{group}"] for group in groups),
                    sum(after[f"units/dead_{group}"] for group in groups), sum(heard.values()),
                    f"{sum(heard.values()) / revival.units:.1%}" if revival.units else "-")]))
    print()
    print(f"message passing layers (left alone): {before['units/dead_trunk']} dead before, "
          f"{after['units/dead_trunk']} after")
    print("largest output difference on the sample: "
          + ", ".join(f"{name} {diff:.1e}" for name, diff in revival.diffs.items())
          + f"; over all {revival.max_diff:.1e} (the trainer's limit {revive.TOLERANCE:.0e})")
    own = sum(count for _, count in learning.values())
    print(f"gradient of one loss on {len(picked):,} positions: {sum(heard.values())} of {revival.units} revived units "
          f"have a gradient on their outgoing weights, {own} on their own")
    if optimizer is not None:
        print("optimizer: the state's AdamW moments, reset for the changed weights")
    else:
        print("optimizer: none (the state does not hold this checkpoint's weights)")
    print(revival.summary())
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""The plain mean of several checkpoints' weights, saved as a checkpoint of its own.

Every floating-point tensor is the mean over the given checkpoints (in float64, stored in the
tensor's own dtype); any other tensor must be equal in all of them. The file carries the last
checkpoint's header (config, code, epoch, agent steps) and no run: an eval that plays it files
its record under ``runs/_evals``. ``--score`` prints, for each given trainer state, the value
loss against the game results and the KL from the stored search policies on ``--positions``
evenly spaced replay rows, for the mean and for each end of the list.

    python tools/average_checkpoints.py OUT.pt REF [REF ...] [--score TRAINER_STATE ...]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from catanrl import checkpoint
from catanrl.runs import load_checkpoint


def mean_state(checkpoints):
    last = checkpoints[-1].state_dict
    state = dict(last)
    for key, tensor in last.items():
        if tensor.is_floating_point():
            state[key] = (sum(c.state_dict[key].double() for c in checkpoints) / len(checkpoints)).to(tensor.dtype)
        elif not all(torch.equal(c.state_dict[key], tensor) for c in checkpoints):
            raise SystemExit(f"{key}: not a float tensor and not equal in every checkpoint")
    return state


def replay_rows(path, positions):
    state = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    replay = next(v for v in state.values() if isinstance(v, dict) and "obs" in v)
    index = torch.arange(positions) * (int(replay["size"]) // positions)
    return {key: replay[key][index].clone() for key in ("obs", "policy", "has_policy", "value", "present")}


@torch.no_grad()
def score(model, rows):
    """(value BCE, policy KL) of ``model`` on replay ``rows``."""
    bce = weight = kl = 0.0
    count = 0
    for start in range(0, len(rows["obs"]), 512):
        part = {key: value[start:start + 512] for key, value in rows.items()}
        logits, value_logits, _, _ = model.training_heads(part["obs"].float())
        loss = torch.nn.functional.binary_cross_entropy_with_logits(value_logits.float(), part["value"],
                                                                    reduction="none")
        bce += float((loss * part["present"]).sum())
        weight += float(part["present"].sum())
        has = part["has_policy"]
        if has.any():
            target = part["policy"][has].float()
            log_policy = torch.log_softmax(logits[has].float(), -1).clamp_min(-50)
            kl += float((target * (torch.log(target.clamp_min(1e-12)) - log_policy)).sum())
            count += int(has.sum())
    return bce / weight, kl / max(count, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("refs", nargs="+")
    parser.add_argument("--score", nargs="*", default=[], metavar="TRAINER_STATE")
    parser.add_argument("--positions", type=int, default=4096)
    args = parser.parse_args()

    checkpoints = [load_checkpoint(ref) for ref in args.refs]
    last = checkpoints[-1]
    model = last.model(part="all", device="cpu")
    model.load_state_dict(mean_state(checkpoints))
    ref = checkpoint.save(args.out, model, run=None, epoch=last.header["epoch"],
                          agent_steps=last.header["agent_steps"], config=last.header["config"],
                          code=last.header["code"])
    load_checkpoint(str(args.out)).model(part="all", device="cpu")  # the self-test
    print(f"mean of {len(checkpoints)} checkpoints -> {args.out}#{ref.weights_sha256[:12]}")
    for path in args.score:
        rows = replay_rows(path, args.positions)
        print(f"{path}: {args.positions} replay rows, value BCE and policy KL")
        ends = [("first", checkpoints[0]), ("last", last)]
        for name, net in [("mean", model.eval())] + [(n, c.model(part="all", device="cpu").eval()) for n, c in ends]:
            bce, kl = score(net, rows)
            print(f"  {name:5s} {bce:.4f}  {kl:.4f}")


if __name__ == "__main__":
    main()

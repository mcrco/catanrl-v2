"""The rollout's policy forward (``PufferPolicy.forward_eval``) by ``train.rollout_kernels``: the
compiled module against ``fused`` and ``fused16``, on the rows of real base-2p-fr games.

A checkpoint plays itself (``--envs`` games, the module's sampled actions); after ``--warmup``
steps each of ``--steps`` steps is run by every evaluator in turn and timed with the device
synchronized. Reported: milliseconds a step (median), seconds an epoch (``--horizon`` steps), and
against the module the mean and largest KL of the policies, the share of rows with the same best
action, and the largest value difference.

    env PATH=/opt/cuda/bin:$PATH .venv/bin/python tools/rollout_kernels_bench.py --ckpt CKPT.pt --out OUT.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--envs", type=int, default=1032, help="games (rows: twice that; the run's 1,032)")
    parser.add_argument("--warmup", type=int, default=300)
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--settle", type=int, default=8, help="first steps left out of the timings")
    parser.add_argument("--horizon", type=int, default=64)
    parser.add_argument("--memory-fraction", type=float, default=None, help="cap on the card's memory")
    args = parser.parse_args()
    import numpy as np
    import torch

    from catanrl.checkpoint import Checkpoint
    from catanrl.envs.puffer import CatanPufferEnv, plan_env
    from catanrl.train.puffer_policy import PufferPolicy, RolloutKernels

    if args.memory_fraction:
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    ckpt = Checkpoint.load(args.ckpt)
    model = ckpt.model("all").eval().cuda()
    plan = plan_env({"scenarios": [{"game": "base-2p-fr", "maps": 256, "turn_limit": 1000}]}, pool_seed=1)
    env = CatanPufferEnv(plan.scenarios, names=["fr"], num_envs=args.envs, dims=plan.dims, level=ckpt.levels["level"],
                         threads=4, seed=1, dice_state=ckpt.dice_state)
    env.reset(1)
    policies = {"torch": PufferPolicy(model, num_rows=env.num_agents, compile=True)}
    for kernels in ("fused", "fused16"):
        policies[kernels] = PufferPolicy(model, num_rows=env.num_agents,
                                         rollout_kernels=RolloutKernels(model, kernels, "cuda"))
    generator = torch.Generator().manual_seed(1)
    times = {name: [] for name in policies}
    stats = {name: {"kl_sum": 0.0, "kl_max": 0.0, "same": 0, "rows": 0, "value_max": 0.0} for name in policies}
    for step in range(args.warmup + args.steps):
        obs = torch.from_numpy(env.observations.copy()).cuda()
        out = {}
        for name, policy in policies.items():
            if step < args.warmup and name != "torch":
                continue
            torch.cuda.synchronize()
            start = time.perf_counter()
            with torch.no_grad():
                out[name] = policy.forward_eval(obs)
            torch.cuda.synchronize()
            if step >= args.warmup + args.settle:
                times[name].append(1e3 * (time.perf_counter() - start))
        logits, values = out["torch"]
        if step >= args.warmup:
            acting = policies["torch"].acted(obs)
            want = torch.log_softmax(logits[acting].double(), 1)
            for name in out:
                got = torch.log_softmax(out[name][0][acting].double(), 1)
                kl = (want.exp() * (want - got)).sum(1)
                s = stats[name]
                s["kl_sum"] += float(kl.sum())
                s["kl_max"] = max(s["kl_max"], float(kl.max()))
                s["same"] += int((got.argmax(1) == want.argmax(1)).sum())
                s["rows"] += int(acting.sum())
                s["value_max"] = max(s["value_max"], float((out[name][1] - values).abs().max()))
        probs = torch.softmax(logits.float().cpu(), 1)
        env.step(torch.multinomial(probs, 1, generator=generator).squeeze(1).numpy().astype(np.int32))
    result = {"ckpt": args.ckpt, "envs": args.envs, "steps": args.steps, "evaluators": {}}
    for name, s in stats.items():
        ms = statistics.median(times[name])
        result["evaluators"][name] = {
            "step_ms": ms, "epoch_s": ms * args.horizon / 1e3, "rows_per_step": s["rows"] / args.steps,
            "kl_mean": s["kl_sum"] / s["rows"], "kl_max": s["kl_max"], "same_best": s["same"] / s["rows"],
            "value_max_diff": s["value_max"],
            "exact_steps": policies[name].pop_rollout_kernels().get("exact_steps", 0.0)}
        print(name, result["evaluators"][name], flush=True)
    Path(args.out).write_text(json.dumps(result, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

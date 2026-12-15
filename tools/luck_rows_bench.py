"""The luck rows of a PPO rollout, valued by each ``train.luck_kernels`` evaluator: speed,
agreement with the float32 module, and how much of the advantage variance each one removes.

A checkpoint (``--ckpt``: a ``.pt`` path, read-only) plays ``--envs`` base-2p-fr games against
itself, sampling its policy as the trainer's rollout does (``PufferPolicy.forward_eval``,
``--compile`` as ``runtime.compile``). After ``--warmup`` steps (the games spread over their
phases; nothing is valued) every step of a ``--steps`` rollout hands the same engine rows to
one :class:`~catanrl.train.luck.LuckBaseline` per evaluator, the trainer's own code path:

    torch            the rollout's module (``luck_kernels: torch``, what a run does today)
    torch+dedup      the same with byte-identical rows valued once
    fused            the float32 kernels, the whole forward (``value_only`` off)
    fused+vo         ... stopping at the value head
    fused+vo+count   ... and hashing the rows to count identical ones (``luck_kernels: fused``)
    fused+dedup      ... the whole forward, identical rows valued once
    fused+vo+dedup   ... value head only, identical rows valued once
    fused16...       the same five with the half-precision kernels (``+vo+count``: ``fused16``)

Per evaluator: the seconds its luck forwards took (upload, forward, download, as the trainer
times ``luck/forward_s``; the first ``--settle`` steps are left out of every timing: compiles
and first calls), rows a second, those seconds scaled to ``--scale-rows`` rows (620,000: an
epoch of the reference run), the largest and the RMS difference of its per-slot values from
the float32 module's on the chance rows, the share of live rows that are byte-identical to
an earlier row of their forward call (``duplicate_share``: exact with ``dedup``, by hash with
``count``, null otherwise), the steps valued again in float32 (``exact_steps``), and on the same
rollout the variance of the advantages with its luck over the variance without any
(``advantage_var_ratio`` at ``--gae-lambda``, ``mc_advantage_var_ratio`` at lambda 1: the
share of the variance left; ``trainer.apply_luck``'s numbers). The rollout's stored values
are the module's for every evaluator, as in training. ``refresh``: the kernels' fold of the
weights (``LuckKernels.refresh``, what a run pays once per epoch), median and largest of
``--refreshes`` folds, and the first build (extension load included).

``--moves`` adds ``train.luck_moves`` (move rows and decision rows). ``--device cpu`` runs
the two torch evaluators only (the kernels are CUDA's): the duplicate share and the
variances without a GPU.

The kernels build with nvcc and ninja on PATH (tools/kernels_check.py); the card should be
free. A progress line per step goes to stderr; nothing is written but ``--out`` (JSON).

    P=PATH=<a directory with ninja>:/opt/cuda/bin:$PATH
    env $P PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python tools/luck_rows_bench.py \\
        --out /home/marco/.cache/catanrl-luck-kernels/luck_rows_bench.json
    CUDA_VISIBLE_DEVICES= .venv/bin/python tools/luck_rows_bench.py --device cpu --envs 64 --steps 24 \\
        --warmup 200 --no-compile --out /tmp/x.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace

DEFAULT_CKPT = "/home/marco/dev/catanrl-v2/runs/graph-m-2p-luck-warm/main/checkpoints/e003500.pt"


def say(text: str) -> None:
    print(text, file=sys.stderr, flush=True)


def parse(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ckpt", default=DEFAULT_CKPT, help="checkpoint path (.pt), read-only")
    parser.add_argument("--out", required=True, help="where the JSON goes")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--envs", type=int, default=512, help="games side by side (rows: twice that)")
    parser.add_argument("--warmup", type=int, default=300, help="steps played before the rollout")
    parser.add_argument("--steps", type=int, default=64, help="the rollout's steps (the run's horizon: 64)")
    parser.add_argument("--settle", type=int, default=4, help="first steps left out of the timings")
    parser.add_argument("--moves", action="store_true", help="train.luck_moves: move rows too")
    parser.add_argument("--threads", type=int, default=4, help="the VecEnv's threads and torch's CPU threads")
    parser.add_argument("--chunk", type=int, default=2048, help="rows per luck forward (max_minibatch_size)")
    parser.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True,
                        help="torch.compile the module's heads as runtime.compile does")
    parser.add_argument("--evaluators", default=None,
                        help="comma-separated names from the list above (default: all the device runs)")
    parser.add_argument("--scale-rows", type=int, default=620_000)
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--refreshes", type=int, default=20)
    parser.add_argument("--maps", type=int, default=256)
    parser.add_argument("--seed", type=int, default=1)
    return parser.parse_args(argv)


def evaluator_names(device: str) -> list[str]:
    names = ["torch", "torch+dedup"]
    if device == "cuda":
        for kernels in ("fused", "fused16"):
            names += [kernels, f"{kernels}+vo", f"{kernels}+vo+count", f"{kernels}+dedup", f"{kernels}+vo+dedup"]
    return names


def main(argv=None) -> int:
    args = parse(argv)
    import numpy as np
    import torch

    from catanrl._puffer import import_pufferl
    from catanrl.checkpoint import Checkpoint
    from catanrl.envs.puffer import CatanPufferEnv, plan_env
    from catanrl.train.luck import LuckBaseline, LuckKernels, position_values
    from catanrl.train.puffer_policy import PufferPolicy

    pufferl = import_pufferl()
    torch.set_num_threads(args.threads)
    names = args.evaluators.split(",") if args.evaluators else evaluator_names(args.device)
    unknown = sorted(set(names) - set(evaluator_names(args.device)))
    if unknown:
        raise SystemExit(f"evaluators {unknown} do not run on {args.device}: {evaluator_names(args.device)}")
    if "torch" not in names:
        names = ["torch", *names]  # the reference of every difference
    device = torch.device(args.device)

    ckpt = Checkpoint.load(args.ckpt)
    model = ckpt.model("all").eval().to(device)
    plan = plan_env({"scenarios": [{"game": "base-2p-fr", "maps": args.maps, "turn_limit": 1000}]},
                    pool_seed=args.seed)
    if dict(plan.dims) != dict(ckpt.dims):
        raise SystemExit(f"the checkpoint's dims {ckpt.dims} are not base-2p-fr's {dict(plan.dims)}")
    env = CatanPufferEnv(plan.scenarios, names=["fr"], num_envs=args.envs, dims=plan.dims,
                         level=ckpt.levels["level"], threads=args.threads, seed=args.seed,
                         dice_state=ckpt.dice_state, luck=True, **({"luck_moves": True} if args.moves else {}))
    env.reset(args.seed)
    rows, players = env.num_agents, env.max_players
    policy = PufferPolicy(model, num_rows=rows, compile=args.compile)
    generator = torch.Generator().manual_seed(args.seed)

    def act(logits: torch.Tensor) -> None:
        probs = torch.softmax(logits.detach().float().cpu(), dim=1)
        env.step(torch.multinomial(probs, 1, generator=generator).squeeze(1).numpy().astype(np.int32))

    say(f"checkpoint {args.ckpt} (epoch {ckpt.ref.epoch}), {args.envs} games, {args.device}, "
        f"compile {args.compile}, moves {args.moves}")
    started = time.perf_counter()
    for step in range(args.warmup):
        with torch.no_grad():
            logits, _ = policy.forward_eval(torch.from_numpy(env.observations).to(device))
        act(logits)
        if (step + 1) % 25 == 0 or step + 1 == args.warmup:
            elapsed = time.perf_counter() - started
            say(f"warm-up {step + 1}/{args.warmup}  {elapsed:.0f}s  eta "
                f"{elapsed * (args.warmup - step - 1) / (step + 1):.0f}s")

    # one baseline per evaluator, all on the same steps
    refresh = {}
    evaluators = {}
    for name in names:
        parts = name.split("+")
        kernels, value_only, dedup = parts[0], "vo" in parts, "dedup" in parts
        if kernels == "torch":
            critic = policy
        else:
            if device.type == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            luck_kernels = LuckKernels(model, kernels, device, value_only=value_only)
            if device.type == "cuda":
                torch.cuda.synchronize()
            built = time.perf_counter() - start
            critic = SimpleNamespace(model=model, luck_kernels=luck_kernels, outcome_values=luck_kernels)
            if kernels not in refresh:
                times = []
                for _ in range(args.refreshes):
                    before = luck_kernels.refresh_s
                    luck_kernels.refresh()
                    times.append(luck_kernels.refresh_s - before)
                refresh[kernels] = {"first_build_s": built, "median_ms": 1e3 * statistics.median(times),
                                    "max_ms": 1e3 * max(times), "folds": len(times)}
                say(f"refresh {kernels}: median {refresh[kernels]['median_ms']:.2f} ms, max "
                    f"{refresh[kernels]['max_ms']:.2f} ms, first build {built:.2f} s")
        baseline = LuckBaseline(env, horizon=args.steps, chunk=args.chunk, moves=args.moves,
                                own_values=kernels != "torch", dedup=dedup, count_duplicates="count" in parts)
        baseline.begin()
        evaluators[name] = {"critic": critic, "baseline": baseline, "kernels": kernels, "step_s": [],
                            "step_rows": [], "step_valued": [], "step_distinct": [], "diff_max": 0.0,
                            "diff_sq": 0.0, "diff_n": 0}

    values = torch.zeros(rows, args.steps)
    rewards, terminals = torch.zeros(rows, args.steps), torch.zeros(rows, args.steps)
    acted = torch.zeros(rows, args.steps, dtype=torch.bool)
    started = time.perf_counter()
    for step in range(args.steps):
        observations = torch.from_numpy(env.observations.copy()).to(device)
        with torch.no_grad():
            logits, step_values = policy.forward_eval(observations)
        values[:, step] = step_values.float().cpu()
        rewards[:, step] = torch.from_numpy(env.rewards.astype(np.float32))
        terminals[:, step] = torch.from_numpy(env.terminals.astype(np.float32))
        acted[:, step] = policy.acted(observations).cpu()
        # the step's live luck rows, the same for every evaluator (the kernels add the decision rows)
        chance = env.vec.chance_rows()
        common = 0
        if step > 0:
            common = int((chance["observer"] >= 0).sum())
            if args.moves:
                common += int((env.vec.move_rows()["observer"] >= 0).sum())
        for name, entry in evaluators.items():
            baseline = entry["baseline"]
            before = (baseline.forward_s, baseline.decision_rows, baseline.valued_rows, baseline.distinct_rows)
            if device.type == "cuda":
                torch.cuda.synchronize()
            if entry["kernels"] == "torch":
                baseline.observe(entry["critic"], device, logits, step_values)
            else:
                baseline.observe(entry["critic"], device, logits, None, observations)
            step_rows = common + baseline.decision_rows - before[1]
            entry["step_s"].append(baseline.forward_s - before[0])
            entry["step_rows"].append(step_rows)
            entry["step_valued"].append(baseline.valued_rows - before[2] if baseline.dedup else step_rows)
            entry["step_distinct"].append(baseline.distinct_rows - before[3])
        # the chance rows' values by each evaluator against the float32 module's (not timed)
        if step > 0 and int(chance["observer"].shape[0]):
            want = None
            for name, entry in evaluators.items():
                kernels = getattr(entry["critic"], "luck_kernels", None)
                if kernels is not None:
                    kernels.begin_step()
                got, _, _ = position_values(entry["critic"], device, chance["observations"], chance["observer"],
                                            chance["winner"], players, args.chunk)
                if name == "torch":
                    want = got
                gap = np.abs(got - want)
                entry["diff_max"] = max(entry["diff_max"], float(gap.max()))
                entry["diff_sq"] += float((gap ** 2).sum())
                entry["diff_n"] += int(gap.size)
        act(logits)
        elapsed = time.perf_counter() - started
        say(f"step {step + 1}/{args.steps}  {elapsed:.0f}s  eta {elapsed * (args.steps - step - 1) / (step + 1):.0f}s  "
            f"chance rows {int(chance['observer'].shape[0])}")

    def advantages(lam: float, reward: torch.Tensor) -> torch.Tensor:
        return pufferl.compute_puff_advantage(values, reward, terminals, torch.ones_like(values),
                                              torch.zeros_like(values), args.gamma, lam, 1.0, 1.0)

    steps_mask = acted.any(dim=1, keepdim=True).expand_as(acted).clone()
    steps_mask[:, -1] = False
    raw = {"advantage": float(advantages(args.gae_lambda, rewards)[steps_mask].var()),
           "mc_advantage": float(advantages(1.0, rewards)[steps_mask].var())}
    settle = min(args.settle, max(args.steps - 1, 0))
    out = {"ckpt": str(args.ckpt), "epoch": int(ckpt.ref.epoch), "device": args.device, "envs": args.envs,
           "steps": args.steps, "warmup": args.warmup, "settle": settle, "moves": bool(args.moves),
           "compile": bool(args.compile), "chunk": args.chunk, "threads": args.threads,
           "scale_rows": args.scale_rows, "gamma": args.gamma, "gae_lambda": args.gae_lambda,
           "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
           "advantage_var_raw": raw["advantage"], "mc_advantage_var_raw": raw["mc_advantage"],
           "refresh": refresh, "evaluators": {}}
    say("")
    say(f"{'evaluator':<18}{'rows/s':>10}{'s/620k':>9}{'dup':>7}{'max diff':>10}{'rms diff':>10}"
        f"{'adv var':>9}{'mc var':>8}{'exact':>6}")
    for name, entry in evaluators.items():
        baseline = entry["baseline"]
        luck = torch.from_numpy(baseline.luck.copy())
        corrected = rewards - luck
        stats = {
            "advantage_var": float(advantages(args.gae_lambda, corrected)[steps_mask].var()),
            "mc_advantage_var": float(advantages(1.0, corrected)[steps_mask].var()),
            "luck_abs_mean": float(luck[:, 1:][steps_mask[:, :-1]].abs().mean()),
        }
        stats["advantage_var_ratio"] = stats["advantage_var"] / raw["advantage"] if raw["advantage"] else None
        stats["mc_advantage_var_ratio"] = (stats["mc_advantage_var"] / raw["mc_advantage"]
                                           if raw["mc_advantage"] else None)
        seconds = sum(entry["step_s"][settle:])
        rows_timed = sum(entry["step_rows"][settle:])
        valued = sum(entry["step_valued"][settle:])
        rate = rows_timed / seconds if seconds > 0 else None
        stats.update({
            "forward_s": seconds, "rows": rows_timed, "valued_rows": valued,
            "rows_per_s": rate, "scaled_s": args.scale_rows / rate if rate else None,
            "duplicate_share": (1.0 - sum(entry["step_distinct"][settle:]) / rows_timed
                                if rows_timed and (baseline.dedup or baseline.count_duplicates) else None),
            "value_max_diff": entry["diff_max"],
            "value_rms_diff": (entry["diff_sq"] / entry["diff_n"]) ** 0.5 if entry["diff_n"] else 0.0,
            "exact_steps": int(baseline.exact_steps),
            "luck_max_diff": float((luck - torch.from_numpy(evaluators["torch"]["baseline"].luck)).abs().max()),
        })
        out["evaluators"][name] = stats
        share = "-" if stats["duplicate_share"] is None else f"{stats['duplicate_share']:.3f}"
        say(f"{name:<18}{rate or 0:>10.0f}{stats['scaled_s'] or 0:>9.2f}{share:>7}"
            f"{stats['value_max_diff']:>10.2e}{stats['value_rms_diff']:>10.2e}"
            f"{stats['advantage_var_ratio'] or 0:>9.4f}{stats['mc_advantage_var_ratio'] or 0:>8.4f}"
            f"{stats['exact_steps']:>6d}")
    base = out["evaluators"]["torch"]
    for name, stats in out["evaluators"].items():
        if stats["scaled_s"] and base["scaled_s"]:
            stats["speedup_vs_torch"] = base["scaled_s"] / stats["scaled_s"]
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1) + "\n")
    say(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

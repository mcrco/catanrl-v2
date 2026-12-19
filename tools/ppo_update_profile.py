"""Where the GPU time of one PPO update goes: ``torch.profiler`` over one real ``train()`` of
the trainer at a run's settings.

The experiment file (``--config``, default graph-m-2p-luck-warm: minibatches of 16,384 row
steps in micro-batches of 2,048, float32, Muon, ``runtime.compile``) is resolved as the runner
resolves it, without its ``eval``, ``init_from`` and ``meta`` sections, and trained by
``catanrl.train.puffer.train_ppo`` itself with a writer that keeps nothing: the network starts
from ``--ckpt``'s weights (a ``.pt`` path, read-only; the optimizer's state is new), plays
``--warm-epochs`` whole epochs (rollout and update: the compiles, cuBLAS' first calls, the
optimizer's first steps), then one more epoch whose update, ``CatanPuffeRL.train()``, runs
under the profiler (CPU and CUDA activities, input shapes recorded). No run is created and
nothing is written but ``--out`` (PuffeRL's ``data_dir`` is a private cache directory it
does not write to either).

The split. Every profiled CPU-side operator event carries the GPU time of the kernels it
launched itself (``self_device_time_total``); each is filed under a phase and a group:

    phase      forward (inside ``PufferPolicy.forward``), backward (under an autograd node:
               ``autograd::engine::evaluate_function``, the compiled backward included),
               optimizer (inside ``CatanPuffeRL.optimizer_step``: the norm clip, Muon's step,
               zero_grad), other (the advantages, the sampling, the minibatch copies, the
               losses, the value-loss hook)
    group      topology        the incidence matrices. Eager (``--no-compile``): everything inside
                               ``catanrl.models.graph.model.topology``. Compiled: a ``bmm`` whose
                               operands are not hidden wide, and generated kernels named after
                               comparisons or ``arange`` (the rest of it is in ``fused``)
               bmm             the dense message-passing ``bmm`` (an operand ``hidden`` wide)
               gather          ``--message-passing gather`` / ``kernel``: the gathers over the neighbour
                               tables and their backward (``index_select``, ``index``, ``gather``,
                               ``index_add`` / ``scatter_add`` / ``index_put``, the custom operators
                               ``catanrl::gather_sum`` / ``assemble`` / ``assemble_backward``, and
                               generated kernels named after an indexing operator)
               gemm            ``addmm`` / ``mm`` / ``linear`` (the Linear layers)
               norm_act        layer norm and activations (and the compiled kernels fused from them)
               fused           other compiled (triton) kernels: fused pointwise and reductions
               host_sync       ``nonzero``, ``item`` / ``_local_scalar_dense``, copies to the host
               other           everything else

so "backward / gemm" is the backward of the Linear layers, and so on. Under ``torch.compile``
the pointwise operators are fused into generated kernels whose names list what they fuse:
those are filed by name, which is a reading, not a fact; ``--no-compile`` profiles the eager
update, where every operator and autograd node is its own event. ``by_op`` (the ``--top``
largest phase / operator rows) and ``by_kernel`` (the largest GPU kernels by name, from the
device's own events) are in the JSON to check the filing against. Host syncs cost the CPU
waiting, not GPU time: their CPU time and counts are listed beside.

``--device cpu`` is a smoke of the plumbing: each aten operator's own CPU time stands in for
the GPU time, so the table shows where the filing puts things, not what a GPU spends.

Also: the wall time of the profiled ``train()`` and of the warm one before it (no profiler),
and, for reference, the forward alone (no gradient) of one real micro-batch's acting rows
through the module as the trainer compiles it and through
:class:`~catanrl.models.graph.kernels.FusedGraph` (float32), the median of 30.

``--message-passing`` sets ``model.args.message_passing`` (dense, gather, kernel:
:mod:`catanrl.models.graph.sparse`) on the same weights, and ``--formulation`` how ``gather`` is
written. ``update_s_per_epoch`` scales the last unprofiled update's wall time to 132,096 row steps
x 2 passes (the run's epoch; at the run's settings it is that update's time).

    P=PATH=<a directory with ninja>:/opt/cuda/bin:$PATH
    env $P PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True WANDB_MODE=disabled .venv/bin/python \\
        tools/ppo_update_profile.py --out /home/marco/.cache/catanrl-luck-kernels/ppo_update_profile.json
    CUDA_VISIBLE_DEVICES= .venv/bin/python tools/ppo_update_profile.py --device cpu --envs 16 --horizon 8 \\
        --no-compile --no-luck --out /tmp/x.json      # a smoke of the plumbing: CPU times only
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CKPT = "/home/marco/dev/catanrl-v2/runs/graph-m-2p-luck-warm/main/checkpoints/e003500.pt"
DEFAULT_CONFIG = ROOT / "configs" / "experiments" / "graph-m-2p-luck-warm.yaml"
CACHE = Path.home() / ".cache" / "catanrl-luck-kernels" / "profile"

TOPOLOGY_WORDS = ("eq", "arange", "one_hot", "scatter", "sort", "searchsorted")
GATHER_OPS = ("index_select", "index", "gather", "take_along_dim", "index_add", "index_add_", "scatter_add",
              "scatter_add_", "index_put", "index_put_", "_index_put_impl_", "gather_sum", "assemble",
              "assemble_backward")
GATHER_WORDS = ("index_select", "index", "gather", "index_put", "scatter_add")
#: The run's epoch: 1,032 games x 2 rows x 64 steps, each trained on twice.
RUN_ROW_STEPS, RUN_PASSES = 132_096, 2
NORM_ACT_WORDS = ("layer_norm", "var_mean", "relu", "threshold", "sigmoid", "tanh", "gelu", "silu", "softplus")
SYNC_OPS = ("aten::nonzero", "aten::item", "aten::_local_scalar_dense", "aten::is_nonzero")


def say(text: str) -> None:
    print(text, file=sys.stderr, flush=True)


def parse(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="experiment YAML (one variant)")
    parser.add_argument("--ckpt", default=DEFAULT_CKPT, help="checkpoint path (.pt) the weights start from")
    parser.add_argument("--out", required=True, help="where the JSON goes")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--warm-epochs", type=int, default=1, help="whole epochs before the profiled one")
    parser.add_argument("--envs", type=int, default=None, help="env.num_envs (default: the config's)")
    parser.add_argument("--horizon", type=int, default=None, help="train.bptt_horizon (default: the config's)")
    parser.add_argument("--threads", type=int, default=4, help="runtime.threads and torch's CPU threads")
    parser.add_argument("--compile", action=argparse.BooleanOptionalAction, default=None,
                        help="runtime.compile (default: the config's)")
    parser.add_argument("--luck", action=argparse.BooleanOptionalAction, default=None,
                        help="train.luck_baseline (default: the config's); --no-luck: a faster rollout, and the "
                             "update without the unclamped targets' two host syncs per micro-batch")
    parser.add_argument("--update-epochs", type=int, default=None,
                        help="train.update_epochs (default: the config's; 1 halves the profile's events)")
    parser.add_argument("--message-passing", default=None, choices=["dense", "gather", "kernel"],
                        help="model.args.message_passing (default: the config's)")
    parser.add_argument("--formulation", default=None,
                        help="catanrl.models.graph.sparse.FORMULATION: how gather is written (default: the module's)")
    parser.add_argument("--top", type=int, default=40, help="rows of by_op and by_kernel")
    parser.add_argument("--forward-repeats", type=int, default=30)
    return parser.parse_args(argv)


def load_config(args: argparse.Namespace) -> dict:
    import yaml

    from catanrl.config import resolve

    raw = yaml.safe_load(Path(args.config).read_text())
    for section in ("eval", "init_from", "meta"):
        raw.pop(section, None)
    raw.setdefault("runtime", {})
    raw["runtime"].update(device=args.device, threads=args.threads)
    if args.compile is not None:
        raw["runtime"]["compile"] = bool(args.compile)
    if args.envs is not None:
        raw["env"]["num_envs"] = int(args.envs)
    if args.horizon is not None:
        raw["train"]["bptt_horizon"] = int(args.horizon)
    if args.update_epochs is not None:
        raw["train"]["update_epochs"] = int(args.update_epochs)
    if args.luck is not None:
        raw["train"]["luck_baseline"] = bool(args.luck)
        if not args.luck:
            for key in ("luck_fraction", "luck_moves", "luck_kernels"):
                raw["train"].pop(key, None)
    if args.message_passing is not None:
        model = raw["model"] = dict(raw["model"])
        model["args"] = {**(model.get("args") or {}), "message_passing": args.message_passing}
    rows = int(raw["env"]["num_envs"]) * 2 * int(raw["train"]["bptt_horizon"])
    raw["train"]["total_timesteps"] = rows * (args.warm_epochs + 1)
    raw["train"]["checkpoint_interval"] = 10**9
    if args.envs is not None or args.horizon is not None:  # a smoke: the minibatches must fit the batch
        raw["train"]["minibatch_size"] = min(int(raw["train"]["minibatch_size"]), rows)
        raw["train"]["max_minibatch_size"] = min(int(raw["train"]["max_minibatch_size"]),
                                                 int(raw["train"]["minibatch_size"]))
    name = raw.pop("name", "profile")
    return resolve(raw, experiment=f"{name}-profile", variant="main")


class NullWriter:
    """A run writer that keeps nothing (no run directory, no checkpoint, no metrics file)."""

    mode = "new"
    launch = 0
    stop_reason = None

    def __init__(self) -> None:
        CACHE.mkdir(parents=True, exist_ok=True)
        self.path = CACHE
        self.rows: list[dict] = []
        self.status = None

    def record_runtime(self, runtime) -> None:
        self.runtime = runtime

    def save_checkpoint(self, model, *, epoch, agent_steps):
        return SimpleNamespace(path="(not saved)", epoch=epoch, agent_steps=agent_steps)

    def save_trainer_state(self, state) -> None:
        pass

    def should_stop(self) -> bool:
        return False

    def log(self, logs, step) -> None:
        self.rows.append(dict(logs))

    def finish(self, status) -> None:
        self.status = status


def self_device_us(event) -> float:
    for name in ("self_device_time_total", "self_cuda_time_total"):
        value = getattr(event, name, None)
        if value is not None:
            return float(value)
    return 0.0


def phase_of(event) -> str:
    """forward / backward / optimizer / other, from the event's ancestors on its thread."""
    phase = "other"
    node = event
    while node is not None:
        name = node.name
        if name.startswith("autograd::engine::evaluate_function") or name.endswith("Backward") \
                or "Backward0" in name or name == "catanrl::backward":
            return "backward"
        if name == "catanrl::optimizer_step" or name.startswith("Optimizer.step"):
            phase = "optimizer"
        elif name == "catanrl::forward" and phase == "other":
            phase = "forward"
        node = node.cpu_parent
    return phase


def group_of(event, hidden: int) -> str:
    """The group of one operator event (see the module's docstring)."""
    name = event.name
    short = name.split("::")[-1]
    if name in SYNC_OPS:
        return "host_sync"
    node = event.cpu_parent
    while node is not None:  # eager only: the region around catanrl.models.graph.model.topology
        if node.name == "catanrl::topology":
            return "topology"
        if node.name.split("::")[-1] in ("gather_sum", "assemble", "assemble_backward"):
            return "gather"  # what a custom operator's reference launches
        node = node.cpu_parent
    if short in GATHER_OPS:
        return "gather"
    if short in ("bmm", "baddbmm"):
        shapes = [shape for shape in (getattr(event, "input_shapes", None) or []) if shape]
        wide = any(len(shape) == 3 and shape[-1] == hidden for shape in shapes)
        return "bmm" if wide or not shapes else "topology"
    if short in ("addmm", "mm", "linear", "matmul", "addmv", "mv"):
        return "gemm"
    if name.startswith(("triton_", "cpp_fused")):
        words = name.lower()
        if any(word in words for word in NORM_ACT_WORDS):
            return "norm_act"
        if any(f"_{word}_" in words or words.endswith(f"_{word}") for word in TOPOLOGY_WORDS):
            return "topology"
        if any(f"_{word}_" in words or words.endswith(f"_{word}") for word in GATHER_WORDS):
            return "gather"
        return "fused"
    if any(word in short for word in NORM_ACT_WORDS) or short in ("clamp_min", "clamp_min_"):
        return "norm_act"
    if short in ("eq", "arange", "one_hot"):
        return "topology"
    if short in ("copy_", "to", "_to_copy"):
        return "copy"
    return "other"


def analyse(prof, hidden: int, top: int, cuda: bool = True) -> dict:
    import torch
    from torch.autograd import DeviceType

    events = prof.events()
    split: dict[tuple[str, str], list[float]] = defaultdict(lambda: [0.0, 0.0, 0])
    by_op: dict[tuple[str, str, str], list[float]] = defaultdict(lambda: [0.0, 0.0, 0])
    by_kernel: dict[str, list[float]] = defaultdict(lambda: [0.0, 0])
    device_total = 0.0
    for event in events:
        if event.device_type != DeviceType.CPU:
            duration = float(getattr(event, "device_time_total", 0.0) or getattr(event, "cuda_time_total", 0.0)
                             or 0.0)
            by_kernel[event.name][0] += duration
            by_kernel[event.name][1] += 1
            device_total += duration
            continue
        gpu, cpu = self_device_us(event), float(event.self_cpu_time_total)
        if not cuda:  # a CPU smoke: the operators' own CPU time stands in for the GPU time
            gpu = cpu if event.name.startswith(("aten::", "triton_", "cpp_fused")) else 0.0
        if gpu <= 0.0 and event.name not in SYNC_OPS:
            continue
        phase, group = phase_of(event), group_of(event, hidden)
        if group == "copy":  # a copy to the host is a sync; the rest are device copies
            group = "other"
        for table, key in ((split, (phase, group)), (by_op, (phase, group, event.name))):
            table[key][0] += gpu
            table[key][1] += cpu
            table[key][2] += 1
    attributed = sum(row[0] for row in split.values())
    ms = lambda us: us / 1e3
    out = {
        "gpu_ms_attributed": ms(attributed), "gpu_ms_device_events": ms(device_total),
        "split": [{"phase": phase, "group": group, "gpu_ms": ms(row[0]), "cpu_ms": ms(row[1]), "calls": row[2],
                   "gpu_share": row[0] / attributed if attributed else 0.0}
                  for (phase, group), row in sorted(split.items(), key=lambda item: -item[1][0])],
        "by_op": [{"phase": phase, "group": group, "op": op, "gpu_ms": ms(row[0]), "cpu_ms": ms(row[1]),
                   "calls": row[2]}
                  for (phase, group, op), row in sorted(by_op.items(), key=lambda item: -item[1][0])[:top]],
        "by_kernel": [{"kernel": name, "gpu_ms": ms(row[0]), "calls": row[1]}
                      for name, row in sorted(by_kernel.items(), key=lambda item: -item[1][0])[:top]],
        "host_syncs": [{"op": op, "phase": phase, "calls": row[2], "cpu_ms": ms(row[1])}
                       for (phase, group, op), row in sorted(by_op.items(), key=lambda item: -item[1][1])
                       if group == "host_sync"],
        "torch": torch.__version__,
        "time_is": "the GPU time of the kernels each operator launched" if cuda
                   else "CPU smoke: each aten operator's own CPU time (no GPU)",
    }
    return out


def forward_reference(policy, observations, repeats: int) -> dict:
    """The forward alone of one micro-batch's acting rows: the trainer's module and FusedGraph."""
    import torch

    model = policy.model
    acting = torch.nonzero(model.acting(observations)).squeeze(1)
    rows = observations.index_select(0, acting).contiguous()
    cuda = rows.device.type == "cuda"

    def timed(run) -> float:
        times = []
        for index in range(repeats + 5):
            if cuda:
                torch.cuda.synchronize()
            start = time.perf_counter()
            run()
            if cuda:
                torch.cuda.synchronize()
            if index >= 5:
                times.append(time.perf_counter() - start)
        return 1e3 * statistics.median(times)

    def module():
        with torch.no_grad():
            policy._heads(rows)

    out = {"micro_batch_rows": int(observations.shape[0]), "acting_rows": int(rows.shape[0]),
           "module_forward_ms": timed(module)}
    if cuda:
        from catanrl.models.graph.kernels import FusedGraph, FusedGraph16

        try:
            fused, half = FusedGraph(model), FusedGraph16(model)
            out["fused_forward_ms"] = timed(lambda: fused.forward(rows))
            out["fused_value_only_ms"] = timed(lambda: fused.value_only(rows))
            out["fused16_forward_ms"] = timed(lambda: half.forward(rows))
        except (ValueError, RuntimeError) as error:
            out["fused_error"] = str(error)
    return out


def main(argv=None) -> int:
    args = parse(argv)
    import torch
    from torch.profiler import ProfilerActivity, profile, record_function

    from catanrl.checkpoint import Checkpoint
    from catanrl.config import Variant, config_hash
    from catanrl.train import puffer
    from catanrl.train.puffer_policy import PufferPolicy

    torch.set_num_threads(args.threads)
    cfg = load_config(args)
    train = cfg["train"]
    say(f"config {args.config}: {cfg['env']['num_envs']} games x 2 rows x {train['bptt_horizon']} steps, "
        f"minibatch {train['minibatch_size']} / {train['max_minibatch_size']}, optimizer {train['optimizer']}, "
        f"precision {train['precision']}, compile {cfg['runtime'].get('compile', False)}, "
        f"luck {train.get('luck_baseline', False)}, device {args.device}")
    ckpt = Checkpoint.load(args.ckpt)
    build = puffer.build_policy_model

    def build_from_checkpoint(config, dims):
        model = build(config, dims)
        model.load_state_dict(ckpt.state_dict)
        say(f"weights: {args.ckpt} (epoch {ckpt.ref.epoch})")
        return model

    state = {"train_calls": 0, "prof": None, "walls": [], "observations": None, "policy": None, "epoch_start": None}
    original_train = puffer.CatanPuffeRL.train
    original_step = puffer.CatanPuffeRL.optimizer_step
    original_backward = puffer.CatanPuffeRL.backward
    original_forward = PufferPolicy.forward
    cuda = args.device == "cuda"

    def forward(self, observations, state_=None):
        if state["prof"] is not None and state["observations"] is None:
            state["observations"], state["policy"] = observations.detach().clone(), self
        with record_function("catanrl::forward"):
            return original_forward(self, observations, state_)

    def backward(self, loss):
        with record_function("catanrl::backward"):
            return original_backward(self, loss)

    def optimizer_step(self):
        with record_function("catanrl::optimizer_step"):
            return original_step(self)

    def profiled_train(self):
        index = state["train_calls"]
        state["train_calls"] += 1
        if cuda:
            torch.cuda.synchronize()
        collected = time.perf_counter() - state["epoch_start"] if state["epoch_start"] else None
        start = time.perf_counter()
        if index < args.warm_epochs:
            result = original_train(self)
            if cuda:
                torch.cuda.synchronize()
            state["walls"].append(time.perf_counter() - start)
            say(f"epoch {index + 1}/{args.warm_epochs + 1} (warm): rollout "
                f"{collected or 0:.1f}s, update {state['walls'][-1]:.1f}s")
            state["epoch_start"] = time.perf_counter()
            return result
        say(f"epoch {index + 1}/{args.warm_epochs + 1}: rollout {collected or 0:.1f}s, profiling the update ...")
        activities = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if cuda else [])
        with profile(activities=activities, record_shapes=True) as prof:
            state["prof"] = prof
            result = original_train(self)
            if cuda:
                torch.cuda.synchronize()
        state["walls"].append(time.perf_counter() - start)
        state["minibatches"] = int(self.total_minibatches)
        state["accumulate"] = int(self.accumulate_minibatches)
        say(f"profiled update: {state['walls'][-1]:.1f}s, {state['minibatches']} micro-batches, an optimizer step "
            f"every {state['accumulate']}")
        return result

    from catanrl.models.graph import model as graph
    from catanrl.models.graph import sparse as graph_sparse

    original_topology, original_sparse = graph.topology, graph_sparse.sparse_topology
    original_formulation = graph_sparse.FORMULATION
    if args.formulation is not None:
        if args.formulation not in graph_sparse.FORMULATIONS:
            raise SystemExit(f"--formulation is one of {sorted(graph_sparse.FORMULATIONS)}")
        graph_sparse.FORMULATION = args.formulation
    compiled = bool(cfg["runtime"].get("compile", False))

    def topology(rows, valid):
        with record_function("catanrl::topology"):
            return original_topology(rows, valid)

    def sparse_topology(rows, valid, kernel=False):
        with record_function("catanrl::topology"):
            return original_sparse(rows, valid, kernel)

    if not compiled:  # a compiled forward is left exactly as the trainer compiles it
        graph.topology = topology
        graph_sparse.sparse_topology = sparse_topology
    writer = NullWriter()
    variant = Variant(cfg.get("name") or "profile", "main", None, {}, cfg, config_hash(cfg))
    puffer.build_policy_model = build_from_checkpoint
    puffer.CatanPuffeRL.train = profiled_train
    puffer.CatanPuffeRL.optimizer_step = optimizer_step
    puffer.CatanPuffeRL.backward = backward
    PufferPolicy.forward = forward
    state["epoch_start"] = time.perf_counter()
    try:
        puffer.train_ppo(variant, writer)
    finally:
        graph.topology = original_topology
        graph_sparse.sparse_topology, graph_sparse.FORMULATION = original_sparse, original_formulation
        puffer.build_policy_model = build
        puffer.CatanPuffeRL.train = original_train
        puffer.CatanPuffeRL.optimizer_step = original_step
        puffer.CatanPuffeRL.backward = original_backward
        PufferPolicy.forward = original_forward
    if state["prof"] is None:
        raise SystemExit("the profiled epoch did not run")

    say("reading the profile ...")
    policy = state["policy"]
    hidden = int(getattr(getattr(policy.model, "backbone", None), "hidden", 0))
    out = {"config": str(args.config), "ckpt": str(args.ckpt), "device": args.device,
           "gpu": torch.cuda.get_device_name(0) if cuda else None,
           "envs": int(cfg["env"]["num_envs"]), "horizon": int(train["bptt_horizon"]),
           "minibatch_size": int(train["minibatch_size"]), "max_minibatch_size": int(train["max_minibatch_size"]),
           "update_epochs": int(train["update_epochs"]), "optimizer": train["optimizer"],
           "precision": train["precision"], "compile": bool(cfg["runtime"].get("compile", False)),
           "luck_baseline": bool(train.get("luck_baseline", False)), "warm_epochs": args.warm_epochs,
           "micro_batches": state["minibatches"], "accumulate": state["accumulate"],
           "update_wall_s_profiled": state["walls"][-1],
           "update_wall_s_warm": state["walls"][-2] if len(state["walls"]) > 1 else None}
    passes = int(cfg["env"]["num_envs"]) * 2 * int(train["bptt_horizon"]) * int(train["update_epochs"])
    message_passing = (cfg["model"].get("args") or {}).get("message_passing", "dense")
    out["message_passing"] = message_passing
    out["formulation"] = graph_sparse.FORMULATIONS and (args.formulation or original_formulation) \
        if message_passing == "gather" else None
    out["update_walls_s"] = list(state["walls"])
    out["update_s_per_epoch"] = (out["update_wall_s_warm"] * RUN_ROW_STEPS * RUN_PASSES / passes
                                 if out["update_wall_s_warm"] else None)
    out.update(analyse(state["prof"], hidden, args.top, cuda))
    say("timing the forward alone ...")
    out["forward_reference"] = forward_reference(policy, state["observations"], args.forward_repeats)

    say("")
    say(f"message passing {message_passing}" + (f" ({out['formulation']})" if out["formulation"] else "")
        + (f": {out['update_s_per_epoch']:.2f}s per epoch of {RUN_ROW_STEPS:,} row steps x {RUN_PASSES} passes "
           "(the last unprofiled update, scaled)" if out["update_s_per_epoch"] else ""))
    say(f"update: {out['update_wall_s_profiled']:.2f}s under the profiler"
        + (f", {out['update_wall_s_warm']:.2f}s without (the warm epoch)" if out["update_wall_s_warm"] else "")
        + f"; GPU time attributed {out['gpu_ms_attributed']:.0f} ms (device events {out['gpu_ms_device_events']:.0f} ms)")
    say(f"{'phase':<11}{'group':<11}{'GPU ms':>10}{'share':>8}{'CPU ms':>10}{'calls':>9}")
    for row in out["split"]:
        say(f"{row['phase']:<11}{row['group']:<11}{row['gpu_ms']:>10.1f}{row['gpu_share']:>8.1%}"
            f"{row['cpu_ms']:>10.1f}{row['calls']:>9d}")
    by_phase: dict[str, float] = defaultdict(float)
    for row in out["split"]:
        by_phase[row["phase"]] += row["gpu_ms"]
    out["by_phase_gpu_ms"] = dict(by_phase)
    say("by phase: " + ", ".join(f"{phase} {value:.0f} ms" for phase, value in sorted(by_phase.items())))
    say("host syncs: " + (", ".join(f"{row['op']} ({row['phase']}) x{row['calls']} {row['cpu_ms']:.0f} ms CPU"
                                    for row in out["host_syncs"]) or "none"))
    say(f"largest operators (the first {min(12, len(out['by_op']))} of by_op):")
    for row in out["by_op"][:12]:
        say(f"  {row['phase']:<10}{row['group']:<10}{row['gpu_ms']:>9.1f} ms  x{row['calls']:<7d}{row['op'][:70]}")
    reference = out["forward_reference"]
    say("forward alone, one micro-batch's acting rows (" + str(reference["acting_rows"]) + "): "
        + ", ".join(f"{key[:-3]} {value:.2f} ms" for key, value in reference.items() if key.endswith("_ms")))
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1) + "\n")
    say(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

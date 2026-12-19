"""One training step's network time by ``model.args.message_passing``: the forward and backward of
graph-m's heads on a fixed batch of real rows, for dense, every ``gather`` formulation
(:data:`catanrl.models.graph.sparse.FORMULATIONS`) and ``kernel``, eager and as the PPO trainer
compiles it (``torch.compile(model.heads, dynamic=True)``).

The rows are base-2p-fr positions at the full level (random play from the first ``--positions``
map seeds, tiled to ``--rows``: about a PPO micro-batch's acting rows), the network graph-m with a
shared trunk (``--ckpt``'s weights when given, else random at a trained scale), the loss a
weighted sum of every output. Each cell is the median of ``--repeats`` steps after warm steps, the
device synchronized around each; ``step`` is forward + backward + zeroing the gradients (no
optimizer), ``forward`` the forward alone without a gradient. Beside the times: the largest
differences from the dense network's outputs and gradients on the same rows.

    P=PATH=/opt/cuda/bin:$PATH
    env $P PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python tools/message_passing_bench.py \\
        --out /home/marco/.cache/catanrl-sparse/message_passing_bench.json
    CUDA_VISIBLE_DEVICES= .venv/bin/python tools/message_passing_bench.py --device cpu --rows 64 \\
        --positions 16 --repeats 3 --no-compile --out /tmp/x.json     # a smoke
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path


def say(text: str) -> None:
    print(text, file=sys.stderr, flush=True)


def parse(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--ckpt", default=None, help="a checkpoint (.pt) of a shared graph network on base-2p-fr")
    parser.add_argument("--rows", type=int, default=1024)
    parser.add_argument("--positions", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--warm", type=int, default=5)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True,
                        help="also time the compiled heads (--no-compile: eager only)")
    parser.add_argument("--eager", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--modes", default=None,
                        help="comma-separated: dense, kernel, gather:<formulation> (default: all)")
    return parser.parse_args(argv)


def positions(model, count: int, seed: int = 0):
    import numpy as np

    from catanrl import games
    from catanrl.envs.encoding import make_encoder

    config = games.load_game("base-2p-fr")
    encoder = make_encoder(model.dims, model.levels["level"], bool(model.levels.get("dice_state")))
    rng = np.random.default_rng(seed)
    out = []
    for i in range(count):
        game = config.cppanatron_game(map_seed=i, seed=i)
        for _ in range(int(rng.integers(0, 300))):
            if game.winning_color is not None:
                break
            actions = game.playable_actions
            game.execute(actions[int(rng.integers(len(actions)))])
        out.append(encoder.encode(game, game.current_player_index))
    return np.stack(out)


def build(mode: str, state, ckpt):
    import torch

    from catanrl.envs.encoding import action_size, dims_for, row_layout
    from catanrl.models import build_model

    extra = {} if mode == "dense" else {"message_passing": mode}
    if ckpt is not None:
        spec = {"class": ckpt.header["model"]["class"], "args": {**ckpt.header["model"]["args"], **extra}}
        dims, levels = ckpt.dims, ckpt.levels
        from catanrl.envs.encoding import critic_level_of, dice_state_of

        layout = row_layout(dims, levels["level"], critic_level_of(levels["level"], levels["critic_level"]),
                            dice_state_of(levels))
    else:
        dims, levels = dims_for(["base-2p-fr"]), {"level": "full"}
        spec = {"class": "graph", "args": {"hidden": 192, "global_hidden": 96, "layers": 4, "head_hidden": 256,
                                           "shared": True, **extra}}
        layout = row_layout(dims, "full")
    torch.manual_seed(0)
    model = build_model(spec, dims=dims, levels=levels, num_actions=action_size(dims), layout=layout)
    if state is not None:
        model.load_state_dict(state)
    elif ckpt is None:
        with torch.no_grad():
            for p in model.parameters():
                p.mul_(3.0)
    return model


def main(argv=None) -> int:
    args = parse(argv)
    import torch

    from catanrl.models.graph import sparse as graph_sparse

    torch.set_num_threads(args.threads)
    cuda = args.device == "cuda"
    ckpt = None
    if args.ckpt:
        from catanrl.checkpoint import Checkpoint

        ckpt = Checkpoint.load(args.ckpt)
    dense = build("dense", ckpt.state_dict if ckpt else None, ckpt)
    state = dense.state_dict()
    base = torch.from_numpy(positions(dense, args.positions))
    obs = base.repeat((args.rows + len(base) - 1) // len(base), 1)[: args.rows].to(args.device).float().contiguous()
    generator = torch.Generator().manual_seed(0)
    weights: dict = {}

    def loss_of(heads):
        logits, values, present = heads(obs)
        if not weights:
            weights["l"] = torch.randn(logits.shape, generator=generator).to(logits)
            weights["v"] = torch.randn(values.shape, generator=generator).to(values)
        legal = logits > -1e8
        return ((torch.where(legal, logits, 0.0) * weights["l"]).sum() / legal.sum()
                + (values * weights["v"] * present).mean()), logits, values

    def timed(run) -> float:
        times = []
        for index in range(args.warm + args.repeats):
            if cuda:
                torch.cuda.synchronize()
            start = time.perf_counter()
            run()
            if cuda:
                torch.cuda.synchronize()
            if index >= args.warm:
                times.append(time.perf_counter() - start)
        return 1e3 * statistics.median(times)

    modes = [("dense", None)] + [("gather", name) for name in graph_sparse.FORMULATIONS] + [("kernel", None)]
    if args.modes:
        wanted = args.modes.split(",")
        modes = [(m, f) for m, f in modes if (m if f is None else f"{m}:{f}") in wanted]
    reference = None
    table = []
    for mode, formulation in modes:
        if formulation is not None:
            graph_sparse.FORMULATION = formulation
        label = mode if formulation is None else f"{mode}:{formulation}"
        model = build(mode, state, ckpt).to(args.device)
        params = [p for p in model.parameters()]
        row = {"mode": label}
        for how in (["eager"] if args.eager else []) + (["compiled"] if args.compile else []):
            heads = torch.compile(model.heads, dynamic=True) if how == "compiled" else model.heads

            def step():
                loss, _, _ = loss_of(heads)
                loss.backward()
                for p in params:
                    p.grad = None

            def forward():
                with torch.no_grad():
                    heads(obs)

            begin = time.perf_counter()
            step()
            if cuda:
                torch.cuda.synchronize()
            row[f"{how}_first_step_s"] = time.perf_counter() - begin
            row[f"{how}_step_ms"] = timed(step)
            row[f"{how}_forward_ms"] = timed(forward)
            if cuda:
                torch.cuda.reset_peak_memory_stats()
                step()
                row[f"{how}_step_peak_mb"] = torch.cuda.max_memory_allocated() / 2**20
            loss, logits, values = loss_of(heads)
            loss.backward()
            grads = [p.grad.detach().clone() for p in params]
            for p in params:
                p.grad = None
            if reference is None:
                reference = (logits.detach(), values.detach(), grads)
            legal = reference[0] > -1e8
            scale = max(1.0, float(reference[0][legal].abs().max()))
            row[f"{how}_logit_diff"] = float((logits.detach() - reference[0])[legal].abs().max()) / scale
            row[f"{how}_value_logit_diff"] = float((values.detach() - reference[1]).abs().max())
            row[f"{how}_grad_diff"] = max(float((g - r).abs().max()) / max(float(r.abs().max()), 1e-30)
                                          for g, r in zip(grads, reference[2]))
            say(f"{label:<18}{how:<9} step {row[f'{how}_step_ms']:8.2f} ms  forward {row[f'{how}_forward_ms']:7.2f} ms"
                f"  first step {row[f'{how}_first_step_s']:6.1f} s  diff logits {row[f'{how}_logit_diff']:.1e} "
                f"values {row[f'{how}_value_logit_diff']:.1e} grads {row[f'{how}_grad_diff']:.1e}"
                + (f"  peak {row[f'{how}_step_peak_mb']:.0f} MB" if cuda else ""))
        table.append(row)
        del model, params
        if cuda:
            torch.cuda.empty_cache()
    out = {"device": args.device, "gpu": torch.cuda.get_device_name(0) if cuda else None, "rows": int(obs.shape[0]),
           "positions": int(len(base)), "ckpt": args.ckpt, "torch": torch.__version__, "repeats": args.repeats,
           "table": table}
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1) + "\n")
    say(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""``train.layer_products: bf16``: the graph layers' stacked products in bfloat16.

The embeddings, LayerNorms, weights and gradients stay float32, so the network is the float32
one up to bfloat16's rounding: checked on its outputs and on every parameter's gradient (its
direction and its length), and the CUDA kernels against the operators' PyTorch reference.
"""

from __future__ import annotations

import pytest
import torch
from run_helpers import train
from test_graph_kernels import needs_kernels, shared_model, wide_model, wide_rows
from test_graph_kernels import rows as game_rows
from test_graph_sparse import CASES, outputs_and_gradients, small_tables, twin
from test_luck_baseline import resolved
from test_luck_off_golden import reference_shaped

from catanrl.config import ConfigError, config_hash
from catanrl.models.graph import sparse as graph_sparse
from catanrl.train import puffer


def alike(got, want, cosine: float, length: float) -> None:
    """Every parameter's gradient points where the float32 one points and is as long."""
    got, want = got[-1], want[-1]
    items = want.items() if isinstance(want, dict) else enumerate(want)
    for name, w in items:
        g, w = got[name].double().flatten(), w.double().flatten()
        if float(w.norm()) < 1e-9:
            continue
        assert g.dtype == torch.float64 and torch.isfinite(g).all()
        assert float(torch.dot(g, w) / (g.norm() * w.norm())) >= cosine, name
        assert abs(float(g.norm() / w.norm()) - 1) <= length, name


def test_the_key_is_optional_and_hashed_only_when_set():
    plain = resolved()
    for unset in (None, "float32"):
        assert config_hash(resolved(layer_products=unset)) == config_hash(plain)
    assert config_hash(resolved(layer_products="bf16")) != config_hash(plain)
    for bad in (True, "fp16", 16):
        with pytest.raises(ConfigError, match="layer_products"):
            resolved(layer_products=bad)
    config = puffer.puffer_config(resolved(layer_products="bf16")["train"], {"device": "cpu"}, rows=16, seed=1,
                                  data_dir=".")
    assert "layer_products" not in config


def test_a_network_without_the_kernel_layers_is_refused():
    with pytest.raises(ValueError, match="message_passing: kernel"):
        train(puffer.train_ppo, reference_shaped(layer_products="bf16"), "cpu")


def test_the_reference_is_the_float_network_up_to_rounding():
    scenarios, scenario = CASES[0]
    model = shared_model(scenarios)
    other = twin(model, "kernel", scenarios)
    assert graph_sparse.set_half_products(other) == len(other.backbone.layers)
    obs = torch.from_numpy(game_rows(model, scenario, count=48))
    want, got = outputs_and_gradients(model, obs), outputs_and_gradients(other, obs)
    alike(got, want, 0.99, 0.05)
    assert set(other.state_dict()) == set(model.state_dict())


@pytest.mark.gpu
@needs_kernels
@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
def test_graph_m_on_cuda(compiled):
    model = wide_model()
    obs = torch.from_numpy(wide_rows(model, count=256)).cuda()
    other = twin(model, "kernel", wide=True).cuda()
    graph_sparse.set_half_products(other)
    model = model.cuda()
    if compiled:
        other.heads = torch.compile(other.heads, dynamic=True)
    for count in (256, 100):
        want, got = outputs_and_gradients(model, obs[:count]), outputs_and_gradients(other, obs[:count])
        alike(got, want, 0.99, 0.05)


@pytest.mark.gpu
@needs_kernels
def test_the_half_kernels_are_their_reference():
    topo, _ = small_tables(count=48)
    sizes = [g.idx.shape[0] for g in (topo.node_from_node, topo.tile_from_node, topo.edge_from_node)]
    hidden, generator = 96, torch.Generator().manual_seed(0)
    g = (topo.node_from_node, topo.node_from_tile, topo.node_from_edge, topo.tile_from_node, topo.edge_from_node)
    tables, weights, back = [x.idx for x in g], [x.w.float() for x in g], [x.t_w.float() for x in g]
    rand = lambda *shape: torch.randn(*shape, generator=generator)
    cuda = lambda xs: [x.cuda() for x in xs]
    near = lambda got, want, tol: all(a.dtype == b.dtype and float((a.cpu().float() - b.float()).abs().max()) <=
                                      tol * float(b.float().abs().max()) for a, b in zip(got, want))
    y, norms = [rand(size, hidden) for size in sizes], [rand(hidden) for _ in range(6)]
    args = (*y, *norms, *tables, *weights, *back)
    want = graph_sparse.norm_assemble(*args, eps=1e-5, half=True)
    assert all(x.dtype == torch.bfloat16 for x in want)
    assert near(graph_sparse.norm_assemble(*cuda(args), eps=1e-5, half=True), want, 1e-2)
    args = (*(rand(*x.shape).bfloat16() for x in want), *y, *norms[:3], *tables, *back)
    assert near(graph_sparse.norm_assemble_backward(*cuda(args), eps=1e-5),
                graph_sparse.norm_assemble_backward(*args, eps=1e-5), 1e-4)
    u, bias = [rand(size, hidden).bfloat16() for size in sizes], [rand(hidden) for _ in range(3)]
    valid = [(torch.rand(size, generator=generator) > 0.2).float() for size in sizes]
    args = (*y, *u, *bias, *valid)
    assert near(graph_sparse.residual(*cuda(args)), graph_sparse.residual(*args), 1e-5)
    assert near(graph_sparse.residual_backward(*cuda(args)), graph_sparse.residual_backward(*args), 1e-4)

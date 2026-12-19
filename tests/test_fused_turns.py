"""``runtime.fused_turns``: a layer's end and the next layer's LayerNorm in one operator are the
layer-by-layer network, outputs and every gradient, in float32 and with bf16 products."""

from __future__ import annotations

import pytest
import torch
from test_graph_kernels import needs_kernels, shared_model, wide_model, wide_rows
from test_graph_kernels import rows as game_rows
from test_graph_sparse import CASES, IDS, outputs_and_gradients, twin

from catanrl.models.graph import sparse as graph_sparse


def worst(got, want) -> tuple[float, float]:
    """(largest output difference, largest relative gradient error of a parameter)."""
    legal = want[0] > -1e8
    out = max(float((got[0] - want[0])[legal].abs().max()) / max(1.0, float(want[0][legal].abs().max())),
              float((got[1] - want[1]).abs().max()))
    return out, max(float((got[2][k] - w).norm() / w.norm()) for k, w in want[2].items() if float(w.norm()) > 1e-9)


def pair(model, half, **kwargs):
    by_layer, fused = twin(model, "kernel", **kwargs), twin(model, "kernel", **kwargs)
    assert graph_sparse.set_fused_turns(fused) == len(fused.backbone.layers)
    if half:
        for net in (by_layer, fused):
            graph_sparse.set_half_products(net)
    return by_layer, fused


@pytest.mark.parametrize("half", [False, True], ids=["float32", "bf16"])
@pytest.mark.parametrize("scenarios,scenario", CASES, ids=IDS)
def test_the_reference_is_the_layers_one_by_one(scenarios, scenario, half):
    model = shared_model(scenarios)
    by_layer, fused = pair(model, half, scenarios=scenarios)
    obs = torch.from_numpy(game_rows(model, scenario, count=12))
    out, grad = worst(outputs_and_gradients(fused, obs), outputs_and_gradients(by_layer, obs))
    assert out <= 1e-6 and grad <= 1e-5, (out, grad)


def test_a_dense_network_is_refused():
    with pytest.raises(ValueError, match="message_passing: kernel"):
        graph_sparse.set_fused_turns(shared_model(CASES[0][0]))


@pytest.mark.gpu
@needs_kernels
@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
@pytest.mark.parametrize("half", [False, True], ids=["float32", "bf16"])
def test_graph_m_on_cuda(half, compiled):
    model = wide_model()
    obs = torch.from_numpy(wide_rows(model, count=256)).cuda()
    by_layer, fused = (net.cuda() for net in pair(model, half, wide=True))
    if compiled:
        fused.heads = torch.compile(fused.heads, dynamic=True)
    for count in (256, 100):
        out, grad = worst(outputs_and_gradients(fused, obs[:count]), outputs_and_gradients(by_layer, obs[:count]))
        assert out <= (1e-2 if half else 2e-5) and grad <= (5e-2 if half else 1e-3), (out, grad)

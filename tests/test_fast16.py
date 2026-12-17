"""``fast16`` (catanrl.models.graph_fast): the rollout's half forward against the float32 kernels."""

from __future__ import annotations

import pytest
import torch
from run_helpers import train
from test_graph_kernels import needs_kernels, wide_model, wide_rows
from test_luck_baseline import resolved
from test_luck_off_golden import reference_shaped

from catanrl.config import ConfigError, config_hash, resolve
from catanrl.train import puffer


def test_only_the_rollouts_keys_take_it():
    hashes = {config_hash(resolved(rollout_kernels=k)) for k in ("torch", "fused", "fused16", "fast16")}
    assert len(hashes) == 4
    resolved(luck_baseline=True, luck_kernels="fast16")
    from catanrl.search.evaluator import BatchEvaluator

    with pytest.raises(ValueError, match="kernels must be"):
        BatchEvaluator(torch.nn.Linear(1, 1), device="cpu", kernels="fast16")
    with pytest.raises(ConfigError):
        resolved(rollout_kernels="fast")


def test_fused_turns_is_not_hashed():
    config = reference_shaped()
    plain = config_hash(resolve(config, experiment="t", variant="v"))
    config["runtime"] = {**config.get("runtime", {}), "fused_turns": True}
    assert config_hash(resolve(config, experiment="t", variant="v")) == plain


@pytest.mark.gpu
@needs_kernels
def test_the_forward_is_the_float_kernels_within_rounding():
    from catanrl.models.graph_fast import FastGraph16

    model = wide_model().cuda()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.mul_(1.5)
    obs = torch.from_numpy(wide_rows(model, count=300)).cuda()
    net = FastGraph16(model)
    logits, values, flag = net.forward(obs)
    want, exact, _ = net.exact(obs)
    assert int(flag) == 0 and logits.dtype == values.dtype == torch.float32
    legal = want > -1e8
    assert torch.equal(logits > -1e8, legal)
    assert float((logits - want)[legal].abs().max()) <= 1e-2 * max(1.0, float(want[legal].abs().max()))
    assert float((values - exact).abs().max()) <= 5e-3
    alone, flag = net.value_only(obs)
    assert int(flag) == 0 and float((alone - values).abs().max()) <= 1e-6
    some, _ = net.value_only(obs[40:75])  # a row's value does not depend on its batch
    assert float((some - alone[40:75]).abs().max()) <= 2e-3


@pytest.mark.gpu
@needs_kernels
@pytest.mark.parametrize("name", ["node_projection", "node_injection.0"])
def test_a_half_past_its_range_is_flagged(name):
    from catanrl.models.graph_fast import FastGraph16

    model = wide_model().cuda()
    obs = torch.from_numpy(wide_rows(model, count=64)).cuda()
    with torch.no_grad():
        model.backbone.get_submodule(name).weight.mul_(1e7)
    net = FastGraph16(model)
    assert int(net.value_only(obs)[1]) & 2 and int(net.forward(obs)[2]) & 2
    assert torch.isfinite(net.exact_value_only(obs)[0]).all()


@pytest.mark.gpu
@needs_kernels
def test_training_with_everything_on():
    config = reference_shaped(luck_baseline=True, luck_kernels="fast16", rollout_kernels="fast16", layer_products="bf16")
    config["model"] = {"preset": "graph-s", "args": {"shared": True, "message_passing": "kernel"}}
    config["runtime"] = {**config.get("runtime", {}), "device": "cuda", "luck_async": True, "fused_turns": True}
    writer = train(puffer.train_ppo, config, "gpu-fast16")
    assert writer is not None

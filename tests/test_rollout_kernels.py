"""``train.rollout_kernels``: the rollout's policy forwards on the search's fused kernels
(catanrl.train.puffer_policy.RolloutKernels). CPU: the key and its refusals. GPU: the rollout's
logits and values against the module's, after the weights moved too; the float32 fallback; a
training run. Without the key nothing changes: the golden tests of tests/test_luck_kernels.py
and tests/test_luck_off_golden.py run the same code paths."""

from __future__ import annotations

import math

import pytest
import torch
from run_helpers import train
from test_graph_kernels import needs_kernels, wide_model, wide_rows
from test_luck_kernels import resolved
from test_luck_off_golden import reference_shaped

from catanrl.config import ConfigError, config_hash
from catanrl.train import puffer
from catanrl.train.luck import LuckKernels
from catanrl.train.puffer_policy import PufferPolicy, RolloutKernels


def test_the_key_is_optional_and_hashed_only_when_set():
    plain = resolved()
    for unset in (None, "torch"):
        assert config_hash(resolved(rollout_kernels=unset)) == config_hash(plain)
    hashes = {config_hash(plain)} | {config_hash(resolved(rollout_kernels=k)) for k in ("fused", "fused16")}
    assert len(hashes) == 3
    for bad in (True, 1, "half"):
        with pytest.raises(ConfigError, match="train.rollout_kernels"):
            resolved(rollout_kernels=bad)
    config = puffer.puffer_config(resolved(rollout_kernels="fused16")["train"], {"device": "cpu"}, rows=16, seed=1,
                                  data_dir=".")
    assert "rollout_kernels" not in config


@pytest.mark.train
def test_training_on_the_cpu_is_refused():
    with pytest.raises(ValueError, match="train.rollout_kernels: fused16 runs on CUDA"):
        train(puffer.train_ppo, reference_shaped(rollout_kernels="fused16"), "cpu")


@pytest.mark.gpu
@needs_kernels
@pytest.mark.parametrize("kernels", ["fused", "fused16"])
@pytest.mark.parametrize("shared", [False, True], ids=["own", "shared"])
def test_the_rollouts_logits_and_values_are_the_modules(kernels, shared):
    model = wide_model().cuda()
    obs = torch.from_numpy(wide_rows(model, count=64)).cuda()
    share = LuckKernels(model, kernels, "cuda") if shared else None
    policy = PufferPolicy(model, num_rows=64, critic_gamma=1.0,
                          rollout_kernels=RolloutKernels(model, kernels, "cuda", share=share))
    assert policy.rollout_kernels.shared is shared
    plain = PufferPolicy(model, num_rows=64)
    for moved in (False, True):
        if moved:
            with torch.no_grad():
                for parameter in model.parameters():
                    parameter.mul_(0.9)
        if share is not None:
            share.refresh()  # begin_rollout's, when the policy has the luck's kernels
        policy.begin_rollout()
        with torch.no_grad():
            logits, values = policy.forward_eval(obs)
            want, want_values = plain.forward_eval(obs)
        assert not logits.is_inference() and not values.is_inference()
        legal = want > -1e8
        assert torch.equal(logits > -1e8, legal)
        scale = max(1.0, float(want[legal].abs().max()))
        bound = 2e-5 if kernels == "fused" else 5e-3
        assert float((logits - want)[legal].abs().max()) <= bound * scale
        assert float((values - want_values).abs().max()) <= (1e-5 if kernels == "fused" else 2e-3)
    assert policy.pop_rollout_kernels() == {"exact_steps": 0.0}


@pytest.mark.gpu
@needs_kernels
def test_a_half_past_its_range_runs_the_step_in_float32():
    model = wide_model()
    with torch.no_grad():
        dict(model.named_parameters())["backbone.layers.1.node_self.weight"].mul_(1e4)
    model.cuda()
    obs = torch.from_numpy(wide_rows(model, count=16)).cuda()
    half, full = RolloutKernels(model, "fused16", "cuda"), RolloutKernels(model, "fused", "cuda")
    for got, want in zip(half(obs), full(obs)):
        assert torch.equal(got, want)
    assert half.exact_steps == 1 and full.exact_steps == 0


@pytest.mark.gpu
@pytest.mark.train
@needs_kernels
@pytest.mark.parametrize("luck", [False, True], ids=["alone", "with-luck-kernels"])
def test_training_on_the_gpu(luck):
    config = reference_shaped(rollout_kernels="fused16",
                              **({"luck_baseline": True, "luck_kernels": "fused16"} if luck else {}))
    config["model"] = {"preset": "graph-s", "args": {"shared": True}}
    config["runtime"] = {"device": "cuda", "threads": 2}
    config["train"]["total_timesteps"] = 8 * 2 * 16 * 2
    writer = train(puffer.train_ppo, config, "rollout")
    assert len(writer.rows) == 2
    for row in writer.rows:
        assert row["rollout/exact_steps"] == 0.0 and math.isfinite(row["losses/value_loss"])
        assert abs(row["losses/approx_kl"]) < 1.0

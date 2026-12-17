"""``runtime.luck_async``: the luck rows valued in the background are the luck rows valued in place.

On the CPU a stand-in with :class:`LuckKernels`' protocol takes the kernels' place; on the GPU
(``-m gpu``) the kernels run on their own stream beside the rollout.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from run_helpers import train
from test_graph_kernels import needs_kernels
from test_luck_baseline import fr_env, random_actions, tiny_model
from test_luck_off_golden import reference_shaped

from catanrl.config import config_hash, resolve
from catanrl.train import puffer
from catanrl.train.luck import LuckBaseline, LuckKernels
from catanrl.train.puffer_policy import PufferPolicy


class StandIn:
    """The module's heads behind LuckKernels' protocol; the calls in ``overflow`` flag a half
    overflow, and the half function is another one than the exact."""

    kernels = "fused16"

    def __init__(self, model, overflow=()) -> None:
        self.model, self.overflow, self.calls = model, set(overflow), 0
        self.exact = self.overflowed = False

    def begin_step(self, exact=False):
        self.exact, self.overflowed = bool(exact), False

    def launch(self, observations):
        with torch.no_grad():
            _, logits, present = self.model.heads(observations)
        flag = 0
        if not self.exact:
            logits = logits * 0.9
            flag = 2 if self.calls in self.overflow else 0
            self.calls += 1
        return torch.sigmoid(logits.float()) * present, present, torch.tensor(flag, dtype=torch.int32)

    def __call__(self, observations):
        values, present, flag = self.launch(observations)
        self.overflowed |= bool(int(flag) & 2)
        return values, present


def rollouts(horizon, *, overflow=(), max_pending=24, chunk=2048):
    out = []
    for background in (False, True):
        env = fr_env(8, seed=3, luck=True)
        model = tiny_model(env)
        kernels = StandIn(model, overflow)
        policy = SimpleNamespace(model=model, luck_kernels=kernels, outcome_values=kernels)
        baseline = LuckBaseline(env, horizon=horizon, own_values=True, count_duplicates=True, chunk=chunk,
                                background=background, max_pending=max_pending)
        generator = np.random.default_rng(5)
        for _ in range(2):  # two epochs: the second starts clean
            baseline.begin()
            for _ in range(horizon):
                baseline.observe(policy, torch.device("cpu"), None, None, None)
                env.step(random_actions(env, generator))
            baseline.finish(policy)
        out.append(baseline)
    return out


@pytest.mark.parametrize("overflow, chunk", [((), 2048), ((2, 5, 17), 2048), ((), 7)], ids=["plain", "half", "chunks"])
def test_the_luck_in_the_background_is_the_luck_in_place(overflow, chunk):
    here, there = rollouts(40, overflow=overflow, chunk=chunk)
    assert np.abs(here.luck).max() > 1e-4
    assert np.allclose(here.luck, there.luck, atol=1e-6, rtol=0)
    assert here.exact_steps == there.exact_steps == len(overflow)
    for name in ("rows", "single_action", "live_rows", "ended", "valued_rows"):
        assert getattr(here, name) == getattr(there, name), name
    assert np.array_equal(here.events, there.events)
    stats = there.pop_stats(decisions=320, collect_s=1.0)
    assert stats["exact_steps"] == len(overflow) and "duplicate_share" not in stats


def test_a_rollout_is_not_started_over_rows_still_out():
    env = fr_env(8, seed=3, luck=True)
    kernels = StandIn(tiny_model(env))
    policy = SimpleNamespace(model=kernels.model, luck_kernels=kernels)
    baseline = LuckBaseline(env, horizon=30, own_values=True, background=True)
    baseline.begin()
    generator = np.random.default_rng(5)
    while not baseline._pending:
        baseline.observe(policy, torch.device("cpu"))
        env.step(random_actions(env, generator))
    with pytest.raises(RuntimeError, match="finish"):
        baseline.begin()


def test_the_option_is_not_hashed_and_refuses_what_it_cannot_do():
    config = reference_shaped()
    config["train"] = {**config["train"], "luck_baseline": True}
    plain = resolve(config, experiment="t", variant="v")
    config["runtime"] = {**config.get("runtime", {}), "luck_async": True}
    assert config_hash(resolve(config, experiment="t", variant="v")) == config_hash(plain)
    with pytest.raises(ValueError, match="luck_async"):
        train(puffer.train_ppo, config)
    env = SimpleNamespace(vec=SimpleNamespace(chance_outcomes=True, move_outcomes=True), max_players=2, num_games=1)
    for bad in ({"own_values": False}, {"own_values": True, "moves": True}, {"own_values": True, "dedup": True}):
        with pytest.raises(ValueError, match="background"):
            LuckBaseline(env, horizon=4, background=True, **bad)


@pytest.mark.gpu
@needs_kernels
def test_on_the_gpu_beside_the_rollout():
    device, lucks = torch.device("cuda"), []
    for background in (False, True):
        env = fr_env(64, seed=3, luck=True)
        config = reference_shaped()
        config["model"] = {"preset": "graph-s", "args": {"shared": True}}
        torch.manual_seed(5)
        model = puffer.build_policy_model(resolve(config, experiment="test", variant="v"), env.dims)
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.mul_(3.0)
        model.cuda()
        policy = PufferPolicy(model, num_rows=env.num_agents)
        kernels = LuckKernels(model, "fused16", device)
        critic = SimpleNamespace(model=model, luck_kernels=kernels, outcome_values=kernels)
        baseline = LuckBaseline(env, horizon=64, own_values=True, background=background, max_pending=5)
        generator = np.random.default_rng(5)
        baseline.begin()
        for _ in range(64):
            with torch.no_grad():
                policy.forward_eval(torch.from_numpy(env.observations.copy()).to(device))
            baseline.observe(critic, device, None, None, None)
            env.step(random_actions(env, generator))
        baseline.finish(critic)
        lucks.append(baseline)
    here, there = lucks
    assert np.abs(here.luck).max() > 1e-4
    assert np.allclose(here.luck, there.luck, atol=2e-6, rtol=0)
    assert here.rows == there.rows and here.single_action == there.single_action

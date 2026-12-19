"""PuffeRL's acting-row mask: only steps whose row acted weigh in the
prioritized sampling, the advantage normalization and the loss/KL means."""

from __future__ import annotations

import pufferlib.pytorch
import pytest
import torch
from run_helpers import train
from train_configs import tiny_ppo

from catanrl.train import puffer
from catanrl.train.puffer_policy import PufferPolicy


def config(prio_alpha: float):
    cfg = tiny_ppo(epochs=2, learning_rate=0.0, update_epochs=2, prio_alpha=prio_alpha, prio_beta0=0.5)
    # Padding rows (2p games in 4-seat rows) and bot rows (R never acts).
    cfg["env"]["dims"] = {"max_players": 4, "max_tiles": 19, "max_nodes": 54, "max_edges": 72}
    return cfg


@pytest.mark.parametrize("prio_alpha", [0.0, 0.8])
def test_only_acting_steps_count(tmp_path, monkeypatch, prio_alpha):
    batches = []
    original = PufferPolicy.value_loss

    def spy(self, outputs, returns, *, idx, values, advantages):
        batches.append(idx.clone())
        return original(self, outputs, returns, idx=idx, values=values, advantages=advantages)

    trainers = []
    original_init = puffer.CatanPuffeRL.__init__

    def init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        trainers.append(self)

    monkeypatch.setattr(PufferPolicy, "value_loss", spy)
    monkeypatch.setattr(puffer.CatanPuffeRL, "__init__", init)
    writer = train(puffer.train_ppo, config(prio_alpha), "mask")
    trainer = trainers[0]
    policy = trainer.uncompiled_policy
    acting = policy.acting_mask(trainer.observations)
    assert 0 < acting.float().mean() < 0.5  # most rows wait, are bots or padding
    # A segment's last step has no advantage (test_the_last_step_of_a_segment_has_no_advantage...): it
    # is out of the mask though rows did act there, and the mask is the acting steps otherwise.
    acted = policy.acted(trainer.observations)
    assert acted.shape == acting.shape and bool(acted[:, -1].any()) and not bool(acting[:, -1].any())
    assert torch.equal(acting[:, :-1], acted[:, :-1])
    # Segments that never act (bots, padding) are never sampled.
    last_epoch = batches[-trainer.total_minibatches:]
    for idx in last_epoch:
        assert bool(acting[idx].any(axis=1).all())
    # With learning rate 0 the logged entropy is the mean over minibatches of the
    # entropy of their acting steps (not diluted by the waiting rows' zeros).
    expected = []
    with torch.no_grad():
        for idx in last_epoch:
            obs = trainer.observations[idx].reshape(-1, trainer.observations.shape[-1])
            logits, _ = policy(obs)
            _, _, entropy = pufferlib.pytorch.sample_logits(logits, action=trainer.actions[idx])
            mask = acting[idx].reshape(-1).float()
            expected.append(float((entropy * mask).sum() / mask.sum()))
    logged = writer.rows[-1]["losses/entropy"]
    assert logged == pytest.approx(sum(expected) / len(expected), rel=1e-4)


def test_the_last_step_of_a_segment_has_no_advantage_and_is_out_of_the_policy_loss():
    """PufferLib's advantages (puff_advantage_row) run from step horizon - 2 down: whatever the
    values, rewards and terminals, the last step's stays the buffer's zero, while every earlier
    step gets an estimate (the 2026-12-01 audit, 3.1). acting_mask therefore leaves that step out
    of what PuffeRL means its policy loss, entropy, KL and advantage normalization over, as
    value_loss leaves it out of the value loss; acted() still has it."""
    from types import SimpleNamespace

    from pufferlib.pufferl import compute_puff_advantage

    generator = torch.Generator().manual_seed(0)
    segments, horizon = 6, 8
    values, rewards = torch.rand(segments, horizon, generator=generator), torch.rand(segments, horizon, generator=generator)
    terminals = (torch.rand(segments, horizon, generator=generator) < 0.2).float()
    advantages = compute_puff_advantage(values, rewards, terminals, torch.ones(segments, horizon),
                                        torch.zeros(segments, horizon), 1.0, 0.9, 1.0, 1.0)
    assert bool((advantages[:, -1] == 0).all()) and bool((advantages[:, :-1] != 0).all())

    # the mask on hand-made rows: the no-op's mask bit is 0 where the row acts
    policy = SimpleNamespace(model=SimpleNamespace(mask_offset=3, noop=2))
    policy.acted = lambda obs: PufferPolicy.acted(policy, obs)
    observations = torch.ones(3, 4, 7)
    for segment, step in ((0, 0), (0, 3), (1, 3), (2, 1), (2, 2)):
        observations[segment, step, 5] = 0.0
    assert PufferPolicy.acted(policy, observations).tolist() == [
        [True, False, False, True], [False, False, False, True], [False, True, True, False]]
    mask = PufferPolicy.acting_mask(policy, observations)
    assert mask.dtype == torch.bool and mask.tolist() == [
        [True, False, False, False], [False, False, False, False], [False, True, True, False]]
    assert observations[0, 3, 5] == 0.0  # the rows are not written

"""``train.luck_baseline`` off (the default) leaves PPO training as it was.

A small run in the reference run's shape (graph-m-2p-lr: two-seat self-play on
base-2p-fr, full observations, Muon, cosine, prioritized segments, undiscounted
lambda targets), strict on the CPU. Every epoch's rollout buffers
(observations, actions, log-probs, rewards, terminals, values) and the critic's
lambda targets computed from them are hashed before the update, and the saved
weights after it. The pinned hashes in tests/data/golden_luck_off.json were
taken at the commit before the option existed (09e330a, engine 4ab3bfe), so
with the option absent, null or false the rollouts, the targets and the
updates are bit for bit that commit's. The same holds for ``train.luck_moves``
(absent, null or false; tests/test_luck_moves.py pins it against the luck
baseline's own run too).

``CATANRL_UPDATE_GOLDEN=1`` rewrites the file; any change means training
without the option changed.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest
import torch
from run_helpers import train
from train_configs import tiny_ppo

from catanrl.train import puffer
from catanrl.train.puffer import train_ppo

pytestmark = pytest.mark.train

GOLDEN = Path(__file__).with_name("data") / "golden_luck_off.json"
#: torch's CPU threads while the run trains: strict CPU results depend on their number here (the
#: golden was taken at 4, and the same run at 2 gives other bits from the first update on).
THREADS = 4


def reference_shaped(**train_keys) -> dict:
    """graph-m-2p-lr shrunk: 8 games x 2 rows x 16 steps, 3 epochs, graph-tiny."""
    config = tiny_ppo(
        seed=42, optimizer="muon", learning_rate=0.0025, anneal_lr=True, min_lr_ratio=0.1,
        adam_beta1=0.95, adam_eps=1e-12, gamma=1.0, gae_lambda=0.95, update_epochs=2, vf_coef=2.0,
        max_grad_norm=2.0, ent_coef=0.005, bptt_horizon=16, minibatch_size=128, max_minibatch_size=64,
        prio_alpha=0.8, prio_beta0=0.2, critic_targets="lambda", critic_gamma=1.0, checkpoint_interval=1,
        **train_keys)
    config["env"]["scenarios"] = [{"game": "base-2p-fr", "maps": 4, "turn_limit": 1000}]
    config["obs"] = {"level": "full"}
    config["model"] = {"preset": "graph-tiny", "args": {"shared": True}}
    config["train"]["total_timesteps"] = 8 * 2 * 16 * 3
    return config


def digest(tensor: torch.Tensor) -> str:
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()[:16]


def fingerprint(monkeypatch, name: str, **train_keys) -> dict:
    """Train ``reference_shaped`` and hash each epoch's rollout and targets, and the weights."""
    epochs: list[dict] = []
    original = puffer.CatanPuffeRL.train

    def hashed_train(self):
        targets = puffer.pufferl.compute_puff_advantage(
            self.values, self.rewards, self.terminals, torch.ones_like(self.ratio),
            torch.zeros_like(self.values), 1.0, 0.95, 1.0, 1.0) + self.values
        epochs.append({
            "observations": digest(self.observations), "actions": digest(self.actions),
            "logprobs": digest(self.logprobs), "rewards": digest(self.rewards),
            "terminals": digest(self.terminals), "values": digest(self.values), "targets": digest(targets),
        })
        return original(self)

    monkeypatch.setattr(puffer.CatanPuffeRL, "train", hashed_train)
    threads = torch.get_num_threads()
    torch.set_num_threads(THREADS)
    try:
        writer = train(train_ppo, reference_shaped(**train_keys), name)
    finally:
        torch.set_num_threads(threads)
    assert writer.status == "finished"
    return {
        "epochs": epochs,
        "weights": [[ref.epoch, ref.weights_sha256] for ref in writer.saved],
        "losses": [{k: v for k, v in row.items() if k.startswith("losses/")} for row in writer.rows],
    }


@pytest.mark.parametrize("keys", [{}, {"luck_baseline": False}, {"luck_baseline": None}, {"luck_moves": False},
                                  {"luck_baseline": False, "luck_moves": None}],
                         ids=["absent", "false", "null", "moves-false", "moves-null"])
def test_training_without_the_option_is_the_base_commits(monkeypatch, keys):
    if keys and "luck_baseline" not in __import__("catanrl.config", fromlist=["x"]).TRAIN_OPTIONAL["ppo"]:
        pytest.skip("the option does not exist yet (taking the golden at the base commit)")
    found = fingerprint(monkeypatch, "off", **keys)
    assert len(found["epochs"]) == 3 and len(found["weights"]) == 4
    if os.environ.get("CATANRL_UPDATE_GOLDEN"):
        GOLDEN.write_text(json.dumps(found, indent=1, sort_keys=True) + "\n")
    assert GOLDEN.exists(), "no golden yet: run with CATANRL_UPDATE_GOLDEN=1 at the base commit"
    assert found == json.loads(GOLDEN.read_text())

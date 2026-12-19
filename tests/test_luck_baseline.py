"""``train.luck_baseline``: chance luck subtracted from PPO's returns (catanrl.train.luck).

* The key is optional and hashed only when set (``luck_fraction`` with it).
* A hand-built event: the seat a roll favours gets positive luck, the other negative, through
  each seat's own value slot of a row encoded for the other seat, and a consistent critic's
  residual vanishes once the luck is subtracted.
* The baseline's luck on a real VecEnv with a real network equals a recomputation by hand.
* With a synthetic critic that reads the hands, in games where the hands only hold what the
  dice paid (the seats never spend), luck-corrected returns have the mean of the uncorrected
  ones, and the one-step returns the trainer corrects (reward + next value) keep under a
  fifth of their variance (about half with half the events). The hand critic is no
  martingale (the seat with the better tiles expects more cards every roll, and that drift
  is no luck), so the variance of returns summed over many steps, which is mostly that
  drift between games, falls less; a trained critic has no such drift (the CPU smoke with
  graph-m-2p-lr's weights: a quarter of the variance left at lambda 1). Under random play
  the seats spend what they roll and the hand critic predicts little: the mean still holds
  and the one-step variance still falls, less. That is the method's limit, never a bias.
* With the option on the critic's targets are not clamped, and training runs, is seeded,
  subtracts exactly the stored luck from the rewards and logs ``luck/*``.

That training without the option is unchanged is tests/test_luck_off_golden.py's; the
engine's side (odds, outcomes, the events recorded) is engine/cppanatron's
tests/python/test_vec_env_chance.py.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from run_helpers import train
from test_luck_off_golden import reference_shaped
from train_configs import tiny_ppo

from catanrl.config import ConfigError, config_hash, resolve
from catanrl.envs.puffer import CatanPufferEnv, plan_env
from catanrl.train import puffer
from catanrl.train.luck import LuckBaseline, event_luck, row_luck, seat_values
from catanrl.train.puffer_policy import PufferPolicy, ValueBatch, seat_rows


def resolved(**train_keys) -> dict:
    return resolve(tiny_ppo(**train_keys), experiment="test", variant="v")


def fr_env(num_envs: int, seed: int = 1, game: dict | str = "base-2p-fr", **kwargs) -> CatanPufferEnv:
    plan = plan_env({"scenarios": [{"game": game, "maps": 4, "turn_limit": 1000}]}, pool_seed=1)
    env = CatanPufferEnv(plan.scenarios, names=["fr"], num_envs=num_envs, dims=plan.dims, level="full",
                         threads=2, seed=seed, **kwargs)
    env.reset(seed)
    return env


def random_actions(env: CatanPufferEnv, rng: np.random.Generator) -> np.ndarray:
    offset, (size,) = env.vec.encoder.layout()["action_mask"]
    mask = env.observations[:, offset: offset + size]
    return np.argmax(np.where(mask > 0, rng.random(mask.shape), -1.0), axis=1).astype(np.int32)


def passive_actions(env: CatanPufferEnv, rng: np.random.Generator) -> np.ndarray:
    """End the turn whenever that is legal, else a random legal action (placements, robber moves)."""
    offset, _ = env.vec.encoder.layout()["action_mask"]
    end_turn = env.vec.encoder.action_space.names().index("END_TURN")
    actions = random_actions(env, rng)
    actions[env.observations[:, offset + end_turn] > 0] = end_turn
    return actions


# ---------------------------------------------------------------- config


def test_the_option_is_optional_and_hashed_only_when_set():
    plain = resolved()
    assert "luck_baseline" not in plain["train"] and "luck_fraction" not in plain["train"]
    for unset in (resolved(luck_baseline=False), resolved(luck_baseline=None),
                  resolved(luck_baseline=False, luck_fraction=1.0)):
        assert config_hash(unset) == config_hash(plain) and unset["train"] == plain["train"]
    on = resolved(luck_baseline=True)
    assert on["train"]["luck_baseline"] is True and "luck_fraction" not in on["train"]
    assert config_hash(on) != config_hash(plain)
    assert config_hash(resolved(luck_baseline=True, luck_fraction=1.0)) == config_hash(on)
    half = resolved(luck_baseline=True, luck_fraction=0.5)
    assert half["train"]["luck_fraction"] == 0.5 and config_hash(half) not in (config_hash(on), config_hash(plain))
    for bad in (1, "yes", 0.5):
        with pytest.raises(ConfigError, match="train.luck_baseline"):
            resolved(luck_baseline=bad)
    for bad in (0, 0.0, -0.5, 1.5, "half"):
        with pytest.raises(ConfigError, match="train.luck_fraction"):
            resolved(luck_baseline=True, luck_fraction=bad)
    with pytest.raises(ConfigError, match="needs train.luck_baseline"):
        resolved(luck_fraction=0.5)
    with pytest.raises(ConfigError, match="unknown key 'train.luck_baseline'"):
        resolve({**tiny_ppo(), "train": {"algo": "imitation", "luck_baseline": True}}, experiment="test",
                variant="v")
    # the trainer's keys: PuffeRL never sees them
    config = puffer.puffer_config(on["train"], {"device": "cpu"}, rows=16, seed=1, data_dir=".")
    assert "luck_baseline" not in config


# ---------------------------------------------------------------- the arithmetic, by hand


def test_a_favourable_roll_is_positive_luck_for_that_seat_and_negative_for_the_other():
    """Env 1 of two, one roll with two outcomes (odds 1/4 and 3/4), rows encoded for seat 1,
    the seat to move after it. Slot 0 is the observer's own value, slot 1 the next seat's
    (seat 0). The roll that happened is the one seat 0 likes: 0.7 against 0.4."""
    probs = np.array([[0.3, 0.7], [0.6, 0.4]])
    present = np.ones((2, 2))
    values = seat_values(probs, present, observer=np.array([1, 1]))
    assert values.tolist() == [[0.7, 0.3], [0.4, 0.6]]  # by seat
    luck = event_luck(values, probability=np.array([0.25, 0.75]), event=np.array([0, 0]),
                      actual=np.array([1, 0], dtype=np.uint8), events=1)
    assert luck[0] == pytest.approx([0.7 - 0.475, 0.3 - 0.525])  # +0.225 for seat 0, -0.225 for seat 1
    rows = row_luck(luck, event_env=np.array([1]), num_envs=2)
    assert rows == pytest.approx([0.0, 0.0, 0.225, -0.225])  # row = env * 2 + seat

    # A consistent critic valued the position before the roll at the outcomes' mean (0.475 for
    # seat 0) and the next decision at the outcome's value: the raw residual is the luck, the
    # corrected one is zero. The luck arrives with the next step, like a reward.
    values = torch.tensor([[0.5, 0.5], [0.5, 0.5], [0.475, 0.7], [0.525, 0.3]])
    rewards = torch.zeros(4, 2)
    stored = torch.zeros(4, 2)
    stored[:, 1] = torch.from_numpy(rows).float()

    def advantages(r):
        return puffer.pufferl.compute_puff_advantage(values, r, torch.zeros(4, 2), torch.ones(4, 2),
                                                     torch.zeros(4, 2), 1.0, 0.95, 1.0, 1.0)[:, 0]

    assert advantages(rewards).tolist() == pytest.approx([0.0, 0.0, 0.225, -0.225])
    assert advantages(rewards - stored).tolist() == pytest.approx([0.0, 0.0, 0.0, 0.0], abs=1e-7)


def test_seat_values_wrap_by_player_count_and_an_ended_game_is_its_result():
    probs = np.array([[0.1, 0.2, 0.3, 0.0], [0.5, 0.6, 0.0, 0.0]])
    present = np.array([[1, 1, 1, 0], [1, 1, 0, 0]], dtype=np.float32)
    values = seat_values(probs, present, observer=np.array([2, 1]))
    assert values.tolist() == [[0.2, 0.3, 0.1, 0.0], [0.6, 0.5, 0.0, 0.0]]
    # two events in one env add up; an outcome that ended the game is worth 1 to its winner
    values = np.array([[1.0, 0.0], [0.4, 0.6], [0.2, 0.8], [0.5, 0.5]])
    luck = event_luck(values, np.array([0.2, 0.8, 0.5, 0.5]), np.array([0, 0, 1, 1]),
                      np.array([1, 0, 0, 1], dtype=np.uint8), 2)
    assert luck == pytest.approx(np.array([[1.0 - 0.52, 0.0 - 0.48], [0.5 - 0.35, 0.5 - 0.65]]))
    assert row_luck(luck, np.array([0, 0]), 1) == pytest.approx([0.48 + 0.15, -0.48 - 0.15])


# ---------------------------------------------------------------- on a real VecEnv


def tiny_model(env: CatanPufferEnv):
    cfg = resolve(reference_shaped(), experiment="test", variant="v")
    torch.manual_seed(5)
    return puffer.build_policy_model(cfg, env.dims)


def test_the_baseline_equals_a_recomputation_by_hand():
    """A real network on a real VecEnv: every step's stored luck against per-event loops over
    a copy of the engine's rows, for a small chunk and one large batch."""
    lucks = []
    for chunk in (5, 4096):
        env = fr_env(6, seed=4, luck=True)
        horizon = 40
        baseline = LuckBaseline(env, horizon=horizon, chunk=chunk)
        model = tiny_model(env)
        policy = PufferPolicy(model, num_rows=env.num_agents, luck=baseline)
        policy.begin_rollout()
        generator = torch.Generator().manual_seed(1)
        expected = np.zeros((env.num_agents, horizon))
        events = 0
        for t in range(horizon):
            chance = {name: np.array(array) for name, array in env.vec.chance_rows().items()}
            obs = torch.from_numpy(env.observations)
            with torch.no_grad():
                logits, _ = policy.forward_eval(obs)
            if t > 0 and len(chance["event_env"]):
                with torch.no_grad():
                    _, value_logits, present = model.heads(torch.from_numpy(chance["observations"]))
                slots = (torch.sigmoid(value_logits) * present).double().numpy()
                for i, e in enumerate(chance["event_env"]):
                    rows = np.flatnonzero(chance["event"] == i)
                    for seat in range(2):
                        by_row = []
                        for r in rows:
                            if chance["winner"][r] >= 0:
                                by_row.append(1.0 if chance["winner"][r] == seat else 0.0)
                            else:
                                by_row.append(slots[r, (seat - chance["observer"][r]) % 2])
                        by_row = np.array(by_row)
                        happened = by_row[chance["actual"][rows] == 1].item()
                        expected[e * 2 + seat, t] += happened - (chance["probability"][rows] * by_row).sum()
                events += len(chance["event_env"])
            actions = torch.multinomial(torch.softmax(logits, dim=1), 1, generator=generator).squeeze(1)
            env.step(actions.numpy().astype(np.int32))
        assert events > 60 and np.abs(expected).max() > 1e-4
        assert not baseline.luck[:, 0].any()  # the transition into step 0 is the previous epoch's
        assert np.allclose(baseline.luck, expected, atol=2e-6)
        stats = baseline.pop_stats(decisions=horizon * 6, collect_s=1.0)
        assert stats["events_per_decision"] == pytest.approx(events / (horizon * 6))
        assert stats["rolls_per_decision"] + stats["cards_per_decision"] + stats["steals_per_decision"] == \
            pytest.approx(stats["events_per_decision"])
        assert 0.0 <= stats["single_action_share"] <= 1.0 and stats["forward_s"] > 0.0
        assert stats["rows_per_decision"] > 2 * stats["events_per_decision"]
        with pytest.raises(RuntimeError, match="more rollout steps than the horizon"):
            baseline.observe(policy, torch.device("cpu"))
        lucks.append(baseline.luck.copy())
    assert np.allclose(lucks[0], lucks[1], atol=2e-6)  # chunks do not matter


class HandCritic:
    """A synthetic zero-sum critic that reads the hands: a seat's value is a sigmoid of its
    resource cards minus the other seat's (``scale`` per 20 cards), so what a roll pays (and a
    steal moves) is its luck."""

    def __init__(self, env: CatanPufferEnv, scale: float = 2.0) -> None:
        encoder = env.vec.encoder
        offset, (players, features) = encoder.layout()["players"]
        names = encoder.feature_names()["players"]
        self.hand = [offset + k * features + names.index("hand_size") for k in range(players)]
        self.present = [offset + k * features + names.index("present") for k in range(players)]
        mask_offset, (actions,) = encoder.layout()["action_mask"]
        self.model = SimpleNamespace(mask_offset=mask_offset, num_actions=actions, noop=encoder.action_space.noop)
        self.scale = scale

    def outcome_values(self, observations: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        own = torch.sigmoid(self.scale * (observations[:, self.hand[0]] - observations[:, self.hand[1]]))
        return torch.stack((own, 1.0 - own), dim=1), observations[:, self.present]

    def rollout_values(self, observations: torch.Tensor) -> torch.Tensor:
        """Every row's value, as PufferPolicy.forward_eval fills them from the acting rows."""
        acting = torch.nonzero(observations[:, self.model.mask_offset + self.model.noop] == 0).squeeze(1)
        probs, present = self.outcome_values(observations[acting])
        values = torch.zeros(observations.shape[0])
        target, valid = seat_rows(acting, present, 2)
        values[target[valid]] = probs[valid]
        return values


#: base-2p-fr with no discards: with seats that never spend, a hand is what the dice paid
#: (and a steal moved), nothing else.
NO_DISCARDS = {"name": "fr-keep", "num_players": 2, "map": {"type": "BASE"}, "victory_points_to_win": 15,
               "discard_limit": 99, "friendly_robber": True, "dice_mode": "balanced"}


def hand_rollout(num_envs: int, horizon: int, seed: int, fraction: float = 1.0, passive: bool = True):
    """Play after a warm-up, passive (the seats never spend) or random: stored values, rewards,
    terminals and luck as PuffeRL and the baseline store them."""
    env = fr_env(num_envs, seed=seed, game=NO_DISCARDS if passive else "base-2p-fr", luck=True,
                 luck_fraction=fraction)
    critic = HandCritic(env)
    rng = np.random.default_rng(seed)
    act = passive_actions if passive else random_actions
    for _ in range(16 if passive else 80):  # past the initial placements
        env.step(act(env, rng))
    baseline = LuckBaseline(env, horizon=horizon)
    baseline.begin()
    values, rewards, terminals = (torch.zeros(env.num_agents, horizon) for _ in range(3))
    for t in range(horizon):
        values[:, t] = critic.rollout_values(torch.from_numpy(env.observations))
        rewards[:, t] = torch.from_numpy(env.rewards)
        terminals[:, t] = torch.from_numpy(env.terminals.astype(np.float32))
        baseline.observe(critic, torch.device("cpu"))
        env.step(act(env, rng))
    return values, rewards, terminals, torch.from_numpy(baseline.luck.copy()), baseline


def monte_carlo(values, rewards, terminals) -> torch.Tensor:
    """Advantages at lambda 1: the return to the game's end or the segment's last value, minus the value."""
    return puffer.pufferl.compute_puff_advantage(values, rewards, terminals, torch.ones_like(values),
                                                 torch.zeros_like(values), 1.0, 1.0, 1.0, 1.0)


@pytest.mark.parametrize("fraction", [1.0, 0.5])
def test_corrected_returns_keep_their_mean_and_lose_variance_with_a_synthetic_critic(fraction):
    values, rewards, terminals, luck, baseline = hand_rollout(256, 24, seed=7, fraction=fraction)
    raw = monte_carlo(values, rewards, terminals)
    corrected = monte_carlo(values, rewards - luck, terminals)
    # one sample per game: seat 0's row, from the segment's first step (the two seats' values mirror)
    a, b = raw[0::2, 0].double().numpy(), corrected[0::2, 0].double().numpy()
    difference = a - b  # the luck summed along the row
    error = difference.std(ddof=1) / math.sqrt(len(difference))
    assert difference.std() > 0.05, "the rolls move this critic"
    assert abs(difference.mean()) < 4.0 * error, (difference.mean(), error)
    assert abs(a.mean() - b.mean()) < 4.0 * error
    # the one-step returns reward + V(next), as the trainer corrects them (seat 0's rows)
    alive = 1.0 - terminals[0::2, 1:]
    one_step = rewards[0::2, 1:] + values[0::2, 1:] * alive
    ratio = float((one_step - luck[0::2, 1:] - values[0::2, :-1]).var() / (one_step - values[0::2, :-1]).var())
    assert ratio < 0.2 if fraction == 1.0 else 0.3 < ratio < 0.75, ratio
    assert corrected[:, :-1].var() < raw[:, :-1].var()  # summed returns: less, by the drift (docstring)
    step_luck = luck[0::2, 1:].double().numpy().ravel()  # the per-step luck itself is mean zero
    assert abs(step_luck.mean()) < 4.0 * step_luck.std(ddof=1) / math.sqrt(len(step_luck))
    stats = baseline.pop_stats(decisions=256 * 24, collect_s=1.0)
    assert stats["events_per_decision"] > 0.3 * fraction


def test_a_poor_critic_keeps_the_mean_and_the_one_step_gain_only():
    """Random play: the seats spend what they roll, so the hand critic predicts little. The
    luck is still mean zero and still lowers the variance of the one-step residuals; the long
    returns' variance it does not lower (the luck adds up while the hands revert)."""
    values, rewards, terminals, luck, _ = hand_rollout(256, 32, seed=7, passive=False)
    residual = rewards[:, 1:] + values[:, 1:] * (1.0 - terminals[:, 1:]) - values[:, :-1]
    assert (residual - luck[:, 1:]).var() < 0.9 * residual.var()
    summed = luck[0::2].sum(dim=1).double().numpy()
    assert abs(summed.mean()) < 4.0 * summed.std(ddof=1) / math.sqrt(len(summed))


def test_half_the_events_cost_about_half():
    full = hand_rollout(64, 32, seed=3, passive=False)[4].pop_stats(64 * 32, 1.0)
    half = hand_rollout(64, 32, seed=3, fraction=0.5, passive=False)[4].pop_stats(64 * 32, 1.0)
    assert 0.35 < half["rows_per_decision"] / full["rows_per_decision"] < 0.65


# ---------------------------------------------------------------- the policy adapter and training


def test_luck_corrected_targets_are_not_clamped():
    env = fr_env(1, luck=True)
    model = tiny_model(env)
    losses = {}
    for name, luck in (("clamped", None), ("free", LuckBaseline(env, horizon=3))):
        policy = PufferPolicy(model, num_rows=2, luck=luck)
        values = torch.zeros(2, 3)
        advantages = torch.tensor([[1.4, 0.0, 0.0], [-0.3, 0.0, 0.0]])
        outputs = ValueBatch(index=torch.tensor([0]), logits=torch.tensor([[1.0, -1.0]]),
                             present=torch.ones(1, 2), rows=6)
        _, loss = policy.value_loss(outputs, None, idx=torch.tensor([0, 1]), values=values, advantages=advantages)
        losses[name] = float(loss)
        assert policy.pop_luck() == ({} if luck is None else {"targets_outside": 1.0})
    softplus = [math.log1p(math.exp(1.0)), math.log1p(math.exp(-1.0))]
    # binary cross-entropy with logits: softplus(z) - target * z
    assert losses["clamped"] == pytest.approx((softplus[0] - 1.0 * 1.0 + softplus[1] - 0.0 * -1.0) / 2, abs=1e-6)
    assert losses["free"] == pytest.approx((softplus[0] - 1.4 * 1.0 + softplus[1] - (-0.3) * -1.0) / 2, abs=1e-6)


def test_a_recurrent_network_is_refused():
    with pytest.raises(ValueError, match="feed-forward"):
        PufferPolicy(SimpleNamespace(recurrent=True), num_rows=2, luck=object())


def test_the_baseline_needs_a_recording_env():
    with pytest.raises(ValueError, match="records chance events"):
        LuckBaseline(fr_env(1), horizon=4)


def luck_training(monkeypatch, name: str, epochs: int = 3, **train_keys):
    seen = []
    original = puffer.CatanPuffeRL.apply_luck

    def spy(self, decisions, collect_s):
        before = self.rewards.clone()
        out = original(self, decisions, collect_s)
        seen.append((before, self.rewards.clone(), torch.from_numpy(self.uncompiled_policy.luck.luck.copy())))
        return out

    config = reference_shaped(luck_baseline=True, **train_keys)
    config["train"]["total_timesteps"] = 8 * 2 * 16 * epochs
    # A context of its own: monkeypatch.undo() would also undo conftest's private runs directory.
    with monkeypatch.context() as patch:
        patch.setattr(puffer.CatanPuffeRL, "apply_luck", spy)
        writer = train(puffer.train_ppo, config, name)
    assert writer.status == "finished"
    return writer, seen


@pytest.mark.train
def test_training_with_the_luck_baseline(monkeypatch):
    writer, seen = luck_training(monkeypatch, "on")
    assert len(seen) == 3
    for before, after, luck in seen:
        assert torch.equal(after, before - luck) and not luck[:, 0].any() and luck.abs().max() > 0
    keys = {"luck/abs_mean", "luck/mean", "luck/std", "luck/advantage_var", "luck/advantage_var_raw",
            "luck/advantage_var_ratio", "luck/mc_advantage_var", "luck/mc_advantage_var_raw", "luck/target_var",
            "luck/target_var_raw", "luck/events_per_decision", "luck/rows_per_decision", "luck/rolls_per_decision",
            "luck/cards_per_decision", "luck/steals_per_decision", "luck/forward_s", "luck/forward_share",
            "luck/gather_s", "luck/engine_thread_s", "luck/single_action_share", "luck/targets_outside"}
    for row in writer.rows:
        assert keys <= set(row), sorted(keys - set(row))
        assert all(math.isfinite(row[key]) for key in keys)
        assert 0.0 < row["luck/forward_share"] < 1.0 and row["luck/rows_per_decision"] > row["luck/events_per_decision"]
        assert math.isfinite(row["losses/value_loss"])
    weights = [ref.weights_sha256 for ref in writer.saved]
    again, _ = luck_training(monkeypatch, "again")
    assert [ref.weights_sha256 for ref in again.saved] == weights  # seeded
    off = train(puffer.train_ppo, reference_shaped(), "off")
    assert not any(key.startswith("luck/") for row in off.rows for key in row)
    assert [ref.weights_sha256 for ref in off.saved][1:] != weights[1:]  # and it does change the updates
    assert off.saved[0].weights_sha256 == weights[0]


@pytest.mark.train
def test_training_with_a_fraction_of_the_events(monkeypatch):
    full, _ = luck_training(monkeypatch, "full", epochs=2)
    half, seen = luck_training(monkeypatch, "half", epochs=2, luck_fraction=0.5)
    assert len(seen) == 2
    # the first epoch's games are the same (same seed, same weights): about half the events
    a, b = full.rows[0]["luck/events_per_decision"], half.rows[0]["luck/events_per_decision"]
    assert 0.25 * a < b < 0.75 * a


@pytest.mark.train
def test_training_against_a_bot_runs(monkeypatch):
    """tiny_ppo's mix (self-play and against R, private observations): bot seats' rolls count too."""
    writer = train(puffer.train_ppo, tiny_ppo(epochs=2, luck_baseline=True, critic_targets="lambda",
                                              critic_gamma=1.0), "bots")
    assert writer.status == "finished"
    assert all(row["luck/events_per_decision"] > 0 for row in writer.rows)

"""``train.luck_moves``: the other seats' sampled moves subtracted from PPO's returns
(catanrl.train.luck, "The other seats' sampled moves").

* The key is optional, hashed only when set, and needs ``luck_baseline``.
* The arithmetic by hand: a seat's move luck is the afterstate value of the action the other
  seat played minus the policy-weighted mean, the mover's own is zero, and with the chance
  luck it adds up to the next decision's value minus its expectation over the mover's policy
  and chance (the chance node's mean cancels), so a consistent critic's residual vanishes.
* On a real VecEnv with a real network: the stored move luck equals a recomputation by hand
  from copies of the engine's rows; the chance luck and the games are those without the
  option; the mover's own row gets none; and the identity of the module's docstring holds on
  every transition, cleanly (no gap) wherever the afterstate is the next decision itself.
* Its mean is zero over many sampled steps with a fixed random critic and a skewed policy,
  and with a critic the moves move a lot; told another policy than the one sampled, it is not.
* A decision of a game with one learner seat costs no rows; a move is one decision with at
  least two legal actions (the engine plays single-action positions itself).
* Training with the option runs, is seeded, changes the rewards of the seats that did not
  move only, and logs ``luck/move_*``; without it (absent, false, null) training with
  ``luck_baseline`` is bit for bit the code before the option (tests/data/golden_luck_on.json,
  taken at 0c62aa3 with engine 00d88d1, before the option existed).

The engine's side (where each legal action leads) is engine/cppanatron's
tests/python/test_vec_env_moves.py.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from run_helpers import train
from test_luck_baseline import HandCritic, fr_env, tiny_model
from test_luck_off_golden import THREADS, reference_shaped
from train_configs import tiny_ppo

from catanrl.config import ConfigError, config_hash, resolve
from catanrl.envs.puffer import CatanPufferEnv, plan_env
from catanrl.train import puffer
from catanrl.train.luck import LuckBaseline, event_luck, move_luck, row_luck
from catanrl.train.puffer_policy import PufferPolicy

GOLDEN = Path(__file__).with_name("data") / "golden_luck_on.json"


def resolved(**train_keys) -> dict:
    return resolve(tiny_ppo(**train_keys), experiment="test", variant="v")


# ---------------------------------------------------------------- config


def test_the_option_is_optional_hashed_only_when_set_and_needs_the_baseline():
    plain, on = resolved(), resolved(luck_baseline=True)
    for unset in (resolved(luck_moves=False), resolved(luck_moves=None)):
        assert config_hash(unset) == config_hash(plain) and unset["train"] == plain["train"]
    for unset in (resolved(luck_baseline=True, luck_moves=False), resolved(luck_baseline=True, luck_moves=None)):
        assert config_hash(unset) == config_hash(on) and unset["train"] == on["train"]
    moves = resolved(luck_baseline=True, luck_moves=True)
    assert moves["train"]["luck_moves"] is True and config_hash(moves) not in (config_hash(on), config_hash(plain))
    for bad in (1, "yes", 0.5):
        with pytest.raises(ConfigError, match="train.luck_moves"):
            resolved(luck_baseline=True, luck_moves=bad)
    for keys in ({"luck_moves": True}, {"luck_moves": True, "luck_baseline": False}):
        with pytest.raises(ConfigError, match="train.luck_moves needs train.luck_baseline"):
            resolved(**keys)
    with pytest.raises(ConfigError, match="unknown key 'train.luck_moves'"):
        resolve({**tiny_ppo(), "train": {"algo": "imitation", "luck_moves": True}}, experiment="test", variant="v")
    config = puffer.puffer_config(moves["train"], {"device": "cpu"}, rows=16, seed=1, data_dir=".")
    assert "luck_moves" not in config


# ---------------------------------------------------------------- the arithmetic, by hand


def test_move_luck_by_hand_and_the_movers_own_is_zero():
    """Two moves. Move 0 (seat 1 moved): three legal actions worth 0.2, 0.5, 0.9 to seat 0,
    played with odds 0.5, 0.3, 0.2; the last was played. Move 1 (seat 0 moved): two actions."""
    values = np.array([[0.2, 0.8], [0.5, 0.5], [0.9, 0.1], [0.6, 0.4], [0.3, 0.7]])
    odds = np.array([0.5, 0.3, 0.2, 0.25, 0.75])
    luck = move_luck(values, odds, alt_move=np.array([0, 0, 0, 1, 1]),
                     alt_actual=np.array([0, 0, 1, 1, 0], dtype=np.uint8), move_seat=np.array([1, 0]))
    mean = 0.5 * 0.2 + 0.3 * 0.5 + 0.2 * 0.9  # 0.43
    assert luck[0] == pytest.approx([0.9 - mean, 0.0])  # seat 0: +0.47; the mover (seat 1): nothing
    assert luck[1] == pytest.approx([0.0, 0.4 - (0.25 * 0.4 + 0.75 * 0.7)])
    assert row_luck(luck, np.array([0, 2]), 3) == pytest.approx([0.47, 0.0, 0.0, 0.0, 0.0, 0.4 - 0.625])


def test_move_and_chance_luck_add_up_to_the_next_value_minus_its_expectation():
    """One env, seat 1 moves at step 0, seat 0 watches. Seat 1's legal actions: a quiet one
    (worth 0.5 to seat 0), another (0.2), and buying a card, a chance node with two outcomes
    (worth 0.3 and 0.7 to seat 0, odds 1/4 and 3/4). Seat 1 buys (odds 0.5, 0.3, 0.2) and
    draws the second card; the next decision is the position after it (worth 0.7 to seat 0).

    The chance node's mean, 0.6, is the afterstate value of buying. It enters the move luck
    with a plus and the chance luck with a minus: the sum is the next value minus the
    expectation over the policy and the cards, 0.7 - (0.5 x 0.5 + 0.3 x 0.2 + 0.2 x 0.6)."""
    outcomes = np.array([[0.3, 0.7], [0.7, 0.3]])  # by seat
    odds = np.array([0.25, 0.75])
    chance = event_luck(outcomes, odds, event=np.array([0, 0]), actual=np.array([0, 1], dtype=np.uint8), events=1)
    node = (outcomes * odds[:, None]).sum(axis=0)
    assert node == pytest.approx([0.6, 0.4]) and chance[0] == pytest.approx([0.1, -0.1])
    afterstates = np.array([[0.5, 0.5], [0.2, 0.8], node])
    policy = np.array([0.5, 0.3, 0.2])
    moves = move_luck(afterstates, policy, alt_move=np.array([0, 0, 0]),
                      alt_actual=np.array([0, 0, 1], dtype=np.uint8), move_seat=np.array([1]))
    expectation = 0.5 * 0.5 + 0.3 * 0.2 + 0.2 * 0.6  # 0.43, over the policy and the cards
    assert moves[0] == pytest.approx([0.6 - expectation, 0.0])
    assert (moves + chance)[0, 0] == pytest.approx(0.7 - expectation)  # V(next) - E[V], no mean left over
    assert (moves + chance)[0, 1] == pytest.approx(-0.1)  # the mover: its card's luck only

    # A consistent critic valued the position before the move at that expectation (0.43 for
    # seat 0): seat 0's raw residual is all luck, and the corrected one is zero. Seat 1's
    # residual keeps what its own choice was worth: the node's 0.4 against its mean 0.57.
    values = torch.tensor([[expectation, 0.7], [1.0 - expectation, 0.3]])
    stored = torch.zeros(2, 2)
    stored[:, 1] = torch.from_numpy(row_luck(moves + chance, np.array([0]), 1)).float()

    def advantages(rewards):
        return puffer.pufferl.compute_puff_advantage(values, rewards, torch.zeros(2, 2), torch.ones(2, 2),
                                                     torch.zeros(2, 2), 1.0, 0.95, 1.0, 1.0)[:, 0]

    assert advantages(torch.zeros(2, 2)).tolist() == pytest.approx([0.27, -0.27])
    assert advantages(-stored).tolist() == pytest.approx([0.0, 0.4 - (1.0 - expectation)], abs=1e-6)


# ---------------------------------------------------------------- on a real VecEnv


def copies(rows: dict) -> dict:
    return {name: np.array(array) for name, array in rows.items()}


def rollout(num_envs: int, horizon: int, seed: int, *, moves: bool = True, skew: float = 0.0, seats=None,
            hands: bool = False, warmup: int = 0, told: float = 1.0):
    """A rollout as PuffeRL runs it (sampled from the network's own distribution, or with
    ``skew`` from one that prefers some actions by a fixed random offset of its logits),
    keeping a copy of everything each step's luck was made from. ``hands``: the critic is
    test_luck_baseline's HandCritic (the network still plays), after ``warmup`` steps.
    ``told`` scales the offset in the logits the baseline is told (1: the truth)."""
    kwargs = {"luck_moves": True} if moves else {}
    if seats is None:
        env = fr_env(num_envs, seed=seed, luck=True, **kwargs)
    else:
        plan = plan_env({"scenarios": [{"game": "base-2p-fr", "maps": 4, "turn_limit": 1000, "seats": seats}]},
                        pool_seed=1)
        env = CatanPufferEnv(plan.scenarios, names=["bot"], num_envs=num_envs, dims=plan.dims, level="full",
                             threads=2, seed=seed, luck=True, **kwargs)
        env.reset(seed)
    baseline = LuckBaseline(env, horizon=horizon, moves=moves)
    model = tiny_model(env)
    policy = PufferPolicy(model, num_rows=env.num_agents)  # the baseline is called by hand, below
    baseline.begin()
    generator = torch.Generator().manual_seed(seed)
    offset = skew * torch.randn(model.num_actions, generator=torch.Generator().manual_seed(seed + 1))
    critic = HandCritic(env) if hands else policy
    steps = []
    for at in range(-warmup, horizon):
        step = {"chance": copies(env.vec.chance_rows()), "moves": copies(env.vec.move_rows()) if moves else None,
                "observations": env.observations.copy(), "terminals": env.terminals.copy()}
        with torch.no_grad():
            logits, values = policy.forward_eval(torch.from_numpy(step["observations"]))
        if hands:
            values = critic.rollout_values(torch.from_numpy(step["observations"]))
        told_logits, logits = logits + told * offset, logits + offset
        if at < 0:
            env.step(torch.multinomial(torch.softmax(logits, dim=1), 1, generator=generator).squeeze(1)
                     .numpy().astype(np.int32))
            continue
        baseline.observe(critic, torch.device("cpu"), told_logits, values)
        probs = torch.softmax(logits, dim=1)
        step["policy"] = torch.softmax(logits.double(), dim=1).numpy()
        step["values"] = values.double().numpy().copy()
        steps.append(step)
        env.step(torch.multinomial(probs, 1, generator=generator).squeeze(1).numpy().astype(np.int32))
    return env, baseline, model, steps


def slot_values(model, rows: dict) -> np.ndarray:
    """Per-seat values [N, 2] of engine rows, by loops."""
    with torch.no_grad():
        _, value_logits, present = model.heads(torch.from_numpy(rows["observations"]))
    slots = (torch.sigmoid(value_logits) * present).double().numpy()
    out = np.zeros((len(rows["observer"]), 2))
    for r in range(len(out)):
        for seat in range(2):
            if rows["observer"][r] >= 0:
                out[r, seat] = slots[r, (seat - rows["observer"][r]) % 2]
            elif rows["winner"][r] >= 0:
                out[r, seat] = 1.0 if rows["winner"][r] == seat else 0.0
    return out


def by_hand(model, steps: list[dict], t: int) -> list[dict]:
    """Every move of the transition into step ``t``, valued by loops: the afterstates, the
    policy's odds, the events of its env."""
    moved, chance = steps[t]["moves"], steps[t]["chance"]
    move_values = slot_values(model, moved) if len(moved["observer"]) else np.zeros((0, 2))
    chance_values = slot_values(model, chance) if len(chance["observer"]) else np.zeros((0, 2))
    out = []
    for m, e in enumerate(moved["move_env"]):
        seat = int(moved["move_seat"][m])
        events = []
        for k in np.flatnonzero(chance["event_env"] == e):
            rows = np.flatnonzero(chance["event"] == k)
            actual = rows[chance["actual"][rows] == 1].item()
            events.append({"mean": (chance["probability"][rows, None] * chance_values[rows]).sum(axis=0),
                           "actual": chance_values[actual], "row": actual, "index": int(k)})
        afterstates, odds, played = [], [], None
        for alt in np.flatnonzero(moved["alt_move"] == m):
            source = int(moved["alt_source"][alt])
            if source == -1:
                rows = np.flatnonzero(moved["alternative"] == alt)
                value = (moved["probability"][rows, None] * move_values[rows]).sum(axis=0)
            elif source == -2:
                value = steps[t]["values"][e * 2: e * 2 + 2]
            else:
                value = next(event["mean"] for event in events if event["index"] == source)
            afterstates.append(value)
            odds.append(steps[t - 1]["policy"][e * 2 + seat, moved["alt_action"][alt]])
            if moved["alt_actual"][alt]:
                played = (value, source)
        afterstates, odds = np.array(afterstates), np.array(odds)
        out.append({"env": int(e), "seat": seat, "afterstates": afterstates, "odds": odds, "played": played[0],
                    "source": played[1], "expectation": (odds[:, None] * afterstates).sum(axis=0),
                    "events": events})
    return out


def test_the_move_luck_equals_a_recomputation_by_hand_and_the_identity_holds():
    env, baseline, model, steps = rollout(6, 60, seed=4)
    plain_env, plain, _, plain_steps = rollout(6, 60, seed=4, moves=False)
    # the option changes neither the games nor the chance luck
    assert all(np.array_equal(a["observations"], b["observations"]) for a, b in zip(steps, plain_steps))
    assert np.allclose(baseline.luck - baseline.move_luck, plain.luck, atol=1e-6)
    expected = np.zeros_like(baseline.move_luck, dtype=np.float64)
    counts = {"moves": 0, "next": 0, "node": 0, "clean": 0, "gap": 0, "ended": 0}
    for t in range(1, 60):
        for move in by_hand(model, steps, t):
            e, mover, other = move["env"], move["seat"], 1 - move["seat"]
            assert move["odds"].sum() == pytest.approx(1.0, abs=1e-9) and len(move["odds"]) >= 2
            expected[e * 2 + other, t] = (move["played"] - move["expectation"])[other]
            assert baseline.move_luck[e * 2 + mover, t] == 0.0  # the mover's own return keeps its choice
            counts["moves"] += 1
            if steps[t]["terminals"][e * 2: e * 2 + 2].any():
                counts["ended"] += 1  # the next rows are another game's
                continue
            # move luck + chance luck = V(next decision) - E over policy and chance [V] - the gap
            total = float(baseline.luck[e * 2 + other, t])
            following = float(steps[t]["values"][e * 2 + other])
            events = move["events"]
            reached = [float(event["mean"][other]) for event in events[1:]] + [following]
            gap = sum(after - float(event["actual"][other]) for event, after in zip(events, reached))
            if move["source"] == -2:
                assert not events and gap == 0.0  # straight to the next decision: nothing in between
                counts["next"] += 1
            elif move["source"] >= 0:
                assert move["source"] == events[0]["index"]  # the env's first event is the chance node
                counts["node"] += 1
            else:  # an unrecorded chance node (one distinct outcome): its own row is one more link
                gap += (reached[0] if events else following) - float(move["played"][other])
            assert total == pytest.approx(following - float(move["expectation"][other]) - gap, abs=2e-6)
            # no gap where the last outcome's position is the next decision itself
            row = e * 2 + int(np.argmax(acting_rows(env, steps[t]["observations"])[e * 2: e * 2 + 2]))
            if len(events) == 1 and np.array_equal(steps[t]["chance"]["observations"][events[0]["row"]],
                                                   steps[t]["observations"][row]):
                assert abs(gap) < 2e-6
                assert total == pytest.approx(following - float(move["expectation"][other]), abs=4e-6)
                counts["clean"] += 1
            counts["gap"] += abs(gap) > 1e-4
    assert np.allclose(baseline.move_luck, expected, atol=2e-6)
    assert not baseline.move_luck[:, 0].any() and np.abs(expected).max() > 1e-4
    assert counts["moves"] == 6 * 59 and counts["next"] > 60 and counts["node"] > 60 and counts["clean"] > 5
    assert counts["gap"] > 20  # and the older gap of single-action outcome positions is there, as documented
    stats = baseline.pop_stats(decisions=6 * 60, collect_s=1.0)
    assert stats["moves_per_decision"] == pytest.approx(59 / 60)  # all but the epoch's first transition
    assert stats["move_actions_per_decision"] >= 2 * stats["moves_per_decision"]
    assert stats["move_rows_per_decision"] > 0 and stats["move_mass_error"] < 1e-9
    assert 0.0 < stats["move_forward_s"] <= stats["forward_s"]


def acting_rows(env, observations: np.ndarray) -> np.ndarray:
    offset, (size,) = env.vec.encoder.layout()["action_mask"]
    return observations[..., offset + env.vec.encoder.action_space.noop] == 0


def test_move_luck_is_mean_zero_with_a_fixed_random_critic():
    """A random network as the critic and a policy far from uniform (the network's logits
    plus a fixed random offset per action): over every recorded move, the watching seat's
    move luck averages zero."""
    env, baseline, _, steps = rollout(96, 80, seed=11, skew=2.5)
    watching = ~acting_rows(env, np.stack([step["observations"] for step in steps], axis=1))[:, :-1]
    luck = baseline.move_luck[:, 1:][watching].astype(np.float64)
    assert len(luck) == 96 * 79 and luck.std() > 5e-5, "the moves move this critic"  # float32 steps are 6e-8
    assert abs(luck.mean()) < 4.0 * luck.std(ddof=1) / math.sqrt(len(luck)), (luck.mean(), luck.std())
    for seat in range(2):  # and for each seat on its own
        mine = baseline.move_luck[seat::2, 1:][watching[seat::2]].astype(np.float64)
        assert abs(mine.mean()) < 4.0 * mine.std(ddof=1) / math.sqrt(len(mine))
    # the policy is far from uniform: a decision's largest odds are well above one in its legal actions
    acting = [step["policy"][acting_rows(env, step["observations"])] for step in steps]
    top = np.mean([odds.max(axis=1).mean() for odds in acting])
    uniform = np.mean([(1.0 / (odds > 0).sum(axis=1)).mean() for odds in acting])
    assert top > 0.4 and top > 1.5 * uniform, (top, uniform)


def test_move_luck_is_mean_zero_with_a_critic_the_moves_move_and_only_with_the_true_policy():
    """The random network's values hardly depend on the move, so the test above would not see
    a wrong policy. A critic that reads the hands does (building spends cards): with the odds
    the actions were sampled from the move luck still averages zero, and told the network's
    logits without the offset they were sampled with, it does not."""
    def z_score(told: float) -> float:
        env, baseline, _, steps = rollout(96, 80, seed=11, skew=2.5, hands=True, warmup=60, told=told)
        watching = ~acting_rows(env, np.stack([step["observations"] for step in steps], axis=1))[:, :-1]
        luck = baseline.move_luck[:, 1:][watching].astype(np.float64)
        assert luck.std() > 0.005
        return float(luck.mean() / (luck.std(ddof=1) / math.sqrt(len(luck))))

    assert abs(z_score(1.0)) < 4.0
    assert abs(z_score(0.0)) > 6.0


def test_single_action_positions_and_single_learner_games_cost_no_rows():
    # self-play: a move is one decision with at least two legal actions, one per env step
    env, baseline, _, steps = rollout(8, 40, seed=2)
    offset, (size,) = env.vec.encoder.layout()["action_mask"]
    for t in range(1, 40):
        moved = steps[t]["moves"]
        assert moved["move_env"].tolist() == list(range(8))
        legal = (steps[t - 1]["observations"][:, offset: offset + size - 1] > 0).sum(axis=1)
        for m, e in enumerate(moved["move_env"]):
            row = e * 2 + moved["move_seat"][m]
            assert (moved["alt_move"] == m).sum() == legal[row] >= 2  # every legal action, never a forced one
    # against a bot the learner is the only seat whose return a move could touch: nothing is recorded
    env, baseline, _, steps = rollout(8, 40, seed=2, seats=["learner", "R"])
    assert all(len(step["moves"]["observer"]) == 0 and len(step["moves"]["move_env"]) == 0 for step in steps)
    assert not baseline.move_luck.any() and np.abs(baseline.luck).max() > 0  # the chance luck is still there
    stats = baseline.pop_stats(decisions=8 * 40, collect_s=1.0)
    assert stats["moves_per_decision"] == 0.0 and stats["move_rows_per_decision"] == 0.0
    assert stats["move_forward_s"] == 0.0


def test_refusals():
    with pytest.raises(ValueError, match="records moves"):
        LuckBaseline(fr_env(1, luck=True), horizon=4, moves=True)
    env = fr_env(1, luck=True, luck_moves=True)
    baseline = LuckBaseline(env, horizon=4, moves=True)
    with pytest.raises(ValueError, match="needs the step's logits and values"):
        baseline.observe(None, torch.device("cpu"))
    from types import SimpleNamespace

    with pytest.raises(ValueError, match="feed-forward"):
        PufferPolicy(SimpleNamespace(recurrent=True), num_rows=2, luck=baseline)


# ---------------------------------------------------------------- training


def digest(array) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()[:16]


def moves_training(monkeypatch, name: str, epochs: int = 3, config: dict | None = None, **train_keys):
    seen = []
    original = puffer.CatanPuffeRL.apply_luck

    def spy(self, decisions, collect_s):
        before = self.rewards.clone()
        out = original(self, decisions, collect_s)
        baseline = self.uncompiled_policy.luck
        seen.append({"before": before, "after": self.rewards.clone(), "luck": torch.from_numpy(baseline.luck.copy()),
                     "moves": None if baseline.move_luck is None else torch.from_numpy(baseline.move_luck.copy()),
                     "acted": self.uncompiled_policy.acted(self.observations).clone()})
        return out

    if config is None:
        config = reference_shaped(luck_baseline=True, **train_keys)
        config["train"]["total_timesteps"] = 8 * 2 * 16 * epochs
    threads = torch.get_num_threads()
    torch.set_num_threads(THREADS)
    try:
        # A context of its own: monkeypatch.undo() would also undo conftest's private runs directory.
        with monkeypatch.context() as patch:
            patch.setattr(puffer.CatanPuffeRL, "apply_luck", spy)
            writer = train(puffer.train_ppo, config, name)
    finally:
        torch.set_num_threads(threads)
    assert writer.status == "finished"
    return writer, seen


@pytest.mark.train
@pytest.mark.parametrize("keys", [{}, {"luck_moves": False}, {"luck_moves": None}], ids=["absent", "false", "null"])
def test_training_without_the_option_is_the_luck_baselines(monkeypatch, keys):
    """The luck, the corrected rewards and the weights of the luck-baseline run, bit for bit
    those of the code before ``luck_moves`` existed."""
    writer, seen = moves_training(monkeypatch, "off", **keys)
    found = {"luck": [digest(epoch["luck"].numpy()) for epoch in seen],
             "rewards": [digest(epoch["after"].numpy()) for epoch in seen],
             "weights": [ref.weights_sha256 for ref in writer.saved]}
    assert all(epoch["moves"] is None for epoch in seen)
    assert not any("move" in key for row in writer.rows for key in row)
    assert found == json.loads(GOLDEN.read_text())


@pytest.mark.train
def test_training_with_the_move_luck(monkeypatch):
    writer, seen = moves_training(monkeypatch, "on", luck_moves=True)
    plain, plain_seen = moves_training(monkeypatch, "plain")
    assert len(seen) == 3
    for epoch in seen:
        assert torch.equal(epoch["after"], epoch["before"] - epoch["luck"])
        moves, acted = epoch["moves"], epoch["acted"]
        assert moves.abs().max() > 0 and not moves[:, 0].any()
        # the seat that moved at a step keeps its reward of the transition out of it ...
        assert not moves[:, 1:][acted[:, :-1]].any()
        # ... and the seat that watched loses the move's luck
        assert (moves[:, 1:][~acted[:, :-1]] != 0).float().mean() > 0.5
    # the first epoch's rollout is the luck baseline's (same seed, same weights): the rewards differ by
    # the move luck, at the watching seats only
    first, base = seen[0], plain_seen[0]
    assert torch.equal(first["before"], base["before"]) and torch.equal(first["acted"], base["acted"])
    assert torch.allclose(first["luck"] - first["moves"], base["luck"], atol=1e-6)
    changed = first["after"] != base["after"]
    assert changed.any() and not changed[:, 1:][first["acted"][:, :-1]].any() and not changed[:, 0].any()
    keys = {"luck/moves_per_decision", "luck/move_rows_per_decision", "luck/move_actions_per_decision",
            "luck/move_abs_mean", "luck/move_std", "luck/move_forward_s", "luck/move_engine_thread_s",
            "luck/move_mass_error", "luck/advantage_var_ratio", "luck/advantage_var_chance",
            "luck/advantage_var_chance_ratio", "luck/mc_advantage_var_chance", "luck/mc_advantage_var_chance_ratio",
            "luck/abs_mean", "luck/rows_per_decision", "luck/forward_share"}
    for row in writer.rows:
        assert keys <= set(row), sorted(keys - set(row))
        assert all(math.isfinite(row[key]) for key in keys)
        assert row["luck/moves_per_decision"] == pytest.approx(15 / 16)  # all but the epoch's first transition
        assert row["luck/move_actions_per_decision"] >= 2 * row["luck/moves_per_decision"]
        assert row["luck/move_mass_error"] < 1e-9 and row["luck/move_abs_mean"] > 0
        assert row["luck/move_forward_s"] <= row["luck/forward_s"]
    weights = [ref.weights_sha256 for ref in writer.saved]
    again, _ = moves_training(monkeypatch, "again", luck_moves=True)
    assert [ref.weights_sha256 for ref in again.saved] == weights  # seeded
    assert [ref.weights_sha256 for ref in plain.saved][1:] != weights[1:]  # and it does change the updates
    assert plain.saved[0].weights_sha256 == weights[0]


@pytest.mark.train
def test_training_against_a_bot_runs(monkeypatch):
    """tiny_ppo's mix (self-play and against R, private observations): the self-play games'
    moves are corrected, the games against the bot record none."""
    config = tiny_ppo(epochs=2, luck_baseline=True, luck_moves=True, critic_targets="lambda", critic_gamma=1.0)
    writer, seen = moves_training(monkeypatch, "bots", config=config)
    assert all(0.0 < row["luck/moves_per_decision"] < 7 / 8 for row in writer.rows)
    for epoch in seen:
        assert not epoch["moves"][:, 1:][epoch["acted"][:, :-1]].any()

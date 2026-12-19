"""``train.luck_kernels``: the luck rows on the search's fused kernels (catanrl.train.luck,
"The luck rows on the search's kernels").

On the CPU (the kernels are CUDA's: a stand-in with their protocol takes their place):

* The key is optional, hashed only when set, needs ``luck_baseline``, and PuffeRL never sees it.
* What the kernels cannot run is refused before the device is touched: a CPU device, a
  recurrent network, a seat-set network, a split or aux-headed network, a width the kernels
  are not built for; and a policy that would hand the kernels a baseline that still reads the
  rollout's stored values.
* :func:`distinct_rows` groups byte-identical rows exactly, whatever its hash does.
* With ``dedup`` the luck is the luck without it and the critic values each distinct row
  once; with ``count_duplicates`` every row is valued and ``luck/duplicate_share`` is the
  share a count by hand finds. (The engine merges an event's identical outcomes, so chance
  rows have next to none; move rows have some.)
* **One evaluator per luck term**: with a luck evaluator that is another function than the
  rollout's critic, every term of every luck (the chance rows, the move rows and the decision
  an action led straight to) is that evaluator's; the same recomputation with the decision's
  stored value in its place (the mix the option must not make) is far from the stored luck.
* A step whose half forward overflows is valued again whole with the exact evaluator, its
  rows counted once.
* The trainer's wiring (``own_values``, ``count_duplicates``, the fold before every rollout,
  the logged keys), with the module's own heads standing in for the kernels.
* Without the option (absent, null, ``torch``) training is bit for bit the code before it:
  tests/data/golden_luck_off.json (no luck), golden_luck_on.json (the luck baseline) and
  golden_luck_moves_on.json (with ``luck_moves``; taken at 7f09cb9, engine a8c236e, before
  the option existed).

On the GPU (``-m gpu``): the value-only forward against the full one and the module, the
fold of moved weights against a new build, the baseline's luck on the kernels against the
module's on the same rollout, a half past its range, and a training run.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from run_helpers import train
from test_graph_kernels import needs_kernels, shared_model, wide_model, wide_rows
from test_graph_kernels import rows as game_rows
from test_luck_baseline import HandCritic, fr_env, luck_training, random_actions, tiny_model
from test_luck_moves import copies, digest, moves_training
from test_luck_off_golden import fingerprint, reference_shaped
from train_configs import tiny_ppo

from catanrl.config import ConfigError, config_hash, resolve
from catanrl.train import luck as luck_module
from catanrl.train import puffer
from catanrl.train.luck import (
    LuckBaseline,
    LuckKernels,
    check_luck_kernels,
    distinct_position_values,
    distinct_rows,
    position_values,
)
from catanrl.train.puffer_policy import PufferPolicy

DATA = Path(__file__).with_name("data")
GOLDEN_MOVES = DATA / "golden_luck_moves_on.json"


def resolved(**train_keys) -> dict:
    return resolve(tiny_ppo(**train_keys), experiment="test", variant="v")


# ---------------------------------------------------------------- config


def test_the_option_is_optional_hashed_only_when_set_and_needs_the_baseline():
    plain, on = resolved(), resolved(luck_baseline=True)
    for unset in (resolved(luck_kernels=None), resolved(luck_kernels="torch")):
        assert config_hash(unset) == config_hash(plain) and unset["train"] == plain["train"]
    for unset in (resolved(luck_baseline=True, luck_kernels=None), resolved(luck_baseline=True, luck_kernels="torch")):
        assert config_hash(unset) == config_hash(on) and unset["train"] == on["train"]
    hashes = {config_hash(plain), config_hash(on)}
    for kernels in ("fused", "fused16"):
        config = resolved(luck_baseline=True, luck_kernels=kernels)
        assert config["train"]["luck_kernels"] == kernels and config_hash(config) not in hashes
        hashes.add(config_hash(config))
        moves = resolved(luck_baseline=True, luck_moves=True, luck_kernels=kernels)
        assert config_hash(moves) not in hashes
    for bad in (True, 1, "half", "fused32", ["fused"]):
        with pytest.raises(ConfigError, match="train.luck_kernels"):
            resolved(luck_baseline=True, luck_kernels=bad)
    for keys in ({"luck_kernels": "fused"}, {"luck_kernels": "fused16", "luck_baseline": False}):
        with pytest.raises(ConfigError, match="train.luck_kernels needs train.luck_baseline"):
            resolved(**keys)
    with pytest.raises(ConfigError, match="unknown key 'train.luck_kernels'"):
        resolve({**tiny_ppo(), "train": {"algo": "imitation", "luck_kernels": "fused"}}, experiment="test",
                variant="v")
    config = puffer.puffer_config(resolved(luck_baseline=True, luck_kernels="fused")["train"], {"device": "cpu"},
                                  rows=16, seed=1, data_dir=".")
    assert "luck_kernels" not in config


# ---------------------------------------------------------------- refusals


def graph_stub(**changes):
    model = SimpleNamespace(spec={"class": "graph"}, shared=True, aux=False, recurrent=False, num_players=2,
                            backbone=SimpleNamespace(hidden=96), value_head=SimpleNamespace(num_players=2))
    for name, value in changes.items():
        setattr(model, name, value)
    return model


def test_what_the_kernels_cannot_run_is_refused_before_the_device_is_touched(monkeypatch):
    from catanrl.models.graph import kernels as graph_kernels

    def no_build(*args, **kwargs):
        raise AssertionError("a refusal must come before the kernels are built")

    monkeypatch.setattr(graph_kernels, "_build", no_build)
    check_luck_kernels(graph_stub(), "fused", "cuda")  # reads the model and the device's name only
    check_luck_kernels(graph_stub(), "fused16", torch.device("cuda", 0))
    for device in ("cpu", torch.device("cpu")):
        for kernels in ("fused", "fused16"):
            with pytest.raises(ValueError, match="runs on CUDA .* not on cpu"):
                check_luck_kernels(graph_stub(), kernels, device)
            with pytest.raises(ValueError, match="runs on CUDA"):
                LuckKernels(graph_stub(), kernels, device)
    with pytest.raises(ValueError, match="torch, fused, fused16 or fast16"):
        check_luck_kernels(graph_stub(), "torch", "cuda")
    with pytest.raises(ValueError, match="feed-forward"):
        check_luck_kernels(graph_stub(recurrent=True), "fused", "cuda")
    with pytest.raises(ValueError, match="seat-set network"):
        check_luck_kernels(graph_stub(spec={"class": "seat"}), "fused16", "cuda")
    for changes in ({"spec": {"class": "mlp"}}, {"shared": False}, {"aux": True}):
        with pytest.raises(ValueError, match="shared-trunk graph networks without an aux head"):
            check_luck_kernels(graph_stub(**changes), "fused", "cuda")
    for hidden in (16, 100):
        with pytest.raises(ValueError, match="multiple of 32"):
            check_luck_kernels(graph_stub(backbone=SimpleNamespace(hidden=hidden)), "fused", "cuda")
    with pytest.raises(ValueError, match="value slot per seat"):
        check_luck_kernels(graph_stub(value_head=SimpleNamespace(num_players=1)), "fused", "cuda")


def test_the_policy_refuses_kernels_whose_baseline_reads_the_stored_values():
    env = fr_env(1, luck=True, luck_moves=True)
    model = tiny_model(env)
    stub = StandIn(HandCritic(env))
    with pytest.raises(ValueError, match="own_values"):
        PufferPolicy(model, num_rows=env.num_agents, luck=LuckBaseline(env, horizon=4, moves=True),
                     luck_kernels=stub)
    with pytest.raises(ValueError, match="need luck"):
        PufferPolicy(model, num_rows=env.num_agents, luck_kernels=stub)
    baseline = LuckBaseline(env, horizon=4, moves=True, own_values=True)
    logits = torch.zeros(env.num_agents, model.num_actions)
    with pytest.raises(ValueError, match="not to read the rollout's stored values"):
        baseline.observe(stub, torch.device("cpu"), logits, torch.zeros(env.num_agents))
    with pytest.raises(ValueError, match="logits and observations"):
        baseline.observe(stub, torch.device("cpu"), logits)


@pytest.mark.train
def test_training_on_the_cpu_with_the_kernels_is_refused():
    for kernels in ("fused", "fused16"):
        config = reference_shaped(luck_baseline=True, luck_kernels=kernels)
        config["model"] = {"preset": "graph-s", "args": {"shared": True}}
        with pytest.raises(ValueError, match="runs on CUDA"):
            train(puffer.train_ppo, config, f"cpu-{kernels}")
    config = reference_shaped(luck_baseline=True, luck_kernels="fused")  # graph-tiny: hidden 16
    with pytest.raises(ValueError, match="runs on CUDA|multiple of 32"):
        train(puffer.train_ppo, config, "tiny")


# ---------------------------------------------------------------- identical rows


def by_bytes(rows: np.ndarray) -> int:
    return len({row.tobytes() for row in rows})


def test_distinct_rows_are_the_byte_identical_ones_whatever_the_hash_does():
    rng = np.random.default_rng(3)
    base = rng.standard_normal((40, 37)).astype(np.float32)
    rows = base[rng.integers(0, 40, size=500)]
    rows[7, 3], rows[8] = 0.0, rows[7]
    rows[8, 3] = -0.0                                      # equal as floats, not as bytes
    rows[9], rows[10] = rows[7], rows[8]
    rows[11, 5] = np.nan                                   # not equal as floats, equal as bytes
    rows[12] = rows[11]
    tensor = torch.from_numpy(rows)
    first, group = distinct_rows(tensor)
    assert np.array_equal(rows[first[group].numpy()].view(np.int32), rows.view(np.int32))
    assert first.numel() == by_bytes(rows) and group[11] == group[12] and group[7] != group[8]
    assert group[7] == group[9] and group[8] == group[10]
    assert sorted(first.tolist()) == sorted({int(np.flatnonzero(group.numpy() == g)[0]) for g in range(len(first))})
    # a hash that collides for everything, and one that splits identical rows: still exact
    for hashes in (torch.zeros(500, dtype=torch.int64), torch.arange(500) % 3, torch.arange(500)):
        first, group = distinct_rows(tensor, hashes)
        assert np.array_equal(rows[first[group].numpy()].view(np.int32), rows.view(np.int32))
        assert first.numel() >= by_bytes(rows)
    first, group = distinct_rows(torch.zeros(0, 5))
    assert first.numel() == 0 and group.numel() == 0
    with pytest.raises(ValueError, match="float32 rows"):
        distinct_rows(torch.zeros(3, 5, dtype=torch.float64))
    state = torch.get_rng_state()
    distinct_rows(torch.from_numpy(rng.standard_normal((9, 11)).astype(np.float32)))  # a new width: new multipliers
    assert torch.equal(torch.get_rng_state(), state), "the global RNG is not drawn"


class Counting:
    """A critic that counts the rows it values."""

    def __init__(self, critic) -> None:
        self.critic, self.model, self.rows = critic, critic.model, 0

    def outcome_values(self, observations):
        self.rows += observations.shape[0]
        return self.critic.outcome_values(observations)


def test_identical_rows_are_counted_or_valued_once_and_the_luck_is_the_same():
    """Chance rows (no two alike within an event: the engine merges them) and move rows (some
    alike) of random play, through three baselines: plain, counting and dedup."""
    env = fr_env(24, seed=7, luck=True, luck_moves=True)
    rng = np.random.default_rng(7)
    for _ in range(80):
        env.step(random_actions(env, rng))
    model = tiny_model(env)
    names = ("plain", "count", "dedup")
    critics = {name: Counting(PufferPolicy(model, num_rows=env.num_agents)) for name in names}
    baselines = {"plain": LuckBaseline(env, horizon=40), "count": LuckBaseline(env, horizon=40, count_duplicates=True),
                 "dedup": LuckBaseline(env, horizon=40, dedup=True, chunk=7)}
    assert not baselines["plain"].counted and baselines["count"].counted and baselines["dedup"].counted
    live = distinct = move_live = move_distinct = 0
    cpu = torch.device("cpu")
    for baseline in baselines.values():
        baseline.begin()
    for t in range(40):
        chance, moved = copies(env.vec.chance_rows()), copies(env.vec.move_rows())
        if t > 0 and len(chance["observer"]):
            alive = chance["observations"][chance["observer"] >= 0]
            live, distinct = live + len(alive), distinct + by_bytes(alive)
        for rows in (chance, moved):
            if not len(rows["observer"]):
                continue
            alive = rows["observations"][rows["observer"] >= 0]
            a = position_values(critics["plain"].critic, cpu, rows["observations"], rows["observer"],
                                rows["winner"], 2, 2048)
            b = distinct_position_values(critics["plain"].critic, cpu, rows["observations"], rows["observer"],
                                         rows["winner"], 2, 5)
            assert np.allclose(a[0], b[0], atol=2e-6) and a[1:] == b[1:3] and b[3] == by_bytes(alive)
            if rows is moved:
                move_live, move_distinct = move_live + len(alive), move_distinct + by_bytes(alive)
        for name, baseline in baselines.items():
            baseline.observe(critics[name], cpu)
        env.step(random_actions(env, rng))
    assert move_distinct < move_live, "move rows of random play have identical rows"
    assert np.allclose(baselines["plain"].luck, baselines["dedup"].luck, atol=2e-6)
    assert np.array_equal(baselines["plain"].luck, baselines["count"].luck), "counting changes no forward"
    assert np.abs(baselines["plain"].luck).max() > 1e-4
    assert critics["plain"].rows == critics["count"].rows == live and critics["dedup"].rows == distinct <= live
    stats = {name: baselines[name].pop_stats(decisions=24 * 40, collect_s=1.0) for name in names}
    assert not {"duplicate_share", "valued_rows_per_decision", "exact_steps"} & set(stats["plain"])
    for name in ("count", "dedup"):
        assert stats[name]["duplicate_share"] == pytest.approx(1.0 - distinct / live, abs=1e-12)
        assert stats[name]["rows_per_decision"] == stats["plain"]["rows_per_decision"]
        assert stats[name]["exact_steps"] == 0.0
    assert stats["dedup"]["valued_rows_per_decision"] == pytest.approx(distinct / (24 * 40))
    assert stats["count"]["valued_rows_per_decision"] == pytest.approx(live / (24 * 40))
    # synthetic rows with many copies: counted by hash, valued once by dedup
    observations = np.repeat(chance["observations"][:3], 5, axis=0)
    observer, winner = np.zeros(15, dtype=np.int32), np.full(15, -1, dtype=np.int32)
    counter = Counting(critics["plain"].critic)
    values, alive, _, valued = distinct_position_values(counter, cpu, observations, observer, winner, 2, 2)
    assert (alive, valued, counter.rows) == (15, 3, 3) and np.array_equal(values[:5], np.repeat(values[:1], 5, axis=0))
    hashed = luck_module._Hashed(critics["plain"].critic)
    position_values(hashed, cpu, observations, observer, winner, 2, 4)
    assert hashed.distinct() == 3


# ---------------------------------------------------------------- one evaluator per luck term


class StandIn:
    """:class:`LuckKernels`' protocol on the CPU: ``critic`` values the luck rows (another
    function than the rollout's heads). ``half``: the function before ``begin_step(exact=True)``
    (None: ``critic`` always); its calls numbered in ``overflow`` flag an overflow."""

    def __init__(self, critic, half=None, overflow=()) -> None:
        self.critic, self.half, self.overflow = critic, half, set(overflow)
        self.exact = self.overflowed = False
        self.refreshes, self.refresh_s, self.calls, self.exact_calls, self.rows = 0, 0.0, 0, 0, 0

    def refresh(self) -> None:
        self.refreshes += 1

    def begin_step(self, exact: bool = False) -> None:
        self.exact, self.overflowed = bool(exact), False

    def __call__(self, observations):
        self.rows += observations.shape[0]
        if self.exact or self.half is None:
            self.exact_calls += int(self.exact)
            return self.critic.outcome_values(observations)
        self.calls += 1
        if self.calls in self.overflow:
            self.overflowed = True
        return self.half.outcome_values(observations)


def seat_table(critic, rows: dict) -> np.ndarray:
    """Per-seat values [N, 2] of engine rows by ``critic``, by loops."""
    out = np.zeros((len(rows["observer"]), 2))
    if not len(out):
        return out
    probs, _ = critic.outcome_values(torch.from_numpy(rows["observations"]))
    probs = probs.double().numpy()
    for r in range(len(out)):
        for seat in range(2):
            if rows["observer"][r] >= 0:
                out[r, seat] = probs[r, (seat - rows["observer"][r]) % 2]
            elif rows["winner"][r] >= 0:
                out[r, seat] = 1.0 if rows["winner"][r] == seat else 0.0
    return out


def decision_table(critic, model, observations: np.ndarray, env: int) -> np.ndarray:
    """Per-seat values [2] of the decision of ``env`` in a step's rows, by ``critic``."""
    acting = observations[env * 2: env * 2 + 2, model.mask_offset + model.noop] == 0
    assert acting.sum() == 1
    seat = int(np.argmax(acting))
    probs, _ = critic.outcome_values(torch.from_numpy(observations[env * 2 + seat: env * 2 + seat + 1]))
    probs = probs.double().numpy()[0]
    return np.array([probs[(s - seat) % 2] for s in range(2)])


def kernel_rollout(num_envs: int, horizon: int, seed: int, *, moves: bool = True, scale: float = 2.0,
                   half_scale: float | None = None, overflow=(), dedup: bool = True):
    """A rollout through ``PufferPolicy.forward_eval`` (the tiny network plays and fills the
    stored values) whose luck evaluator is a :class:`StandIn` over a HandCritic: every step's
    engine rows, observations, stored values and policy, as copies."""
    env = fr_env(num_envs, seed=seed, luck=True, **({"luck_moves": True} if moves else {}))
    baseline = LuckBaseline(env, horizon=horizon, moves=moves, own_values=True, dedup=dedup, chunk=64)
    model = tiny_model(env)
    stand_in = StandIn(HandCritic(env, scale), None if half_scale is None else HandCritic(env, half_scale), overflow)
    policy = PufferPolicy(model, num_rows=env.num_agents, luck=baseline, luck_kernels=stand_in)
    policy.begin_rollout()
    generator = torch.Generator().manual_seed(seed)
    steps = []
    for _ in range(horizon):
        step = {"chance": copies(env.vec.chance_rows()), "moves": copies(env.vec.move_rows()) if moves else None,
                "observations": env.observations.copy(), "exact_before": baseline.exact_steps}
        with torch.no_grad():
            logits, values = policy.forward_eval(torch.from_numpy(step["observations"]))
        step["exact"] = baseline.exact_steps > step["exact_before"]
        step["policy"] = torch.softmax(logits.double(), dim=1).numpy()
        step["values"] = values.double().numpy().copy()
        steps.append(step)
        env.step(torch.multinomial(torch.softmax(logits, dim=1), 1, generator=generator).squeeze(1)
                 .numpy().astype(np.int32))
    return env, baseline, model, stand_in, steps


def luck_by_hand(critic, model, steps: list[dict], t: int, num_envs: int, *, stored_decisions: bool = False):
    """(chance luck, move luck) [rows] of the transition into step ``t`` with every term valued
    by ``critic``; ``stored_decisions``: the afterstate of an action that led straight to the
    step's decision is the rollout's stored value instead (the mix). Also how many moves led
    straight to a decision."""
    chance, moved = steps[t]["chance"], steps[t]["moves"]
    chance_luck, moves_luck, straight = np.zeros(num_envs * 2), np.zeros(num_envs * 2), 0
    chance_values = seat_table(critic, chance)
    means = {}
    for k, e in enumerate(chance["event_env"]):
        rows = np.flatnonzero(chance["event"] == k)
        means[k] = (chance["probability"][rows, None] * chance_values[rows]).sum(axis=0)
        actual = rows[chance["actual"][rows] == 1].item()
        chance_luck[e * 2: e * 2 + 2] += chance_values[actual] - means[k]
    if moved is None:
        return chance_luck, moves_luck, straight
    move_values = seat_table(critic, moved)
    for m, e in enumerate(moved["move_env"]):
        seat = int(moved["move_seat"][m])
        afterstates, odds, played = [], [], None
        for alt in np.flatnonzero(moved["alt_move"] == m):
            source = int(moved["alt_source"][alt])
            if source == -1:
                rows = np.flatnonzero(moved["alternative"] == alt)
                value = (moved["probability"][rows, None] * move_values[rows]).sum(axis=0)
            elif source == -2:
                straight += 1
                value = (steps[t]["values"][e * 2: e * 2 + 2] if stored_decisions
                         else decision_table(critic, model, steps[t]["observations"], int(e)))
            else:
                value = means[source]
            afterstates.append(value)
            odds.append(steps[t - 1]["policy"][e * 2 + seat, moved["alt_action"][alt]])
            if moved["alt_actual"][alt]:
                played = value
        expectation = (np.array(odds)[:, None] * np.array(afterstates)).sum(axis=0)
        moves_luck[e * 2 + (1 - seat)] += (played - expectation)[1 - seat]
    return chance_luck, moves_luck, straight


def test_every_term_of_a_luck_is_the_luck_evaluators_and_a_mix_with_the_stored_values_is_caught():
    """The luck evaluator reads the hands; the rollout's stored values are a random network's.
    Every stored luck equals the recomputation with the hand critic in every term. The
    recomputation that takes the stored value where an action led straight to the step's
    decision, as the baseline does when the luck evaluator is the rollout's own critic, is
    the mix: it must be far from what is stored (so this fails if the two are ever mixed)."""
    num_envs, horizon = 12, 80
    _, baseline, model, stand_in, steps = kernel_rollout(num_envs, horizon, seed=4)
    critic = stand_in.critic
    pure, mixed, straight = np.zeros_like(baseline.luck, dtype=np.float64), np.zeros((num_envs * 2, horizon)), 0
    moves_pure = np.zeros_like(pure)
    for t in range(1, horizon):
        chance, moves, count = luck_by_hand(critic, model, steps, t, num_envs)
        pure[:, t], moves_pure[:, t], straight = chance + moves, moves, straight + count
        chance, moves, _ = luck_by_hand(critic, model, steps, t, num_envs, stored_decisions=True)
        mixed[:, t] = chance + moves
    assert straight > 100, "moves that led straight to the next decision: where the mix would be"
    assert np.allclose(baseline.luck, pure, atol=2e-6) and np.allclose(baseline.move_luck, moves_pure, atol=2e-6)
    assert np.abs(moves_pure).max() > 1e-3
    gap = np.abs(mixed - baseline.luck)
    assert gap.max() > 0.05 and (gap > 1e-3).sum() > 50, "the mix is not what is stored"
    assert stand_in.refreshes == 1 and not any(step["exact"] for step in steps)
    stats = baseline.pop_stats(decisions=num_envs * horizon, collect_s=1.0)
    assert stats["exact_steps"] == 0.0 and 0.0 < stats["duplicate_share"] < 1.0
    assert stand_in.rows == round(stats["valued_rows_per_decision"] * num_envs * horizon)

    # without the move luck the chance luck alone, again all the evaluator's
    _, baseline, model, stand_in, steps = kernel_rollout(num_envs, 40, seed=5, moves=False)
    for t in range(1, 40):
        chance, _, _ = luck_by_hand(stand_in.critic, model, steps, t, num_envs)
        assert np.allclose(baseline.luck[:, t], chance, atol=2e-6)
    assert baseline.move_luck is None and np.abs(baseline.luck).max() > 1e-3


def test_the_rollouts_own_critic_still_takes_the_stored_value():
    """Without ``own_values`` (``luck_kernels: torch``) nothing changed: the decision an action
    led straight to is the stored value, which is the same function as the luck rows'."""
    from test_luck_moves import rollout

    _, baseline, _, _ = rollout(6, 30, seed=4)
    assert not baseline.own_values and not baseline.dedup
    stats = baseline.pop_stats(decisions=6 * 30, collect_s=1.0)
    assert not {"duplicate_share", "valued_rows_per_decision", "exact_steps"} & set(stats)


def test_a_half_overflow_values_the_whole_step_again_and_counts_its_rows_once():
    """The stand-in's half function is another critic than its exact one, and some of its
    calls flag an overflow: those steps' luck is the exact critic's in every term, the
    others' the half critic's, and the counters are those of a rollout without overflow."""
    num_envs, horizon = 8, 40
    quiet = kernel_rollout(num_envs, horizon, seed=9, scale=2.0, half_scale=3.0)
    _, baseline, model, stand_in, steps = kernel_rollout(num_envs, horizon, seed=9, scale=2.0, half_scale=3.0,
                                                         overflow=(2, 3, 30, 61, 100))
    assert all(np.array_equal(a["observations"], b["observations"]) for a, b in zip(steps, quiet[4]))
    exact = [t for t, step in enumerate(steps) if step["exact"]]
    assert 3 <= len(exact) <= 5 and baseline.exact_steps == len(exact) and stand_in.exact_calls > 0
    differ = 0
    for t in range(1, horizon):
        critic = stand_in.critic if t in exact else stand_in.half
        chance, moves, _ = luck_by_hand(critic, model, steps, t, num_envs)
        assert np.allclose(baseline.luck[:, t], chance + moves, atol=2e-6), t
        assert np.allclose(baseline.move_luck[:, t], moves, atol=2e-6), t
        other = stand_in.half if t in exact else stand_in.critic
        chance, moves, _ = luck_by_hand(other, model, steps, t, num_envs)
        differ += float(np.abs(baseline.luck[:, t] - chance - moves).max()) > 1e-3
    assert differ > horizon // 2, "the two critics are told apart"
    rest = [t for t in range(horizon) if t not in exact]
    assert np.array_equal(baseline.luck[:, rest], quiet[1].luck[:, rest])
    for name in LuckBaseline.COUNTERS:
        assert np.array_equal(getattr(baseline, name), getattr(quiet[1], name)), name
    assert quiet[1].exact_steps == 0
    stats = baseline.pop_stats(decisions=num_envs * horizon, collect_s=1.0)
    assert stats["exact_steps"] == len(exact)


# ---------------------------------------------------------------- the trainer's wiring


class ModuleKernels:
    """The module's own heads behind :class:`LuckKernels`' interface, on any device: the
    trainer's wiring without CUDA."""

    built: list = []  # noqa: RUF012 (every instance, for the test to find)

    def __init__(self, model, kernels, device, *, value_only=True) -> None:
        self.model, self.kernels, self.device = model, kernels, device
        self.exact = self.overflowed = False
        self.refreshes, self.refresh_s, self.rows = 0, 0.0, 0
        self.weights: list[str] = []
        ModuleKernels.built.append(self)

    def refresh(self) -> None:
        self.refreshes += 1
        self.refresh_s += 1e-3
        self.weights.append(digest(torch.cat([p.detach().reshape(-1) for p in self.model.parameters()]).numpy()))

    def begin_step(self, exact: bool = False) -> None:
        self.exact, self.overflowed = bool(exact), False

    def __call__(self, observations):
        self.rows += observations.shape[0]
        with torch.no_grad():
            _, value_logits, present = self.model.heads(observations)
        return torch.sigmoid(value_logits.float()) * present, present


def stand_in_kernels(monkeypatch) -> None:
    ModuleKernels.built = []
    monkeypatch.setattr(luck_module, "LuckKernels", ModuleKernels)
    monkeypatch.setattr(luck_module, "check_luck_kernels", lambda model, kernels, device: None)


KERNEL_KEYS = {"luck/duplicate_share", "luck/valued_rows_per_decision", "luck/exact_steps", "luck/refresh_s"}


@pytest.mark.train
@pytest.mark.parametrize("kernels", ["fused", "fused16"])
def test_the_trainer_hands_the_luck_rows_to_the_kernels(monkeypatch, kernels):
    """``luck_kernels`` set, with the module's heads standing in for the kernels (the same
    function as the rollout's critic, so the luck is the plain run's up to the batches'
    rounding): the baseline is built with own_values and count_duplicates, the weights are folded before
    every rollout (each time other weights), the keys are logged, and it is seeded."""
    plain, plain_seen = luck_training(monkeypatch, "plain")
    with monkeypatch.context() as patch:
        stand_in_kernels(patch)
        writer, seen = luck_training(patch, "kernels", luck_kernels=kernels)
        (built,) = ModuleKernels.built
        again, _ = luck_training(patch, "again", luck_kernels=kernels)
    assert built.kernels == kernels and built.refreshes == 3 and len(set(built.weights)) == 3 and built.rows > 0
    assert len(seen) == 3
    for before, after, luck in seen:
        assert torch.equal(after, before - luck) and luck.abs().max() > 0
    # the first epoch's rollout is the plain run's (same seed, same weights): the same luck
    assert torch.equal(seen[0][0], plain_seen[0][0])
    assert torch.allclose(seen[0][2], plain_seen[0][2], atol=2e-6)
    for row in writer.rows:
        assert KERNEL_KEYS <= set(row), sorted(KERNEL_KEYS - set(row))
        assert 0.0 <= row["luck/duplicate_share"] < 1.0 and row["luck/exact_steps"] == 0.0
        assert row["luck/refresh_s"] == pytest.approx(1e-3)
        assert 0.0 < row["luck/valued_rows_per_decision"] <= row["luck/rows_per_decision"]
        assert math.isfinite(row["losses/value_loss"])
    assert not any(KERNEL_KEYS & set(row) for row in plain.rows)
    assert [ref.weights_sha256 for ref in again.saved] == [ref.weights_sha256 for ref in writer.saved]


@pytest.mark.train
def test_the_trainer_hands_the_move_rows_and_the_decisions_to_the_kernels(monkeypatch):
    _, plain_seen = moves_training(monkeypatch, "plain", luck_moves=True)
    with monkeypatch.context() as patch:
        stand_in_kernels(patch)
        seen_observe = []
        original = LuckBaseline.observe

        def spy(self, policy, device, logits=None, values=None, observations=None):
            seen_observe.append((self.own_values, self.dedup, self.count_duplicates, values is None,
                                 observations is not None))
            return original(self, policy, device, logits, values, observations)

        patch.setattr(LuckBaseline, "observe", spy)
        writer, seen = moves_training(patch, "kernels", luck_moves=True, luck_kernels="fused16")
    assert set(seen_observe) == {(True, False, True, True, True)}, "the baseline never sees the stored values"
    first, base = seen[0], plain_seen[0]
    assert torch.equal(first["before"], base["before"])
    assert torch.allclose(first["luck"], base["luck"], atol=2e-6)
    assert torch.allclose(first["moves"], base["moves"], atol=2e-6) and first["moves"].abs().max() > 0
    for row in writer.rows:
        assert KERNEL_KEYS <= set(row)
        # every chance row, move row and decision row is a row the kernels may value
        assert row["luck/valued_rows_per_decision"] > 0 and 0.0 <= row["luck/duplicate_share"] < 1.0
        assert row["luck/move_mass_error"] < 1e-9


# ---------------------------------------------------------------- unset: bit for bit


@pytest.mark.train
@pytest.mark.parametrize("keys", [{"luck_kernels": None}, {"luck_kernels": "torch"},
                                  {"luck_baseline": False, "luck_kernels": "torch"}],
                         ids=["null", "torch", "off-torch"])
def test_training_without_the_luck_is_the_base_commits(monkeypatch, keys):
    found = fingerprint(monkeypatch, "off", **keys)
    assert found == json.loads((DATA / "golden_luck_off.json").read_text())


@pytest.mark.train
@pytest.mark.parametrize("keys", [{"luck_kernels": None}, {"luck_kernels": "torch"}], ids=["null", "torch"])
def test_training_with_the_luck_baseline_and_no_kernels_is_the_code_before_the_option(monkeypatch, keys):
    writer, seen = moves_training(monkeypatch, "on", **keys)
    found = {"luck": [digest(epoch["luck"].numpy()) for epoch in seen],
             "rewards": [digest(epoch["after"].numpy()) for epoch in seen],
             "weights": [ref.weights_sha256 for ref in writer.saved]}
    assert found == json.loads((DATA / "golden_luck_on.json").read_text())
    assert not any(KERNEL_KEYS & set(row) for row in writer.rows)


@pytest.mark.train
@pytest.mark.parametrize("keys", [{}, {"luck_kernels": None}, {"luck_kernels": "torch"}],
                         ids=["absent", "null", "torch"])
def test_training_with_the_move_luck_and_no_kernels_is_the_code_before_the_option(monkeypatch, keys):
    """The luck, the move luck, the corrected rewards and the weights of a ``luck_moves`` run,
    bit for bit those of 7f09cb9 (engine a8c236e), the commit before ``luck_kernels``.
    ``CATANRL_UPDATE_GOLDEN=1`` rewrites the file (at that commit only)."""
    writer, seen = moves_training(monkeypatch, "off", luck_moves=True, **keys)
    found = {"luck": [digest(epoch["luck"].numpy()) for epoch in seen],
             "moves": [digest(epoch["moves"].numpy()) for epoch in seen],
             "rewards": [digest(epoch["after"].numpy()) for epoch in seen],
             "weights": [ref.weights_sha256 for ref in writer.saved]}
    if os.environ.get("CATANRL_UPDATE_GOLDEN") and not keys:
        GOLDEN_MOVES.write_text(json.dumps(found, indent=1, sort_keys=True) + "\n")
    assert found == json.loads(GOLDEN_MOVES.read_text())
    assert not any(KERNEL_KEYS & set(row) for row in writer.rows)


# ---------------------------------------------------------------- on the GPU


def module_values(model, obs: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        _, value_logits, present = model.heads(torch.from_numpy(obs).cuda())
    return (torch.sigmoid(value_logits.float()) * present).cpu().numpy()


@pytest.mark.gpu
@needs_kernels
@pytest.mark.parametrize("net", ["graph-s", "graph-m", "graph-m-dice"])
def test_the_value_only_forward_is_the_full_forwards_values(net):
    """Stopping at the value head changes the values by the last bits at most (torch's sigmoid
    for the kernel's), in float32 and in half, and they stay within the kernels' bounds of the
    module (tests/test_graph_kernels.py: 1e-5 for fused, 2e-3 for fused16 against fused)."""
    from catanrl.models.graph.kernels import FusedGraph, FusedGraph16

    if net == "graph-s":
        model = shared_model(["base-2p"]).cuda()
        obs = game_rows(model, "base-2p", count=64)
    else:
        model = wide_model(dice=net.endswith("dice")).cuda()
        obs = wide_rows(model, count=64)
    rows = torch.from_numpy(obs).cuda()
    want = module_values(model, obs)
    fused, half = FusedGraph(model), FusedGraph16(model)
    _, full, _ = fused.forward(rows)
    only, overflow = fused.value_only(rows)
    assert int(overflow) == 0 and only.shape == full.shape
    assert float((only - full).abs().max()) <= 1e-6 and np.abs(only.cpu().numpy() - want).max() <= 1e-5
    _, full16, flag = half.forward(rows)
    only16, overflow16 = half.value_only(rows)
    assert int(flag) == 0 and int(overflow16) == 0
    assert float((only16 - full16).abs().max()) <= 1e-6 and float((only16 - only).abs().max()) <= 2e-3
    exact, _ = half.exact_value_only(rows)
    assert torch.equal(exact, only), "the float32 fallback is fused's value-only forward, bit for bit"
    # absent seats are zero, as in the module
    assert np.array_equal(only.cpu().numpy() == 0.0, want == 0.0)
    kernels = LuckKernels(model, "fused16", "cuda")
    values, present = kernels(rows)
    assert torch.equal(values, only16) and not kernels.overflowed
    _, _, module_present = model.heads(rows)
    assert torch.equal(present, module_present)
    whole = LuckKernels(model, "fused16", "cuda", value_only=False)
    assert torch.equal(whole(rows)[0], full16)


@pytest.mark.gpu
@needs_kernels
@pytest.mark.parametrize("kernels", ["fused", "fused16"])
def test_the_fold_of_moved_weights_is_a_new_builds(kernels):
    """After an update the kernels still hold the old weights' copies; ``refresh`` makes them
    a new build's, bit for bit, without building a kernel."""
    from catanrl.models.graph import kernels as graph_kernels

    model = wide_model().cuda()
    rows = torch.from_numpy(wide_rows(model, count=32)).cuda()
    luck_kernels = LuckKernels(model, kernels, "cuda")
    before = luck_kernels(rows)[0].clone()
    with torch.no_grad():
        for parameter in model.parameters():  # every weight moves, as in an update
            parameter.add_(0.001 * torch.randn_like(parameter))  # 0.01 saturates the values at 1
    stale = luck_kernels(rows)[0].clone()
    builds = dict(graph_kernels._KERNELS)
    luck_kernels.refresh()
    assert graph_kernels._KERNELS == builds, "no kernel is built"
    after = luck_kernels(rows)[0]
    fresh = LuckKernels(model, kernels, "cuda")(rows)[0]
    assert torch.equal(after, fresh)
    assert float((after - before).abs().max()) > 1e-4
    # (stale against fresh is not asserted: this random net's values sit at 1.0 on these rows)
    assert luck_kernels.refreshes == 1 and 0.0 < luck_kernels.refresh_s < 1.0
    bound = 1e-5 if kernels == "fused" else 2e-3
    assert np.abs(after.cpu().numpy() - module_values(model, rows.cpu().numpy())).max() <= bound


def gpu_rollout(horizon: int, *, moves: bool, scale: tuple[str, float] | None = None, num_envs: int = 16):
    """One rollout of a graph-s network on CUDA, its luck by four baselines on the same steps:
    the module (as ``luck_kernels: torch``), fused and fused16 with identical rows valued once,
    and fused16 as the trainer runs it (every row valued, identical ones counted)."""
    env = fr_env(num_envs, seed=3, luck=True, **({"luck_moves": True} if moves else {}))
    config = reference_shaped()
    config["model"] = {"preset": "graph-s", "args": {"shared": True}}
    torch.manual_seed(5)
    model = puffer.build_policy_model(resolve(config, experiment="test", variant="v"), env.dims)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.mul_(3.0)  # trained-scale weights (test_graph_kernels.shared_model)
        if scale is not None:
            dict(model.named_parameters())[scale[0]].mul_(scale[1])
    model.cuda()
    device = torch.device("cuda")
    baselines = {"torch": LuckBaseline(env, horizon=horizon, moves=moves)}
    policies = {"torch": PufferPolicy(model, num_rows=env.num_agents)}
    for name, kernels, dedup in (("fused", "fused", True), ("fused16", "fused16", True), ("plain16", "fused16", False)):
        baselines[name] = LuckBaseline(env, horizon=horizon, moves=moves, own_values=True, dedup=dedup,
                                       count_duplicates=not dedup)
        policies[name] = SimpleNamespace(model=model, luck_kernels=LuckKernels(model, kernels, device))
        policies[name].outcome_values = policies[name].luck_kernels
    for baseline in baselines.values():
        baseline.begin()
    generator = torch.Generator().manual_seed(3)
    for _ in range(horizon):
        observations = torch.from_numpy(env.observations.copy()).to(device)
        with torch.no_grad():
            logits, values = policies["torch"].forward_eval(observations)
        for name, baseline in baselines.items():
            if name == "torch":
                baseline.observe(policies[name], device, logits, values)
            else:
                baseline.observe(policies[name], device, logits, None, observations)
        env.step(torch.multinomial(torch.softmax(logits.cpu(), dim=1), 1, generator=generator).squeeze(1)
                 .numpy().astype(np.int32))
    return baselines


@pytest.mark.gpu
@needs_kernels
@pytest.mark.parametrize("moves", [False, True], ids=["chance", "moves"])
def test_the_luck_on_the_kernels_is_the_modules_within_rounding(moves):
    baselines = gpu_rollout(48, moves=moves)
    want = baselines["torch"].luck
    assert np.abs(want).max() > 1e-4
    assert np.abs(baselines["fused"].luck - want).max() <= 5e-5
    assert np.abs(baselines["fused16"].luck - want).max() <= 2e-2
    assert np.allclose(baselines["fused16"].luck, baselines["plain16"].luck, atol=2e-6), "dedup changes no value"
    if moves:
        assert np.abs(baselines["fused"].move_luck - baselines["torch"].move_luck).max() <= 5e-5
        assert np.abs(baselines["torch"].move_luck).max() > 1e-5
    stats = {name: baseline.pop_stats(decisions=16 * 48, collect_s=1.0) for name, baseline in baselines.items()}
    assert stats["fused16"]["exact_steps"] == 0.0
    # counted by hash (the trainer's) and found exactly (dedup): the same share
    assert stats["plain16"]["duplicate_share"] == pytest.approx(stats["fused16"]["duplicate_share"], abs=1e-12)
    assert 0.0 <= stats["fused16"]["duplicate_share"] < 1.0
    assert stats["plain16"]["valued_rows_per_decision"] >= stats["fused16"]["valued_rows_per_decision"]
    if moves:
        assert stats["fused16"]["duplicate_share"] > 0.0
    assert stats["fused"]["rows_per_decision"] == stats["torch"]["rows_per_decision"]


@pytest.mark.gpu
@needs_kernels
def test_a_half_past_its_range_values_the_step_with_the_float_kernels():
    """Weights no half forward can carry (tests/test_graph_kernels.py's ``update`` case): every
    step with luck rows is valued again by the float32 kernels, and its luck is fused's bits."""
    baselines = gpu_rollout(24, moves=True, scale=("backbone.layers.1.node_self.weight", 1e4))
    assert baselines["fused16"].exact_steps >= 20 and baselines["fused"].exact_steps == 0
    assert np.array_equal(baselines["fused16"].luck, baselines["fused"].luck)
    assert np.array_equal(baselines["fused16"].move_luck, baselines["fused"].move_luck)
    for name in LuckBaseline.COUNTERS:
        assert np.array_equal(getattr(baselines["fused16"], name), getattr(baselines["fused"], name)), name
    assert np.isfinite(baselines["fused16"].luck).all()


@pytest.mark.gpu
@pytest.mark.train
@needs_kernels
@pytest.mark.parametrize("kernels,moves", [("fused", False), ("fused16", False), ("fused16", True)])
def test_training_on_the_gpu_with_the_kernels(monkeypatch, kernels, moves):
    """A short run on CUDA: it trains, logs the kernels' keys, and its first epoch's luck is
    the plain run's within the kernels' rounding (same seed and weights: the same rollout)."""
    def config(**keys):
        out = reference_shaped(luck_baseline=True, **({"luck_moves": True} if moves else {}), **keys)
        out["model"] = {"preset": "graph-s", "args": {"shared": True}}
        out["runtime"] = {"device": "cuda", "threads": 2}
        out["train"]["total_timesteps"] = 8 * 2 * 16 * 2
        return out

    writer, seen = moves_training(monkeypatch, "kernels", config=config(luck_kernels=kernels))
    plain, plain_seen = moves_training(monkeypatch, "plain", config=config())
    assert len(seen) == 2 and len(writer.rows) == 2
    for epoch in seen:
        assert torch.equal(epoch["after"], epoch["before"] - epoch["luck"].to(epoch["before"].device))
        assert torch.isfinite(epoch["luck"]).all() and epoch["luck"].abs().max() > 0
    if torch.equal(seen[0]["before"], plain_seen[0]["before"]):  # the same rollout (same seed and weights)
        bound = 5e-5 if kernels == "fused" else 2e-2
        assert float((seen[0]["luck"] - plain_seen[0]["luck"]).abs().max()) <= bound
    for row in writer.rows:
        assert KERNEL_KEYS <= set(row), sorted(KERNEL_KEYS - set(row))
        assert 0.0 <= row["luck/duplicate_share"] < 1.0 and row["luck/exact_steps"] == 0.0
        assert 0.0 < row["luck/refresh_s"] < 5.0 and math.isfinite(row["losses/value_loss"])
        assert math.isfinite(row["luck/advantage_var_ratio"])
    assert not any(KERNEL_KEYS & set(row) for row in plain.rows)

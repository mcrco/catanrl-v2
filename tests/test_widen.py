"""Widening a network without changing what it computes (``train.widen_from_parent``,
catanrl.train.widen).

* the wide network computes the narrow one's outputs (every head, in float64 to rounding of the
  doubles and in float32 to rounding of the weights) with the trunk at two and three times its
  width and the global state and the heads at widths that are no multiple, and with only some of
  the widths grown; the widths left alone keep their weights to the bit;
* the refusals: a trunk that does not grow by a whole multiple, a width that shrinks, another
  argument that differs, nothing that grows, separate actor and critic networks, another
  network class;
* the weights: a copy has its source's incoming row (to the bit where the row reads raw
  features), the copies of a column share the source's weight with factors of their own in
  every row, a LayerNorm and the ``nobody`` vector follow the map; the same seed gives the same
  weights and the global generators are not drawn from;
* the copies of a unit get different gradients, so one update separates their incoming rows;
* ``train.widen_from_parent`` is an optional key (unset, a config keeps its hash) for continued
  runs of a shared-trunk graph network, and catanrl fork compares the widths;
* a fork with the key widens at its first launch (logged with that launch's first iteration,
  with a fresh optimizer), again to the same weights when a launch commits nothing, and never
  after its first commit; it composes with ``train.revive_dead_units``; without the key a fork
  with other widths fails at its launch as before;
* tools/widen_check.py reports the widening of a checkpoint and writes nothing unless asked.
"""

from __future__ import annotations

import copy
import functools
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_alphazero import variant as separate
from test_alphazero_tricks import ENV, TRAIN, network, played, selfplay, variant

from catanrl import canon, runs
from catanrl.checkpoint import Checkpoint
from catanrl.config import TRAIN_OPTIONAL, ConfigError, load_plan
from catanrl.envs.puffer import plan_env
from catanrl.runs import RunError, RunWriter, load_experiment
from catanrl.train import revive as rv
from catanrl.train import widen as wd
from catanrl.train.alphazero import ALPHAZERO_OPTIONAL, check_train, learn, train_alphazero
from catanrl.train.puffer import build_policy_model

ROOT = Path(__file__).resolve().parents[1]
#: The losses of a network with every head.
HEADS = {"outcome_vp_coef": 0.1, "outcome_turns_coef": 0.1, "soft_policy_coef": 1.0}
#: graph-tiny's widths, and the fork's in the run tests (the trunk doubled, the others no multiple).
OLD = {"hidden": 16, "global_hidden": 8, "head_hidden": 16}
WIDE = ["model.args.hidden=32", "model.args.global_hidden=11", "model.args.head_hidden=21"]


@pytest.fixture(autouse=True)
def runs_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("CATANRL_RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.chdir(tmp_path)


def build(hidden: int = 16, global_hidden: int = 8, head_hidden: int = 16, seed: int = 0, **args):
    """A shared-trunk graph-tiny network with every head at the given widths."""
    torch.manual_seed(seed)
    args = {"shared": True, "outcome": True, "soft_policy": True, "hidden": hidden, "global_hidden": global_hidden,
            "head_hidden": head_hidden, **args}
    cfg = {"model": {"preset": "graph-tiny", "args": args}, "obs": {"level": "full", "dice_state": True}}
    return build_policy_model(cfg, plan_env(ENV, pool_seed=1).dims).eval()


@functools.cache
def _played():
    """A shared-trunk network with every head whose every parameter is off its initial value
    (a fresh network's biases, norms and ``nobody`` are zeros and ones), and a replay of
    self-play."""
    model = network(soft=True, outcome=True, seed=1)
    play, replay = selfplay(model, **HEADS)
    played(play, replay, steps=120)
    generator = torch.Generator().manual_seed(7)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(0.1 * torch.randn(parameter.shape, generator=generator))
    return model.eval(), replay, check_train({**play.train, "updates_per_iteration": 1, "minibatch_size": 64})


def narrow():
    """(a copy of :func:`_played`'s network, the replay, train options, the sample's rows)."""
    model, replay, train = _played()
    return copy.deepcopy(model), replay, train, rv.sample(replay.obs, replay.size)


def outputs(model, obs) -> dict[str, torch.Tensor]:
    with torch.no_grad():
        return rv._outputs(model, torch.from_numpy(np.ascontiguousarray(obs, dtype=np.float32)))[0]


def pairs(new: int, old: int) -> list[tuple[int, int]]:
    """(a wide unit past the narrow width, the first copy of its source)."""
    return [(i, i % old) for i in range(old, new)]


# ---------------------------------------------------------------- the outputs


@pytest.mark.parametrize("hidden, global_hidden, head_hidden", [
    (32, 11, 21), (48, 20, 40), (32, 16, 32), (16, 8, 37), (16, 13, 16), (32, 8, 16)])
def test_the_wide_network_computes_what_the_narrow_one_computes(hidden, global_hidden, head_hidden):
    model, _, _, obs = narrow()
    wide = build(hidden, global_hidden, head_hidden, seed=3)
    before = {name: value.clone() for name, value in model.state_dict().items()}
    result = wd.widen(model, wide, obs, seed=11)
    assert all(torch.equal(value, before[name]) for name, value in model.state_dict().items())
    assert result.before == OLD
    assert result.after == {"hidden": hidden, "global_hidden": global_hidden, "head_hidden": head_hidden}
    assert result.after == wd.widths(wide) == wd.state_widths(wide.state_dict())
    assert result.params_before == sum(p.numel() for p in model.parameters()) < result.params_after
    assert result.params_after == sum(p.numel() for p in wide.parameters())
    assert result.positions == len(obs) and set(result.diffs) == set(result.precise)
    assert set(result.diffs) == {"policy", "value", "outcome", "soft_policy"}
    # float64, the weights before their rounding: the doubles' rounding and no more
    assert 0.0 < result.max_precise < 1e-12 < wd.PRECISE_TOLERANCE
    # float32, as the networks run: the rounding of the weights
    assert 0.0 < result.max_diff < 1e-4 < wd.TOLERANCE and result.same_move == 1.0
    want, got = outputs(model, obs), outputs(wide, obs)
    for name in want:
        assert float((got[name] - want[name]).abs().max()) == pytest.approx(result.diffs[name], abs=1e-7), name
    assert result.logs() == {
        "widen/params_before": result.params_before, "widen/params_after": result.params_after,
        "widen/max_output_diff": result.max_diff, "widen/precise_output_diff": result.max_precise,
        "widen/same_move": 1.0, "widen/positions": len(obs)}
    assert result.summary().startswith(
        f"widened the parent's network (hidden 16 -> {hidden}, global_hidden 8 -> {global_hidden}, head_hidden "
        f"16 -> {head_hidden}; {result.params_before:,} -> {result.params_after:,} parameters) on {len(obs)} "
        "replay positions: largest output difference ")


def test_the_float64_copy_of_a_network_is_the_network():
    """The check's float64 forward is the model's own: its raw outputs, cut to float32, are what
    the heads return."""
    model, _, _, obs = narrow()
    rows = torch.from_numpy(np.ascontiguousarray(obs[:64], dtype=np.float32))
    precise = wd._Precise(model)
    raw = precise(rows)
    assert set(raw) == {"policy", "value", "outcome", "soft_policy"}
    assert all(part.dtype == torch.float64 for parts in raw.values() for part in parts)
    assert all(p.dtype == torch.float32 for p in model.parameters())  # the model itself is untouched
    with torch.no_grad():
        want, _ = rv._outputs(model, rows)
        got, _ = rv._outputs(precise.model, rows)
    for name in want:
        assert torch.allclose(got[name].float(), want[name], atol=1e-4), name
    assert float((got["policy"].double() - want["policy"].double()).abs().max()) > 0.0  # and not a float32 one


def test_a_check_above_its_bounds_raises():
    result = wd.Widening(OLD, {**OLD, "hidden": 32}, 1, 2, {"policy": 1e-5}, {"policy": 1e-14}, 1.0, 8)
    result.check()
    with pytest.raises(RuntimeError, match="float64 outputs by up to 1e-06 of their scale"):
        wd.Widening(OLD, OLD, 1, 2, {"policy": 1e-5}, {"policy": 1e-6}, 1.0, 8).check()
    with pytest.raises(RuntimeError, match=f"outputs by up to {10 * wd.TOLERANCE:.3g} "):
        wd.Widening(OLD, OLD, 1, 2, {"policy": 10 * wd.TOLERANCE}, {"policy": 1e-14}, 1.0, 8).check()
    with pytest.raises(RuntimeError, match="float64"):
        wd.Widening(OLD, OLD, 1, 2, {"policy": 0.0}, {"policy": float("nan")}, 1.0, 8).check()
    # a wide network that is not the narrow one: the same weights with one head's output scaled
    model, _, _, obs = narrow()
    wide = build(32, 11, 21)
    state = wd.widened_state(model, wide, seed=0)
    state["value_head.mlp.4.weight"] = state["value_head.mlp.4.weight"] * 1.01
    wide.load_state_dict({name: value.float() for name, value in state.items()})
    result = wd.compare(model, wide, state, obs)
    assert result.precise["value"] > 1e-4 and result.diffs["value"] > 1e-4
    assert max(result.precise["policy"], result.precise["soft_policy"]) < 1e-12
    with pytest.raises(RuntimeError, match="float64"):
        result.check()


# ---------------------------------------------------------------- the refusals


def test_only_widths_that_copies_can_reach_are_accepted():
    args = build().spec["args"]
    wd.check_widths(args, {**args, "hidden": 32, "global_hidden": 9, "head_hidden": 17})
    wd.check_widths(args, {**args, "hidden": 48})
    wd.check_widths(args, {**args, "head_hidden": 17})
    with pytest.raises(ValueError, match=r"whole multiple \(16 -> 32, 48, ...\), not 16 -> 24: its LayerNorms"):
        wd.check_widths(args, {**args, "hidden": 24})
    with pytest.raises(ValueError, match=r"model.args.hidden: widening grows a width \(16 -> 8\)"):
        wd.check_widths(args, {**args, "hidden": 8})
    with pytest.raises(ValueError, match=r"model.args.head_hidden: widening grows a width \(16 -> 15\)"):
        wd.check_widths(args, {**args, "hidden": 32, "head_hidden": 15})
    with pytest.raises(ValueError, match=r"model.args.global_hidden: widening grows a width \(8 -> 4\)"):
        wd.check_widths(args, {**args, "global_hidden": 4})
    with pytest.raises(ValueError, match=r"model.args.layers: widening changes the widths only .* \(1 -> 2\)"):
        wd.check_widths(args, {**args, "hidden": 32, "layers": 2})
    with pytest.raises(ValueError, match="model.args.soft_policy: widening changes the widths only"):
        wd.check_widths(args, {**{k: v for k, v in args.items() if k != "soft_policy"}, "hidden": 32})
    with pytest.raises(ValueError, match=r"nothing to widen: .* are the parent's \(16, 8, 16\)"):
        wd.check_widths(args, dict(args))


def test_widening_refuses_what_it_has_no_rule_for():
    model, _, _, obs = narrow()
    with pytest.raises(ValueError, match="whole multiple"):
        wd.widen(model, build(24), obs, seed=0)
    with pytest.raises(ValueError, match="grows a width"):
        wd.widen(build(32), model, obs, seed=0)
    with pytest.raises(ValueError, match="nothing to widen"):
        wd.widen(model, build(), obs, seed=0)
    with pytest.raises(ValueError, match="model.args.layers"):
        wd.widen(model, build(32, layers=2), obs, seed=0)
    plain = build(32, soft_policy=False)  # a wide network without one of the narrow one's heads
    with pytest.raises(ValueError, match="model.args.soft_policy"):
        wd.widen(model, plain, obs, seed=0)
    dims = plan_env(ENV, pool_seed=1).dims
    obs_spec = {"level": "full", "dice_state": True}
    apart = [build_policy_model({"model": {"preset": "graph-tiny", "args": {"hidden": hidden}}, "obs": obs_spec}, dims)
             for hidden in (16, 32)]
    with pytest.raises(ValueError, match="shared trunk .* the narrow network has separate actor and critic"):
        wd.widen(*apart, obs, seed=0)
    with pytest.raises(ValueError, match="the wide network has separate actor and critic"):
        wd.widen(model, apart[1], obs, seed=0)
    cnn = build_policy_model({"model": {"preset": "cnn-tiny"}, "obs": obs_spec}, dims)
    with pytest.raises(ValueError, match="grows the graph network .* the narrow network is a cnn network"):
        wd.widen(cnn, build(32), obs, seed=0)
    with pytest.raises(ValueError, match="has no backbone.node_projection.weight"):
        wd.state_widths(apart[0].state_dict())
    # a parameter the layout does not know is refused, not copied as it is
    model.backbone.extra = torch.nn.Parameter(torch.zeros(16))
    with pytest.raises(ValueError, match="no rule for the parameter backbone.extra"):
        wd.widened_state(model, build(32), seed=0)


# ---------------------------------------------------------------- the weights


def test_the_factors_of_a_columns_copies_sum_to_one_in_every_row():
    generator = torch.Generator().manual_seed(0)
    assert wd.source(7, 3).tolist() == [0, 1, 2, 0, 1, 2, 0]
    f = wd.factors(500, 7, 3, generator)  # unit 0 has three copies, units 1 and 2 two
    assert f.shape == (500, 7) and f.dtype == torch.float64
    sums = torch.zeros(500, 3, dtype=torch.float64).index_add_(1, wd.source(7, 3), f)
    assert float((sums - 1.0).abs().max()) < 1e-15
    two, three = f[:, [1, 4, 2, 5]], f[:, [0, 3, 6]]
    assert 0.25 <= float(two.min()) < 0.26 and 0.74 < float(two.max()) <= 0.75
    # three: (1 + u - the mean of the three u) / 3, so within 4/3 of the spread of a third
    low, high = (1 - 4 * wd.SPREAD / 3) / 3, (1 + 4 * wd.SPREAD / 3) / 3
    assert low <= float(three.min()) < low + 0.02 and high - 0.02 < float(three.max()) <= high
    assert len(torch.unique(f)) == f.numel()  # every weight draws its own
    assert abs(float(two[:, 0].mean()) - 0.5) < 0.02 and abs(float(three.mean()) - 1 / 3) < 1e-9
    one = wd.factors(4, 5, 3, generator)  # unit 2 has one copy: it keeps its weight
    assert torch.equal(one[:, 2], torch.ones(4, dtype=torch.float64))
    assert torch.equal(wd.factors(4, 3, 3, generator), torch.ones(4, 3, dtype=torch.float64))
    again = wd.factors(500, 7, 3, torch.Generator().manual_seed(0))
    assert torch.equal(again, f) and not torch.equal(wd.factors(500, 7, 3, torch.Generator().manual_seed(1)), f)


def test_a_copy_has_its_sources_incoming_row_and_shares_its_outgoing_weights():
    model, _, _, _ = narrow()
    wide = build(32, 11, 21)
    old = {name: value.double() for name, value in model.state_dict().items()}
    new = wd.widened_state(model, wide, seed=5)
    assert set(new) == set(wide.state_dict()) and all(value.dtype == torch.float64 for value in new.values())
    trunk, glob, head = wd.source(32, 16), wd.source(11, 8), wd.source(21, 16)
    # rows that read raw features: the copy's row is its source's, to the bit
    for name, index in (("backbone.node_projection", trunk), ("backbone.tile_projection", trunk),
                        ("backbone.edge_projection", trunk), ("backbone.player_projection", trunk),
                        ("backbone.tile_dice_projection", trunk), ("backbone.global_projection", glob),
                        ("backbone.dice_projection", glob)):
        assert torch.equal(new[f"{name}.weight"], old[f"{name}.weight"][index]), name
        if f"{name}.bias" in old:  # the dice input's projections have none
            assert torch.equal(new[f"{name}.bias"], old[f"{name}.bias"][index]), name
    # LayerNorms and the nobody vector follow the trunk's map; every bias follows its rows'
    for name in ("backbone.node_injection.1.weight", "backbone.node_injection.1.bias", "backbone.layers.0.node_norm.weight",
                 "policy_head.nobody", "soft_policy_head.nobody", "backbone.layers.0.node_self.bias"):
        assert name in old, name
        assert torch.equal(new[name], old[name][trunk]), name
    for name in ("policy_head.other.0.bias", "value_head.mlp.2.bias", "policy_head.road.0.bias"):
        assert torch.equal(new[name], old[name][head]), name
    for name in ("policy_head.other.4.bias", "value_head.mlp.4.bias", "outcome_head.turns.4.bias",
                 "policy_head.robber_output.bias"):
        assert torch.equal(new[name], old[name]), name  # a head's outputs stay

    def summed(weight: torch.Tensor, blocks: list[tuple[int, torch.Tensor]]) -> torch.Tensor:
        """The wide weight with the columns of every narrow column's copies added up."""
        parts, start = [], 0
        for width, index in blocks:
            block = weight[:, start : start + len(index)]
            parts.append(torch.zeros(len(weight), width, dtype=torch.float64).index_add_(1, index, block))
            start += len(index)
        assert start == weight.shape[1]
        return torch.cat(parts, dim=1)

    t, g, h = (16, trunk), (8, glob), (16, head)
    cases = {"backbone.node_injection.0": (trunk, [t, g]), "backbone.layers.0.node_self": (trunk, [t]),
             "policy_head.other.0": (head, [t, t, t, g]), "policy_head.other.2": (head, [h]),
             "policy_head.other.4": (None, [h]), "policy_head.road.0": (head, [t, t]),
             "policy_head.settlement.0": (head, [t]), "policy_head.robber_tile": (head, [t]),
             "policy_head.robber_victim": (head, [t]), "policy_head.robber_output": (None, [h]),
             "soft_policy_head.city.0": (head, [t]), "value_head.mlp.0": (head, [t, t, t, g, t]),
             "value_head.mlp.4": (None, [h]), "outcome_head.vp.0": (head, [t, t, t, g, t]),
             "outcome_head.turns.0": (head, [t, t, t, g])}
    for name, (rows, blocks) in cases.items():
        weight, source = new[f"{name}.weight"], old[f"{name}.weight"]
        want = source if rows is None else source[rows]
        assert torch.allclose(summed(weight, blocks), want, rtol=0, atol=1e-15), name
        # the copies of a column take shares of their own in every row: between a quarter and three
        # quarters each where there are two
        width, index = blocks[0]
        share = weight[:, : len(index)] / want[:, :width][:, index]
        twice = torch.bincount(index, minlength=width)[index] == 2
        assert 0.25 <= float(share[:, twice].min()) and float(share[:, twice].max()) <= 0.75, name
        assert len(torch.unique(share[:, twice])) > 0.99 * share[:, twice].numel(), name
        assert bool((share[:, ~twice] == 1.0).all()), name
        if rows is not None:  # the copies of a unit: the same value through different weights
            for copy_, first in pairs(len(rows), int(rows.max()) + 1):
                assert not torch.equal(weight[copy_], weight[first]), name
    # the layout names every parameter, and each tensor draws from its own stream
    assert set(wd._layout(model)) == {name for name, _ in model.named_parameters()}
    a, b = new["policy_head.settlement.0.weight"], new["soft_policy_head.settlement.0.weight"]
    assert not torch.equal(a / old["policy_head.settlement.0.weight"][head][:, trunk],
                           b / old["soft_policy_head.settlement.0.weight"][head][:, trunk])


def test_a_width_left_alone_keeps_its_weights_to_the_bit():
    model, _, _, obs = narrow()
    state = model.state_dict()
    heads = build(16, 8, 37)
    wd.widen(model, heads, obs, seed=1)
    got = heads.state_dict()
    assert all(torch.equal(got[name], value) for name, value in state.items() if name.startswith("backbone."))
    assert got["policy_head.other.0.weight"].shape == (37, 56)
    assert torch.equal(got["policy_head.other.0.weight"], state["policy_head.other.0.weight"][wd.source(37, 16)])
    trunk = build(32, 8, 16)
    wd.widen(model, trunk, obs, seed=1)
    got = trunk.state_dict()
    for name in ("policy_head.other.2.weight", "policy_head.other.4.weight", "value_head.mlp.2.weight",
                 "policy_head.robber_output.weight", "backbone.global_projection.weight"):
        assert torch.equal(got[name], state[name]), name
    # the global state's columns of a widened reader stay too
    assert torch.equal(got["backbone.node_injection.0.weight"][:, 32:],
                       state["backbone.node_injection.0.weight"][wd.source(32, 16)][:, 16:])


def test_the_same_seed_widens_to_the_same_weights_and_draws_nothing_global():
    model, _, _, obs = narrow()
    torch.manual_seed(123)
    np.random.seed(123)
    states = torch.get_rng_state(), np.random.get_state()[1].copy()
    first, second, other = build(32, 11, 21, seed=1), build(32, 11, 21, seed=2), build(32, 11, 21, seed=1)
    torch.set_rng_state(states[0])
    a = wd.widen(model, first, obs, seed=9)
    b = wd.widen(model, second, obs, seed=9)  # whatever the wide network held
    wd.widen(model, other, obs, seed=10)
    assert torch.equal(torch.get_rng_state(), states[0]) and np.array_equal(np.random.get_state()[1], states[1])
    assert a == b and all(torch.equal(value, second.state_dict()[name]) for name, value in first.state_dict().items())
    changed = [name for name, value in first.state_dict().items() if not torch.equal(value, other.state_dict()[name])]
    split = [name for name, (_, columns) in wd._layout(model).items() if columns and any(columns)]
    assert sorted(changed) == sorted(split)  # another seed: other shares, the same copies


# ---------------------------------------------------------------- learning


def test_one_update_separates_the_copies_of_a_unit():
    """The copies of a unit compute the same value and are read through different weights, so
    their incoming rows get different gradients: the rows that start equal to the bit (the
    first projections') differ after one update, and every unit's copies have gradients of
    their own."""
    model, replay, train, obs = narrow()
    wide = build(32, 11, 21)
    wd.widen(model, wide, obs, seed=4)
    wide.train()
    optimizer = torch.optim.SGD(wide.parameters(), lr=1.0)  # the step is the (clipped) gradient
    start = {name: value.clone() for name, value in wide.state_dict().items()}
    raw = {"backbone.node_projection": 16, "backbone.tile_projection": 16, "backbone.edge_projection": 16,
           "backbone.player_projection": 16, "backbone.global_projection": 8}
    for name, old in raw.items():
        weight = start[f"{name}.weight"]
        assert all(torch.equal(weight[copy_], weight[first]) for copy_, first in pairs(len(weight), old)), name
    learn(wide, optimizer, replay, {**train, "weight_decay": 0.0}, "cpu", np.random.default_rng(0))
    after = wide.state_dict()
    for name, old in raw.items():
        weight, was = after[f"{name}.weight"], start[f"{name}.weight"]
        apart = [not torch.equal(weight[copy_], weight[first]) for copy_, first in pairs(len(weight), old)]
        still = [torch.equal(weight[copy_], was[copy_]) and torch.equal(weight[first], was[first])
                 for copy_, first in pairs(len(weight), old)]
        # (a unit that fires on nothing in the batch has no gradient, and neither have its copies)
        assert all(a or s for a, s in zip(apart, still)) and 2 * sum(apart) >= len(apart), (name, apart)
    # every row that follows a width: the copies' rows moved by different steps
    moved = []
    for name, (rows, columns) in wd._layout(wide).items():
        step = after[name] - start[name]
        if rows is None or columns is None or not bool(step.any()):  # (no city is legal in games this short)
            continue
        found = pairs(len(step), OLD[rows])
        apart = [not torch.equal(step[copy_], step[first]) for copy_, first in found]
        still = [not bool(step[copy_].any() or step[first].any()) for copy_, first in found]
        assert all(a or s for a, s in zip(apart, still)) and any(apart), (name, apart)
        moved.extend((name, a) for a in apart)
    assert sum(a for _, a in moved) >= 0.75 * len(moved)
    moved = {name for name, _ in moved}
    assert len(moved) >= 30 and {"backbone.layers.0.node_self.weight", "policy_head.other.0.weight",
                                 "value_head.mlp.2.weight", "backbone.node_injection.0.weight"} <= moved


# ---------------------------------------------------------------- the config key


def test_the_key_is_optional_and_for_continued_runs_of_a_shared_graph_network():
    assert TRAIN_OPTIONAL["alphazero"] == ALPHAZERO_OPTIONAL and ALPHAZERO_OPTIONAL["widen_from_parent"] is False
    plain = variant("plain")
    assert "widen_from_parent" not in plain.config["train"]
    unset = variant("plain", widen_from_parent=False)
    assert unset.config_hash == plain.config_hash and unset.config["train"] == plain.config["train"]
    kata = load_plan("az-2p-kata").variants[0]  # a config from before the key: its hash as it was
    assert kata.config_hash == "2e3b1866f7a37e4a" and "widen_from_parent" not in kata.config["train"]
    with pytest.raises(ConfigError, match="continued run"):
        variant("fresh", widen_from_parent=True)
    with pytest.raises(ConfigError, match="continued run"):  # a warm start is no continuation
        variant("warm", widen_from_parent=True, init_from={"ckpt": "azt/t@latest"})
    with pytest.raises(ConfigError, match="expected bool"):
        variant("plain", widen_from_parent="yes")
    with pytest.raises(ConfigError, match="widen_from_parent"):
        variant("plain", widen_from_parents=True)
    continued = {"ckpt": "azt/t@e1", "parts": ["actor", "critic"], "restore": "weights+optimizer"}
    on = variant("on", widen_from_parent=True, init_from=continued)
    assert on.config["train"]["widen_from_parent"] is True and on.config_hash != plain.config_hash
    with pytest.raises(ConfigError, match="shared"):  # separate actor and critic networks
        separate(widen_from_parent=True, init_from={**continued, "ckpt": "az/t@e1"})
    assert check_train({**TRAIN, "widen_from_parent": True})["widen_from_parent"] is True
    with pytest.raises(ValueError, match="true or false"):
        check_train({**TRAIN, "widen_from_parent": 1})
    # handed to the trainer all the same, a fresh run refuses it before it plays
    v = variant("t", iterations=1)
    config = {**v.config, "train": {**v.config["train"], "widen_from_parent": True}}
    with RunWriter.open(v, argv=["test"]) as writer, pytest.raises(ValueError, match="starts fresh"):
        train_alphazero(SimpleNamespace(config=config), writer)


# ---------------------------------------------------------------- runs


SHOULD_STOP = RunWriter.should_stop


def stop_after(monkeypatch, rows: int) -> None:
    """Interrupt a launch once its run has logged ``rows`` iterations."""

    def should_stop(self):
        if len(canon.read_jsonl(self.path / "metrics.jsonl")) >= rows:
            self.stop_reason = "interrupted"
            return True
        return SHOULD_STOP(self)

    monkeypatch.setattr(RunWriter, "should_stop", should_stop)


def run(v, monitors: bool = True) -> RunWriter:
    with RunWriter.open(v, argv=["test"]) as writer:
        train_alphazero(writer.variant_for_training, writer, monitors=monitors)
    return writer


def parent(**train):
    """A finished one-iteration run of a shared-trunk network with every head: ``azt/t``."""
    assert run(variant("t", soft=True, outcome=True, **HEADS, iterations=1, **train)).status == "finished"
    return load_experiment("azt/t")


def test_fork_compares_the_widths_when_the_key_is_set():
    parent()
    root = runs.runs_root() / "azt"
    with pytest.raises(RunError, match=r"azt/bad: train.widen_from_parent: model.args.hidden: the trunk grows by a "
                                       r"whole multiple \(16 -> 32, 48, ...\), not 16 -> 24"):
        runs.fork("azt/t", as_="bad", overrides=["model.args.hidden=24", "train.widen_from_parent=true"])
    with pytest.raises(RunError, match="widening grows a width"):
        runs.fork("azt/t", as_="bad", overrides=["model.args.head_hidden=8", "train.widen_from_parent=true"])
    with pytest.raises(RunError, match="model.args.layers: widening changes the widths only"):
        runs.fork("azt/t", as_="bad", overrides=[*WIDE, "model.args.layers=2", "train.widen_from_parent=true"])
    with pytest.raises(RunError, match="nothing to widen"):
        runs.fork("azt/t", as_="bad", overrides=["train.widen_from_parent=true"])
    assert not (root / "bad").exists()  # refused before anything is written
    child = runs.fork("azt/t", as_="good", overrides=[*WIDE, "train.widen_from_parent=true"])
    assert child.config["train"]["widen_from_parent"] is True
    assert {key: child.config["model"]["args"][key] for key in OLD} == {
        "hidden": 32, "global_hidden": 11, "head_hidden": 21}
    assert (root / "good" / "fork_state.pt").exists()


def test_a_fork_with_other_widths_and_no_key_fails_at_its_launch_as_before():
    parent()
    child = runs.fork("azt/t", as_="t+bare", overrides=WIDE)
    assert "widen_from_parent" not in child.config["train"]
    with pytest.raises(RuntimeError, match="size mismatch"):
        run(child)


def test_a_fork_with_the_key_widens_at_its_first_launch_and_never_again(monkeypatch, capsys):
    """The fork's first launch builds the parent's network from the state it copied, widens it
    into its own and logs it with its first iteration; a launch that commits nothing leaves the
    parent's state in place, so the next one widens again, to the same weights; a resume after
    the first commit does not. The optimizer starts fresh, with the fork's settings."""
    before = parent()
    assert not any(key.startswith("widen/") for row in before.metrics() for key in row)
    child = runs.fork("azt/t", as_="t+wide", overrides=[*WIDE, "train.iterations=3", "train.widen_from_parent=true",
                                                        "train.learning_rate=0.0005"])
    path = runs.runs_root() / "azt" / "t+wide"
    state = torch.load(path / "fork_state.pt", weights_only=False)
    assert wd.state_widths(state["model"]) == OLD
    steps = {int(entry["step"]) for entry in state["optimizer"]["state"].values()}
    assert steps == {TRAIN["updates_per_iteration"]}  # the parent's optimizer: one iteration of updates

    seen = []
    real = wd.widen

    def spy(narrow, wide, obs, *, seed):
        result = real(narrow, wide, obs, seed=seed)
        seen.append((result, len(obs), seed, wd.widths(narrow), {k: v.clone() for k, v in wide.state_dict().items()}))
        return result

    monkeypatch.setattr(wd, "widen", spy)
    stop_after(monkeypatch, 0)  # a launch that stops before its first iteration: nothing committed
    assert run(child).status == "interrupted" and len(seen) == 1
    stop_after(monkeypatch, 1)
    assert run(child).status == "interrupted" and len(seen) == 2
    (first, rows, seed, old, weights), (second, _, again, _, same) = seen
    assert rows == min(state["replay"]["size"], rv.SAMPLE_ROWS) and seed == again and old == OLD
    assert first == second and all(torch.equal(weights[key], same[key]) for key in weights)
    assert first.before == OLD and first.after == {"hidden": 32, "global_hidden": 11, "head_hidden": 21}
    forked = load_experiment("azt/t+wide")
    (row,) = forked.metrics()
    assert {key: row[key] for key in first.logs()} == first.logs()
    assert row["widen/params_before"] == sum(v.numel() for v in state["model"].values())
    assert row["widen/params_after"] == sum(v.numel() for v in weights.values()) > row["widen/params_before"]
    assert 0.0 < row["widen/max_output_diff"] < 1e-4 and row["widen/precise_output_diff"] < 1e-12
    assert row["widen/positions"] == rows and row["widen/same_move"] == 1.0
    assert row["epoch"] == 2 and row["replay"] > state["replay"]["size"]  # the parent's replay, and its count
    assert not any(key.startswith("revive/") for key in row)
    out = capsys.readouterr().out
    assert out.count("azt/t+wide: widened the parent's network (hidden 16 -> 32, global_hidden 8 -> 11, "
                     "head_hidden 16 -> 21; ") == 2
    # the first commit holds the wide network, and an optimizer that has taken this launch's updates only
    committed = torch.load(path / "trainer_state.pt", weights_only=False)
    assert wd.state_widths(committed["model"]) == first.after
    assert {int(entry["step"]) for entry in committed["optimizer"]["state"].values()} == steps
    assert len(committed["optimizer"]["state"]) == len(weights)
    assert [group["lr"] for group in committed["optimizer"]["param_groups"]] == [0.0005]
    wide = forked.resolve("latest")
    model = runs.load_checkpoint(str(wide)).model(part="all", device="cpu")  # with its self-test
    assert wd.widths(model) == first.after and wide.epoch == 2
    # its first commit is past the parent's epoch: the launches after it resume the wide network
    stop_after(monkeypatch, 10)
    assert run(child).status == "finished" and len(seen) == 2
    later = load_experiment("azt/t+wide").metrics()
    assert len(later) == 2 and not any(key.startswith("widen/") for key in later[1])
    assert "widened" not in capsys.readouterr().out
    final = torch.load(path / "trainer_state.pt", weights_only=False)
    assert {int(entry["step"]) for entry in final["optimizer"]["state"].values()} == {2 * steps.pop()}
    # the parent is as it was
    assert wd.state_widths(torch.load(before.path / "trainer_state.pt", weights_only=False)["model"]) == OLD
    # a fork of the wide run takes the key along and has nothing to widen: it says so, and continues without
    with pytest.raises(RunError, match="azt/t\\+wider: train.widen_from_parent: model.args: nothing to widen"):
        runs.fork("azt/t+wide", as_="t+wider", overrides=["train.iterations=4"])
    again = runs.fork("azt/t+wide", as_="t+wider", overrides=["train.iterations=4", "train.widen_from_parent=false"])
    assert "widen_from_parent" not in again.config["train"]
    assert run(again).status == "finished" and len(seen) == 2
    assert wd.state_widths(torch.load(path.parent / "t+wider" / "trainer_state.pt", weights_only=False)["model"]) == first.after


def test_widening_composes_with_reviving_the_dead_units(monkeypatch):
    """With both keys the first launch widens and then revives on the wide network: the copies
    of a dead unit are dead, and all of them are revived."""
    parent()
    child = runs.fork("azt/t", as_="t+both", overrides=[*WIDE, "train.iterations=2", "train.widen_from_parent=true",
                                                        "train.revive_dead_units=true"])
    path = runs.runs_root() / "azt" / "t+both"
    state = torch.load(path / "fork_state.pt", weights_only=False)
    killed = 4
    for key in ("policy_head.other.0.bias", "value_head.mlp.0.bias", "backbone.node_projection.bias"):
        state["model"][key][:killed] = -1e4
    torch.save(state, path / "fork_state.pt")
    order = []
    real = wd.widen, rv.revive
    monkeypatch.setattr(wd, "widen", lambda *a, **k: (order.append("widen"), real[0](*a, **k))[1])

    def revive(model, optimizer, obs, *, seed):
        order.append("revive")
        assert wd.widths(model) == {"hidden": 32, "global_hidden": 11, "head_hidden": 21}
        assert not optimizer.state_dict()["state"]  # the fresh optimizer
        return real[1](model, optimizer, obs, seed=seed)

    monkeypatch.setattr(rv, "revive", revive)
    assert run(child).status == "finished" and order == ["widen", "revive"]
    (row,) = load_experiment("azt/t+both").metrics()
    assert row["widen/max_output_diff"] < 1e-4 and row["widen/same_move"] == 1.0
    # head units 0-3 have two copies each at 21 wide, trunk units two at 32
    assert row["revive/policy"] >= 2 * killed and row["revive/value"] >= 2 * killed
    assert row["revive/inputs"] >= 2 * killed and row["revive/max_output_diff"] <= rv.TOLERANCE


def test_a_widened_fork_with_matrices_only_decay_starts_its_two_group_optimizer_fresh(monkeypatch):
    """train.weight_decay_matrices_only on a widening fork (and a revival after it): the parent's
    one-group optimizer state is not loaded (its moments are a narrower network's), the fork's
    fresh optimizer has the two groups, and the run trains and stores them."""
    parent()
    child = runs.fork("azt/t", as_="t+decay", overrides=[
        *WIDE, "train.iterations=2", "train.widen_from_parent=true", "train.revive_dead_units=true",
        "train.weight_decay=0.01", "train.weight_decay_matrices_only=true"])
    path = runs.runs_root() / "azt" / "t+decay"
    assert len(torch.load(path / "fork_state.pt", weights_only=False)["optimizer"]["param_groups"]) == 1
    seen = []
    real = rv.revive

    def revive(model, optimizer, obs, *, seed):
        seen.append(([(len(g["params"]), g["weight_decay"]) for g in optimizer.param_groups],
                     len(optimizer.state_dict()["state"]),
                     [sum(p.ndim >= 2 for p in model.parameters()), sum(p.ndim < 2 for p in model.parameters())]))
        return real(model, optimizer, obs, seed=seed)

    monkeypatch.setattr(rv, "revive", revive)
    assert run(child).status == "finished"
    ((groups, moments, (matrices, vectors)),) = seen
    assert groups == [(matrices, 0.01), (vectors, 0.0)] and moments == 0  # fresh, and grouped
    stored = torch.load(path / "trainer_state.pt", weights_only=False)["optimizer"]
    assert [(len(g["params"]), g["weight_decay"]) for g in stored["param_groups"]] == groups
    assert {int(entry["step"]) for entry in stored["state"].values()} == {TRAIN["updates_per_iteration"]}


# ---------------------------------------------------------------- tools/widen_check.py


def test_the_dry_run_tool_reports_the_widening_and_writes_only_what_it_is_asked_to(capsys, tmp_path):
    parent()
    path = runs.runs_root() / "azt" / "t"
    files = {file: (file.stat().st_mtime_ns, file.stat().st_size) for file in path.rglob("*") if file.is_file()}
    state = torch.load(path / "trainer_state.pt", weights_only=False)
    spec = importlib.util.spec_from_file_location("widen_check", ROOT / "tools" / "widen_check.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    capsys.readouterr()
    widths = ["--hidden", "32", "--global-hidden", "11", "--head-hidden", "21"]
    assert tool.main(["azt/t@e1", str(path / "trainer_state.pt"), *widths, "--seed", "3"]) == 0
    out = capsys.readouterr().out
    narrow_ = runs.load_checkpoint("azt/t@e1").model(part="all", device="cpu")
    obs = rv.sample(state["replay"]["obs"], state["replay"]["size"])
    wide = build(32, 11, 21)
    want = wd.widen(narrow_, wide, obs, seed=3)
    assert f"{len(obs):,} of {state['replay']['size']:,} replay positions" in out
    tables = [{line.split()[0]: line.split() for line in block.splitlines()} for block in out.split("\n\n")]
    _, lines, diffs, dead, _, _ = tables
    assert lines["hidden"] == ["hidden", "16", "32"] and lines["global_hidden"] == ["global_hidden", "8", "11"]
    assert lines["head_hidden"] == ["head_hidden", "16", "21"]
    assert lines["parameters"] == ["parameters", f"{want.params_before:,}", f"{want.params_after:,}"]
    for name in want.diffs:
        assert diffs[name] == [name, f"{want.diffs[name]:.1e}", f"{want.precise[name]:.1e}"]
    assert diffs["all"] == ["all", f"{want.max_diff:.1e}", f"{want.max_precise:.1e}"]
    assert f"the same best move on 100.0000% of {len(obs):,} positions" in out
    before, after = rv.dead_units(narrow_, obs), rv.dead_units(wide, obs)
    for key in before:
        group = key.removeprefix("units/dead_")
        assert dead[group] == [group, str(int(before[key])), str(int(after[key]))]
        assert after[key] >= before[key]
    assert "kernels: fused16 not compared (--device cuda runs them)" in out and want.summary() in out
    # the run is as it was, and nothing else was written
    assert files == {file: (file.stat().st_mtime_ns, file.stat().st_size) for file in path.rglob("*") if file.is_file()}
    assert sorted(p.name for p in tmp_path.iterdir()) == ["runs"]
    # --save: the wide network as a checkpoint of its own, never under the runs directory
    with pytest.raises(SystemExit, match="not under the runs directory"):
        tool.main(["azt/t@e1", str(path / "trainer_state.pt"), *widths, "--save", str(path / "wide.pt")])
    saved = tmp_path / "wide.pt"
    assert tool.main(["azt/t@e1", str(path / "trainer_state.pt"), *widths, "--seed", "3", "--rows", "32",
                      "--save", str(saved)]) == 0
    out = capsys.readouterr().out
    assert "32 of" in out and f"saved the wide network: {saved}#" in out
    loaded = Checkpoint.load(saved)
    model = loaded.model(part="all", device="cpu")  # with its self-test
    assert wd.widths(model) == want.after and loaded.header["epoch"] == 1 and loaded.header["run"] is None
    assert all(torch.equal(value, wide.state_dict()[name]) for name, value in model.state_dict().items())
    with pytest.raises(SystemExit, match="exists"):
        tool.main(["azt/t@e1", str(path / "trainer_state.pt"), *widths, "--save", str(saved)])
    # the checkpoint file itself is a ref too, and widths no copies can reach are refused
    assert tool.main([str(saved), str(path / "trainer_state.pt"), "--head-hidden", "30", "--rows", "16"]) == 0
    assert ["head_hidden", "21", "30"] in [line.split() for line in capsys.readouterr().out.splitlines()]
    with pytest.raises(SystemExit, match="whole multiple"):
        tool.main(["azt/t@e1", str(path / "trainer_state.pt"), "--hidden", "24"])
    with pytest.raises(SystemExit, match="nothing to widen"):
        tool.main(["azt/t@e1", str(path / "trainer_state.pt")])
    assert files == {file: (file.stat().st_mtime_ns, file.stat().st_size) for file in path.rglob("*") if file.is_file()}

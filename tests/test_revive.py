"""Dead ReLU units of the graph network (catanrl.train.revive): the ``units/dead_*`` health check
and ``train.revive_dead_units``.

* the sites are the head MLPs' hidden layers, the robber blocks and the input projections, in
  both layouts (a shared trunk with every head; separate actor and critic networks), and no
  other class has any;
* units killed by hand are found dead and revived: every output is what it was on the sample,
  the units fire on about their site's share of it, and the same seed gives the same weights;
* the optimizer's moments of the changed weights are reset and no others, so the first update
  moves a revived unit's outgoing weights only and the second its incoming ones;
* unset, the key leaves config hashes as they were; set, it is refused on a run that starts
  fresh; a fork with it revives at its first launch (again from the same state if that launch
  commits nothing) and logs ``revive/*``, and a resume after its first commit does not;
* every run logs ``units/dead_*`` at its checkpoints;
* ``tools/revive_check.py`` reports a checkpoint's dead units on a trainer state's replay and what
  a revival would do, and saves nothing.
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
from test_alphazero import ENV, TRAIN, run, variant
from test_alphazero_tricks import network, played, selfplay

from catanrl import canon, runs
from catanrl.config import TRAIN_OPTIONAL, ConfigError, load_plan
from catanrl.envs.puffer import plan_env
from catanrl.runs import RunWriter, load_experiment
from catanrl.train import revive as rv
from catanrl.train.alphazero import ALPHAZERO_OPTIONAL, check_train, learn, train_alphazero
from catanrl.train.puffer import build_policy_model

ROOT = Path(__file__).resolve().parents[1]
#: The losses of a network with every head.
HEADS = {"outcome_vp_coef": 0.1, "outcome_turns_coef": 0.1, "soft_policy_coef": 1.0}
#: Units killed per site.
KILLED = 4


@pytest.fixture(autouse=True)
def runs_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("CATANRL_RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.chdir(tmp_path)


@functools.cache
def _played():
    """A shared-trunk network with every head, a replay of its own self-play, and the optimizer
    after three updates on it (so it holds moments for every weight)."""
    model = network(soft=True, outcome=True, seed=1)
    play, replay = selfplay(model, **HEADS)
    played(play, replay, steps=120)
    train = check_train({**play.train, "updates_per_iteration": 3, "minibatch_size": 64, "weight_decay": 0.0})
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
    learn(model, optimizer, replay, train, "cpu", np.random.default_rng(0))
    return model.eval(), optimizer, replay, train


def trained():
    """(network, its optimizer, replay, train options, the sample's rows): fresh copies of
    :func:`_played`'s, so each test changes its own."""
    model, optimizer, replay, train = _played()
    model = copy.deepcopy(model)
    again = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
    again.load_state_dict(copy.deepcopy(optimizer.state_dict()))
    return model, again, replay, train, rv.sample(replay.obs, replay.size)


def kill(model, count: int = KILLED) -> dict[str, list[int]]:
    """Make the first ``count`` units of every site dead: a bias no input outweighs."""
    with torch.no_grad():
        for site in rv.sites(model):
            site.incoming[0].bias[:count] = -1e4
    return {site.name: list(range(count)) for site in rv.sites(model)}


def outputs(model, obs) -> dict[str, torch.Tensor]:
    rows = torch.from_numpy(np.ascontiguousarray(obs, dtype=np.float32))
    with torch.no_grad():
        logits, values, present, extras = model.training_heads(rows)
    return {"policy": logits, "value": values * present, "final_vp": extras["final_vp"] * present,
            "turns_left": extras["turns_left"], "soft_policy": extras["soft_policy"]}


def shares(model, obs) -> dict[str, torch.Tensor]:
    """Per site, each unit's firing share of the valid entities."""
    found = rv.sites(model)
    census = rv._census(model, found, obs)
    return {site.name: census.fired[site.name].double() / census.valid[site.name] for site in found}


# ---------------------------------------------------------------- sites


def test_the_sites_are_the_head_layers_the_robber_blocks_and_the_input_projections():
    model = trained()[0]
    found = {site.name: site for site in rv.sites(model)}
    heads = ["other.1", "other.2", "settlement.1", "city.1", "road.1", "road.2", "robber"]
    assert sorted(found) == sorted(
        [f"inputs.{kind}" for kind in ("nodes", "tiles", "edges")]
        + [f"{head}.{name}" for head in ("policy", "soft_policy") for name in heads]
        + [f"{mlp}.{layer}" for mlp in ("value.mlp", "outcome.vp", "outcome.turns") for layer in (1, 2)])
    trunk, policy = model.backbone, model.policy_head
    assert found["inputs.tiles"].incoming == (trunk.tile_projection,)
    assert found["inputs.tiles"].zeroed == (trunk.tile_dice_projection,)  # the dice input's row of a tile unit
    assert found["inputs.edges"].outgoing is trunk.edge_injection[0]
    assert found["policy.road.1"].outgoing is found["policy.road.2"].incoming[0] is policy.road[2]
    assert found["policy.robber"].incoming == (policy.robber_tile, policy.robber_victim)
    assert found["policy.robber"].outgoing is policy.robber_output
    assert all(site.units == 16 for site in found.values())
    # separate actor and critic networks: each trunk's inputs, the actor's policy, the critic's value
    split = build_policy_model({"model": {"preset": "graph-tiny"}, "obs": {"level": "private"}},
                               plan_env(ENV, pool_seed=1).dims)
    assert not split.shared
    assert sorted(site.name for site in rv.sites(split)) == sorted(
        [f"inputs.{net}.{kind}" for net in ("actor", "critic") for kind in ("nodes", "tiles", "edges")]
        + [f"policy.{name}" for name in heads] + ["value.mlp.1", "value.mlp.2"])


@pytest.mark.parametrize("preset", ["mlp", "lstm-tiny", "graph-seat-tiny"])
def test_other_network_classes_have_no_sites(preset):
    model = build_policy_model({"model": {"preset": preset}, "obs": {"level": "private"}},
                               plan_env(ENV, pool_seed=1).dims)
    with pytest.raises(ValueError, match="graph network"):
        rv.sites(model)
    assert rv.dead_units(model, np.zeros((4, 8), np.float16)) == {}


# ---------------------------------------------------------------- reviving


def test_killed_units_are_counted_dead_and_reviving_keeps_every_output():
    model, optimizer, _, _, obs = trained()
    before = rv.dead_units(model, obs)
    assert set(before) == {f"units/dead_{group}" for group in ("trunk", *rv.GROUPS)}
    killed = kill(model)
    dead = rv.dead_units(model, obs)
    by_group = {group: sum(len(units) for name, units in killed.items() if name.split(".")[0] == group)
                for group in rv.GROUPS}
    assert all(dead[f"units/dead_{group}"] >= count for group, count in by_group.items())
    reference = outputs(model, obs)
    revival = rv.revive(model, optimizer, obs, seed=11)
    assert revival.max_diff <= rv.TOLERANCE and revival.positions == len(obs)
    after = outputs(model, obs)
    assert all(torch.allclose(after[name], values, rtol=0.0, atol=1e-5) for name, values in reference.items())
    for row in revival.rows:
        assert row["revived"] == row["dead"] >= KILLED and set(killed[row["name"]]) <= set(
            revival.index[row["name"]].tolist())
    logs = revival.logs()
    assert logs["revive/units"] == sum(row["revived"] for row in revival.rows) == sum(
        logs[f"revive/{group}"] for group in rv.GROUPS)
    assert all(logs[f"revive/{group}"] >= count for group, count in by_group.items())
    assert logs["revive/max_output_diff"] == revival.max_diff and logs["revive/positions"] == len(obs)
    assert f"revived {revival.units} dead units" in revival.summary()
    # nothing of a head or an input is dead any more, and the trunk is what it was
    left = rv.dead_units(model, obs)
    assert all(left[f"units/dead_{group}"] == 0 for group in rv.GROUPS)
    assert left["units/dead_trunk"] == dead["units/dead_trunk"]
    assert rv.revive(model, optimizer, obs, seed=11).units == 0  # a second revival finds none


def test_revived_units_fire_on_their_sites_share_with_rows_as_wide_as_their_live_neighbours():
    model, optimizer, _, _, obs = trained()
    kill(model)
    live = shares(model, obs)
    found = {site.name: site for site in rv.sites(model)}
    norms = {name: [linear.weight.detach().norm(dim=1) for linear in site.incoming] for name, site in found.items()}
    revival = rv.revive(model, optimizer, obs, seed=11)
    now = shares(model, obs)
    census = rv._census(model, list(found.values()), obs)
    for row in revival.rows:
        name, index = row["name"], revival.index[row["name"]]
        alive = live[name] > 0
        target = float(live[name][alive].median().clamp(*rv.SHARE_RANGE)) if bool(alive.any()) else rv.SHARE_RANGE[1]
        assert row["share"] == pytest.approx(target)
        assert bool((now[name][index] > 0).all()) and row["firing"] == row["units"]
        if row["group"] != "inputs":  # a board row's few distinct values tie: the nearest level that fires
            assert float((now[name][index] - target).abs().max()) <= 0.02 + 2.0 / census.valid[name]
        else:
            assert float(now[name][index].max()) < 1.0
        for linear, before in zip(found[name].incoming, norms[name]):
            rows = linear.weight.detach()[index]
            crossed = found[name].incoming[0] in [site.outgoing for site in found.values()]
            assert torch.allclose(rows.norm(dim=1), before[alive].median().expand(len(index)), rtol=1e-4)
            assert crossed or bool((rows != 0).all())
        assert bool((found[name].outgoing.weight.detach()[:, index] == 0).all())
    # a tile unit's row of the dice input starts at 0, as a new network's
    assert bool((model.backbone.tile_dice_projection.weight.detach()[revival.index["inputs.tiles"]] == 0).all())
    # a second layer's new rows do not read the first layer's revived units
    second, first = found["policy.other.2"].incoming[0].weight.detach(), revival.index["policy.other.1"]
    assert bool((second[:, first] == 0).all())


def test_the_same_seed_revives_to_the_same_weights():
    states = []
    for seed in (11, 11, 12):
        model, optimizer, _, _, obs = trained()
        kill(model)
        rv.revive(model, optimizer, obs, seed=seed)
        states.append((model.state_dict(), optimizer.state_dict()["state"]))
    (a, moments_a), (b, moments_b), (c, _) = states
    assert all(torch.equal(a[key], b[key]) for key in a)
    assert all(torch.equal(moments_a[i][key], moments_b[i][key]) for i in moments_a for key in ("exp_avg", "exp_avg_sq"))
    assert any(not torch.equal(a[key], c[key]) for key in a)


def test_reviving_draws_nothing_from_the_global_generators():
    model, optimizer, _, _, obs = trained()
    kill(model)
    torch.manual_seed(5)
    np.random.seed(5)
    expected = (torch.rand(3), np.random.rand(3))
    torch.manual_seed(5)
    np.random.seed(5)
    rv.revive(model, optimizer, obs, seed=11)
    rv.dead_units(model, obs)
    assert torch.equal(torch.rand(3), expected[0]) and np.array_equal(np.random.rand(3), expected[1])


def changed_entries(model, revival) -> dict[torch.nn.Parameter, torch.Tensor]:
    """Per changed parameter, which entries a revival wrote: the revived units' rows and biases
    (and tile dice rows), and their columns of the reader."""
    masks: dict[torch.nn.Parameter, torch.Tensor] = {}

    def mark(parameter):
        return masks.setdefault(parameter, torch.zeros_like(parameter, dtype=torch.bool))

    for site in rv.sites(model):
        index = revival.index.get(site.name)
        if index is None:
            continue
        for linear in (*site.incoming, *site.zeroed):
            mark(linear.weight)[index] = True
        mark(site.incoming[0].bias)[index] = True
        mark(site.outgoing.weight)[:, index] = True
    return masks


def test_the_optimizer_forgets_the_changed_weights_and_no_others():
    model, optimizer, _, _, obs = trained()
    kill(model)
    before = {p: {key: optimizer.state[p][key].clone() for key in ("exp_avg", "exp_avg_sq")}
              for p in model.parameters() if p in optimizer.state}
    assert len(before) == len(list(model.parameters()))
    steps = {p: optimizer.state[p]["step"].clone() for p in before}
    revival = rv.revive(model, optimizer, obs, seed=11)
    masks = changed_entries(model, revival)
    assert len(masks) > 20
    for parameter, old in before.items():
        state, mask = optimizer.state[parameter], masks.get(parameter)
        assert torch.equal(state["step"], steps[parameter])
        if mask is None:
            assert torch.equal(state["exp_avg"], old["exp_avg"]) and torch.equal(state["exp_avg_sq"], old["exp_avg_sq"])
            continue
        assert bool(mask.any()) and not bool(mask.all())
        assert bool((state["exp_avg"][mask] == 0).all())
        assert bool((state["exp_avg_sq"][mask] == old["exp_avg_sq"][~mask].median()).all())
        assert torch.equal(state["exp_avg"][~mask], old["exp_avg"][~mask])
        assert torch.equal(state["exp_avg_sq"][~mask], old["exp_avg_sq"][~mask])
    # without moments (no step taken) or without an optimizer there is nothing to settle
    fresh, _, _, _, _ = trained()
    kill(fresh)
    untouched = torch.optim.AdamW(fresh.parameters(), lr=1e-3)
    assert rv.revive(fresh, untouched, obs, seed=11).units == revival.units and not untouched.state
    bare, _, _, _, _ = trained()
    kill(bare)
    assert rv.revive(bare, None, obs, seed=11).units == revival.units
    assert all(torch.equal(a, b) for a, b in zip(bare.state_dict().values(), fresh.state_dict().values()))


#: The sites every revived unit of which fires where its reader has a loss in a short replay:
#: the board's inputs, the value head, and the heads of an opening's moves.
LEARNING = ("inputs.nodes", "inputs.tiles", "inputs.edges", "policy.settlement.1", "policy.road.1", "policy.road.2",
            "value.mlp.1", "value.mlp.2", "soft_policy.settlement.1", "soft_policy.road.1", "soft_policy.road.2")
#: The sites that may have a unit firing only where the reader has none (the positions of an
#: opening have no move of the "other" head; a quick search's position trains no policy).
PARTLY = ("policy.other.1", "policy.other.2", "soft_policy.other.1", "soft_policy.other.2")


def test_the_first_update_moves_the_outgoing_weights_and_the_second_the_incoming_ones():
    """A revived unit's reader starts listening at the first update: its outgoing weights get the
    gradient of every position the unit fires on. Its own weights wait for that (their gradient
    passes through the outgoing weights, 0 until then; this run has no weight decay), and move
    at the second. A unit whose reader has no loss where it fires (a city or a robber move is
    rare in games of eight turns, and none is labelled with an outcome) waits with all of it."""
    model, optimizer, replay, train, obs = trained()
    kill(model)
    revival = rv.revive(model, optimizer, obs, seed=11)
    found = {site.name: site for site in rv.sites(model)}
    assert set(revival.index) == set(found)
    step = {**train, "updates_per_iteration": 1, "minibatch_size": 4 * replay.size}

    def weights(name):
        site, index = found[name], revival.index[name]
        return (torch.cat([linear.weight.detach()[index] for linear in site.incoming], dim=1).clone(),
                site.incoming[0].bias.detach()[index].clone(), site.outgoing.weight.detach()[:, index].clone())

    start = {name: weights(name) for name in found}
    assert all(bool((outgoing == 0).all()) for _, _, outgoing in start.values())
    learn(model, optimizer, replay, step, "cpu", np.random.default_rng(1))
    first = {name: weights(name) for name in found}
    heard = {name: (outgoing != 0).any(dim=0) for name, (_, _, outgoing) in first.items()}
    for name in found:
        assert torch.equal(first[name][0], start[name][0]) and torch.equal(first[name][1], start[name][1]), name
    assert all(bool(heard[name].all()) for name in LEARNING), {name: heard[name].tolist() for name in LEARNING}
    assert all(float(heard[name].float().mean()) >= 0.5 for name in PARTLY)
    learn(model, optimizer, replay, step, "cpu", np.random.default_rng(2))
    for name in found:
        rows, bias, _ = weights(name)
        moved = (rows != first[name][0]).any(dim=1)
        assert torch.equal(moved, heard[name]), name
        assert not bool(((bias != first[name][1]) & ~heard[name]).any()), name


# ---------------------------------------------------------------- the config key


def test_the_key_is_optional_and_refused_on_a_run_that_starts_fresh():
    assert TRAIN_OPTIONAL["alphazero"] == ALPHAZERO_OPTIONAL and ALPHAZERO_OPTIONAL["revive_dead_units"] is False
    plain = variant("plain")
    assert "revive_dead_units" not in plain.config["train"]
    unset = variant("plain", revive_dead_units=False)
    assert unset.config_hash == plain.config_hash and unset.config["train"] == plain.config["train"]
    kata = load_plan("az-2p-kata").variants[0]  # a config from before the key: its hash as it was
    assert kata.config_hash == "2e3b1866f7a37e4a" and "revive_dead_units" not in kata.config["train"]
    with pytest.raises(ConfigError, match="continued run"):
        variant(revive_dead_units=True)
    with pytest.raises(ConfigError, match="continued run"):  # a warm start has no replay either
        variant(revive_dead_units=True, init_from={"ckpt": "az/t@latest"})
    with pytest.raises(ConfigError, match="expected bool"):
        variant(revive_dead_units="yes")
    with pytest.raises(ConfigError, match="revive_dead_units"):
        variant(revive_dead_unit=True)
    assert check_train({**TRAIN, "revive_dead_units": True})["revive_dead_units"] is True
    with pytest.raises(ValueError, match="true or false"):
        check_train({**TRAIN, "revive_dead_units": 1})
    # handed to the trainer all the same, a fresh run refuses it before it plays
    v = variant(iterations=1)
    config = {**v.config, "train": {**v.config["train"], "revive_dead_units": True}}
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


def test_a_fork_with_the_key_revives_at_its_first_launch_and_never_again(monkeypatch, capsys):
    """The fork's first launch revives the units dead on the parent's replay (here some killed in
    the state it copied) and logs it with its first iteration; a launch that commits nothing
    leaves the parent's state in place, so the next one revives again, to the same weights; a
    resume after the first commit does not."""
    assert run(variant(iterations=1)).status == "finished"
    parent = load_experiment("az/t")
    assert not any(key.startswith("revive/") for row in parent.metrics() for key in row)
    child = runs.fork("az/t", as_="t+revive", overrides=["train.iterations=3", "train.revive_dead_units=true"])
    assert child.config["train"]["revive_dead_units"] is True
    assert "revive_dead_units" not in parent.config["train"]
    path = runs.runs_root() / "az" / "t+revive"
    state = torch.load(path / "fork_state.pt", weights_only=False)
    killed = ("actor.policy.other.0.bias", "actor.policy.road.2.bias", "critic.value.mlp.0.bias",
              "critic.trunk.node_projection.bias")
    for key in killed:
        state["model"][key][:KILLED] = -1e4
    torch.save(state, path / "fork_state.pt")

    seen = []
    real = rv.revive

    def spy(model, optimizer, obs, *, seed):
        revival = real(model, optimizer, obs, seed=seed)
        seen.append((revival, len(obs), seed, {k: v.clone() for k, v in model.state_dict().items()}))
        return revival

    monkeypatch.setattr(rv, "revive", spy)
    stop_after(monkeypatch, 0)  # a launch that stops before its first iteration: nothing committed
    assert run(child).status == "interrupted" and len(seen) == 1
    stop_after(monkeypatch, 1)
    assert run(child).status == "interrupted" and len(seen) == 2
    (first, rows, seed, weights), (second, _, again, same) = seen
    replay = state["replay"]["size"]
    assert rows == min(replay, rv.SAMPLE_ROWS) and seed == again
    assert first.logs() == second.logs() and all(torch.equal(weights[key], same[key]) for key in weights)
    assert all(bool((weights[key][:KILLED] != -1e4).all()) for key in killed)
    forked = load_experiment("az/t+revive")
    (row,) = forked.metrics()
    assert {key: row[key] for key in first.logs()} == first.logs()
    assert row["revive/units"] >= len(killed) * KILLED and row["revive/policy"] >= 2 * KILLED
    assert row["revive/value"] >= KILLED and row["revive/inputs"] >= KILLED
    assert row["revive/max_output_diff"] <= rv.TOLERANCE and row["revive/positions"] == rows
    assert "revive/outcome" not in row and "revive/soft_policy" not in row  # heads this network lacks
    out = capsys.readouterr().out
    assert out.count(f"az/t+revive: revived {first.units} dead units on {rows} replay positions") == 2
    # its first commit is past the parent's epoch: the launches after it leave the units alone
    stop_after(monkeypatch, 10)
    assert run(child).status == "finished" and len(seen) == 2
    later = load_experiment("az/t+revive").metrics()
    assert len(later) == 2 and not any(key.startswith("revive/") for key in later[1])
    assert "revived" not in capsys.readouterr().out


def test_every_run_logs_its_dead_units_at_its_checkpoints():
    assert run(variant(iterations=4, checkpoint_interval=2)).status == "finished"
    rows = load_experiment("az/t").metrics()
    keys = {"units/dead_trunk", "units/dead_inputs", "units/dead_policy", "units/dead_value"}
    assert [keys <= set(row) for row in rows] == [False, True, False, True]
    assert not any(key.startswith("units/") for row in (rows[0], rows[2]) for key in row)
    for row in (rows[1], rows[3]):
        assert {key for key in row if key.startswith("units/")} == keys  # no outcome or soft policy head
        assert all(float(row[key]).is_integer() and row[key] >= 0 for key in keys)
    # without the monitors (and so without a probe) there is nothing to count them on
    assert run(variant("bare", iterations=1, checkpoint_interval=1), monitors=False).status == "finished"
    assert not any(key.startswith("units/") for row in load_experiment("az/bare").metrics() for key in row)


# ---------------------------------------------------------------- tools/revive_check.py


def test_the_dry_run_tool_reports_the_dead_units_and_saves_nothing(capsys):
    assert run(variant(iterations=1)).status == "finished"
    path = runs.runs_root() / "az" / "t"
    files = {file: (file.stat().st_mtime_ns, file.stat().st_size) for file in path.rglob("*") if file.is_file()}
    state = torch.load(path / "trainer_state.pt", weights_only=False)
    spec = importlib.util.spec_from_file_location("revive_check", ROOT / "tools" / "revive_check.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    capsys.readouterr()
    assert tool.main(["az/t@e1", str(path / "trainer_state.pt"), "--batch", "64"]) == 0
    out = capsys.readouterr().out
    model = runs.load_checkpoint("az/t@e1").model(part="all", device="cpu")
    obs = rv.sample(state["replay"]["obs"], state["replay"]["size"])
    dead = rv.dead_units(model, obs)
    assert f"{len(obs)} of {state['replay']['size']} replay positions; holds the checkpoint's weights" in out
    lines = {line.split()[0]: line.split() for line in out.splitlines() if line.strip()}
    assert lines["site"] == ["site", "units", "dead", "revive", "share", "firing", "after", "outgoing", "grad", "own",
                             "grad"]
    for site in rv.sites(model):
        assert lines[site.name][1] == str(site.units) and lines[site.name][2] == lines[site.name][3]
        assert lines[site.name][5] == str(site.units)  # every unit fires after the revival
    for group in ("inputs", "policy", "value"):
        count = str(int(dead[f"units/dead_{group}"]))
        assert lines[group][2:6] == [count, count, count, "0"]
    assert "outcome" not in lines and "soft_policy" not in lines
    assert "over all 0.0e+00" in out and "0 on their own" in out
    assert "optimizer: the state's AdamW moments, reset for the changed weights" in out
    # the run is as it was: its files, and the checkpoint's weights
    assert files == {file: (file.stat().st_mtime_ns, file.stat().st_size) for file in path.rglob("*") if file.is_file()}
    assert all(torch.equal(value, state["model"][key]) for key, value in model.state_dict().items())
    # a state of other weights: the revival runs without an optimizer, and says so
    other = {**state, "model": {key: value + 1 for key, value in state["model"].items()}}
    torch.save(other, Path.cwd() / "other_state.pt")
    assert tool.main(["az/t@e1", str(Path.cwd() / "other_state.pt"), "--batch", "64", "--rows", "32"]) == 0
    out = capsys.readouterr().out
    assert "32 of" in out and "does not hold the checkpoint's weights" in out and "optimizer: none" in out

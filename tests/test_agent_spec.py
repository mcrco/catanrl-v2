"""Test 9: agent specs: canonical forms, param checks, key dicts, fairness, registry."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import cppanatron as cpp
import numpy as np
import pytest
import torch
from catanatron.models.player import Color
from catanatron.registry import REGISTRY, SpecError

from catanrl.agents import MctsParams, TradeParams, resolve_agent
from catanrl.agents.spec import (
    TradePlayer,
    check_spec_syntax,
    key_params,
    keyed_fields,
    search_details,
    spec_ckpts,
    trade_shapes,
)
from catanrl.checkpoint import save
from catanrl.config import Variant, config_hash, resolve
from catanrl.envs.encoding import action_size, dims_for, row_layout
from catanrl.models import build_model
from catanrl.runs import RunWriter, spec_runs
from catanrl.search.pool import search_config

#: MCTS lineup entries (``params``, ``search``, the canonical ``spec``) of stored eval records
#: whose keys must rebuild unchanged whatever options MctsParams and SearchConfig gain.
STORED_MCTS_KEYS = Path(__file__).with_name("data") / "stored_mcts_keys.json"


def tiny(level="private", games=("base-2p",), preset="graph-tiny", seed=0):
    torch.manual_seed(seed)
    dims = dims_for(list(games))
    return build_model({"preset": preset}, dims=dims, levels=level, num_actions=action_size(dims),
                       layout=row_layout(dims, level))


@pytest.fixture
def ckpts(tmp_path, monkeypatch):
    monkeypatch.setenv("CATANRL_RUNS_DIR", str(tmp_path / "runs"))
    paths = {}
    for level in ("private", "public", "full"):
        model = tiny(level)
        paths[level] = save(tmp_path / f"{level}.pt", model, run=None, epoch=0, agent_steps=0,
                            config={"model": model.spec}, code={}).path
    raw = {"seed": 1, "env": {"scenarios": [{"game": "base-2p"}]}, "model": {"preset": "graph-tiny"}}
    cfg = resolve(raw, experiment="exp", variant="v")
    with RunWriter.open(Variant("exp", "v", None, {}, cfg, config_hash(cfg)), argv=["t"]) as w:
        model = tiny()
        w.save_checkpoint(model, epoch=0, agent_steps=0)
        w.save_trainer_state({"epoch": 0})
        ref = w.save_checkpoint(tiny(seed=1), epoch=3, agent_steps=30)
        w.save_trainer_state({"epoch": 3})
        w.set_alias("best", ref, record=SimpleNamespace(eval_id="x", summary={"score_rate": 0.5}))
        w.finish("finished")
    paths["run"] = ref
    return paths


def test_canonical_is_a_fixed_point_and_pins_best(ckpts):
    ref = ckpts["run"]
    agent = resolve_agent("POLICY:exp/v")  # positional ckpt, default @best
    assert agent.canonical == (f"POLICY:ckpt=exp/v@e3#{ref.weights_sha256[:12]}:sample=false:temperature=1.0"
                               ":allow_drift=false")
    assert resolve_agent(agent.canonical).canonical == agent.canonical
    assert agent.checkpoint.epoch == 3 and agent.fair
    mcts = resolve_agent("MCTS:ckpt=exp/v@latest:sims=8:dets=2:device=cpu:threads=3")
    assert resolve_agent(mcts.canonical).canonical == mcts.canonical
    assert "device" not in mcts.canonical and "threads" not in mcts.canonical
    assert mcts.params.threads == 3  # still used to execute
    # pending leaves per forward change the search, keyed through the engine config
    # (so records made before the option keep their canonical spec and key).
    batched = resolve_agent("MCTS:ckpt=exp/v@latest:sims=8:dets=2:pending=4")
    assert batched.canonical == resolve_agent("MCTS:ckpt=exp/v@latest:sims=8:dets=2").canonical
    assert "pending" not in batched.canonical and batched.params.pending == 4
    assert batched.key_dict()["search"]["max_pending"] == 4 and mcts.key_dict()["search"]["max_pending"] == 1
    assert batched.key_dict() != mcts.key_dict()
    with pytest.raises(SpecError, match="pending"):
        resolve_agent("MCTS:ckpt=exp/v@latest:pending=0")
    path = resolve_agent(f"BELIEF:ckpt={ckpts['full']}")
    sha = path.checkpoint.weights_sha256[:12]
    assert path.canonical.startswith(f"BELIEF:ckpt={ckpts['full'].resolve()}#{sha}:worlds=16")
    assert resolve_agent(path.canonical).canonical == path.canonical


def test_bad_specs_raise(ckpts):
    for spec in ("MCTS:ckpt=exp/v:det=8", "MCTS:ckpt=exp/v:oracle=true:dets=4", "MCTS:ckpt=exp/v:dets=0",
                 "POLICY:ckpt=exp/v,F", "POLICY:ckpt=/tmp/a:b.pt", "POLICY:sample=true",
                 "POLICY:ckpt=exp/v@nope", "POLICY:ckpt=exp/missing", "NOPE",
                 "MCTS:ckpt=exp/v:oracle=true:tracker=exact", "BELIEF:ckpt=exp/v:tracker=perfect"):
        with pytest.raises(SpecError):
            resolve_agent(spec)


def test_tracker_param(ckpts):
    """``tracker`` (pool by default, or exact) is part of the canonical spec, the key dict and the
    native agent; it decides nothing for an oracle."""
    pool = resolve_agent("BELIEF:ckpt=exp/v:worlds=2")
    exact = resolve_agent("BELIEF:ckpt=exp/v:worlds=2:tracker=exact")
    assert pool.canonical.endswith(":allow_drift=false:tracker=pool") and pool.params.tracker == "pool"
    assert exact.canonical.endswith(":tracker=exact") and resolve_agent(exact.canonical).canonical == exact.canonical
    assert pool.key_dict()["params"]["tracker"] == "pool" and exact.key_dict()["params"]["tracker"] == "exact"
    assert pool.key_dict() != exact.key_dict() and exact.fair
    assert exact.native(device="cpu").tracker_mode == cpp.TrackerMode.EXACT
    assert pool.native(device="cpu").tracker_mode == cpp.TrackerMode.POOL
    mcts = resolve_agent("MCTS:ckpt=exp/v:sims=4:dets=2:tracker=exact:device=cpu")
    assert mcts.fair and mcts.native().tracker_mode == cpp.TrackerMode.EXACT and mcts.native().needs_trackers
    assert mcts.key_dict()["params"]["tracker"] == "exact"
    assert mcts.key_dict()["search"] == resolve_agent("MCTS:ckpt=exp/v:sims=4:dets=2").key_dict()["search"]


def test_key_dict(ckpts):
    a = resolve_agent("MCTS:ckpt=exp/v:sims=8:oracle=true:device=cpu:threads=2")
    b = resolve_agent("MCTS:ckpt=exp/v:sims=8:oracle=true:device=cuda:threads=4")
    assert a.key_dict() == b.key_dict()
    search = a.key_dict()["search"]
    assert search["simulations"] == 8 and search["determinizations"] == 0 and search["root"] == "PUCT"
    assert set(search) >= {"c_puct", "fpu_value", "gumbel_c_visit", "max_pending", "skip_forced"}
    assert resolve_agent("MCTS:ckpt=exp/v:sims=9").key_dict() != resolve_agent("MCTS:ckpt=exp/v:sims=8").key_dict()
    assert resolve_agent("POLICY:exp/v@e0").key_dict()["checkpoint"]["weights_sha256"] != \
        resolve_agent("POLICY:exp/v@e3").key_dict()["checkpoint"]["weights_sha256"]


def test_reuse_transpositions_and_dedup_are_keyed_only_when_set(ckpts):
    base = resolve_agent("MCTS:ckpt=exp/v:sims=8")
    assert base.canonical.endswith(":allow_drift=false:tracker=pool")
    assert base.canonical == resolve_agent("MCTS:ckpt=exp/v:sims=8:reuse=false:transpositions=false:dedup=false").canonical
    assert not {"reuse", "transpositions", "dedup"} & set(base.key_dict()["params"])
    assert "transpositions" not in base.key_dict()["search"]
    reuse = resolve_agent("MCTS:ckpt=exp/v:sims=8:reuse=true")
    assert reuse.canonical == base.canonical + ":reuse=true" and reuse.fair
    assert resolve_agent(reuse.canonical).canonical == reuse.canonical
    assert reuse.key_dict()["params"] == {**base.key_dict()["params"], "reuse": True}
    assert reuse.key_dict()["search"] == base.key_dict()["search"]
    assert reuse.native(device="cpu").reuse and reuse.native(device="cpu").needs_memory
    # The server bridge streams a seat's decisions (ViewAgent); the Catanatron player does not.
    assert resolve_agent("MCTS:ckpt=exp/v:sims=8:reuse=true", harness="server").canonical == reuse.canonical
    with pytest.raises(SpecError, match="reuse"):
        resolve_agent("MCTS:ckpt=exp/v:sims=8:reuse=true", harness="catanatron")
    nodedup = resolve_agent("MCTS:ckpt=exp/v:sims=8:dedup=false")
    assert nodedup.canonical == base.canonical and nodedup.key_dict() == base.key_dict()
    assert not nodedup.native(device="cpu").dedup and base.native(device="cpu").dedup
    table = resolve_agent("MCTS:ckpt=exp/v:sims=8:transpositions=true")
    assert table.canonical == base.canonical + ":transpositions=true"
    assert resolve_agent(table.canonical).canonical == table.canonical
    assert table.key_dict()["params"] == {**base.key_dict()["params"], "transpositions": True}
    assert table.key_dict()["search"] == {**base.key_dict()["search"], "transpositions": True}
    assert table.native(device="cpu").config.transpositions
    both = resolve_agent("MCTS:ckpt=exp/v:sims=8:reuse=true:transpositions=true")
    assert both.canonical == base.canonical + ":reuse=true:transpositions=true" and both.fair
    assert both.key_dict()["params"] == {**base.key_dict()["params"], "reuse": True, "transpositions": True}
    assert both.key_dict()["search"] == table.key_dict()["search"]
    native = both.native(device="cpu")
    assert native.reuse and native.needs_memory and native.config.transpositions


def test_fused_kernels_are_keyed_only_when_set(ckpts):
    """kernels=fused changes the network's outputs in the last bits: keyed when set, and
    the default leaves every stored key as it was. The CPU refuses it when the agent builds
    its evaluator."""
    base = resolve_agent("MCTS:ckpt=exp/v:sims=8")
    assert resolve_agent("MCTS:ckpt=exp/v:sims=8:kernels=torch").key_dict() == base.key_dict()
    assert "kernels" not in base.key_dict()["params"]
    fused = resolve_agent("MCTS:ckpt=exp/v:sims=8:reuse=true:kernels=fused")
    assert fused.canonical == base.canonical + ":reuse=true:kernels=fused"
    assert resolve_agent(fused.canonical).canonical == fused.canonical
    assert fused.key_dict()["params"] == {**base.key_dict()["params"], "reuse": True, "kernels": "fused"}
    with pytest.raises(SpecError):
        resolve_agent("MCTS:ckpt=exp/v:sims=8:kernels=triton")
    with pytest.raises(ValueError, match="CUDA"):
        fused.native(device="cpu")


def test_a_deadline_is_keyed_only_when_set_and_only_the_server_takes_it(ckpts):
    """deadline=S stops a search by the wall clock: keyed when set (the default leaves every
    stored key as it was), and refused where games must replay (native, catanatron)."""
    base = resolve_agent("MCTS:ckpt=exp/v:sims=8", harness="server")
    assert "deadline" not in base.key_dict()["params"]
    timed = resolve_agent("MCTS:ckpt=exp/v:sims=8:reuse=true:deadline=45", harness="server")
    assert timed.canonical == base.canonical + ":reuse=true:deadline=45.0"
    assert resolve_agent(timed.canonical, harness="server").canonical == timed.canonical
    assert timed.key_dict()["params"] == {**base.key_dict()["params"], "reuse": True, "deadline": 45.0}
    assert timed.native(device="cpu").deadline == 45.0
    for harness in ("native", "catanatron"):
        with pytest.raises(SpecError, match="deadline"):
            resolve_agent("MCTS:ckpt=exp/v:sims=8:deadline=45", harness=harness)
    with pytest.raises(SpecError, match="deadline"):
        resolve_agent("MCTS:ckpt=exp/v:sims=8:deadline=-1", harness="server")


def test_pick_is_keyed_only_when_set_and_plays_the_best_valued_final_candidate(ckpts):
    """pick=value plays the best-valued of the root's final candidates in place of the search's
    own choice: keyed when set, and the default leaves every canonical spec and key as it was."""
    base = resolve_agent("MCTS:ckpt=exp/v:sims=8:root=gumbel")
    written = resolve_agent("MCTS:ckpt=exp/v:sims=8:root=gumbel:pick=search")
    assert written.canonical == base.canonical and written.key_dict() == base.key_dict()
    assert "pick" not in base.key_dict()["params"] and "pick" not in keyed_fields(base.params)
    value = resolve_agent("MCTS:ckpt=exp/v:sims=8:root=gumbel:pick=value")
    assert value.canonical == base.canonical + ":pick=value" and value.fair
    assert value.key_dict()["params"] == {**base.key_dict()["params"], "pick": "value"}
    assert value.key_dict()["search"] == base.key_dict()["search"]  # the search itself is the same
    with pytest.raises(SpecError, match="pick=value"):
        resolve_agent("MCTS:ckpt=exp/v:sims=8:pick=value:temperature=1.0")
    assert base.native(device="cpu").pick == "search"
    native = value.native(device="cpu")
    assert native.pick == "value"

    class Root:
        def __init__(self, visits, q):
            self._visits, self._q = np.array(visits, dtype=np.uint32), np.array(q, dtype=np.float64)

        def visits(self, sid):
            return self._visits

        def q(self, sid):
            return self._q

    nan = float("nan")
    # The two finalists (480 visits each): the search chose 0, the other is valued 5 points higher.
    assert native._picked(Root([480, 480, 224, 32, 0], [0.50, 0.55, 0.70, 0.90, nan]), 7, 0) == 1
    assert native.counters["repicked"] == 1
    # The search's own choice stands where it is the best-valued finalist, or the only one.
    assert native._picked(Root([480, 479, 224, 0], [0.55, 0.50, 0.70, nan]), 7, 0) == 0
    assert native._picked(Root([2048, 0, 0], [0.4, nan, nan]), 7, 0) == 0
    # A choice that is no finalist (a search cut short) gives way to the best-valued one.
    assert native._picked(Root([100, 480, 470], [0.9, 0.3, 0.4]), 7, 0) == 2
    assert native._picked(Root([0, 0, 0], [nan, nan, nan]), 7, 1) == 1  # nothing searched
    assert native.counters["repicked"] == 2
    # pick=search never looks.
    assert base.native(device="cpu")._picked(Root([480, 480], [0.1, 0.9]), 7, 0) == 0


def test_world_choice_is_keyed_only_when_set(ckpts):
    """world_choice=likely searches the dets most likely worlds by their probabilities: keyed when
    set, in the params and in the engine SearchConfig, and the default leaves every canonical
    spec, key and eval id as it was."""
    from catanrl import canon
    from catanrl.eval import results
    from catanrl.eval.suites import Suite

    suite = Suite(name="t", purpose="dev", seed=1, boards=1, scenarios=({"game": "base-2p"},), turn_limit=500)

    def eval_id(agent) -> str:
        return canon.digest(results.eval_key([agent, resolve_agent("F")], suite, harness="native"))

    base = resolve_agent("MCTS:ckpt=exp/v:sims=8:dets=8")
    written = resolve_agent("MCTS:ckpt=exp/v:sims=8:dets=8:world_choice=sample")
    assert base.canonical.endswith(":allow_drift=false:tracker=pool")
    assert written.canonical == base.canonical and written.key_dict() == base.key_dict()
    assert eval_id(written) == eval_id(base)
    assert "world_choice" not in base.key_dict()["params"] and "world_choice" not in base.key_dict()["search"]
    assert "world_choice" not in keyed_fields(base.params)
    assert base.native(device="cpu").config.world_choice == cpp.WorldChoice.SAMPLE
    assert search_details(search_config(base.params, max_players=2)) == base.key_dict()["search"]

    likely = resolve_agent("MCTS:ckpt=exp/v:sims=8:dets=8:world_choice=likely:reuse=true")
    assert likely.canonical == base.canonical + ":reuse=true:world_choice=likely" and likely.fair
    assert resolve_agent(likely.canonical).canonical == likely.canonical
    assert likely.key_dict()["params"] == {**base.key_dict()["params"], "reuse": True, "world_choice": "likely"}
    assert likely.key_dict()["search"] == {**base.key_dict()["search"], "world_choice": "LIKELY"}
    assert eval_id(likely) != eval_id(resolve_agent("MCTS:ckpt=exp/v:sims=8:dets=8:reuse=true"))
    assert resolve_agent(likely.canonical, harness="server").canonical == likely.canonical
    native = likely.native(device="cpu")
    assert native.config.world_choice == cpp.WorldChoice.LIKELY and native.config.determinizations == 8
    assert native.needs_trackers and native.reuse
    # One world is the single most likely deal.
    assert resolve_agent("MCTS:ckpt=exp/v:sims=8:world_choice=likely").native(device="cpu").config.determinizations == 1

    with pytest.raises(SpecError):
        resolve_agent("MCTS:ckpt=exp/v:sims=8:dets=8:world_choice=best")
    with pytest.raises(SpecError, match="world_choice"):
        resolve_agent("MCTS:ckpt=exp/v:sims=8:oracle=true:world_choice=likely")
    with pytest.raises(ValueError, match="world_choice"):
        search_config({"sims": 8, "oracle": True, "world_choice": "likely"}, max_players=2)
    with pytest.raises(ValueError, match="world_choice"):
        search_config({"sims": 8, "dets": 4, "world_choice": "best"}, max_players=2)
    config = search_config({"sims": 8, "dets": 4, "world_choice": "likely"}, max_players=2)
    assert config.world_choice == cpp.WorldChoice.LIKELY and config.determinizations == 4


def test_root_exploration_is_self_plays_and_keyed_only_when_set(ckpts):
    """The engine's forced playouts and root policy temperature are ``search_config`` params that no
    MCTS agent has: an agent's key holds neither, and a config that sets them reads back with them."""
    base = resolve_agent("MCTS:ckpt=exp/v:sims=8")
    assert not {"forced_playouts", "root_policy_temperature"} & set(base.key_dict()["search"])
    for name in ("forced_playouts=2", "root_policy_temperature=1.25"):
        with pytest.raises(SpecError):
            resolve_agent(f"MCTS:ckpt=exp/v:sims=8:{name}")
    params = {"sims": 8, "oracle": True, "noise": True}
    plain = search_config(params, max_players=2, threads=0)
    assert (plain.forced_playouts, plain.root_policy_temperature) == (0.0, 1.0)
    shaped = search_config({**params, "forced_playouts": 2, "root_policy_temperature": 1.25}, max_players=2, threads=0)
    assert search_details(shaped) == {**search_details(plain), "forced_playouts": 2.0, "root_policy_temperature": 1.25}
    # the collision options: the same (self-play's, keyed only when set)
    assert not {"collision_retries", "exclude_inflight"} & set(base.key_dict()["search"])
    for name in ("collision_retries=8", "exclude_inflight=true"):
        with pytest.raises(SpecError):
            resolve_agent(f"MCTS:ckpt=exp/v:sims=8:{name}")
    assert (plain.collision_retries, plain.exclude_inflight) == (0, False)
    carried_on = search_config({**params, "collision_retries": 8, "exclude_inflight": True}, max_players=2, threads=0)
    assert search_details(carried_on) == {**search_details(plain), "collision_retries": 8, "exclude_inflight": True}


def test_free_backlog_is_the_environments_and_reaches_no_key(ckpts, monkeypatch):
    """``CATANRL_FREE_BACKLOG`` sets the engine's ``free_backlog`` (which thread frees the trees a
    search discards) for every pool this process builds, the MCTS agent's among them, and like
    ``threads`` it is in no key: the agent's key and an eval's key and id are the same with it."""
    from catanrl import canon
    from catanrl.eval import results
    from catanrl.eval.suites import Suite
    from catanrl.search.pool import FREE_BACKLOG_ENV

    spec = "MCTS:ckpt=exp/v:sims=8:dets=2:reuse=true:device=cpu"
    suite = Suite(name="t", purpose="dev", seed=1, boards=1, scenarios=({"game": "base-2p"},), turn_limit=500)

    def keys() -> tuple:
        agent = resolve_agent(spec)
        key = results.eval_key([agent, resolve_agent("F")], suite, harness="native")
        return agent, (agent.canonical, agent.key_dict(), key, canon.digest(key))

    monkeypatch.delenv(FREE_BACKLOG_ENV, raising=False)
    engine = cpp.SearchConfig().free_backlog
    plain, unset = keys()
    assert not {"free_backlog", "threads"} & set(plain.key_dict()["search"])
    assert plain.native().config.free_backlog == engine
    for nodes in (0, 1 << 20):
        monkeypatch.setenv(FREE_BACKLOG_ENV, str(nodes))
        agent, with_it = keys()
        assert with_it == unset
        config = search_config(agent.params, max_players=2, threads=3)
        assert (config.free_backlog, config.threads) == (nodes, 3) != (engine, 3)
        assert search_details(config) == plain.key_dict()["search"]
        native = agent.native()
        assert native.config.free_backlog == nodes  # the config its pool is built with
    for bad in ("-1", "many", "1.5"):
        monkeypatch.setenv(FREE_BACKLOG_ENV, bad)
        with pytest.raises(ValueError, match=FREE_BACKLOG_ENV):
            search_config(plain.params, max_players=2)


def _rebuilds_unchanged(entry: dict) -> None:
    # ``pending`` is no key param (and in no canonical spec): it is keyed as the search's max_pending.
    params = MctsParams(ckpt="x", **entry["params"], pending=entry["search"]["max_pending"])
    assert key_params(params) == entry["params"]
    config = search_config(params, max_players=entry["search"]["max_players"], threads=0)
    assert search_details(config) == entry["search"]
    assert [part.split("=", 1)[0] for part in entry["spec"].split(":")[1:]] == keyed_fields(params)


def test_stored_mcts_keys_rebuild_unchanged():
    entries = json.loads(STORED_MCTS_KEYS.read_text())
    assert len(entries) >= 9
    for entry in entries:
        _rebuilds_unchanged(entry)


@pytest.mark.runs
def test_the_real_stored_mcts_records_rebuild_unchanged():
    from catanrl.eval.results import all_records

    entries = []
    for path in all_records():
        data = json.loads(path.read_text())
        for slot, entry in enumerate(data["key"]["lineup"]):
            # Records from before ``tracker`` was keyed rebuild with it added: already apart.
            if entry.get("key") == "MCTS" and "tracker" in entry["params"]:
                entries.append({**entry, "spec": data["specs"][slot]})
    if not entries:
        pytest.skip("no stored MCTS record in the runs directory")
    for entry in entries:
        _rebuilds_unchanged(entry)


def test_fairness_and_harness_gates(ckpts):
    fair = {level: resolve_agent(f"POLICY:ckpt={path}").fair for level, path in ckpts.items() if level != "run"}
    assert fair == {"private": True, "public": True, "full": False}
    assert not resolve_agent(f"POLICY:ckpt={ckpts['public']}", games=["base-4p"]).fair
    assert resolve_agent(f"BELIEF:ckpt={ckpts['full']}").fair
    assert not resolve_agent(f"MCTS:ckpt={ckpts['full']}:oracle=true").fair
    assert resolve_agent(f"MCTS:ckpt={ckpts['full']}:dets=2").fair
    assert not resolve_agent("F").fair and not resolve_agent("R").fair
    with pytest.raises(SpecError, match="BELIEF"):
        resolve_agent(f"POLICY:ckpt={ckpts['full']}", harness="server")
    resolve_agent(f"POLICY:ckpt={ckpts['private']}", harness="server")
    with pytest.raises(SpecError):
        resolve_agent("AB:2")  # Catanatron-only, natively
    assert resolve_agent("AB:2", harness="catanatron").canonical.startswith("AB:depth=2")
    with pytest.raises(SpecError):
        resolve_agent("F:value_fn=contender")


def test_registry_and_defaults(ckpts):
    for key in ("POLICY", "MCTS", "BELIEF"):
        assert key in REGISTRY
    assert MctsParams(ckpt="x").c_puct == cpp.SearchConfig().c_puct
    player = REGISTRY.build(f"POLICY:ckpt={ckpts['private']}", Color.RED)
    assert player.color == Color.RED and player.params.ckpt == str(ckpts["private"])


def test_mlp_dims_must_match(ckpts, tmp_path):
    model = tiny(preset="mlp")
    path = save(tmp_path / "mlp.pt", model, run=None, epoch=0, agent_steps=0, config={}, code={}).path
    resolve_agent(f"POLICY:ckpt={path}", games=["base-2p"])
    with pytest.raises(SpecError, match="dims"):
        resolve_agent(f"POLICY:ckpt={path}", games=["base-4p"])
    resolve_agent(f"POLICY:ckpt={ckpts['private']}", games=["base-4p"])  # graph nets run anywhere


@pytest.mark.parametrize("spec", ["POLICY:ckpt={path}:sample=true", "BELIEF:ckpt={path}:worlds=2"])
def test_whole_catanatron_games_stay_in_sync(ckpts, spec):
    from catanrl.agents import player
    from catanrl.games import load_game

    config = load_game("base-2p")
    players = [player(spec.format(path=ckpts["private"]), Color.RED), REGISTRY.build("R", Color.BLUE)]
    game = config.catanatron_game(players, map_seed=3, seed=5)
    game.play()
    assert game.state.num_turns > 10 and len(players[0]._mirror["records"]) > 50


def test_a_path_spec_pins_its_weights(ckpts, tmp_path, monkeypatch):
    agent = resolve_agent(f"POLICY:ckpt={ckpts['private']}")
    ckpts["private"].unlink()  # other weights at the same path
    save(ckpts["private"], tiny(seed=1), run=None, epoch=0, agent_steps=0, config={}, code={})
    with pytest.raises(SpecError, match="not #"):
        resolve_agent(agent.canonical)
    monkeypatch.chdir(tmp_path)
    relative = resolve_agent("POLICY:ckpt=public.pt")
    assert relative.checkpoint.path.is_absolute() and relative.checkpoint.run is None


def test_the_mirror_follows_an_undo(ckpts):
    """Undo then another action keeps the log's length; the mirror must still rebuild."""
    from cppanatron.catanatron import from_catanatron_action

    from catanrl.agents import player
    from catanrl.games import load_game

    red = player(f"POLICY:ckpt={ckpts['private']}", Color.RED)
    game = load_game("base-2p").catanatron_game([red, REGISTRY.build("R", Color.BLUE)], map_seed=3, seed=5)
    while len(game.state.action_records) < 30 or len(game.playable_actions) < 2:
        game.play_tick()
    snapshot = game.copy()
    game.execute(game.playable_actions[0])
    red._sync(game, red._agent())
    snapshot.execute(snapshot.playable_actions[-1])  # the undo, then a different action
    mirror = red._sync(snapshot, red._agent())
    native = {tuple(a) for a in mirror["game"].playable_actions}
    assert native == {tuple(from_catanatron_action(a)) for a in snapshot.playable_actions}


# ---------------------------------------------------------------- TRADE


@pytest.fixture
def trade_ckpts(ckpts, tmp_path):
    """``ckpts`` plus the critics v1 refuses: a recurrent (lstm-tiny) network and a graph
    network with a separate full critic block."""
    lstm = tiny(preset="lstm-tiny")
    ckpts["lstm"] = save(tmp_path / "lstm.pt", lstm, run=None, epoch=0, agent_steps=0,
                         config={"model": lstm.spec}, code={}).path
    torch.manual_seed(2)
    dims = dims_for(["base-2p"])
    block = build_model({"preset": "graph-tiny"}, dims=dims, levels={"level": "private", "critic_level": "full"},
                        num_actions=action_size(dims), layout=row_layout(dims, "private", "full"))
    ckpts["block"] = save(tmp_path / "block.pt", block, run=None, epoch=0, agent_steps=0,
                          config={"model": block.spec}, code={}).path
    return ckpts


def test_trade_canonical_names_the_critic_and_keys_both_networks(ckpts):
    ref = ckpts["run"]
    pinned = f"exp/v@e3#{ref.weights_sha256[:12]}"
    one = resolve_agent("TRADE:ckpt=exp/v")
    assert one.canonical == (f"TRADE:ckpt={pinned}:critic={pinned}:margin=0.0:accept_margin=0.0:dets=8"
                             ":min_feasible=0.25:tracker=pool:offers=3:when=first:shapes=11-21-12:propose=true"
                             ":oracle=false:sample=false:temperature=1.0:allow_drift=false")
    assert resolve_agent(one.canonical).canonical == one.canonical
    for same in ("TRADE:ckpt=exp/v:critic=exp/v", "TRADE:ckpt=exp/v@best:critic=exp/v@e3",
                 "TRADE:ckpt=exp/v:audit=true:device=cpu"):
        other = resolve_agent(same)
        assert other.canonical == one.canonical and other.key_dict() == one.key_dict()
    assert str(one.critic) == str(one.checkpoint) == str(ref) and one.checkpoints == (one.checkpoint,)
    assert one.fair and one.label == "TRADE:exp/v@e3" and isinstance(one.params, TradeParams)
    assert one.params.critic == pinned and one.params.audit is False
    key = one.key_dict()
    assert key["checkpoint"]["weights_sha256"] == ref.weights_sha256 == key["critic"]["weights_sha256"]
    assert key["critic"]["levels"]["level"] == "private" and key["critic"]["model"]["class"] == "graph"
    assert key["params"] == {"margin": 0.0, "accept_margin": 0.0, "dets": 8, "min_feasible": 0.25, "tracker": "pool",
                             "offers": 3, "when": "first", "shapes": "11-21-12", "propose": True, "oracle": False,
                             "sample": False, "temperature": 1.0, "allow_drift": False}
    arm = resolve_agent("TRADE:ckpt=exp/v:margin=1")
    assert arm.key_dict() != key and ":margin=1.0:" in arm.canonical and arm.key_dict()["params"]["margin"] == 1.0
    two = resolve_agent("TRADE:ckpt=exp/v:critic=exp/v@e0:propose=false")
    assert two.label == "TRADE:exp/v@e3+critic exp/v@e0" and two.critic.epoch == 0 and two.checkpoint.epoch == 3
    assert two.checkpoints == (two.checkpoint, two.critic) and not two.key_dict()["params"]["propose"]
    assert two.key_dict()["critic"]["weights_sha256"] != ref.weights_sha256
    assert resolve_agent(two.canonical).canonical == two.canonical
    assert spec_ckpts("TRADE:ckpt=exp/v@best:critic=exp/v@e0:margin=1") == ["exp/v@best", "exp/v@e0"]
    assert spec_ckpts("TRADE:ckpt=exp/v") == ["exp/v"]
    assert spec_runs("TRADE:ckpt=exp/v@best:critic=exp/w@e0") == ["exp/v", "exp/w"]
    assert spec_runs(f"TRADE:ckpt=exp/v:critic={ckpts['private']}") == ["exp/v"]
    check_spec_syntax("TRADE:ckpt=${run}@best:critic=exp/v@best:margin=1")
    check_spec_syntax("TRADE:ckpt=exp/v@best:critic=${params.critic}")
    assert trade_shapes("21") == ((2, 1),) and trade_shapes("11-21-12") == ((1, 1), (2, 1), (1, 2))


def test_trade_fairness_and_refusals(trade_ckpts):
    c = trade_ckpts
    assert resolve_agent(f"TRADE:ckpt={c['private']}").fair
    # The design's notation: oracle=true alone (the true game is the one world: dets pinned to 1).
    oracle = resolve_agent(f"TRADE:ckpt={c['private']}:oracle=true")
    assert not oracle.fair and oracle.params.dets == 1 and ":dets=1:" in oracle.canonical
    assert oracle.canonical == resolve_agent(f"TRADE:ckpt={c['private']}:dets=1:oracle=true").canonical
    assert resolve_agent(oracle.canonical).canonical == oracle.canonical
    check_spec_syntax("TRADE:ckpt=exp/v:oracle=true")
    public = resolve_agent(f"TRADE:ckpt={c['public']}:critic={c['private']}")
    assert public.fair and not resolve_agent(public.canonical, games=["base-4p"]).fair
    assert resolve_agent(f"TRADE:ckpt={c['lstm']}:critic={c['private']}").fair  # a recurrent policy, natively
    for spec, reason in (
        (f"TRADE:ckpt={c['private']}:critic={c['lstm']}", "recurrent"),
        (f"TRADE:ckpt={c['lstm']}", "recurrent"),  # one network: the critic is the policy's
        (f"TRADE:ckpt={c['private']}:critic={c['block']}", "critic block"),
        (f"TRADE:ckpt={c['private']}:critic={c['public']}", "private"),
        (f"TRADE:ckpt={c['full']}", "private"),
        ("TRADE:ckpt=exp/v:dets=0", "dets"),
        ("TRADE:ckpt=exp/v:oracle=true:dets=4", "dets"),  # a written contradiction, as MCTS refuses it
        ("TRADE:ckpt=exp/v:oracle=true:dets=1:tracker=exact", "tracker"),
        ("TRADE:ckpt=exp/v:shapes=22", "shapes"),
        ("TRADE:ckpt=exp/v:shapes=11-11", "shapes"),
        ("TRADE:ckpt=exp/v:shapes=", "shapes"),
        ("TRADE:ckpt=exp/v:margin=-1", "margin"),
        ("TRADE:ckpt=exp/v:accept_margin=-0.5", "margin"),
        ("TRADE:ckpt=exp/v:offers=0", "offers"),
        ("TRADE:ckpt=exp/v:min_feasible=0", "min_feasible"),
        ("TRADE:ckpt=exp/v:min_feasible=1.5", "min_feasible"),
        ("TRADE:ckpt=exp/v:when=never", "when"),
        ("TRADE:ckpt=exp/v:critic=exp/nope", "nope"),
        ("TRADE:ckpt=exp/v:worlds=2", "worlds"),
        ("TRADE:critic=exp/v", "ckpt"),
    ):
        with pytest.raises(SpecError, match=reason):
            resolve_agent(spec)
    for harness in ("catanatron", "server"):
        with pytest.raises(SpecError, match="native"):
            resolve_agent("TRADE:ckpt=exp/v", harness=harness)
    assert "TRADE" in REGISTRY
    player = REGISTRY.build(f"TRADE:ckpt={c['private']}:margin=1", Color.RED)
    assert isinstance(player, TradePlayer) and player.params.margin == 1.0 and player.params.offers == 3
    with pytest.raises(RuntimeError, match="native"):
        player.decide(None, [1, 2])


def test_design_6_5_names_every_model_key():
    """DESIGN.md 6.5 (the section the spec docs point at) keeps up with MODEL_KEYS: the KEY
    grammar, an example and the fairness table name every key."""
    from catanrl.agents.spec import MODEL_KEYS

    text = (Path(__file__).resolve().parents[1] / "DESIGN.md").read_text()
    section = text[text.index("### 6.5 "):text.index("### 6.6 ")]
    grammar = next(line for line in section.splitlines() if line.startswith("KEY  :="))
    fairness = section[section.index("| Agent | Fair when |"):]
    for key in MODEL_KEYS:
        assert f" {key} " in grammar, key
        assert f"`{key}:" in section, key  # an example spec
        assert f"| {key} |" in fairness, key  # a fairness row

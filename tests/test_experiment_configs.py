"""Test 17: every experiment under configs/experiments resolves and validates."""

from __future__ import annotations

from pathlib import Path

import pytest

from catanrl.config import load_plan, validate_plan

EXPERIMENTS = sorted((Path(__file__).resolve().parents[1] / "configs" / "experiments").glob("*.yaml"))


@pytest.mark.parametrize("path", EXPERIMENTS, ids=[p.stem for p in EXPERIMENTS])
def test_experiment_validates(path):
    assert validate_plan(path) == []
    plan = load_plan(path, smoke=True)
    assert plan.variants and all(v.config["runtime"]["device"] == "cpu" for v in plan.variants)


def test_arch_lineage_shape():
    plan = load_plan("arch-lineage")
    assert len(plan.variants) == 12
    ppo, g1 = plan.variant("graph-m-s43.ppo"), plan.variant("graph-m-s43.g1")
    assert ppo.config["train"]["algo"] == "ppo" and ppo.config["init_from"] is None and ppo.depends_on == ()
    assert g1.depends_on == ("graph-m-s43.ppo",) and g1.config["train"]["gamma"] == 1.0
    assert g1.config["init_from"]["ckpt"] == "arch-lineage/graph-m-s43.ppo@3000"


def test_puffer_graph2_keeps_v1_shape():
    """v1 graph2's arithmetic: 132,096 agent steps per epoch, 64 minibatches of 4096 rows
    (16 optimizer steps), cosine T_max 3785 epochs, Muon momentum 0.95, one shared trunk
    with about graph2's parameter count (the notes cite 541,540 against 537,830), and v1's
    effective value/policy balance."""
    from catanrl.envs.encoding import dims_for
    from catanrl.games import load_game
    from catanrl.train.puffer import build_policy_model, puffer_config

    plan = load_plan("puffer-graph2")
    assert [v.name for v in plan.variants] == ["full", "public"]
    for v in plan.variants:
        cfg = v.config
        assert cfg["obs"]["critic_level"] is None and cfg["model"]["args"]["shared"]
        config = puffer_config(cfg["train"], cfg["runtime"], rows=2 * cfg["env"]["num_envs"], seed=0, data_dir=".")
        assert config["batch_size"] == 132_096
        assert config["total_timesteps"] // config["batch_size"] == 3785
        assert config["update_epochs"] * config["batch_size"] // config["max_minibatch_size"] == 64
        assert config["minibatch_size"] // config["max_minibatch_size"] == 4
        assert (config["optimizer"], config["adam_beta1"], config["anneal_lr"]) == ("muon", 0.95, True)
        # v1's waiting rows halved its policy and entropy terms: twice the value weight, clip at twice v1's
        assert (config["vf_coef"], config["max_grad_norm"]) == (2.0, 2.0)
        model = build_policy_model(cfg, dims_for([load_game("base-2p")]))
        assert sum(p.numel() for p in model.parameters()) == 541_540


def test_ppo_4p_is_puffer_graph2_per_decision():
    """ppo-4p is puffer-graph2's recipe at four rows per game, matched per decision (one row in
    four acts): about 66k decisions per epoch, 8192 decisions per optimizer step and 16 steps
    per epoch with no micro-batch left over, v1's 250M decisions over the same ~3800-epoch
    cosine, a clip scaled with the accumulated micro-batches, a private shared trunk, pure
    self-play, and a rollout buffer that leaves the 8 GB card room to train."""
    from catanrl.envs.encoding import dims_for, row_layout, row_size
    from catanrl.games import load_game
    from catanrl.train.puffer import build_policy_model, puffer_config, rollout_bytes

    ref = load_plan("puffer-graph2").variant("full").config
    plan = load_plan("ppo-4p")
    assert [v.name for v in plan.variants] == ["main"]
    cfg = plan.variants[0].config
    (scenario,) = cfg["env"]["scenarios"]
    assert scenario["game"]["name"] == "base-4p" and not scenario.get("seats")  # every seat learns
    assert scenario["turn_limit"] == 1000 and scenario["maps"] == 4096
    assert cfg["obs"] == {"level": "private", "critic_level": None} and cfg["model"]["args"]["shared"]

    same = ("optimizer", "learning_rate", "lr_schedule", "anneal_lr", "min_lr_ratio", "adam_beta1", "gamma",
            "gae_lambda", "update_epochs", "clip_coef", "vf_coef", "ent_coef", "bptt_horizon", "prio_alpha",
            "prio_beta0", "vtrace_rho_clip", "vtrace_c_clip", "precision", "amp", "checkpoint_interval")
    assert {k: cfg["train"][k] for k in same} == {k: ref["train"][k] for k in same}

    num_envs, ref_envs = cfg["env"]["num_envs"], ref["env"]["num_envs"]
    config = puffer_config(cfg["train"], cfg["runtime"], rows=4 * num_envs, seed=0, data_dir=".")
    ref_config = puffer_config(ref["train"], ref["runtime"], rows=2 * ref_envs, seed=0, data_dir=".")
    horizon = config["bptt_horizon"]
    assert config["batch_size"] == 262_144 and num_envs * horizon == 65_536   # decisions per epoch
    assert abs(num_envs / ref_envs - 1) < 0.01                                   # 2p: 66,048
    assert abs(config["total_timesteps"] // 4 - ref_config["total_timesteps"] // 2) < 1_000_000  # ~250M decisions
    assert config["total_timesteps"] == 3800 * config["batch_size"]  # whole epochs, a multiple of the select interval

    def steps(c, players):
        micro = c["update_epochs"] * c["batch_size"] // c["max_minibatch_size"]
        accumulate = c["minibatch_size"] // c["max_minibatch_size"]
        return micro, accumulate, c["minibatch_size"] // players                # decisions per step

    micro, accumulate, decisions = steps(config, 4)
    ref_micro, ref_accumulate, ref_decisions = steps(ref_config, 2)
    assert config["update_epochs"] * config["batch_size"] % config["max_minibatch_size"] == 0
    assert micro % accumulate == 0 and micro // accumulate == ref_micro // ref_accumulate == 16
    assert decisions == ref_decisions == 8192
    # PuffeRL sums the micro-batch means: twice the micro-batches, twice the clip
    assert config["max_grad_norm"] / accumulate == ref_config["max_grad_norm"] / ref_accumulate

    dims = dims_for([load_game("base-4p")])
    assert sum(p.numel() for p in build_policy_model(cfg, dims).parameters()) == 541_540
    obs = row_size(row_layout(dims, "private"))
    assert obs == 3202 and rollout_bytes(4 * num_envs, horizon, obs) < 3.2 * 2**30

    assert cfg["eval"]["select"] == {"suite": "select-4p", "lineup": ["POLICY:ckpt=${self}", "F", "F", "F"],
                                     "every": 50, "metric": "score_rate"}


def test_ppo_4p_critic_fix_is_ppo_4p_but_the_critic():
    """Fine-tunes of ppo-4p's latest weights for 100 of its epochs at its cosine floor, all
    with lambda critic targets: gamma 0.999, the critic undiscounted, both undiscounted, and
    the value output layer off Muon; everything else is ppo-4p's recipe."""
    ref = load_plan("ppo-4p").variants[0].config
    plan = load_plan("ppo-4p-critic-fix")
    assert [v.name for v in plan.variants] == ["lambda", "lambda-critic-g1", "lambda-g1", "lambda-adamw"]
    changed = {"total_timesteps", "learning_rate", "anneal_lr", "gamma", "critic_targets", "critic_gamma",
               "muon_exclude", "muon_exclude_lr"}
    for v in plan.variants:
        cfg = v.config
        assert cfg["init_from"] == {"ckpt": "ppo-4p/main@latest", "parts": ["actor", "critic"], "restore": "weights"}
        assert {k: cfg[k] for k in ("seed", "env", "obs", "model")} == {k: ref[k] for k in ("seed", "env", "obs", "model")}
        assert cfg["eval"]["select"] == ref["eval"]["select"]
        assert {k: cfg["train"][k] for k in cfg["train"] if k not in changed} == \
            {k: ref["train"][k] for k in ref["train"] if k not in changed}
        assert cfg["train"]["total_timesteps"] // (4096 * 64) == 100
        assert cfg["train"]["learning_rate"] == ref["train"]["learning_rate"] * ref["train"]["min_lr_ratio"]
        assert cfg["train"]["critic_targets"] == "lambda"
    options = {v.name: {k: v.config["train"][k] for k in ("gamma", "critic_gamma", "muon_exclude")}
               for v in plan.variants}
    assert options == {
        "lambda": {"gamma": 0.999, "critic_gamma": None, "muon_exclude": []},
        "lambda-critic-g1": {"gamma": 0.999, "critic_gamma": 1.0, "muon_exclude": []},
        "lambda-g1": {"gamma": 1.0, "critic_gamma": None, "muon_exclude": []},
        "lambda-adamw": {"gamma": 0.999, "critic_gamma": None, "muon_exclude": ["value_head.mlp.4.weight"]},
    }


def test_az_2p_2048_starts_from_puffer_graph2_public():
    """The owner's az-2p-2048 (2026-10-21): puffer-graph2/public's network, rows, rules and
    training pool, so init_from loads e3600 whole (graph-s alone is unshared); fair Gumbel
    targets at 2048 simulations on every move; a select whose first 200 boards are
    select-2p's; raw finals only, the BELIEF anchor paired on heldout-2p; and the search
    finals (az-2p-2048-search) at exactly the training search."""
    from catanrl.eval.suites import load_suite

    ref = load_plan("puffer-graph2").variant("public").config
    (v,) = load_plan("az-2p-2048").variants
    cfg = v.config
    assert {k: cfg[k] for k in ("seed", "obs", "model")} == {k: ref[k] for k in ("seed", "obs", "model")}
    assert cfg["model"]["args"]["shared"] and cfg["obs"]["level"] == "public"
    assert cfg["env"]["scenarios"] == ref["env"]["scenarios"] and cfg["env"]["map_pool"] == ref["env"]["map_pool"]
    assert cfg["init_from"] == {"ckpt": "puffer-graph2/public@e3600", "parts": ["actor", "critic"]}
    train = cfg["train"]
    assert {k: train[k] for k in ("root", "sims", "full_search_prob", "dets", "gumbel_m", "dirichlet_noise",
                                  "iterations", "checkpoint_interval")} == {
        "root": "gumbel", "sims": 2048, "full_search_prob": 1.0, "dets": 1, "gumbel_m": 16, "dirichlet_noise": False,
        "iterations": 30, "checkpoint_interval": 2}

    select = cfg["eval"]["select"]
    assert select["lineup"] == ["POLICY:ckpt=${self}", "POLICY:ckpt=${init}"] and select["every"] == 1
    suite, small = load_suite(select["suite"]), load_suite("select-2p")
    assert (suite.purpose, suite.boards) == ("select", 2000)
    assert type(suite)(**{**suite.__dict__, "boards": small.boards}).schedule_hash(2) == small.schedule_hash(2)

    finals = [(f["suite"], f["lineup"]) for f in cfg["eval"]["final"]]
    best, anchor = f"POLICY:ckpt={v.ref}@best", "BELIEF:ckpt=puffer-graph2/full@e3350:worlds=16"
    assert finals == [("heldout-2p", [best, "POLICY:ckpt=${init}"]), ("heldout-2p", [best, "F"]),
                      ("heldout-2p", [best, anchor]), ("heldout-2p", [f"POLICY:ckpt={v.ref}@init", anchor])]

    search = (f"sims={train['sims']}:dets=1:root={train['root']}:c_puct={train['c_puct']}"
              f":gumbel_m={train['gumbel_m']}")
    (s,) = load_plan("az-2p-2048-search").variants
    assert s.kind == "eval" and [(f["suite"], f["lineup"]) for f in s.config["eval"]["final"]] == [
        ({"name": "heldout-2p", "boards": 500}, [f"MCTS:ckpt={v.ref}@{which}:{search}", "POLICY:ckpt=puffer-graph2/public@e3600"])
        for which in ("best", "init")]


def test_critic_refit_2p_is_puffer_graph2_public_with_only_the_critic_training():
    """Marco's critic refit (2026-10-22): puffer-graph2/public@e3600's network, rows, rules and
    training pool, the policy frozen (split into two trunks in main, the shared trunk in head),
    undiscounted outcome targets over 256-step segments in the start's rollout memory budget,
    uniform segments, one pass per rollout, 500 epochs; the search rows exactly
    az-2p-2048-soft's select (512 sims, select-2p-500) and gumbel-edge-2p's final (2048 sims,
    heldout-2p's first 500 boards), against the start's raw policy."""
    from catanrl.envs.encoding import dims_for, row_layout, row_size
    from catanrl.games import load_game
    from catanrl.train.puffer import build_policy_model, puffer_config, rollout_bytes

    ref = load_plan("puffer-graph2").variant("public").config
    soft = load_plan("az-2p-2048-soft").variants[0].config
    edge = load_plan("gumbel-edge-2p").variants[0].config
    plan = load_plan("critic-refit-2p")
    assert [v.name for v in plan.variants] == ["main", "head"]
    dims = dims_for([load_game("base-2p")])
    trained = {}
    for v in plan.variants:
        cfg = v.config
        assert {k: cfg[k] for k in ("seed", "obs")} == {k: ref[k] for k in ("seed", "obs")}
        assert cfg["env"]["scenarios"] == ref["env"]["scenarios"] and cfg["env"]["map_pool"] == ref["env"]["map_pool"]
        args = {k: a for k, a in cfg["model"]["args"].items() if k != "shared"}
        assert args == {k: a for k, a in ref["model"]["args"].items() if k != "shared"}
        assert cfg["model"]["args"]["shared"] == (v.name == "head")
        assert cfg["init_from"] == {"ckpt": "puffer-graph2/public@e3600", "parts": ["actor", "critic"],
                                    **({"split_shared": True} if v.name == "main" else {})}
        train = cfg["train"]
        assert train["freeze"] == ["actor"]
        assert (train["critic_targets"], train["critic_gamma"], train["gae_lambda"]) == ("lambda", 1.0, 1.0)
        assert (train["update_epochs"], train["prio_alpha"], train["optimizer"]) == (1, 0.0, "adam")
        rows = 2 * cfg["env"]["num_envs"]
        config = puffer_config(train, cfg["runtime"], rows=rows, seed=0, data_dir=".")
        assert config["batch_size"] == 264_192 and config["total_timesteps"] // config["batch_size"] == 500
        assert config["total_timesteps"] % config["batch_size"] == 0
        assert config["bptt_horizon"] == 256 and config["minibatch_size"] // config["max_minibatch_size"] == 4
        obs = row_size(row_layout(dims, "public"))
        start_rollout = rollout_bytes(2 * ref["env"]["num_envs"], ref["train"]["bptt_horizon"], obs)
        assert rollout_bytes(rows, config["bptt_horizon"], obs) == 2 * start_rollout < 2.6 * 2**30

        select = cfg["eval"]["select"]
        assert {k: select[k] for k in ("suite", "lineup", "metric")} == \
            {k: soft["eval"]["select"][k] for k in ("suite", "lineup", "metric")}
        assert select["every"] == 500  # e0 and the last epoch only
        (edge_final,) = edge["eval"]["final"]
        (final,) = cfg["eval"]["final"]
        assert final["suite"] == edge_final["suite"]
        assert final["lineup"] == [edge_final["lineup"][0].replace("puffer-graph2/public@e3600", f"{v.ref}@latest"),
                                   "POLICY:ckpt=${init}"]
        model = build_policy_model(cfg, dims)
        assert sum(p.numel() for p in model.parameters()) == (541_540 if v.name == "head" else 843_652)
        trained[v.name] = sum(p.numel() for n, p in model.named_parameters()
                              if not n.startswith(tuple(model.parts["actor"])))
    assert trained == {"main": 376_225, "head": 74_113}


def test_ppo_2p_fr_is_puffer_graph2_full_continued():
    """Marco's friendly-robber continuation (2026-10-24): puffer-graph2/full@best (e3350) trained
    on for ~1B agent steps on base-2p-fr (base-2p plus OpenHex's friendly robber and balanced dice), its recipe key
    for key but the budget and the learning rate (half the start's peak, the same 0.1x cosine),
    from its weights (init_from, a fresh optimizer); best follows the champion monitor (POLICY
    vs the start), F is a monitor; the finals on heldout-2p-fr pair @best and the start."""
    from catanrl.train.puffer import puffer_config

    ref = load_plan("puffer-graph2").variant("full").config
    (v,) = load_plan("ppo-2p-fr").variants
    cfg = v.config
    assert v.name == "full" and cfg["obs"] == ref["obs"] == {"level": "full", "critic_level": None}
    assert {k: cfg[k] for k in ("seed", "model", "runtime")} == {k: ref[k] for k in ("seed", "model", "runtime")}
    assert {k: cfg["env"][k] for k in cfg["env"] if k != "scenarios"} == \
        {k: ref["env"][k] for k in ref["env"] if k != "scenarios"}
    (scenario,), (start,) = cfg["env"]["scenarios"], ref["env"]["scenarios"]
    assert {**scenario, "game": None} == {**start, "game": None}  # turn limit, maps, weight, seats
    assert {**scenario["game"], "name": None, "friendly_robber": None, "dice_mode": None} == \
        {**start["game"], "name": None, "friendly_robber": None, "dice_mode": None}
    assert scenario["game"]["friendly_robber"] and not start["game"]["friendly_robber"]
    assert scenario["game"]["dice_mode"] == "balanced" and "dice_mode" not in start["game"]  # start: fair dice

    changed = {"total_timesteps", "learning_rate"}
    assert {k: cfg["train"][k] for k in cfg["train"] if k not in changed} == \
        {k: ref["train"][k] for k in ref["train"] if k not in changed}
    assert cfg["train"]["learning_rate"] == ref["train"]["learning_rate"] / 2
    config = puffer_config(cfg["train"], cfg["runtime"], rows=2 * cfg["env"]["num_envs"], seed=0, data_dir=".")
    epochs = config["total_timesteps"] // config["batch_size"]
    assert config["batch_size"] == 132_096 and config["total_timesteps"] == epochs * config["batch_size"]
    assert epochs == 7600 and epochs % config["checkpoint_interval"] == 0  # the last epoch is a select epoch

    assert cfg["init_from"] == {"ckpt": "puffer-graph2/full@best#3355b5059503", "parts": ["actor", "critic"]}
    assert "champion" not in cfg["eval"]  # ${champion} is ${init}: the start
    champion = {"name": "champion", "suite": "select-2p-fr", "lineup": ["POLICY:ckpt=${self}", "POLICY:ckpt=${init}"],
                "every": 50, "metric": "score_rate"}
    f = {"name": "f", "suite": "select-2p-fr", "lineup": ["POLICY:ckpt=${self}", "F"], "every": 50,
         "metric": "score_rate"}
    assert cfg["eval"]["monitor"] == [champion, f]
    assert cfg["eval"]["select"] == {**{k: x for k, x in champion.items() if k != "name"}, "from": "champion"}
    best, start_ref = f"{v.ref}@best", "${init}"
    finals = [(e["suite"], e["lineup"]) for e in cfg["eval"]["final"]]
    assert finals == [("heldout-2p-fr", lineup) for lineup in (
        [f"POLICY:ckpt={best}", "F"], [f"BELIEF:ckpt={best}:worlds=16", "F"],
        [f"POLICY:ckpt={start_ref}", "F"], [f"BELIEF:ckpt={start_ref}:worlds=16", "F"],
        [f"POLICY:ckpt={best}", f"POLICY:ckpt={start_ref}"],
        [f"BELIEF:ckpt={best}:worlds=16", f"BELIEF:ckpt={start_ref}:worlds=16"])]


def test_az_gate_2p_fits_fr3_at_az_2p_2048s_dose_and_pairs_every_final():
    """The offline distillation gate (approved 2026-11-09): fr3's network, rows, rules and training
    pool; one collect variant searching 102,400 positions with az-2p-2048's Gumbel search on the true
    game; three fits of that one dataset that differ only in the target, each given az-2p-2048's
    update dose at its e6 select (learn() ran in iterations 5 and 6: 2 x 64 updates of 512) at its
    optimizer settings; and finals that all play the same 2,000 games of heldout-2p-fr, the harness
    rows in exactly the baseline's search."""
    fr3 = load_plan("ppo-2p-fr3").variant("full").config
    az = load_plan("az-2p-2048").variants[0].config["train"]
    plan = load_plan("az-gate-2p")
    assert [v.name for v in plan.variants] == ["positions", "engine", "canopy", "canopy-anchor"]
    start = "ppo-2p-fr3/full@e4350#43eca7ffdd41"
    for v in plan.variants:
        cfg = v.config
        assert {k: cfg[k] for k in ("seed", "obs", "model")} == {k: fr3[k] for k in ("seed", "obs", "model")}
        assert cfg["env"]["scenarios"] == fr3["env"]["scenarios"] and cfg["env"]["map_pool"] == fr3["env"]["map_pool"]
        assert cfg["init_from"] == {"ckpt": start, "parts": ["actor", "critic"]}
        train = cfg["train"]
        assert (train["root"], train["sims"], train["gumbel_m"], train["c_puct"]) == (
            az["root"], az["sims"], az["gumbel_m"], az["c_puct"])
        assert train["dets"] == 0 and train["games"] * train["positions_per_game"] == 102_400
        assert train["games"] % cfg["env"]["num_envs"] == 0
        assert v.depends_on == (() if v.name == "positions" else ("positions",))
    positions, *fits = plan.variants
    assert positions.config["train"]["phase"] == "collect"
    collect = {k: positions.config["train"][k] for k in ("games", "positions_per_game", "sims", "kernels")}
    targets = {"engine": ("engine", 0.1, True, 0.0), "canopy": ("gumbel", 1.0, False, 0.0),
               "canopy-anchor": ("gumbel", 1.0, False, 0.5)}
    shape = ("policy_target", "target_c_scale", "target_rescale", "target_anchor")
    for v in fits:
        train = v.config["train"]
        assert train["phase"] == "fit" and train["dataset"] == "az-gate-2p/positions"
        assert {k: train[k] for k in collect} == collect
        assert tuple(train[k] for k in shape) == targets[v.name]
        assert (train["target_c_visit"], train["target_prior_temperature"]) == (50.0, 1.0)
        assert train["updates"] == 2 * az["updates_per_iteration"] == 128
        assert (train["minibatch_size"], train["learning_rate"], train["weight_decay"], train["max_grad_norm"]) == (
            az["minibatch_size"], az["learning_rate"], az["weight_decay"], az["max_grad_norm"])
        same = {k: x for k, x in train.items() if k not in shape}
        assert same == {k: x for k, x in fits[0].config["train"].items() if k not in shape}

    suite = {"name": "heldout-2p-fr", "boards": 1000}  # x 2 seat orders: 2,000 games, the same in every row
    search = "sims=512:dets=1:root=gumbel:gumbel_m=16:kernels=fused"
    opponent = f"BELIEF:ckpt={start}:worlds=16"
    assert [(e["suite"], e["lineup"]) for e in positions.config["eval"]["final"]] == [
        (suite, [f"MCTS:ckpt={start}:{search}", opponent])]
    for v in fits:
        assert [(e["suite"], e["lineup"]) for e in v.config["eval"]["final"]] == [
            (suite, [f"MCTS:ckpt={v.ref}@latest:{search}", opponent]),
            (suite, [f"BELIEF:ckpt={v.ref}@latest:worlds=16", opponent])]


@pytest.mark.runs
def test_az_2p_2048_had_two_learning_steps_by_its_e6_select():
    """az-gate-2p's dose: az-2p-2048's learn() ran first in iteration 5 (replay reached min_replay),
    so its e6 checkpoint (the 48.0 select) had two learn() calls of updates_per_iteration each."""
    from catanrl.runs import RunError, load_experiment

    try:
        run = load_experiment("az-2p-2048/main")
    except RunError:
        pytest.skip("az-2p-2048/main is not in the runs directory")
    learned = [row["epoch"] for row in run.metrics() if "train/policy_loss" in row and row["epoch"] <= 6]
    assert learned == [5, 6]
    assert run.config["train"]["updates_per_iteration"] == 64


def test_fp16_2p_is_graph_m_2p_lr_for_300_epochs_in_both_precisions():
    """The fp16 A/B (approved 2026-11-09): graph-m-2p-lr's run exactly, stopped after epoch 300 on
    its whole budget's cosine, once in float32 and once in float16 (precision and amp the only
    hashed difference); the champion monitor only; the finals all on heldout-2p-fr's 5,000 games
    against fr3, plus graph-m-2p-lr's own e300 (pinned) as the run-to-run yardstick."""
    import math

    import torch

    from catanrl.config import config_diff, hashed_part
    from catanrl.train.puffer import amp_dtype, puffer_config

    ref = load_plan("graph-m-2p-lr").variants[0].config
    plan = load_plan("fp16-2p")
    assert [v.name for v in plan.variants] == ["fp32", "fp16"] and all(v.depends_on == () for v in plan.variants)
    fp32, fp16 = (v.config for v in plan.variants)
    assert config_diff(hashed_part(fp32), hashed_part(fp16)) == [
        "train.amp: False -> True", "train.precision: 'float32' -> 'float16'"]
    diff = config_diff(hashed_part(ref), hashed_part(fp32))
    assert [d.split(":")[0] for d in diff] == ["eval.monitor", "train.stop_epoch"], diff
    assert fp32["train"]["stop_epoch"] == 300 and fp32["train"]["max_minibatch_size"] == 2048
    assert fp32["runtime"] == ref["runtime"] and fp32["meta"]["wandb"] == ref["meta"]["wandb"]

    champion = "ppo-2p-fr3/full@e4350#43eca7ffdd41"
    assert fp32["eval"]["champion"] == champion == ref["eval"]["champion"]
    monitor = {"name": "champion", "suite": "select-2p-fr", "every": 100, "metric": "score_rate",
               "lineup": ["POLICY:ckpt=${self}", "POLICY:ckpt=${champion}"]}
    for cfg in (fp32, fp16):
        assert cfg["eval"]["monitor"] == [monitor] and cfg["eval"]["select"]["from"] == "champion"
    finals = {v.name: [(e["suite"], e["lineup"]) for e in v.config["eval"]["final"]] for v in plan.variants}
    vs_fr3 = "POLICY:ckpt=${champion}"
    assert finals == {
        "fp32": [("heldout-2p-fr", ["POLICY:ckpt=fp16-2p/fp32@latest", vs_fr3]),
                 ("heldout-2p-fr", ["POLICY:ckpt=graph-m-2p-lr/main@e300#21153dbc209c", vs_fr3])],
        "fp16": [("heldout-2p-fr", ["POLICY:ckpt=fp16-2p/fp16@latest", vs_fr3])]}

    # 132,096 agent steps an epoch, 16 optimizer steps of 8 micro-batches (one left over, as in
    # graph-m-2p-lr), the cosine over the whole budget: e300 is 1.3% of it, the lr 99.96% of peak.
    config = puffer_config(fp32["train"], fp32["runtime"], rows=2 * fp32["env"]["num_envs"], seed=0, data_dir=".")
    epochs = config["total_timesteps"] // config["batch_size"]
    assert config["batch_size"] == 132_096 and epochs == 22_710 and "stop_epoch" not in config
    micro = config["update_epochs"] * config["batch_size"] // config["max_minibatch_size"]
    assert (micro, micro // (config["minibatch_size"] // config["max_minibatch_size"])) == (129, 16)
    lr = config["min_lr_ratio"] + (1 - config["min_lr_ratio"]) * (1 + math.cos(math.pi * 300 / epochs)) / 2
    assert 0.9995 < lr < 1.0
    half = puffer_config(fp16["train"], fp16["runtime"], rows=2 * fp16["env"]["num_envs"], seed=0, data_dir=".")
    assert {k: v for k, v in half.items() if k not in ("precision", "amp")} == \
        {k: v for k, v in config.items() if k not in ("precision", "amp")}
    assert (half["precision"], half["amp"]) == ("float32", False)  # PuffeRL's autocast off; catanrl's on
    assert amp_dtype(fp16["train"], "cpu") is torch.float16 and amp_dtype(fp32["train"], "cpu") is None

    smoke = load_plan("fp16-2p", smoke=True)
    assert [v.config["train"]["stop_epoch"] for v in smoke.variants] == [2, 2]
    assert "stop_epoch" not in load_plan("graph-m-2p-lr", smoke=True).variants[0].config["train"]


@pytest.mark.runs
def test_fp16_2p_pins_graph_m_2p_lrs_own_e300():
    from catanrl.runs import RunError, load_experiment

    try:
        run = load_experiment("graph-m-2p-lr/main")
    except RunError:
        pytest.skip("graph-m-2p-lr/main is not in the runs directory")
    ref = run.resolve("e300#21153dbc209c")
    assert ref.epoch == 300 and ref.agent_steps == 300 * 132_096
    assert run.config_hash == load_plan("graph-m-2p-lr").variants[0].config_hash


def test_az_2p_bundle_is_one_run_from_e1800_with_the_dice_input_and_the_outcome_head():
    """The bundled continued run (Marco, 2026-11-15: bundle first, ablate later): one variant from
    search-v3.1's network (weights only: a fresh optimizer and an empty replay) with the dice input
    and the outcome head, no in-run evals, and one final on the 2,000 games of e1800's stored row
    (heldout-2p-fr's first 1,000 boards x 2 seats against BELIEF(fr3, 16 worlds)), so the two rows
    pair game for game."""
    from catanrl.envs.encoding import dims_for
    from catanrl.games import load_game
    from catanrl.train.puffer import build_policy_model

    plan = load_plan("az-2p-bundle")
    assert [v.name for v in plan.variants] == ["main"]
    (v,) = plan.variants
    assert v.depends_on == () and v.config_hash == "da6d138201dd000b"
    cfg = v.config
    assert cfg["init_from"] == {"ckpt": "az-2p-kata/main+1500@e1800#7c44ec80540a", "parts": ["actor", "critic"],
                                "zero_new_inputs": True}  # no restore: weights only
    assert cfg["obs"]["dice_state"] is True and cfg["model"]["args"]["outcome"] is True
    train = cfg["train"]
    assert train["iterations"] == 900 and train["kernels"] == "fused16"
    assert (train["outcome_vp_coef"], train["outcome_turns_coef"]) == (0.5, 0.5)
    assert cfg["eval"]["select"] is None and not cfg["eval"].get("monitor")
    assert [(e["suite"], e["lineup"]) for e in cfg["eval"]["final"]] == [({"name": "heldout-2p-fr", "boards": 1000}, [
        f"MCTS:ckpt={v.ref}@latest:sims=1024:dets=1:pending=64:reuse=true:transpositions=true:kernels=fused",
        "BELIEF:ckpt=ppo-2p-fr3/full@e4350#43eca7ffdd41:worlds=16"])]

    dims = dims_for([load_game("base-2p-fr")])
    model = build_policy_model(cfg, dims)
    assert model.obs_size == 2691 and model.outcome  # 2,564 + 51 global and 4 x 19 tile features
    state = model.state_dict()
    dice = ["backbone.dice_projection.weight", "backbone.tile_dice_projection.weight"]
    assert all(key in state and not state[key].any() for key in dice)
    head = [key for key in state if key.startswith("outcome_head.")]
    assert head and sum(p.numel() for p in model.parameters()) == 685_094  # 541,540 + 7,616 + 135,938
    assert sum(p.numel() for name, p in model.named_parameters() if name.startswith("outcome_head.")) == 135_938


@pytest.mark.runs
def test_az_2p_bundle_trains_as_its_parent_did():
    """Every train key (but the length and the outcome coefficients), the seed, scenario and
    runtime of az-2p-kata/main+1500 as that run stored them; its rows and network plus the dice
    input and the outcome head."""
    from catanrl.runs import RunError, load_experiment

    try:
        parent = load_experiment("az-2p-kata/main+1500").config
    except RunError:
        pytest.skip("az-2p-kata/main+1500 is not in the runs directory")
    cfg = load_plan("az-2p-bundle").variant("main").config
    train = {k: v for k, v in cfg["train"].items() if k not in ("outcome_vp_coef", "outcome_turns_coef")}
    assert {**train, "iterations": 1800} == parent["train"]
    assert {k: cfg[k] for k in ("seed", "env", "runtime")} == {k: parent[k] for k in ("seed", "env", "runtime")}
    assert cfg["obs"] == {**parent["obs"], "dice_state": True}
    assert cfg["model"] == {**parent["model"], "args": {**parent["model"]["args"], "outcome": True}}


def test_graph_m_2p_luck_moves_is_graph_m_2p_luck_warm_with_the_move_luck():
    """The move-luck run's config is graph-m-2p-luck-warm's with train.luck_moves the only hashed
    difference (its start, length and schedule are placeholders until the live run ends)."""
    from catanrl.config import config_diff, hashed_part

    warm = load_plan("graph-m-2p-luck-warm").variants[0]
    plan = load_plan("graph-m-2p-luck-moves")
    assert [v.name for v in plan.variants] == ["main"]
    moves = plan.variants[0]
    assert config_diff(hashed_part(warm.config), hashed_part(moves.config)) == ["train.luck_moves: '<unset>' -> True"]
    assert moves.config["train"]["luck_baseline"] is True and moves.config["train"]["luck_moves"] is True
    assert moves.config["runtime"] == warm.config["runtime"] and moves.config["meta"] == warm.config["meta"]


def test_graph_m_2p_luck_is_graph_m_2p_lr_with_the_luck_baseline():
    """The luck-baseline run (marco, 2026-12-12): graph-m-2p-lr's config exactly (seed, env, network,
    schedule, evals, runtime) with train.luck_baseline the only hashed difference, so
    graph-m-2p-lr/main is its control."""
    from catanrl.config import config_diff, hashed_part
    from catanrl.train.puffer import puffer_config

    ref = load_plan("graph-m-2p-lr").variants[0]
    plan = load_plan("graph-m-2p-luck")
    assert [v.name for v in plan.variants] == ["main"] and plan.variants[0].depends_on == ()
    luck = plan.variants[0]
    assert config_diff(hashed_part(ref.config), hashed_part(luck.config)) == ["train.luck_baseline: '<unset>' -> True"]
    assert luck.config["train"]["luck_baseline"] is True and "luck_fraction" not in luck.config["train"]
    assert "luck_baseline" not in ref.config["train"] and ref.config_hash == "03f356b67c25af9c"
    assert luck.config["runtime"] == ref.config["runtime"] and luck.config["seed"] == ref.config["seed"]
    assert luck.config["meta"] == ref.config["meta"]
    same = lambda cfg: puffer_config(cfg["train"], cfg["runtime"], rows=2 * cfg["env"]["num_envs"], seed=0,  # noqa: E731
                                     data_dir=".")
    assert same(luck.config) == same(ref.config)  # PuffeRL's own config: the option is catanrl's

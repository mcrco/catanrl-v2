"""AlphaZero's ``train.full_root: gumbel``: a Gumbel root in the full searches of a PUCT run, the
fast searches (and their tree reuse) as they are."""

from __future__ import annotations

import cppanatron as cpp
import numpy as np
import pytest
import torch

from catanrl.config import TRAIN_OPTIONAL, ConfigError, Variant, config_hash, load_plan, resolve
from catanrl.envs.puffer import plan_env
from catanrl.runs import RunWriter, load_experiment
from catanrl.train.alphazero import (
    ALPHAZERO_KEYS,
    ALPHAZERO_OPTIONAL,
    SHARP,
    Monitors,
    ReplayBuffer,
    SelfPlay,
    check_train,
    full_root,
    train_alphazero,
)
from catanrl.train.puffer import build_policy_model


@pytest.fixture(autouse=True)
def runs_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("CATANRL_RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.chdir(tmp_path)


TRAIN = {**ALPHAZERO_KEYS, "iterations": 2, "steps_per_iteration": 24, "sims": 4, "fast_sims": 2,
         "full_search_prob": 0.5, "min_replay": 1, "updates_per_iteration": 3, "minibatch_size": 16,
         "replay_capacity": 500, "checkpoint_interval": 1, "search_rows": 16}
ENV = {"scenarios": [{"game": "base-2p", "maps": 4, "turn_limit": 8}], "num_envs": 4}  # short games
#: The mode with the constants of the run it was built for (a softer target than the engine's).
MIXED = {"root": "puct", "full_root": "gumbel", "policy_target": "gumbel", "target_rescale": False,
         "target_c_visit": 200.0, "target_c_scale": 0.035, "target_prior_temperature": 1.0}


def variant(name="t", seed=3, **train) -> Variant:
    raw = {"seed": seed, "env": ENV, "obs": {"level": "private"}, "model": {"preset": "graph-tiny"},
           "train": {**TRAIN, **train}, "runtime": {"device": "cpu", "threads": 2, "determinism": "strict"}}
    cfg = resolve(raw, experiment="az", variant=name)
    return Variant("az", name, None, {}, cfg, config_hash(cfg))


def selfplay(**train):
    cfg = {"model": {"preset": "graph-tiny"}, "obs": {"level": "private"}}
    plan = plan_env(ENV, pool_seed=1)
    model = build_policy_model(cfg, plan.dims).eval()
    play = SelfPlay(plan, {**TRAIN, **train}, model=model, num_envs=4, threads=2, seed=5, device="cpu", mode="strict")
    replay = ReplayBuffer(5000, play.vec.observation_size, play.vec.action_size, play.players)
    return play, replay, model


class Seen:
    """SelfPlay's monitor hook: keeps what each step hands it."""

    def __init__(self) -> None:
        self.steps: list[tuple] = []

    def searched(self, obs, targets, rebuilt=None, pruned=None) -> None:
        self.steps.append((obs.copy(), targets, rebuilt, pruned))


def test_full_root_is_optional_hashed_and_checked():
    """Absent from ALPHAZERO_KEYS and alphazero.yaml: a config without the key, or with it unset,
    hashes as before it existed (az-2p-kata's pinned hash). Gumbel only beside root: puct, with a
    Gumbel root's targets and without the PUCT root's exploration keys, which no search would
    read; the trainer's and the resolver's refusals are the same."""
    assert ALPHAZERO_OPTIONAL["full_root"] == TRAIN_OPTIONAL["alphazero"]["full_root"] == "puct"
    assert "full_root" not in ALPHAZERO_KEYS and "full_root" not in check_train(ALPHAZERO_KEYS)
    puct = {**ALPHAZERO_KEYS, "root": "puct"}
    assert full_root(puct) == "puct" and full_root({**puct, "full_root": "gumbel"}) == "gumbel"
    assert full_root(ALPHAZERO_KEYS) == "gumbel"  # root: gumbel: every search's
    checked = check_train({**puct, **MIXED, "reuse": True, "collision_retries": 8, "exclude_inflight": True})
    assert checked["full_root"] == "gumbel" and checked["collision_retries"] == 8
    assert check_train({**puct, "full_root": "gumbel"})["policy_target"] == "engine"  # the engine's improved policy
    assert check_train({**puct, "full_root": "puct", "policy_target": "pruned", "forced_playouts": 2.0})
    refusals = (({"full_root": "halving"}, "puct or gumbel"),
                ({"full_root": True}, "puct or gumbel"),
                ({"root": "gumbel", "full_root": "gumbel"}, "every search has one already"),
                ({"full_root": "gumbel", "policy_target": "pruned"}, "PUCT root's visits"),
                ({"full_root": "gumbel", "policy_target": "pruned_keep_better"}, "PUCT root's visits"),
                ({"full_root": "gumbel", "forced_playouts": 2.0}, "no search would use it"),
                ({"full_root": "gumbel", "root_policy_temperature": 1.25}, "no search would use it"),
                ({"policy_target": "gumbel"}, "or full_root: gumbel"),  # a PUCT root in every search
                ({"full_root": "puct", "policy_target": "gumbel"}, "or full_root: gumbel"),
                ({"full_root": "gumbel", "target_c_scale": 0.035}, "set policy_target: gumbel"))
    for bad, match in refusals:
        with pytest.raises(ValueError, match=match):
            check_train({**puct, **bad})
        with pytest.raises(ConfigError, match=match):
            variant(**{"root": "puct", **bad})
    with pytest.raises(ConfigError, match="full_root"):
        variant(root="puct", full_roots="gumbel")
    plain = variant("plain", root="puct")
    assert "full_root" not in plain.config["train"]
    unset = variant("plain", root="puct", full_root="puct")
    assert unset.config_hash == plain.config_hash and unset.config["train"] == plain.config["train"]
    mixed = variant("plain", **MIXED)
    assert mixed.config["train"]["full_root"] == "gumbel"
    assert len({plain.config_hash, mixed.config_hash, variant("plain", root="puct", full_root="gumbel").config_hash,
                variant("plain", policy_target="gumbel").config_hash}) == 4
    kata = load_plan("az-2p-kata").variants[0]
    assert kata.config_hash == "2e3b1866f7a37e4a" and "full_root" not in kata.config["train"]


@pytest.mark.parametrize("reuse", [False, True])
def test_full_searches_get_a_gumbel_root_and_fast_ones_stay_puct(reuse):
    """Real self-play in the mode, with two pools and with reuse. No pool has Dirichlet noise; the
    fast searches run in a PUCT pool, the full ones with a Gumbel root (their pool's, or with reuse
    their own in the PUCT pool) from an empty root and at exactly ``sims`` simulations. A full
    search's row carries the rebuilt improved policy (a distribution over its legal actions, not
    the engine's own target), a fast one's none. With reuse a full search never starts from a kept
    tree, and fast searches re-root into the trees the Gumbel searches leave."""
    sims, fast = 32, 8
    torch.manual_seed(0)
    play, replay, model = selfplay(**MIXED, gumbel_m=4, sims=sims, fast_sims=fast, pending=4, fast_pending=2,
                                   full_search_prob=0.4, **({"reuse": True} if reuse else {}))
    assert play.full_gumbel and play.reuse is reuse and len(play.pools) == (1 if reuse else 2)
    assert all(pool.config.dirichlet_alpha == 0.0 and pool.config.gumbel_considered == 4 for pool in play.pools)
    assert play.fast_pool.config.root == cpp.RootSelection.PUCT
    assert play.full_pool.config.root == (cpp.RootSelection.PUCT if reuse else cpp.RootSelection.GUMBEL)
    assert play.options[0].get("root") == cpp.RootSelection.GUMBEL and "root" not in play.options[1]
    play.monitor = seen = Seen()
    started = []  # reuse: (env, full, the search re-rooted a kept tree, the kept tree was a full search's)
    last_full = {}
    if reuse:
        search = play._search

        def watched(pool, env, full, seed, stats):
            before = stats.get("reused", 0.0)
            had = env in play.trees
            sid = search(pool, env, full, seed, stats)
            started.append((env, full, stats.get("reused", 0.0) > before, had and last_full.get(env, False)))
            last_full[env] = full
            return sid

        play._search = watched
    rng, stats = np.random.default_rng(0), {"leaves": 0.0, "full": 0.0, "depth": 0.0, "max_depth": 0.0}
    budgets = []
    for step in range(60):
        games = play.games
        play.step(0, step, rng, replay, stats)
        if play.games != games:  # a finished game's env starts over
            for env in list(last_full):
                if env not in play.trees:
                    last_full.pop(env)
        for env, (pool, sid, _, _) in play.trees.items():  # the searches kept for the next decision
            if last_full.get(env):
                budgets.append((int(pool.stats(sid).simulations), int(pool.visits(sid).sum())))
    assert play.games > 3 and stats["full"] > 30
    pending = sum(len(rows) for rows in play.pending)
    assert replay.size > 0 and replay.size + pending == play.decisions
    has = replay.has_policy[: replay.size]
    with_policy = int(has.sum()) + sum(r.policy is not None for rows in play.pending for r in rows)
    assert with_policy == stats["full"] and 0 < int(has.sum()) < replay.size
    rows = replay.obs[: replay.size].astype(np.float32)
    masks = rows[:, model.mask_offset : model.mask_offset + model.num_actions] > 0
    targets = replay.policy[: replay.size].astype(np.float32)
    assert np.allclose(targets[has].sum(1), 1.0, atol=2e-3)  # float16 targets
    assert np.all(targets[~masks] == 0) and np.all(targets[~has] == 0)
    # the rows trained on are the rebuilt targets, softer than the engine's own of the same searches
    engine = np.concatenate([step[1] for step in seen.steps]).astype(np.float64)
    rebuilt = np.concatenate([step[2] for step in seen.steps]).astype(np.float64)
    assert len(rebuilt) == stats["full"] and all(step[3] is None for step in seen.steps)
    several = (np.concatenate([step[0] for step in seen.steps])[:, play.mask] > 0).sum(1) > 2
    assert several.sum() > 10 and rebuilt[several].max(1).mean() < engine[several].max(1).mean()
    assert np.array_equal(rebuilt > 0, engine > 0)  # both cover the root's legal actions
    if reuse:
        assert budgets and all(ran == sims and visits == sims for ran, visits in budgets)
        fulls = [s for s in started if s[1]]
        assert fulls and not any(rerooted for _, _, rerooted, _ in fulls)  # an empty root, always
        after_full = [rerooted for _, full, rerooted, was_full in started if not full and was_full]
        assert sum(after_full) > 5  # fast searches that started in a Gumbel search's tree
        assert stats["reused"] == sum(rerooted for _, _, rerooted, _ in started)
        assert stats.get("carried_full", 0.0) == 0.0 and stats["carried_fast"] > 0.0


def test_the_mode_is_deterministic_and_changes_only_the_full_searches():
    """Two self-plays in the mode agree to the bit; and against the same run with PUCT full
    searches, the first step's fast-searched rows play the same moves (same pool settings, same
    seeds) while the full-searched ones are the Gumbel root's."""
    common = {"gumbel_m": 4, "sims": 32, "fast_sims": 8, "pending": 4, "fast_pending": 2, "full_search_prob": 0.4,
              "reuse": True, "dirichlet_noise": False}
    played = {}
    for name, extra in (("a", MIXED), ("b", MIXED), ("puct", {"root": "puct"})):
        torch.manual_seed(0)
        play, replay, _ = selfplay(**common, **extra)
        rng, stats = np.random.default_rng(0), {"leaves": 0.0, "full": 0.0, "depth": 0.0, "max_depth": 0.0}
        actions = []
        for step in range(12):
            acting = np.flatnonzero(play.buffers["acting"])
            play.step(0, step, rng, replay, stats)
            actions.append(play.buffers["actions"][acting].copy())
        played[name] = (actions, replay.policy[: replay.size].copy(), replay.obs[: replay.size].copy())
    for mine, other in zip(played["a"], played["b"]):
        assert all(np.array_equal(x, y) for x, y in zip(mine, other))
    # the first step: every search starts empty under either root, and the draws of which rows are
    # searched in full are the same generator's
    full = np.random.default_rng(0).random(len(played["a"][0][0])) < 0.4
    assert full.any() and not full.all()
    assert np.array_equal(played["a"][0][0][~full], played["puct"][0][0][~full])


def test_sharp_targets_are_counted_overall_and_at_two_legal_actions():
    """target/sharp: the share of the rebuilt targets with SHARP or more on one action;
    target/sharp_two_legal: the same among the roots with exactly two legal actions."""
    play, _, model = selfplay()
    b = play.buffers
    rows = b["observations"][np.flatnonzero(b["acting"])]
    rows = np.concatenate([rows, rows, rows])[:8].copy()
    mask = slice(model.mask_offset, model.mask_offset + model.num_actions)
    legal = [np.flatnonzero(row[mask] > 0) for row in rows]
    assert all(len(actions) > 2 for actions in legal)
    for i in (0, 1, 2):  # three roots with two legal actions
        rows[i, mask] = 0
        rows[i, model.mask_offset + legal[i][:2]] = 1.0
        legal[i] = legal[i][:2]
    tops = [1.0, SHARP, 0.6, 0.995, 0.98, 0.5, 1.0, 0.9]  # sharp: rows 0, 1 (two legal) and 3, 6
    rebuilt = np.zeros((len(rows), model.num_actions), np.float32)
    for i, top in enumerate(tops):
        rebuilt[i, legal[i][0]], rebuilt[i, legal[i][1]] = top, 1.0 - top
    forced = rows[:1].copy()  # one legal action: left out, as everywhere in the monitor
    forced[0, mask] = 0
    forced[0, model.mask_offset + legal[0][0]] = 1.0
    forced_target = np.zeros((1, model.num_actions), np.float32)
    forced_target[0, legal[0][0]] = 1.0
    monitors = Monitors(model, device="cpu", rows=3)
    monitors.searched(rows[:5], rebuilt[:5], rebuilt[:5])  # two steps
    monitors.searched(np.concatenate([rows[5:], forced]), np.concatenate([rebuilt[5:], forced_target]),
                      np.concatenate([rebuilt[5:], forced_target]))
    logs = monitors.before_learn(ReplayBuffer(5, rows.shape[1], model.num_actions, 2), 0)
    assert logs["target/sharp"] == pytest.approx(4 / 8) and logs["target/two_legal_rows"] == 3
    assert logs["target/sharp_two_legal"] == pytest.approx(2 / 3)
    assert logs["search/overrule_rows"] == 8 and logs["search/net_entropy"] > 0.0
    # no root with two legal actions: no share of them; no rebuilt target: none of the three
    monitors.begin()
    monitors.searched(rows[3:], rebuilt[3:], rebuilt[3:])
    logs = monitors.before_learn(ReplayBuffer(5, rows.shape[1], model.num_actions, 2), 0)
    assert logs["target/sharp"] == pytest.approx(2 / 5) and logs["target/two_legal_rows"] == 0
    assert "target/sharp_two_legal" not in logs
    monitors.begin()
    monitors.searched(rows, rebuilt)
    assert not any(key.startswith("target/") for key in
                   monitors.before_learn(ReplayBuffer(5, rows.shape[1], model.num_actions, 2), 0))


def run(v: Variant, **kwargs) -> RunWriter:
    with RunWriter.open(v, argv=["test"]) as writer:
        train_alphazero(writer.variant_for_training, writer, **kwargs)
    return writer


@pytest.mark.parametrize("reuse", [True, False])
def test_a_mixed_run_trains_and_logs_the_early_warnings(reuse):
    """Through RunWriter, the mode beside what the line it joins runs with (reuse, collision
    retries, the value blend, decided games, thinned fast rows): the run finishes, learns from
    Gumbel targets, and logs the target's early-warning series every iteration."""
    line = {"collision_retries": 4, "value_search_blend": 0.5, "decided_value": 0.9, "decided_lookback": 2,
            "decided_full_search_prob": 0.25, "record_fast_prob": 0.5}
    name = "reuse" if reuse else "pools"
    writer = run(variant(name, **MIXED, **line, gumbel_m=4, sims=16, fast_sims=4, pending=4, fast_pending=2,
                         iterations=3, **({"reuse": True, "decided_fast_sims": 2} if reuse else {})))
    run_ = load_experiment(f"az/{name}")
    assert writer.status == "finished" and [c.epoch for c in run_.checkpoints()] == [0, 1, 2, 3]
    assert run_.config["train"]["full_root"] == "gumbel" and run_.config["train"]["root"] == "puct"
    metrics = run_.metrics()
    assert [m["epoch"] for m in metrics] == [1, 2, 3] and metrics[-1]["replay"] > 0
    for m in metrics:
        assert 0.0 <= m["target/sharp"] <= 1.0 and m["target/two_legal_rows"] >= 0
        assert ("target/sharp_two_legal" in m) == (m["target/two_legal_rows"] > 0)
        assert m["target/entropy"] > 0.0 and m["search/net_entropy"] > 0.0 and m["target/kl_net"] >= 0.0
        assert 0.0 <= m["target/overrule"] <= 1.0 and "target/pruned" not in m
        assert m["target/entropy"] > m["search/target_entropy"]  # softer than the engine's own target
        assert m["selfplay/recorded_full"] > 0 and m["selfplay/leaves_per_s"] > 0
        assert ("selfplay/reused" in m) == reuse and 0.0 <= m["selfplay/decided"] <= 1.0
        if reuse:
            assert m["selfplay/reused"] > 0.0 and m["selfplay/carried_full"] == 0.0
    assert np.isfinite(metrics[-1]["train/policy_loss"]) and metrics[-1]["train/policy_rows"] > 0
    state = torch.load(run_.path / "trainer_state.pt", weights_only=True)
    has = state["replay"]["has_policy"]
    policy = state["replay"]["policy"].float()
    assert 0 < int(has.sum()) < len(has)
    assert torch.allclose(policy[has].sum(1), torch.ones(int(has.sum())), atol=2e-3) and bool((policy[~has] == 0).all())

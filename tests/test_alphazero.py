"""AlphaZero: targets, playout caps, the replay buffer, and runs through RunWriter."""

from __future__ import annotations

import copy
from types import SimpleNamespace

import cppanatron as cpp
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from catanrl import canon, runs
from catanrl.config import TRAIN_OPTIONAL, ConfigError, Variant, config_hash, load_plan, resolve
from catanrl.envs.encoding import encoder_dims
from catanrl.envs.puffer import POINTS_KEYS, STYLE_KEYS, plan_env
from catanrl.runs import RunWriter, load_experiment
from catanrl.search import BatchEvaluator, run_pools
from catanrl.train.alphazero import (
    ALPHAZERO_KEYS,
    ALPHAZERO_OPTIONAL,
    PROBE_ROWS,
    Monitors,
    ReplayBuffer,
    RootOutputs,
    Rounds,
    SelfPlay,
    _Pending,
    check_train,
    gumbel_target,
    pruned_visits,
    root_log_priors,
    temperature,
    train_alphazero,
    value_targets,
)
from catanrl.train.puffer import build_policy_model


@pytest.fixture(autouse=True)
def runs_dir(request, tmp_path, monkeypatch):
    if request.node.get_closest_marker("runs") is None:  # those read the real one (conftest)
        monkeypatch.setenv("CATANRL_RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.chdir(tmp_path)


TRAIN = {**ALPHAZERO_KEYS, "iterations": 2, "steps_per_iteration": 24, "sims": 4, "fast_sims": 2,
         "full_search_prob": 0.5, "min_replay": 1, "updates_per_iteration": 3, "minibatch_size": 16,
         "replay_capacity": 500, "checkpoint_interval": 1, "search_rows": 16}
ENV = {"scenarios": [{"game": "base-2p", "maps": 4, "turn_limit": 8}], "num_envs": 4}  # short games


def variant(name="t", seed=3, eval=None, init_from=None, **train) -> Variant:
    raw = {"seed": seed, "env": ENV, "obs": {"level": "private"}, "model": {"preset": "graph-tiny"},
           "train": {**TRAIN, **train}, "runtime": {"device": "cpu", "threads": 2, "determinism": "strict"},
           **({"eval": eval} if eval else {}), **({"init_from": init_from} if init_from else {})}
    cfg = resolve(raw, experiment="az", variant=name)
    return Variant("az", name, None, {}, cfg, config_hash(cfg))


def selfplay(level="private", env=ENV, **train):
    cfg = {"model": {"preset": "graph-tiny"}, "obs": {"level": level}}
    plan = plan_env(env, pool_seed=1)
    model = build_policy_model(cfg, plan.dims).eval()
    play = SelfPlay(plan, {**TRAIN, **train}, model=model, num_envs=4, threads=2, seed=5, device="cpu", mode="strict")
    replay = ReplayBuffer(5000, play.vec.observation_size, play.vec.action_size, play.players)
    return play, replay, model


def test_value_targets_are_seat_relative():
    targets, present = value_targets(winner=2, seat=1, num_players=3, max_players=4, truncation="share")
    assert targets.tolist() == [0, 1, 0, 0] and present.tolist() == [1, 1, 1, 0]  # slot 1 = seat 2
    targets, _ = value_targets(winner=0, seat=2, num_players=3, max_players=4, truncation="share")
    assert targets.tolist() == [0, 1, 0, 0]  # seat 0 is one place after seat 2
    shared, _ = value_targets(winner=None, seat=0, num_players=4, max_players=6, truncation="share")
    assert shared.tolist() == [0.25] * 4 + [0, 0]
    zero, _ = value_targets(winner=None, seat=0, num_players=2, max_players=2, truncation="zero")
    assert zero.tolist() == [0, 0]


def test_temperature_decays_over_the_first_moves():
    train = {"temperature_start": 1.0, "temperature_end": 0.2, "temperature_moves": 4}
    assert [temperature(train, ply) for ply in range(6)] == pytest.approx([1.0, 0.8, 0.6, 0.4, 0.2, 0.2])
    assert temperature({**train, "temperature_moves": 0}, 0) == 0.2


def test_finished_games_file_their_positions_with_outcomes():
    play, replay, _ = selfplay()
    b, players = play.buffers, play.players
    obs = np.ones(play.vec.observation_size, np.float16)
    policy = np.zeros(play.vec.action_size, np.float16)
    play.pending[0] = [_Pending(obs, policy, seat=0, num_players=2), _Pending(obs, None, seat=1, num_players=2)]
    play.pending[1] = [_Pending(obs, None, seat=0, num_players=2)]
    b["terminals"][:] = 0
    b["rewards"][:] = 0
    b["terminals"][0 : 2 * players] = 1          # envs 0 and 1 end
    b["rewards"][1] = 1.0                         # env 0: seat 1 wins; env 1: truncated
    play._finish(replay)
    assert replay.size == 3 and play.games == 2
    assert replay.value[:3].tolist() == [[0, 1], [1, 0], [0.5, 0.5]]
    assert replay.has_policy[:3].tolist() == [True, False, False]
    assert play.pending[0] == [] and play.ply[0] == 0


def test_policy_targets_cover_legal_actions_and_the_playout_cap_is_kept():
    play, replay, model = selfplay(full_search_prob=0.5)
    stats = {"leaves": 0.0, "full": 0.0, "depth": 0.0, "max_depth": 0.0}
    rng = np.random.default_rng(0)
    for step in range(60):
        play.step(0, step, rng, replay, stats)
    pending = sum(len(rows) for rows in play.pending)
    assert replay.size > 0 and replay.size + pending == play.decisions
    with_policy = int(replay.has_policy[: replay.size].sum()) + sum(
        r.policy is not None for rows in play.pending for r in rows)
    assert with_policy == stats["full"] and 0.3 < stats["full"] / play.decisions < 0.7
    rows = replay.obs[: replay.size].astype(np.float32)
    masks = rows[:, model.mask_offset : model.mask_offset + model.num_actions] > 0
    targets = replay.policy[: replay.size].astype(np.float32)
    has = replay.has_policy[: replay.size]
    assert np.allclose(targets[has].sum(1), 1.0, atol=2e-3)
    assert np.all(targets[~masks] == 0) and np.all(targets[~has] == 0)


def test_replay_buffer_is_a_fifo_and_round_trips():
    replay = ReplayBuffer(5, obs_size=2, num_actions=3, max_players=2)
    for start in (0, 3, 6):
        n = 3
        replay.add(np.arange(start, start + n)[:, None].repeat(2, 1), np.zeros((n, 3)), np.ones(n, bool),
                   np.zeros((n, 2)), np.ones((n, 2)))
    assert replay.size == 5 and replay.added == 9
    state = replay.state()
    assert state["obs"][:, 0].tolist() == [4, 5, 6, 7, 8]  # oldest first
    other = ReplayBuffer(5, obs_size=2, num_actions=3, max_players=2)
    other.restore(state)
    assert sorted(other.obs[:, 0].tolist()) == [4, 5, 6, 7, 8] and other.added == 9
    small = ReplayBuffer(3, obs_size=2, num_actions=3, max_players=2)
    small.restore(state)  # a smaller capacity keeps the newest
    assert sorted(small.obs[:, 0].tolist()) == [6, 7, 8]


def run(v: Variant, **kwargs) -> RunWriter:
    with RunWriter.open(v, argv=["test"]) as writer:
        train_alphazero(writer.variant_for_training, writer, **kwargs)
    return writer


@pytest.mark.train  # about 10 s with its select evals (the resume test below runs RunWriter by default)
def test_a_tiny_run_trains_checkpoints_and_selects(monkeypatch):
    v = variant(eval={"select": {"suite": {"name": "select-2p", "boards": 1}, "lineup": ["POLICY:ckpt=${self}", "F"],
                                 "every": 2}})
    writer = run(v)
    run_ = load_experiment("az/t")
    assert writer.status == "finished" and [c.epoch for c in run_.checkpoints()] == [0, 1, 2]
    metrics = run_.metrics()
    assert [m["epoch"] for m in metrics] == [1, 2] and metrics[-1]["replay"] > 0
    assert "train/policy_loss" in metrics[-1] and metrics[-1]["selfplay/leaves_per_s"] > 0
    assert "best" in run_.aliases()
    net = run_.build_policy("latest")
    assert net.dims_agnostic


def test_a_run_logs_the_style_of_its_games(monkeypatch):
    """Beside environment/length: the final victory points, the development cards and the
    awards changing hands, as the env's pop_stats gave them for the iteration."""
    popped = []
    original = cpp.VecEnv.pop_stats

    def spy(self):
        popped.append(original(self))
        return popped[-1]

    monkeypatch.setattr(cpp.VecEnv, "pop_stats", spy)
    run(variant())
    rows = load_experiment("az/t").metrics()
    assert len(rows) == len(popped) == 2 and sum(row["environment/episodes"] for row in rows) > 0
    for row, stats in zip(rows, popped):
        assert row["environment/length"] == stats["length"]
        for key in (*POINTS_KEYS, *STYLE_KEYS):
            assert row[f"environment/{key}"] == stats[key], key
    assert rows[-1]["environment/winner_vp"] == 0.0  # every game was cut at 8 turns


def test_resume_restores_the_replay_buffer_and_counters(monkeypatch):
    v = variant()
    real = RunWriter.should_stop

    def stop_after_one(self):
        if self.launch == 0 and len(canon.read_jsonl(self.path / "metrics.jsonl")) >= 1:
            self.stop_reason = "interrupted"
            return True
        return real(self)

    monkeypatch.setattr(RunWriter, "should_stop", stop_after_one)
    assert run(v).status == "interrupted"
    path = load_experiment("az/t").path
    saved = torch.load(path / "trainer_state.pt", weights_only=False)
    assert saved["epoch"] == 1 and saved["replay"]["size"] > 0

    import catanrl.train.alphazero as az

    restored = {}
    original = az.ReplayBuffer.restore

    def spy(self, state):
        original(self, state)
        restored["replay"] = self.state()

    monkeypatch.setattr(az.ReplayBuffer, "restore", spy)
    assert run(v).status == "finished"
    for key in ("size", "added"):
        assert restored["replay"][key] == saved["replay"][key]
    for key in ("obs", "policy", "has_policy", "value", "present"):
        assert torch.equal(restored["replay"][key], saved["replay"][key])
    final = torch.load(path / "trainer_state.pt", weights_only=False)
    assert final["epoch"] == 2 and final["decisions"] > saved["decisions"] and final["replay"]["added"] > saved["replay"]["added"]


def test_a_warm_start_selects_against_its_start(monkeypatch):
    """From a network, AlphaZero's default select plays each checkpoint against that network
    (pinned when the run is created); e0, the start's weights, is best first, and best moves
    only above every earlier checkpoint."""
    from catanrl.train import select as select_module

    run(variant("start"))
    start = load_experiment("az/start").resolve("latest")
    rates = {0: 0.5, 1: 0.45, 2: 0.55, 3: 0.52}
    played = []

    def fake_select_eval(select, ref, eval_runtime):
        played.append(select_module.lineup_for(select, ref))
        return SimpleNamespace(eval_id=f"x{ref.epoch}", summary={"score_rate": rates[ref.epoch]}), rates[ref.epoch]

    monkeypatch.setattr(select_module, "select_eval", fake_select_eval)
    warm = variant("warm", init_from={"ckpt": "az/start@latest"}, iterations=3)
    assert warm.config["eval"]["select"]["lineup"] == ["POLICY:ckpt=${self}", "POLICY:ckpt=${init}"]
    run(warm)
    warm_run = load_experiment("az/warm")
    ckpts = warm_run.checkpoints()
    assert ckpts[0].weights_sha256 == start.weights_sha256
    assert {tuple(lineup) for lineup in played} == {(f"POLICY:ckpt={c}", f"POLICY:ckpt={start}") for c in ckpts}
    best = [row for row in canon.read_jsonl(warm_run.path / "aliases.jsonl") if row["name"] == "best"]
    assert [(row["epoch"], row["metric"]) for row in best] == [(0, 0.5), (2, 0.55)]


@pytest.mark.train
def test_the_start_scores_half_against_itself():
    """The real select eval: e0 against the start is a mirror (exactly 50%), and best is e0 or above 50%."""
    run(variant("start"))
    start = str(load_experiment("az/start").resolve("latest"))
    run(variant("warm", init_from={"ckpt": "az/start@latest"},
                eval={"select": {"suite": {"name": "select-2p", "boards": 2}}}))
    warm_run = load_experiment("az/warm")
    records = {r.data["refs"][0]: r for r in warm_run.evals("select-2p")}
    assert sorted(records) == sorted(str(c) for c in warm_run.checkpoints())
    assert all(r.data["refs"][1] == start and all(r.data["fair"]) for r in records.values())
    assert records[str(warm_run.resolve(0))].summary["score_rate"] == 0.5
    best = warm_run.aliases()["best"]
    assert best["epoch"] == 0 or best["metric"] > 0.5


def first_update(monkeypatch) -> dict:
    """What the optimizer holds when a launch first learns: filled by the launches that follow."""
    import catanrl.train.alphazero as az

    seen, original = {}, az.learn

    def spy(model, optimizer, *args, **kwargs):
        seen.setdefault("optimizer", copy.deepcopy(optimizer.state_dict()))
        return original(model, optimizer, *args, **kwargs)

    monkeypatch.setattr(az, "learn", spy)
    return seen


def same_optimizer(a: dict, b: dict, *, but: tuple[str, ...] = ()) -> bool:
    """Two optimizer states: the same moments and step counts, and the same options but ``but``."""
    groups = all({k: v for k, v in x.items() if k not in but} == {k: v for k, v in y.items() if k not in but}
                 for x, y in zip(a["param_groups"], b["param_groups"], strict=True))
    return groups and a["state"].keys() == b["state"].keys() and all(
        torch.equal(torch.as_tensor(a["state"][i][k]), torch.as_tensor(b["state"][i][k]))
        for i in a["state"] for k in a["state"][i])


def test_a_fork_trains_at_its_own_learning_rate_and_weight_decay(monkeypatch):
    """optimizer.load_state_dict restores the stored options with the moments: a continued run
    takes the two its config sets from the config, and keeps Adam's moments."""
    assert run(variant(iterations=1)).status == "finished"
    parent = load_experiment("az/t")
    saved = torch.load(parent.path / "trainer_state.pt", weights_only=False)["optimizer"]
    assert [(g["lr"], g["weight_decay"]) for g in saved["param_groups"]] == [(TRAIN["learning_rate"],
                                                                             TRAIN["weight_decay"])]
    child = runs.fork("az/t", as_="t+lr", overrides=["train.iterations=3", "train.learning_rate=2.5e-5",
                                                     "train.weight_decay=0.01"])
    seen = first_update(monkeypatch)
    assert run(child).status == "finished"
    assert [(g["lr"], g["weight_decay"]) for g in seen["optimizer"]["param_groups"]] == [(2.5e-5, 0.01)]
    assert same_optimizer(seen["optimizer"], saved, but=("lr", "weight_decay")) and saved["state"]
    forked = load_experiment("az/t+lr")
    assert [m["learning_rate"] for m in forked.metrics()] == [2.5e-5, 2.5e-5]
    final = torch.load(forked.path / "trainer_state.pt", weights_only=False)["optimizer"]
    assert [(g["lr"], g["weight_decay"]) for g in final["param_groups"]] == [(2.5e-5, 0.01)]
    assert [m["learning_rate"] for m in parent.metrics()] == [TRAIN["learning_rate"]]


# ---------------------------------------------------------------- several games ending in one step


def test_the_rows_of_a_game_are_dropped_when_another_game_of_its_env_ended_in_the_same_step():
    """The VecEnv plays on after a game ends until a seat has a choice, so a game without one ends
    in the same step and the step's rewards hold both games' winners (the 2026-12-01 audit, 3.5).
    _finish counts the env's finished games (as _last_outcome does for the outcome labels): one
    game, and its rows are filed with the step's winner; more, and they are dropped and counted,
    not labelled with whichever seat comes first. Real self-play on a standard map never has
    two (asserted here on short games)."""
    play, replay, _ = selfplay()
    assert not play.outcome and play.finished.tolist() == [0, 0, 0, 0]
    rng, stats = np.random.default_rng(1), {"leaves": 0.0, "full": 0.0, "depth": 0.0, "max_depth": 0.0}
    for step in range(60):
        play.step(0, step, rng, replay, stats)
    assert play.games > 0 and play.finished.sum() == play.games and play.unattributed == 0
    assert [int(play.vec.last_outcome(env)["games"]) for env in range(4)] == play.finished.tolist()

    class Counting:
        """The VecEnv, with env 0's count of finished games set by the test."""

        def __init__(self, vec):
            self.vec, self.games = vec, 0

        def __getattr__(self, name):
            return getattr(self.vec, name)

        def last_outcome(self, env):
            return {**self.vec.last_outcome(env), "games": self.games} if env == 0 else self.vec.last_outcome(env)

    play.vec = vec = Counting(play.vec)
    b = play.buffers
    obs = b["observations"][0].astype(np.float16)

    def end(games_ended: int, rewards: list[float]) -> None:
        """Env 0's step: ``games_ended`` games over, with two rows of the first one pending."""
        b["terminals"][:] = 0
        b["terminals"][:2] = 1
        b["rewards"][:2] = rewards
        play.pending[0] = [_Pending(obs, None, seat, 2, 0, None, 0.0) for seat in (0, 1)]
        vec.games = int(play.finished[0]) + games_ended
        play._finish(replay)

    size, games = replay.size, play.games
    end(2, [1.0, 1.0])  # two games, a winner each: which won the first is not in the step
    assert replay.size == size and play.unattributed == 1 and play.pending[0] == [] and play.games == games + 1
    assert play.finished[0] == vec.games
    end(2, [0.0, 1.0])  # nor here: seat 1 may have won the second, and the first been cut
    assert replay.size == size and play.unattributed == 2
    end(1, [0.0, 1.0])  # one game: seat 1 won it
    assert replay.size == size + 2 and play.unattributed == 2
    assert replay.value[size:size + 2].tolist() == [[0.0, 1.0], [1.0, 0.0]]  # seat-relative: own slot first
    end(1, [0.0, 0.0])  # one game, cut at the turn limit: shared
    assert replay.size == size + 4 and replay.value[size + 2:size + 4].tolist() == [[0.5, 0.5], [0.5, 0.5]]


# ---------------------------------------------------------------- weight_decay_matrices_only


def by_parameter(model, optimizer) -> dict[str, dict]:
    """An optimizer's state per parameter name."""
    return {name: optimizer.state[parameter] for name, parameter in model.named_parameters()
            if parameter in optimizer.state}


def test_unset_the_optimizer_is_the_one_group_adamw_of_every_earlier_run():
    """Without weight_decay_matrices_only (or with it false) build_optimizer is the call the trainer
    made before the key: one group of model.parameters() in their order, every option the same."""
    from catanrl.train.alphazero import build_optimizer

    model = selfplay()[2]
    train = {**TRAIN, "learning_rate": 3e-4, "weight_decay": 0.02}
    before = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.02)
    for options in (train, {**train, "weight_decay_matrices_only": False}):
        built = build_optimizer(model, options)
        assert type(built) is torch.optim.AdamW and built.state_dict() == before.state_dict()
        (group,) = built.param_groups
        assert all(a is b for a, b in zip(group["params"], model.parameters(), strict=True))
        assert (group["lr"], group["weight_decay"]) == (3e-4, 0.02)


def test_matrices_only_decays_the_parameters_of_two_or_more_dimensions():
    """With the key: two groups, the weight matrices at weight_decay and everything else (biases,
    LayerNorm weights and biases, the policy head's nobody vector) at none, every parameter in
    exactly one, both at the learning rate. A step on zero gradients (Adam moves nothing, so only
    the decay acts) shrinks the matrices by 1 - lr * weight_decay and leaves the rest to the
    bit; the one-group optimizer shrinks all of them."""
    from catanrl.train.alphazero import build_optimizer

    model = selfplay()[2]
    train = {**TRAIN, "learning_rate": 0.5, "weight_decay": 0.1, "weight_decay_matrices_only": True}
    grouped = build_optimizer(model, train)
    decayed, plain = grouped.param_groups
    assert (decayed["lr"], decayed["weight_decay"], plain["lr"], plain["weight_decay"]) == (0.5, 0.1, 0.5, 0.0)
    names = {id(p): name for name, p in model.named_parameters()}
    assert all(p.ndim >= 2 for p in decayed["params"]) and all(p.ndim < 2 for p in plain["params"])
    assert sorted(names[id(p)] for g in grouped.param_groups for p in g["params"]) == sorted(names.values())
    assert len(decayed["params"]) + len(plain["params"]) == len(names)  # each once
    undecayed = {names[id(p)] for p in plain["params"]}
    assert any(name.endswith(".bias") for name in undecayed)
    norms = {f"{module}.{part}" for module, m in model.named_modules() if isinstance(m, torch.nn.LayerNorm)
             for part in ("weight", "bias")}
    assert norms and norms <= undecayed
    assert {name for name in names.values() if name.endswith("nobody")} <= undecayed
    assert not any(name.endswith(".bias") for name in set(names.values()) - undecayed)

    with torch.no_grad():  # off zero, so a decay shows on every parameter
        for parameter in model.parameters():
            parameter.add_(1.0)
    start = {name: p.detach().clone() for name, p in model.named_parameters()}
    for name, optimizer in (("grouped", grouped), ("one", build_optimizer(model, {**train,
                                                                                 "weight_decay_matrices_only": False}))):
        with torch.no_grad():
            for key, parameter in model.named_parameters():
                parameter.copy_(start[key])
                parameter.grad = torch.zeros_like(parameter)
        optimizer.step()
        for key, parameter in model.named_parameters():
            shrunk = name == "one" or parameter.ndim >= 2
            expected = start[key] * (1.0 - 0.5 * 0.1) if shrunk else start[key]
            assert torch.allclose(parameter, expected, rtol=1e-6, atol=0.0), (name, key)
            assert shrunk or torch.equal(parameter, start[key])


def test_a_stored_state_of_the_other_grouping_is_re_indexed_and_keeps_every_moment():
    """load_optimizer_state: a one-group state (every run before the key) into the two-group
    optimizer and back gives each parameter its own step count and moments (AdamW keeps them per
    parameter); a state with the optimizer's own grouping loads as torch loads it; one of another
    network's sizes is refused with a message that names the key."""
    from catanrl.train.alphazero import build_optimizer, load_optimizer_state, set_optimizer_options

    model = selfplay()[2]
    train = {**TRAIN, "learning_rate": 1e-3, "weight_decay": 0.01}
    on = {**train, "weight_decay_matrices_only": True}
    one = build_optimizer(model, train)
    generator = torch.Generator().manual_seed(0)
    for _ in range(3):
        for parameter in model.parameters():
            parameter.grad = torch.randn(parameter.shape, generator=generator)
        one.step()
    stored = copy.deepcopy(one.state_dict())
    assert len(stored["param_groups"]) == 1 and len(stored["state"]) == len(list(model.parameters()))

    def same(a, b) -> bool:
        return a.keys() == b.keys() and all(
            x.keys() == b[k].keys() and all(torch.equal(torch.as_tensor(x[f]), torch.as_tensor(b[k][f])) for f in x)
            for k, x in a.items())

    two = build_optimizer(model, on)
    with pytest.raises(ValueError):  # what torch alone does with it
        build_optimizer(model, on).load_state_dict(stored)
    load_optimizer_state(two, stored, model)
    assert same(by_parameter(model, two), by_parameter(model, one))
    assert all(int(entry["step"]) == 3 for entry in by_parameter(model, two).values())
    assert [(g["lr"], g["weight_decay"]) for g in two.param_groups] == [(1e-3, 0.01), (1e-3, 0.0)]
    set_optimizer_options(two, {**on, "learning_rate": 2e-3, "weight_decay": 0.05})
    assert [(g["lr"], g["weight_decay"]) for g in two.param_groups] == [(2e-3, 0.05), (2e-3, 0.0)]
    # the regrouped optimizer takes the very steps the one-group one takes, but for the decay of the vectors:
    # with no decay at all the two are one optimizer
    weights = {name: p.detach().clone() for name, p in model.named_parameters()}
    grads = [torch.randn(p.shape, generator=generator) for p in model.parameters()]
    results = []
    for optimizer in (one, two):
        set_optimizer_options(optimizer, {**train, "weight_decay": 0.0})
        with torch.no_grad():
            for (name, parameter), grad in zip(model.named_parameters(), grads, strict=True):
                parameter.copy_(weights[name])
                parameter.grad = grad.clone()
        optimizer.step()
        results.append({name: p.detach().clone() for name, p in model.named_parameters()})
    assert all(torch.equal(results[0][name], results[1][name]) for name in weights)
    assert any(not torch.equal(results[0][name], weights[name]) for name in weights)
    # two groups back into one (a fork that drops the key), and the same grouping as torch loads it
    grouped_state = copy.deepcopy(two.state_dict())
    back = build_optimizer(model, train)
    load_optimizer_state(back, grouped_state, model)
    assert same(by_parameter(model, back), by_parameter(model, two))
    again = build_optimizer(model, on)
    load_optimizer_state(again, grouped_state, model)
    assert same(by_parameter(model, again), by_parameter(model, two))
    assert again.state_dict()["param_groups"] == grouped_state["param_groups"]  # its options too, as torch loads
    # another network's state
    other = torch.nn.Linear(3, 2)
    with pytest.raises(RuntimeError, match="weight_decay_matrices_only"):
        load_optimizer_state(build_optimizer(other, on), stored, other)
    with pytest.raises(RuntimeError, match="one parameter group or two"):
        load_optimizer_state(build_optimizer(model, on), {"state": {}, "param_groups": [{"params": []}] * 3}, model)


def test_the_decay_key_is_optional_and_a_parent_without_it_is_forked_into_a_run_with_it(monkeypatch):
    """Unset, the key leaves configs and hashes as they were. A run with it stores a two-group
    state; a fork that sets it on a parent without it starts from the parent's
    moments, regrouped, at its own weight decay on the matrices and none on the rest."""
    assert TRAIN_OPTIONAL["alphazero"] == ALPHAZERO_OPTIONAL and ALPHAZERO_OPTIONAL["weight_decay_matrices_only"] is False
    plain = variant("plain")
    assert "weight_decay_matrices_only" not in plain.config["train"]
    unset = variant("plain", weight_decay_matrices_only=False)
    assert unset.config_hash == plain.config_hash and unset.config["train"] == plain.config["train"]
    assert load_plan("az-2p-kata").variants[0].config_hash == "2e3b1866f7a37e4a"  # from before the key
    on = variant("on", weight_decay_matrices_only=True)
    assert on.config["train"]["weight_decay_matrices_only"] is True and on.config_hash != plain.config_hash
    with pytest.raises(ConfigError, match="expected bool"):
        variant("plain", weight_decay_matrices_only="yes")
    with pytest.raises(ValueError, match="true or false"):
        check_train({**TRAIN, "weight_decay_matrices_only": 1})

    # a run with the key: two groups in its state
    assert run(variant("on", iterations=1, weight_decay_matrices_only=True)).status == "finished"
    stored = torch.load(load_experiment("az/on").path / "trainer_state.pt", weights_only=False)["optimizer"]
    assert [g["weight_decay"] for g in stored["param_groups"]] == [TRAIN["weight_decay"], 0.0] and stored["state"]
    # a fork of a parent without the key, with it
    assert run(variant(iterations=1)).status == "finished"
    parent = torch.load(load_experiment("az/t").path / "trainer_state.pt", weights_only=False)
    assert len(parent["optimizer"]["param_groups"]) == 1
    child = runs.fork("az/t", as_="t+decay", overrides=["train.iterations=2", "train.weight_decay=0.01",
                                                        "train.weight_decay_matrices_only=true"])
    assert child.config["train"]["weight_decay_matrices_only"] is True
    seen = first_update(monkeypatch)
    assert run(child).status == "finished"
    first = seen["optimizer"]
    assert [(g["lr"], g["weight_decay"]) for g in first["param_groups"]] == [(TRAIN["learning_rate"], 0.01),
                                                                            (TRAIN["learning_rate"], 0.0)]
    model = build_policy_model(child.config, plan_env(child.config["env"], pool_seed=1).dims)
    dims = [p.ndim for p in model.parameters()]
    order = [i for i, d in enumerate(dims) if d >= 2] + [i for i, d in enumerate(dims) if d < 2]
    assert [len(g["params"]) for g in first["param_groups"]] == [sum(d >= 2 for d in dims), sum(d < 2 for d in dims)]
    assert len(first["state"]) == len(parent["optimizer"]["state"]) == len(dims)
    for index, position in enumerate(order):  # the fork's entry of a parameter is the parent's
        mine, theirs = first["state"][index], parent["optimizer"]["state"][position]
        assert mine.keys() == theirs.keys() and all(
            torch.equal(torch.as_tensor(mine[k]), torch.as_tensor(theirs[k])) for k in mine)
        assert tuple(mine["exp_avg"].shape) == tuple(list(model.parameters())[position].shape)
    final = torch.load(load_experiment("az/t+decay").path / "trainer_state.pt", weights_only=False)
    assert final["epoch"] == 2 and [g["weight_decay"] for g in final["optimizer"]["param_groups"]] == [0.01, 0.0]


def test_a_run_with_the_decay_key_resumes_from_its_own_two_group_state(monkeypatch):
    """A resume of a run with the key restores its two-group optimizer as it was saved, bit for
    bit, and goes on."""
    v = variant("on", iterations=2, weight_decay_matrices_only=True)
    real = RunWriter.should_stop

    def stop_each_iteration(self):
        if len(canon.read_jsonl(self.path / "metrics.jsonl")) >= self.launch + 1:
            self.stop_reason = "interrupted"
            return True
        return real(self)

    monkeypatch.setattr(RunWriter, "should_stop", stop_each_iteration)
    assert run(v).status == "interrupted"
    path = load_experiment("az/on").path
    saved = torch.load(path / "trainer_state.pt", weights_only=False)["optimizer"]
    assert len(saved["param_groups"]) == 2 and saved["state"]
    seen = first_update(monkeypatch)
    assert run(v).status == "finished"
    assert same_optimizer(seen["optimizer"], saved)
    assert torch.load(path / "trainer_state.pt", weights_only=False)["epoch"] == 2


def test_a_fork_may_play_a_larger_map_pool_and_its_resumes_keep_it(monkeypatch):
    """The parent's state names the parent's pool. A fork that sets its scenarios starts from that
    state on its own pool (map j keeps its seed, so a larger pool holds the parent's boards), and
    stores the pool at its first commit: a later launch on yet another pool is refused."""
    import catanrl.train.alphazero as az
    from catanrl.seeding import derive_seed

    assert run(variant(iterations=1)).status == "finished"
    parent = load_experiment("az/t")
    child = runs.fork("az/t", as_="t+maps", overrides=[
        "train.iterations=3", "env.scenarios=[{game: base-2p, maps: 8, turn_limit: 8}]"])
    real = RunWriter.should_stop

    def stop_after_one(self):
        if len(canon.read_jsonl(self.path / "metrics.jsonl")) >= 1:
            self.stop_reason = "interrupted"
            return True
        return real(self)

    monkeypatch.setattr(RunWriter, "should_stop", stop_after_one)
    assert run(child).status == "interrupted"
    forked = load_experiment("az/t+maps")
    pools = [plan_env(v.config["env"], pool_seed=derive_seed(3, "map_pool")).pool for v in (parent, forked)]
    assert pools[1]["scenarios"][0]["maps"][:4] == pools[0]["scenarios"][0]["maps"]
    assert [m["map_pool"] for m in parent.metrics()] == [pools[0]["hash"]]
    assert [m["map_pool"] for m in forked.metrics()] == [pools[1]["hash"]] and pools[0]["hash"] != pools[1]["hash"]
    state = torch.load(forked.path / "trainer_state.pt", weights_only=False)
    assert state["map_pool"] == pools[1]["hash"] and not az.parents_state(child.config, state)
    with RunWriter.open(child, argv=["test"]) as writer, pytest.raises(RuntimeError, match="map pool"):
        train_alphazero(SimpleNamespace(config={**child.config, "env": parent.config["env"]}), writer)


def test_a_resume_keeps_its_optimizer_and_takes_a_changed_learning_rate(monkeypatch):
    """A resume under the run's own config restores the optimizer as it was saved, bit for bit.
    The launch paths refuse a resume under another config (check_stored); handed one all the
    same, the trainer learns at that config's rate."""
    v = variant(iterations=3)
    real = RunWriter.should_stop

    def stop_each_iteration(self):
        if len(canon.read_jsonl(self.path / "metrics.jsonl")) >= self.launch + 1:
            self.stop_reason = "interrupted"
            return True
        return real(self)

    monkeypatch.setattr(RunWriter, "should_stop", stop_each_iteration)
    assert run(v).status == "interrupted"
    path = load_experiment("az/t").path
    saved = torch.load(path / "trainer_state.pt", weights_only=False)["optimizer"]
    seen = first_update(monkeypatch)
    assert run(v).status == "interrupted"
    assert same_optimizer(seen["optimizer"], saved) and saved["state"]
    seen.clear()
    saved = torch.load(path / "trainer_state.pt", weights_only=False)["optimizer"]
    slower = {**v.config, "train": {**v.config["train"], "learning_rate": 1e-5}}
    with RunWriter.open(v, argv=["test"]) as writer:
        train_alphazero(SimpleNamespace(config=slower), writer)
    assert writer.status == "finished"
    assert [g["lr"] for g in seen["optimizer"]["param_groups"]] == [1e-5]
    assert same_optimizer(seen["optimizer"], saved, but=("lr",))
    assert [m["learning_rate"] for m in load_experiment("az/t").metrics()] == [TRAIN["learning_rate"]] * 2 + [1e-5]


@pytest.mark.train
def test_self_play_and_learning_are_deterministic():
    shas = []
    for name in ("a", "b"):
        run(variant(name))
        shas.append([c.weights_sha256 for c in load_experiment(f"az/{name}").checkpoints()])
    assert shas[0] == shas[1]
    run(variant("c", seed=4))
    assert load_experiment("az/c").checkpoints()[-1].weights_sha256 != shas[0][-1]


# ---------------------------------------------------------------- leaves per round, recorded moves, kernels


@pytest.mark.train
def test_the_defaults_train_the_weights_from_before_the_keys():
    """pending, fast_pending, record_fast and kernels at their defaults: the checkpoints this tiny
    run wrote before the keys existed (main e57b88a; they move with the torch build)."""
    run(variant())
    shas = [c.weights_sha256[:12] for c in load_experiment("az/t").checkpoints()]
    assert shas == ["4bd9521fd942", "337abc40ae6b", "2bfb0524faff"]


def test_record_fast_false_stores_only_the_full_searches():
    play, replay, _ = selfplay(full_search_prob=0.5, record_fast=False)
    stats = {"leaves": 0.0, "full": 0.0, "depth": 0.0, "max_depth": 0.0}
    rng = np.random.default_rng(0)
    for step in range(60):
        play.step(0, step, rng, replay, stats)
    waiting = [r for rows in play.pending for r in rows]
    assert 0 < replay.size and replay.added + len(waiting) == stats["full"] < play.decisions  # every move counts
    assert play.games > 0 and replay.has_policy[: replay.size].all() and all(r.policy is not None for r in waiting)
    assert np.allclose(replay.policy[: replay.size].astype(np.float32).sum(1), 1.0, atol=2e-3)


def recorded(play, replay) -> tuple[int, int]:
    """The decisions stored so far, in the replay or waiting for their game's end: with a policy
    target, and without."""
    waiting = [r for rows in play.pending for r in rows]
    full = sum(r.policy is not None for r in waiting) + (int(replay.has_policy[: replay.size].sum()) if replay.size else 0)
    return full, replay.added + len(waiting) - full


@pytest.mark.parametrize("record_fast", [True, False])
def test_record_fast_prob_at_one_draws_nothing(record_fast):
    play, replay, _ = selfplay(full_search_prob=0.5, record_fast=record_fast, record_fast_prob=1.0)
    stats = {"leaves": 0.0, "full": 0.0, "depth": 0.0, "max_depth": 0.0}
    rng, twin = np.random.default_rng(0), np.random.default_rng(0)
    for step in range(40):
        twin.random(int(play.buffers["acting"].sum()))  # the full-search draws, the step's only ones
        play.step(0, step, rng, replay, stats)
    assert rng.random() == twin.random()
    fast = play.decisions - stats["full"] if record_fast else 0  # every fast search, or none
    assert recorded(play, replay) == (stats["full"], fast) and stats["recorded_fast"] == fast
    assert 0 < stats["full"] < play.decisions


def test_record_fast_prob_stores_that_share_of_the_fast_searches():
    """Each fast-searched move is stored with probability record_fast_prob, by a second draw per
    acting row from the step's generator; the full searches all are, as before."""
    play, replay, _ = selfplay(full_search_prob=0.5, record_fast_prob=0.25)
    stats = {"leaves": 0.0, "full": 0.0, "depth": 0.0, "max_depth": 0.0}
    rng, twin = np.random.default_rng(0), np.random.default_rng(0)
    want = np.zeros(2, np.int64)
    for step in range(150):
        acting = int(play.buffers["acting"].sum())
        full, kept = twin.random(acting) < 0.5, twin.random(acting) < 0.25
        want += (full.sum(), (kept & ~full).sum())
        play.step(0, step, rng, replay, stats)
        assert recorded(play, replay) == tuple(want)
    assert rng.random() == twin.random()
    assert (stats["full"], stats["recorded_fast"]) == tuple(want) and play.games > 0
    fast = play.decisions - stats["full"]
    assert fast > 200 and 0.17 < stats["recorded_fast"] / fast < 0.33  # 0.25 +- 3 sd of 200 draws
    has = replay.has_policy[: replay.size]
    assert has.any() and not has.all() and not replay.policy[: replay.size][~has].any()  # value-only rows, as ever


def test_record_fast_prob_is_optional_hashed_and_checked():
    """Absent from ALPHAZERO_KEYS and alphazero.yaml, so configs without it hash as before it
    existed (az-2p-kata's pinned hash); in (0, 1], and below 1 only with record_fast: true."""
    assert "record_fast_prob" not in ALPHAZERO_KEYS and ALPHAZERO_OPTIONAL["record_fast_prob"] == 1.0
    assert "record_fast_prob" not in check_train(ALPHAZERO_KEYS)
    assert check_train({**TRAIN, "record_fast_prob": 0.25})["record_fast_prob"] == 0.25
    for bad in (0.0, -0.5, 1.5, True, "0.25", None):
        with pytest.raises(ValueError, match=r"record_fast_prob is .* in \(0, 1\]"):
            check_train({**TRAIN, "record_fast_prob": bad})
    with pytest.raises(ValueError, match="record_fast: false stores none"):
        check_train({**TRAIN, "record_fast": False, "record_fast_prob": 0.25})
    assert check_train({**TRAIN, "record_fast": False, "record_fast_prob": 1.0})["record_fast"] is False
    plain = variant("plain")
    assert "record_fast_prob" not in plain.config["train"]
    for unset in ({"record_fast_prob": 1.0}, {"record_fast_prob": 1}, {"record_fast_prob": None},
                  {"record_fast": True, "record_fast_prob": 1.0}):
        same = variant("plain", **unset)
        assert same.config_hash == plain.config_hash and same.config["train"] == plain.config["train"]
    assert variant("plain", record_fast=False, record_fast_prob=1.0).config["train"]["record_fast"] is False
    thinned = variant("plain", record_fast_prob=0.25)
    assert thinned.config["train"]["record_fast_prob"] == 0.25 and thinned.config_hash != plain.config_hash
    for bad, match in (({"record_fast_prob": 0.0}, r"in \(0, 1\]"), ({"record_fast_prob": 1.01}, r"in \(0, 1\]"),
                       ({"record_fast_prob": "0.25"}, r"in \(0, 1\]"),
                       ({"record_fast": False, "record_fast_prob": 0.25}, "record_fast: false stores none"),
                       ({"record_fast_probs": 0.25}, "record_fast_prob")):
        with pytest.raises(ConfigError, match=match):
            variant(**bad)
    assert load_plan("az-2p-kata").variants[0].config_hash == "2e3b1866f7a37e4a"


@pytest.mark.train
def test_a_run_that_thins_its_fast_rows_logs_them_and_resumes(monkeypatch):
    """record_fast_prob in a run: the rows it logs are the rows it stores, the learner's share of
    policy rows rises with it, and a stopped run goes on with the draws of the uninterrupted one
    (they come from the iteration's generator; the games under way at the stop are lost as ever)."""
    run(variant("whole", iterations=3, record_fast_prob=0.25))
    real = RunWriter.should_stop

    def stop_each_iteration(self):
        if len(canon.read_jsonl(self.path / "metrics.jsonl")) >= self.launch + 1:
            self.stop_reason = "interrupted"
            return True
        return real(self)

    monkeypatch.setattr(RunWriter, "should_stop", stop_each_iteration)
    for name in ("cut", "again"):
        statuses = [run(variant(name, iterations=3, record_fast_prob=0.25)).status for _ in range(3)]
        assert statuses == ["interrupted", "interrupted", "finished"]
    whole, cut, again = (load_experiment(f"az/{name}") for name in ("whole", "cut", "again"))
    shas = [[c.weights_sha256 for c in r.checkpoints()] for r in (whole, cut, again)]
    assert shas[1] == shas[2] and shas[0][:2] == shas[1][:2]  # a resume is reproducible
    keys = ("selfplay/recorded_full", "selfplay/recorded_fast")
    counts = [[tuple(m[k] for k in keys) for m in r.metrics()] for r in (whole, cut, again)]
    assert counts[0] == counts[1] == counts[2] and [m["launch"] for m in cut.metrics()] == [0, 1, 2]
    full, fast = np.array(counts[0]).sum(0)
    decisions = whole.metrics()[-1]["decisions"]
    assert 0.1 < fast / (decisions - full) < 0.4 and fast > 0
    state = torch.load(whole.path / "trainer_state.pt", weights_only=False)["replay"]
    assert state["added"] <= full + fast and int(state["has_policy"][: state["size"]].sum()) <= full
    assert all(0.6 < m["train/policy_rows"] <= 1.0 for m in whole.metrics())  # about 0.5 / (0.5 + 0.5 * 0.25)
    run(variant("all", iterations=1))
    assert load_experiment("az/all").metrics()[0]["train/policy_rows"] < 0.75  # about 0.5 with every fast row


@pytest.mark.train
def test_a_run_that_records_only_full_searches_learns_and_logs(capsys):
    run(variant(record_fast=False))
    run_ = load_experiment("az/t")
    state = torch.load(run_.path / "trainer_state.pt", weights_only=False)
    last = run_.metrics()[-1]
    assert state["replay"]["has_policy"].all() and 0 < last["positions"] == state["replay"]["added"] < last["decisions"]
    assert last["games"] > 0 and last["replay"] == state["replay"]["size"]
    assert "train/policy_loss" in last and "oos/value_bce" in last and "search/overrule" in last  # the monitors too
    assert last["selfplay/rounds"] == 5.0  # the root and 4 sims (the fast searches end after 3 rounds)
    line = [row for row in capsys.readouterr().out.splitlines() if row.startswith("az/t: iteration 2/2: ")]
    assert len(line) == 1 and f"{last['games']} games (+" in line[0] and f"{last['positions']} positions (+" in line[0]
    assert all(part in line[0] for part in (" games/h, ", " leaves/s, ", " s, ETA 0.0 h"))


def test_pending_cuts_the_rounds_and_keeps_the_visit_counts():
    """One leaf a search per round: the root, then ``sims`` rounds. With ``pending`` leaves a round
    the same visits take a fraction of the rounds, the target is still the visit distribution and
    nothing is left in flight."""
    rounds = {}
    for pending in (1, 8):
        play = selfplay(root="puct", sims=48, pending=pending, fast_pending=pending)[0]
        assert play.full_pool.config.max_pending == play.fast_pool.config.max_pending == pending
        b, pool = play.buffers, play.full_pool
        acting = np.flatnonzero(b["acting"])
        sids = [pool.add(play.vec.game(int(b["env_index"][row])), seed=int(row)) for row in acting]
        evaluator = Rounds(play.evaluator)
        run_pools([pool], evaluator, batch_rows=[len(sids) * pending])
        rounds[pending] = evaluator.count
        assert pool.pending == 0
        for sid in sids:
            visits = np.asarray(pool.visits(sid), np.float64)
            assert visits.sum() == 48 and visits[pool.select(sid, 0.0)] == visits.max()
            assert np.allclose(pool.policy_target(sid), visits / 48, atol=1e-6)
    assert rounds[1] == 49 and rounds[8] <= 12
    play, replay, _ = selfplay(sims=48, fast_sims=12, pending=8, fast_pending=4)
    stats = {"leaves": 0.0, "full": 0.0, "depth": 0.0, "max_depth": 0.0}
    play.step(0, 0, np.random.default_rng(0), replay, stats)  # both pools, a call of the evaluator per round
    assert stats["rounds"] <= 12 and stats["leaves"] >= 13 * play.decisions


def test_fast_searches_get_no_dirichlet_noise():
    play = selfplay(root="puct", dirichlet_noise=True)[0]
    assert play.full_pool.config.dirichlet_alpha > 0 and play.fast_pool.config.dirichlet_alpha == 0
    quiet = selfplay(root="puct", dirichlet_noise=False)[0]
    assert quiet.full_pool.config.dirichlet_alpha == 0 and repr(quiet.fast_pool.config) == repr(play.fast_pool.config)


class Copies(BatchEvaluator):
    """The fused kernels' contract on the CPU: built from a copy of the weights (FusedGraph's
    buffers), so it evaluates the weights of the moment it was built."""

    def __init__(self, model, *, kernels, **kwargs):
        super().__init__(copy.deepcopy(model) if kernels != "torch" else model, **kwargs)


def test_fused_kernels_follow_the_weights(monkeypatch):
    """The evaluator is rebuilt after every learn(): self-play searches with the weights the
    module has (the same run as ``kernels: torch``). Left on its first weights, the check before
    the next iteration's self-play stops the run."""
    import catanrl.train.alphazero as az

    monkeypatch.setattr(az, "BatchEvaluator", Copies)
    run(variant("torch"))
    run(variant("fused", kernels="fused"))
    shas = [[c.weights_sha256 for c in load_experiment(f"az/{name}").checkpoints()] for name in ("torch", "fused")]
    assert shas[0] == shas[1] and len(set(shas[0])) == 3
    monkeypatch.setattr(az.SelfPlay, "refresh", lambda self: None)
    with pytest.raises(RuntimeError, match="stale"):
        run(variant("stale", kernels="fused", learning_rate=0.01))


def test_half_kernels_follow_the_weights_too(monkeypatch):
    """``kernels: fused16`` is rebuilt and checked as fused is. (Copies evaluates in float32, so
    this run is the torch one; the half kernels' own rounding is test_graph_kernels.py's.)"""
    import catanrl.train.alphazero as az

    monkeypatch.setattr(az, "BatchEvaluator", Copies)
    run(variant("torch"))
    run(variant("fused16", kernels="fused16"))
    shas = [[c.weights_sha256 for c in load_experiment(f"az/{name}").checkpoints()] for name in ("torch", "fused16")]
    assert shas[0] == shas[1] and len(set(shas[0])) == 3
    monkeypatch.setattr(az.SelfPlay, "refresh", lambda self: None)
    with pytest.raises(RuntimeError, match="kernels: fused16: .* stale"):
        run(variant("stale", kernels="fused16", learning_rate=0.01))


class Off:
    """An evaluator whose float32 values are ``stale`` away from the module's, its own a further ``rounding``."""

    def __init__(self, model, stale, rounding):
        self.model, self.stale, self.rounding = model, stale, rounding

    def exact(self, obs):
        with torch.inference_mode():
            return None, self.model(torch.from_numpy(obs))[1].float().numpy() + self.stale

    def __call__(self, obs):
        return None, self.exact(obs)[1] + self.rounding


def test_the_check_tells_half_rounding_from_stale_weights(monkeypatch):
    """fused16's check: the float32 values on the evaluator's copies (exact) within 1e-4 of the
    module's, as fused's; the half values within 1e-2 (rounding moves them by about 1e-3)."""
    import catanrl.train.alphazero as az

    monkeypatch.setattr(az, "BatchEvaluator", Copies)
    play, _, model = selfplay(kernels="fused16")
    assert play.buffers["acting"].any()
    play.check_kernels()
    for stale, rounding, match in ((0.0, 1.5e-3, None), (2e-4, 0.0, "kernels: fused16: .* stale"),
                                   (0.0, 2e-2, "half-precision values")):
        play.evaluator = Off(model, stale, rounding)
        if match is None:
            play.check_kernels()
        else:
            with pytest.raises(RuntimeError, match=match):
                play.check_kernels()
    fused = selfplay(kernels="fused")[0]
    fused.evaluator = Off(model, 0.0, 1.5e-3)  # fused's own values: within 1e-4
    with pytest.raises(RuntimeError, match="kernels: fused: .* stale"):
        fused.check_kernels()


# ---------------------------------------------------------------- monitors


@pytest.mark.parametrize("target", [{}, {"policy_target": "gumbel", "target_c_scale": 0.01},
                                    {"policy_target": "pruned", "root": "puct", "sims": 16}],
                         ids=["engine", "gumbel", "pruned"])
def test_monitors_are_logging_only(target):
    """With and without the monitors: the same replay rows and targets, weights, optimizer,
    RNG and logged training values, bit for bit; with a rebuilt or pruned target too, whose
    monitors also read the searches' own targets."""
    run(variant("on", **target))
    run(variant("off", **target), monitors=False)
    on, off = load_experiment("az/on"), load_experiment("az/off")
    a = torch.load(on.path / "trainer_state.pt", weights_only=False)
    b = torch.load(off.path / "trainer_state.pt", weights_only=False)
    assert "monitors" in a and "monitors" not in b
    assert a["replay"]["size"] > 0 and a["replay"]["added"] == b["replay"]["added"]
    for key in ("obs", "policy", "has_policy", "value", "present"):
        assert torch.equal(a["replay"][key], b["replay"][key])
    assert all(torch.equal(value, b["model"][key]) for key, value in a["model"].items())
    for param, state in a["optimizer"]["state"].items():
        assert all(torch.equal(torch.as_tensor(v), torch.as_tensor(b["optimizer"]["state"][param][k]))
                   for k, v in state.items())
    assert torch.equal(a["rng"]["torch"], b["rng"]["torch"]) and a["rng"]["python"] == b["rng"]["python"]
    assert [c.weights_sha256 for c in on.checkpoints()] == [c.weights_sha256 for c in off.checkpoints()]
    added = ("oos/", "search/overrule", "search/target_entropy", "search/net_entropy", "search/kl_target_net",
             "target/", "drift/", "units/", "throughput/", "selfplay/decisions_per_s", "selfplay/leaves_per_s",
             "selfplay/games_per_hour")
    for x, y in zip(on.metrics(), off.metrics(), strict=True):
        assert "train/policy_loss" in x and "drift/kl_init" in x and "search/overrule" in x
        assert "units/dead_policy" in x  # every checkpoint (here every iteration): catanrl.train.revive
        assert ("target/entropy" in x) == ("target/kl_net" in x) == bool(target)
        assert ("target/pruned" in x) == (target.get("policy_target") == "pruned")
        assert {k: v for k, v in x.items() if not k.startswith(added)} == {
            k: v for k, v in y.items() if not k.startswith(added)}


def test_the_value_health_reads_only_the_newest_rows_out_of_sample():
    play, filled, model = selfplay()
    rng = np.random.default_rng(0)
    stats = {"leaves": 0.0, "full": 0.0, "depth": 0.0, "max_depth": 0.0}
    for step in range(40):
        play.step(0, step, rng, filled, stats)
    assert filled.size >= 30
    replay = ReplayBuffer(25, play.vec.observation_size, play.vec.action_size, play.players)
    obs = filled.obs[:30]
    present = np.ones((30, 2), np.float32)
    old = np.ones((18, 2), np.float32)                     # seat-sums of 2: wrong if read
    new = np.eye(2, dtype=np.float32)[np.arange(12) % 2]   # winners alternate
    replay.add(obs[:18], np.zeros((18, replay.shapes[1])), np.zeros(18, bool), old, present[:18])
    replay.add(obs[18:], np.zeros((12, replay.shapes[1])), np.zeros(12, bool), new, present[18:])  # wraps around
    monitors = Monitors(model, device="cpu", rows=5)
    logs = monitors.before_learn(replay, 12)
    with torch.no_grad():
        logits = model.value_logits(torch.from_numpy(obs[18:].astype(np.float32)))[0]
    target = torch.from_numpy(new)
    p = torch.sigmoid(logits)
    assert logs["oos/rows"] == 12 and logs["oos/target_sum_2p"] == 1.0
    assert logs["oos/value_bce"] == pytest.approx(float(F.binary_cross_entropy_with_logits(logits, target)), rel=1e-5)
    assert logs["oos/value_brier"] == pytest.approx(float(((p - target) ** 2).mean()), rel=1e-5)
    assert logs["oos/value_sum_2p"] == pytest.approx(float(p.sum(1).mean()), rel=1e-5)
    assert logs["oos/sum_gap_2p"] == pytest.approx(abs(float(p.sum(1).mean()) - 1.0), rel=1e-4, abs=1e-6)
    assert not any(k.startswith("search/") for k in logs)  # no searches seen
    assert monitors.before_learn(replay, 0) == {}


def test_the_overrule_rate_compares_targets_with_the_raw_argmax():
    play, _, model = selfplay()
    b = play.buffers
    rows = b["observations"][np.flatnonzero(b["acting"])]
    rows = np.concatenate([rows, rows])
    n, mask = len(rows), slice(model.mask_offset, model.mask_offset + model.num_actions)
    with torch.no_grad():
        logp = F.log_softmax(model.policy_logits(torch.from_numpy(rows)).float(), dim=1)
    best = logp.argmax(1).numpy()
    second = logp.clone()
    second[torch.arange(n), best] = -1e30
    other = second.argmax(1).numpy()
    assert all(rows[i, mask][other[i]] > 0 for i in range(n))  # a legal alternative
    chosen = np.where(np.arange(n) < n // 2, best, other)  # the second half is overruled
    targets = np.zeros((n, model.num_actions), np.float16)
    targets[np.arange(n), chosen] = 1.0
    forced = rows[:1].copy()
    forced[0, mask] = 0
    forced[0, model.mask_offset + int(best[0])] = 1.0  # one legal action: left out
    forced_target = np.zeros((1, model.num_actions), np.float16)
    forced_target[0, int(other[0])] = 1.0
    monitors = Monitors(model, device="cpu", rows=3)
    monitors.searched(rows[: n // 2], targets[: n // 2])  # two steps
    monitors.searched(np.concatenate([rows[n // 2 :], forced]), np.concatenate([targets[n // 2 :], forced_target]))
    logs = monitors.before_learn(ReplayBuffer(5, rows.shape[1], model.num_actions, 2), 0)
    legal = logp > -1e8
    net_entropy = -(logp.exp() * torch.where(legal, logp, torch.zeros_like(logp))).sum(1).mean()
    assert logs["search/overrule_rows"] == n and logs["search/overrule"] == 0.5
    assert logs["search/target_entropy"] == pytest.approx(0.0, abs=1e-6)
    assert logs["search/net_entropy"] == pytest.approx(float(net_entropy), rel=1e-5)
    assert logs["search/kl_target_net"] == pytest.approx(float(-logp[torch.arange(n), chosen].mean()), rel=1e-5)
    assert not any(k.startswith("target/") for k in logs)
    # policy_target: gumbel hands the rebuilt targets too: target/* reads them, search/* still the searches'.
    rebuilt = np.zeros((n, model.num_actions), np.float16)
    rebuilt[np.arange(n), other] = 1.0
    both = Monitors(model, device="cpu", rows=3)
    both.searched(np.concatenate([rows, forced]), np.concatenate([targets, forced_target]),
                  np.concatenate([rebuilt, forced_target]))
    logged = both.before_learn(ReplayBuffer(5, rows.shape[1], model.num_actions, 2), 0)
    assert {k: v for k, v in logged.items() if k.startswith("search/")} == pytest.approx(logs, rel=1e-6)
    assert logged["target/overrule"] == 1.0 and logged["target/entropy"] == pytest.approx(0.0, abs=1e-6)
    assert logged["target/kl_net"] == pytest.approx(float(-logp[torch.arange(n), other].mean()), rel=1e-5)
    assert "target/pruned" not in logged
    # policy_target: pruned hands each search's pruned share too: target/pruned is their mean (forced rows left out).
    both.begin()
    shares = np.linspace(0.0, 0.5, n + 1)
    both.searched(np.concatenate([rows, forced]), np.concatenate([targets, forced_target]),
                  np.concatenate([rebuilt, forced_target]), shares)
    pruned = both.before_learn(ReplayBuffer(5, rows.shape[1], model.num_actions, 2), 0)
    assert pruned["target/pruned"] == pytest.approx(shares[:n].mean())
    assert {k: v for k, v in pruned.items() if k != "target/pruned"} == pytest.approx(logged, rel=1e-6)
    monitors.begin()
    assert monitors.before_learn(ReplayBuffer(5, rows.shape[1], model.num_actions, 2), 0) == {}
    both.begin()
    assert both.before_learn(ReplayBuffer(5, rows.shape[1], model.num_actions, 2), 0) == {}


def test_an_unchanged_network_has_not_drifted_and_the_probe_phases_read_the_rows():
    run(variant(min_replay=10**9))  # no update ever
    metrics = load_experiment("az/t").metrics()
    assert [m["drift/kl_init"] for m in metrics] == [0.0, 0.0]
    assert [m["drift/agree_init"] for m in metrics] == [1.0, 1.0]
    assert all(m["search/overrule_rows"] > 0 and 0.0 <= m["search/overrule"] <= 1.0 for m in metrics)
    assert any(m.get("oos/rows", 0) > 0 for m in metrics) and "train/policy_loss" not in metrics[-1]
    assert all(m["throughput/monitor_s"] > 0 for m in metrics)
    state = torch.load(load_experiment("az/t").path / "trainer_state.pt", weights_only=True)["monitors"]
    rows, init = state["probe_obs"].numpy().astype(np.float32), state["probe_init_logp"]
    assert 0 < len(rows) <= PROBE_ROWS and init.shape == (len(rows), 314) and metrics[0]["drift/rows"] == len(rows)
    plan = plan_env(ENV, pool_seed=1)
    names = np.array(cpp.GraphActionSpace(encoder_dims(plan.dims)).names())
    model = build_policy_model({"model": {"preset": "graph-tiny"}, "obs": {"level": "private"}}, plan.dims)
    legal = rows[:, model.mask_offset : model.mask_offset + model.num_actions] > 0
    assert np.all(legal.sum(1) > 1)  # non-forced decisions only
    phases = Monitors(model, device="cpu", rows=8)
    phases.restore(state)
    allowed = {"robber": ("ROBBER@",), "discard": ("DISCARD_",), "setup": ("SETTLEMENT@", "ROAD@"),
               "build": ("SETTLEMENT@", "CITY@", "ROAD@", "END_TURN", "BUY_", "PLAY_", "MARITIME_", "MONOPOLY_",
                         "YEAR_OF_PLENTY_")}
    for phase, prefixes in allowed.items():
        for row in np.flatnonzero(phases.phases[phase].numpy()):
            assert all(name.startswith(prefixes) for name in names[legal[row]]), (phase, names[legal[row]])
    assert phases.phases["setup"].any() and phases.phases["robber"].any() and phases.phases["build"].any()
    assert metrics[0]["drift/rows_setup"] == int(phases.phases["setup"].sum())


def test_the_drift_probe_is_fixed_for_the_run_and_survives_a_resume(monkeypatch):
    v = variant()
    real = RunWriter.should_stop

    def stop_after_one(self):
        if self.launch == 0 and len(canon.read_jsonl(self.path / "metrics.jsonl")) >= 1:
            self.stop_reason = "interrupted"
            return True
        return real(self)

    monkeypatch.setattr(RunWriter, "should_stop", stop_after_one)
    assert run(v).status == "interrupted"
    path = load_experiment("az/t").path
    saved = torch.load(path / "trainer_state.pt", weights_only=True)["monitors"]
    captures = []
    monkeypatch.setattr(Monitors, "capture", lambda self, *a, **k: captures.append(1))
    assert run(v).status == "finished" and not captures  # the resume restores, never redraws
    final = torch.load(path / "trainer_state.pt", weights_only=True)
    assert final["epoch"] == 2
    for key in ("probe_obs", "probe_init_logp"):
        assert torch.equal(final["monitors"][key], saved[key])
    metrics = load_experiment("az/t").metrics()
    assert [m["launch"] for m in metrics] == [0, 1]
    assert metrics[1]["drift/rows"] == metrics[0]["drift/rows"] == len(saved["probe_obs"])
    assert metrics[1]["drift/kl_init"] > 0.0  # against the start, not the resumed weights


# ---------------------------------------------------------------- rebuilt policy targets

TARGET_KEYS = ("target_c_visit", "target_c_scale", "target_rescale")


def searched_roots(play: SelfPlay, steps: int, rng: np.random.Generator) -> list[dict]:
    """Every acting row's full-budget search over ``steps`` VecEnv steps of ``play`` (moves sampled
    from the search at temperature 1): the engine's target and what gumbel_target reads."""
    b, pool, out = play.buffers, play.full_pool, []
    for _ in range(steps):
        acting = np.flatnonzero(b["acting"])
        roots = RootOutputs(pool, play.mask)
        sids = []
        for row in acting:
            env, seat = int(b["env_index"][row]), int(b["seat"][row])
            sids.append(pool.add(play.vec.game(env), seed=int(rng.integers(2**62)),
                                 tracker=play.vec.tracker(env, seat) if play.dets else None))
            roots.expect(sids[-1])
        run_pools([roots], play.evaluator, batch_rows=[len(acting)])
        for row, sid in zip(acting, sids):
            legal, logits, value = roots.root(sid)
            out.append({"engine": pool.policy_target(sid).astype(np.float64), "logits": logits, "value": value,
                        "legal": legal & (b["observations"][row, play.mask] > 0), "visits": pool.visits(sid),
                        "q": pool.q(sid), "row": b["observations"][row].copy()})
            b["actions"][row] = pool.select(sid, 1.0)
            pool.remove(sid)
        play.vec.step()
    return out


def entropy(p: np.ndarray) -> float:
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def test_the_target_constants_default_to_the_engines_and_never_reach_the_search():
    from catanrl.config import train_defaults

    assert train_defaults("alphazero") == ALPHAZERO_KEYS  # configs/train/alphazero.yaml
    engine = cpp.SearchConfig()
    assert tuple(ALPHAZERO_KEYS[k] for k in TARGET_KEYS) == (
        engine.gumbel_c_visit, engine.gumbel_c_scale, engine.gumbel_rescale_values)
    assert ALPHAZERO_KEYS["policy_target"] == "engine"
    same = repr(selfplay(dets=1)[0].full_pool.config)
    soft = selfplay(dets=1, policy_target="gumbel", target_c_visit=0.0, target_c_scale=0.01, target_rescale=False,
                    target_prior_temperature=10.0)[0]
    assert repr(soft.full_pool.config) == same and "gumbel_c_scale=0.1," in same


def test_check_train_refuses_targets_it_cannot_build():
    assert check_train(ALPHAZERO_KEYS)["policy_target"] == "engine"
    for dets in (0, 1):
        pruned = {**ALPHAZERO_KEYS, "policy_target": "pruned", "root": "puct", "dets": dets}
        assert check_train(pruned)["policy_target"] == "pruned"
    assert check_train({**ALPHAZERO_KEYS, "kernels": "fused16"})["kernels"] == "fused16"
    for bad, match in (({"policy_target": "visits"}, "engine, gumbel, pruned or pruned_keep_better"),
                       ({"policy_target": "gumbel", "root": "puct"}, "Gumbel root's improved policy; a PUCT"),
                       ({"policy_target": "pruned"}, "PUCT root's visits"),  # the default root is gumbel
                       ({"policy_target": "pruned", "root": "puct", "dets": 2}, "dets 0 or 1"),
                       ({"policy_target": "pruned", "root": "puct", "target_c_scale": 0.01},
                        "set policy_target: gumbel"),
                       ({"policy_target": "gumbel", "target_c_scale": -0.1}, "non-negative"),
                       ({"policy_target": "gumbel", "target_prior_temperature": 0.0}, "positive"),
                       ({"pending": 0}, "leaves per network round"), ({"fast_pending": 0}, "leaves per network round"),
                       ({"kernels": "cuda"}, "torch, fused or fused16"),
                       ({"target_c_scale": 0.01}, "set policy_target: gumbel"),  # silently unused otherwise
                       ({"target_prior_temperature": 10.0}, "set policy_target: gumbel")):
        with pytest.raises(ValueError, match=match):
            check_train({**ALPHAZERO_KEYS, **bad})


@pytest.mark.parametrize("level,dets,game", [("private", 0, "base-2p"), ("private", 1, "base-2p"),
                                             ("full", 3, "base-4p")])
def test_gumbel_target_at_the_engine_constants_is_the_engines(level, dets, game):
    """Rebuilt from a searched root's statistics and the network's outputs there, at the engine's
    constants the target is the engine's but for its float32 rounding: on the true game, on one
    tracker world, and on three worlds of a full-information network (whose rows, so priors and
    values, differ per world); roots with unvisited actions (v_mix) and more than gumbel_m included.
    A gentler sigma gives a distribution over the same legal actions."""
    env = {"scenarios": [{"game": game, "maps": 4, "turn_limit": 30}], "num_envs": 4}
    play, _, _ = selfplay(level=level, env=env, dets=dets, sims=24, full_search_prob=1.0)
    roots = searched_roots(play, 20, np.random.default_rng(dets))
    assert any(r["legal"].sum() > 16 and (r["visits"][r["legal"]] == 0).any() for r in roots)
    if dets > 1:
        assert any(len(r["logits"]) > 1 and not np.array_equal(r["logits"][0], r["logits"][1]) for r in roots)
    worst = 0.0
    for r in roots:
        target = gumbel_target(r["logits"], r["legal"], r["visits"], r["q"], r["value"])
        assert np.all(r["engine"][~r["legal"]] == 0) and np.all(target[~r["legal"]] == 0)
        worst = max(worst, float(np.abs(target - r["engine"]).max()))
        for sigma in ({"rescale": False}, {"c_scale": 0.01}, {"c_visit": 0.0, "c_scale": 0.0},
                      {"rescale": False, "c_scale": 0.15, "prior_temperature": 10.0}):
            soft = gumbel_target(r["logits"], r["legal"], r["visits"], r["q"], r["value"], **sigma)
            assert np.all(soft[~r["legal"]] == 0) and np.all(soft[r["legal"]] > 0)
            assert soft.sum() == pytest.approx(1.0, abs=1e-12)
        # A prior temperature is the (float64) logits divided by it, v_mix's prior weights included; T = 1 is exact.
        tempered = gumbel_target(r["logits"], r["legal"], r["visits"], r["q"], r["value"], prior_temperature=10.0)
        divided = r["logits"].astype(np.float64) / 10.0
        assert np.array_equal(tempered, gumbel_target(divided, r["legal"], r["visits"], r["q"], r["value"]))
        assert np.array_equal(target, gumbel_target(r["logits"], r["legal"], r["visits"], r["q"], r["value"],
                                                    prior_temperature=1.0))
    assert worst <= 1e-6


def test_a_gentler_sigma_is_less_concentrated_at_two_moves():
    """Both moves visited: the engine's min-max rescaled sigma puts the better one ~110 logits up at
    2048 simulations, whatever the gap in Q (here 0.03); raw Q (no rescale) or a smaller scale does not."""
    legal = np.zeros(6, dtype=bool)
    legal[[1, 4]] = True
    logits = np.array([-1e9, 0.3, -1e9, -1e9, -0.2, -1e9])
    visits = np.array([0, 1000, 0, 0, 1048, 0])
    q = np.where(legal, np.array([0.0, 0.52, 0.0, 0.0, 0.55, 0.0]), np.nan)
    engine = gumbel_target(logits, legal, visits, q, 0.5)
    assert engine[1] < 1e-40  # exp(0.3 - (-0.2 + 109.8))
    for sigma, expected in (({"rescale": False}, 1 / (1 + np.exp(0.5 - 109.8 * 0.03))),
                            ({"c_scale": 0.001}, 1 / (1 + np.exp(0.5 - 1.098)))):
        soft = gumbel_target(logits, legal, visits, q, 0.5, **sigma)
        assert soft[4] == pytest.approx(expected, rel=1e-12) and soft[1] + soft[4] == pytest.approx(1.0)
        assert np.all(soft[~legal] == 0) and entropy(soft) > entropy(engine)
    # One move visited, one not: the unvisited one is completed by v_mix, (0.5 + 1000 * 0.52) / 1001.
    mixed = (0.5 + 1000 * 0.52) / 1001
    raw = gumbel_target(logits, legal, np.array([0, 1000, 0, 0, 0, 0]), np.where(visits == 1000, 0.52, np.nan), 0.5,
                        rescale=False)
    assert np.log(raw[1] / raw[4]) == pytest.approx(0.5 + 105.0 * (0.52 - mixed), rel=1e-9)
    # A prior temperature T divides the prior's log-odds: a 9-nat prior lead (the knight over a roll, say)
    # is 0.9 at T = 10, under the same sigma.
    sharp = np.array([-1e9, 4.5, -1e9, -1e9, -4.5, -1e9])
    for T in (1.0, 10.0):
        soft = gumbel_target(sharp, legal, visits, q, 0.5, rescale=False, c_scale=0.15, prior_temperature=T)
        assert np.log(soft[1] / soft[4]) == pytest.approx(9.0 / T - (50 + 1048) * 0.15 * 0.03, rel=1e-9)


def test_a_rebuilt_target_changes_the_targets_and_nothing_else():
    """policy_target: gumbel leaves the searches and their moves as the engine target's run has them,
    so (no updates here, which read the targets) every replay row, value target and game: at the
    engine's constants its targets are the engine's (to float16), and with a gentler sigma they are
    softer distributions over the same legal actions, which target/entropy reads while
    search/target_entropy keeps reading the searches' own targets."""
    common = {"dets": 1, "full_search_prob": 1.0, "min_replay": 10**9, "iterations": 1}
    names = {"engine": {}, "same": {"policy_target": "gumbel"},
             "soft": {"policy_target": "gumbel", "target_c_scale": 0.01}}
    for name, train in names.items():
        run(variant(name, **common, **train))
    states = {name: torch.load(load_experiment(f"az/{name}").path / "trainer_state.pt", weights_only=True)
              for name in names}
    engine = states["engine"]
    has = engine["replay"]["has_policy"]
    assert int(has.sum()) > 50
    for name in ("same", "soft"):
        assert (states[name]["games"], states[name]["decisions"]) == (engine["games"], engine["decisions"])
        for key in ("obs", "has_policy", "value", "present"):
            assert torch.equal(states[name]["replay"][key], engine["replay"][key])
    targets = {name: s["replay"]["policy"][has].float() for name, s in states.items()}
    assert torch.allclose(targets["same"], targets["engine"], atol=1e-3)
    model = selfplay()[2]
    legal = engine["replay"]["obs"][has][:, model.mask_offset : model.mask_offset + model.num_actions] > 0
    assert bool((targets["soft"][~legal] == 0).all()) and bool((targets["soft"][legal] > 0).any())
    assert torch.allclose(targets["soft"].sum(1), torch.ones(len(legal)), atol=2e-3)
    metrics = {name: load_experiment(f"az/{name}").metrics() for name in names}
    searched = {name: [m["search/target_entropy"] for m in rows] for name, rows in metrics.items()}
    assert searched["same"] == searched["engine"] and searched["soft"] == searched["engine"]
    assert not any("target/entropy" in m for m in metrics["engine"])
    rebuilt = {name: [m["target/entropy"] for m in metrics[name]] for name in ("same", "soft")}
    assert rebuilt["same"] == pytest.approx(searched["engine"], abs=1e-3)
    assert all(s > e for s, e in zip(rebuilt["soft"], searched["engine"], strict=True))


@pytest.mark.runs
def test_the_rebuilt_target_on_az_2p_2048s_start():
    """az-2p-2048's search (one tracker world, Gumbel m 16; 64 simulations here) on base-2p positions of
    its start's own search play, puffer-graph2/public@e3600: the root's outputs are the network's on
    the row the trainer stores (a public row does not depend on the sampled world), gumbel_target at
    the engine's constants is the engine's target, and a gentler sigma is less concentrated at two
    legal moves, where the engine's target is nearly always one-hot."""
    from catanrl.runs import RunError, load_checkpoint

    try:
        model = load_checkpoint("puffer-graph2/public@e3600#3cd78e6dafac").model("all", "cpu")
    except (RunError, FileNotFoundError):
        pytest.skip("puffer-graph2/public@e3600 is not in the runs directory")
    plan = plan_env({"scenarios": [{"game": "base-2p"}], "num_envs": 8}, pool_seed=1)
    train = {**ALPHAZERO_KEYS, "sims": 64, "dets": 1, "gumbel_m": 16, "dirichlet_noise": False, "search_rows": 64}
    play = SelfPlay(plan, train, model=model, num_envs=8, threads=2, seed=7, device="cpu", mode="strict")
    roots = searched_roots(play, 60, np.random.default_rng(0))
    assert sum(r["legal"].sum() > 16 for r in roots) >= 8
    worst, two = 0.0, []
    for r in roots:
        logits, _ = play.evaluator(r["row"][None])
        assert np.array_equal(r["logits"], logits)
        target = gumbel_target(r["logits"], r["legal"], r["visits"], r["q"], r["value"])
        worst = max(worst, float(np.abs(target - r["engine"]).max()))
        if r["legal"].sum() == 2:
            soft = gumbel_target(r["logits"], r["legal"], r["visits"], r["q"], r["value"], rescale=False)
            two.append((r["engine"].max(), soft.max(), entropy(r["engine"]), entropy(soft)))
    assert worst <= 1e-6
    engine_top, soft_top, engine_entropy, soft_entropy = np.array(two).T
    assert len(two) >= 10 and (engine_top >= 0.99).mean() > (soft_top >= 0.99).mean()
    assert soft_entropy.mean() > engine_entropy.mean()


# ---------------------------------------------------------------- pruned visit targets


def hand_root(weights: dict[int, float], visits: dict[int, int], q: dict[int, float], size: int = 9):
    """A root over ``size`` codec indices whose legal actions are ``weights``' keys, with priors
    proportional to the weights (the logits off them are high, and never read)."""
    legal = np.zeros(size, dtype=bool)
    legal[list(weights)] = True
    logits = np.full(size, 50.0)
    logits[list(weights)] = np.log(list(weights.values()))
    prior = np.zeros(size)
    prior[list(weights)] = np.array(list(weights.values())) / sum(weights.values())
    n = np.zeros(size, dtype=np.uint32)
    n[list(visits)] = list(visits.values())
    values = np.full(size, np.nan)
    values[list(q)] = list(q.values())
    return logits, legal, n, values, prior


def test_pruned_visits_keep_what_the_value_earns_under_the_networks_prior():
    """A hand-made root of 600 visits at c_puct 0.75. Action 0, the most visited, keeps its
    visits and sets the bar S, its PUCT score. Of the others: 1 (no prior to speak of, a worse
    Q: visits only noise explains) loses all; 2 (a real prior, a slightly worse Q) is cut to
    the fewest visits at which its score is no higher than S; 4 (Q above S) keeps all; 5 is
    cut to one visit, so to none; 7 has the one visit it earns and keeps it; 8 is unvisited."""
    c = 0.75
    weights = {0: 0.88, 1: 1e-12, 2: 0.08, 4: 0.015, 5: 0.01, 7: 0.01, 8: 0.005}
    visits = {0: 500, 1: 55, 2: 30, 4: 9, 5: 5, 7: 1}
    q = {0: 0.60, 1: 0.40, 2: 0.58, 4: 0.75, 5: 0.50, 7: 0.50}
    logits, legal, n, values, prior = hand_root(weights, visits, q)
    total = sum(visits.values())
    assert total == 600

    def score(action: int, count: float) -> float:
        return q[action] + c * prior[action] * np.sqrt(total + 1.0) / (1.0 + count)

    bar = score(0, 500)
    kept = pruned_visits(logits, legal, n, values, c_puct=c)
    assert kept.dtype == np.float64 and np.all(kept[~legal] == 0) and kept[8] == 0
    assert kept[0] == 500 and kept[1] == 0
    assert q[4] >= bar and kept[4] == 9
    assert kept[2] == 28 and score(2, 28) <= bar < score(2, 27)
    assert score(5, 1) <= bar < score(5, 0) and kept[5] == 0  # cut from 5 to 1: dropped
    assert score(7, 1) <= bar < score(7, 0) and kept[7] == 1  # not cut
    assert kept.sum() == 500 + 28 + 9 + 1
    target = (kept / kept.sum()).astype(np.float16)
    assert float(target.astype(np.float64).sum()) == pytest.approx(1.0, abs=2e-3) and np.all(target[~legal] == 0)
    assert np.array_equal(kept, pruned_visits(logits[None], legal, n, values, c_puct=c))  # [1, A] logits
    # the cut scales with the exploration constant: none of it, and no visit but the value's is earned
    greedy = pruned_visits(logits, legal, n, values, c_puct=0.0)
    assert greedy[[0, 4]].tolist() == [500, 9] and greedy.sum() == 509


def test_pruned_visits_at_the_edges():
    weights = {1: 0.3, 3: 0.7, 6: 1e-9}
    # one action visited: one-hot
    logits, legal, n, values, _ = hand_root(weights, {6: 40}, {6: 0.2})
    kept = pruned_visits(logits, legal, n, values, c_puct=0.75)
    assert kept.tolist() == [0, 0, 0, 0, 0, 0, 40, 0, 0]
    # no visit at all: zeros, like the engine's target of such a root
    assert not pruned_visits(logits, legal, np.zeros(9, np.uint32), np.full(9, np.nan), c_puct=0.75).any()
    assert not pruned_visits(logits, np.zeros(9, bool), n, values, c_puct=0.75).any()
    # equal Q everywhere: the visits PUCT's own prior term gives are kept, whole
    logits, legal, n, values, _ = hand_root(weights, {1: 30, 3: 70}, {1: 0.5, 3: 0.5})
    assert pruned_visits(logits, legal, n, values, c_puct=0.75).tolist() == n.tolist()
    # a tie in visits goes to the larger prior, which keeps its visits; the other is cut against it:
    # 0.3 / (1 + n) <= 0.7 / 101 first at n = 43
    logits, legal, n, values, _ = hand_root(weights, {1: 100, 3: 100}, {1: 0.5, 3: 0.5})
    assert pruned_visits(logits, legal, n, values, c_puct=0.75).tolist() == [0, 43, 0, 100, 0, 0, 0, 0, 0]
    # equal priors too: the first in the codec's order
    logits, legal, n, values, _ = hand_root({1: 0.5, 3: 0.5}, {1: 100, 3: 100}, {1: 0.5, 3: 0.4})
    kept = pruned_visits(logits, legal, n, values, c_puct=0.75)
    assert kept[1] == 100 and 1 < kept[3] < 100
    # a non-finite logit has no prior: its visits go unless its Q reaches the bar
    logits, legal, n, values, _ = hand_root(weights, {1: 20, 3: 70, 6: 10}, {1: 0.5, 3: 0.5, 6: 0.45})
    logits[6] = -np.inf
    assert pruned_visits(logits, legal, n, values, c_puct=0.75)[6] == 0
    # several root worlds each ran their own PUCT: refused
    with pytest.raises(ValueError, match="one root world"):
        pruned_visits(np.stack([logits, logits]), legal, n, values, c_puct=0.75)


def test_keep_better_never_cuts_an_action_valued_at_least_as_the_most_visited_one():
    """The case of the 2026-12-01 audit (1.1). Action A: prior 0.99, Q 0.50, 900 visits. Action B:
    prior 0.0005, Q 0.52, 400 visits: a move the search found better than the network's
    favourite. The bar S is A's PUCT score, above A's Q by A's exploration term, so B's Q lies
    between the two: under ``pruned`` B is cut to the visits its tiny prior earns, here none;
    with ``keep_better`` (policy_target: pruned_keep_better) B keeps all 400."""
    c = 0.75
    weights = {0: 0.99, 1: 0.0005, 2: 0.0095}
    visits, q = {0: 900, 1: 400}, {0: 0.50, 1: 0.52}
    logits, legal, n, values, prior = hand_root(weights, visits, q)
    assert prior[0] == pytest.approx(0.99) and prior[1] == pytest.approx(0.0005)
    bar = q[0] + c * prior[0] * np.sqrt(1301.0) / 901.0
    assert q[0] < q[1] < bar
    old = pruned_visits(logits, legal, n, values, c_puct=c)
    assert old.tolist() == [900, 0, 0, 0, 0, 0, 0, 0, 0]  # the defect, as documentation: B is gone
    assert np.array_equal(old, pruned_visits(logits, legal, n, values, c_puct=c, keep_better=False))
    new = pruned_visits(logits, legal, n, values, c_puct=c, keep_better=True)
    assert new.tolist() == [900, 400, 0, 0, 0, 0, 0, 0, 0]
    # an action whose Q equals the most visited one's is kept too; one just below is cut as before
    logits, legal, n, values, _ = hand_root(weights, {0: 900, 1: 400, 2: 50}, {0: 0.50, 1: 0.50, 2: 0.4999})
    assert pruned_visits(logits, legal, n, values, c_puct=c).tolist()[:3] == [900, 0, 8]
    assert pruned_visits(logits, legal, n, values, c_puct=c, keep_better=True).tolist()[:3] == [900, 400, 8]


def test_keep_better_is_the_old_rule_when_no_other_action_is_valued_as_high():
    """With every other action's Q below the most visited one's (unvisited ones have none), the
    two rules give the same visits to the bit: on the hand-made roots above and on random ones."""
    c = 0.75
    hand = [({0: 0.88, 1: 1e-12, 2: 0.08, 4: 0.015, 5: 0.01, 7: 0.01, 8: 0.005},
             {0: 500, 1: 55, 2: 30, 4: 9, 5: 5, 7: 1}, {0: 0.60, 1: 0.40, 2: 0.58, 4: 0.55, 5: 0.50, 7: 0.50}),
            ({1: 0.3, 3: 0.7, 6: 1e-9}, {6: 40}, {6: 0.2}),
            ({1: 0.3, 3: 0.7, 6: 1e-9}, {1: 20, 3: 70, 6: 10}, {1: 0.4, 3: 0.5, 6: 0.45})]
    for weights, visits, q in hand:
        logits, legal, n, values, _ = hand_root(weights, visits, q)
        old = pruned_visits(logits, legal, n, values, c_puct=c)
        assert np.array_equal(old, pruned_visits(logits, legal, n, values, c_puct=c, keep_better=True))
    assert old.tolist() != n.tolist()  # and the old rule did cut something
    rng = np.random.default_rng(0)
    cuts = 0
    for _ in range(200):
        size = 12
        legal = rng.random(size) < 0.7
        legal[:2] = True
        logits = rng.normal(0.0, 3.0, size)
        n = np.where(legal & (rng.random(size) < 0.8), rng.integers(1, 200, size), 0).astype(np.uint32)
        n[0] = 500  # the most visited, with the highest Q
        values = np.where(n > 0, rng.uniform(0.0, 0.69, size), np.nan)
        values[0] = 0.7
        old = pruned_visits(logits, legal, n, values, c_puct=c)
        assert np.array_equal(old, pruned_visits(logits, legal, n, values, c_puct=c, keep_better=True))
        cuts += int(old.sum() < n[legal].sum())
    assert cuts > 100
    # no visit at all, and no legal action: zeros under either rule
    assert not pruned_visits(logits, legal, np.zeros(size, np.uint32), np.full(size, np.nan), c_puct=c,
                             keep_better=True).any()


def test_pruned_keep_better_is_a_policy_target_and_moves_no_other_configs_hash(monkeypatch):
    """policy_target: pruned_keep_better resolves and is checked like pruned (a PUCT root, one
    root world); a config that does not name it hashes as before; self-play under it hands
    pruned_visits keep_better and under pruned does not."""
    from catanrl.config import ConfigError, load_plan

    assert load_plan("az-2p-kata").variants[0].config_hash == "2e3b1866f7a37e4a"  # a pruned config, as it was
    pruned, better = variant("a", policy_target="pruned", root="puct"), variant("a", policy_target="pruned_keep_better",
                                                                               root="puct")
    assert better.config["train"]["policy_target"] == "pruned_keep_better"
    assert better.config_hash != pruned.config_hash
    assert {k: v for k, v in better.config["train"].items() if k != "policy_target"} == {
        k: v for k, v in pruned.config["train"].items() if k != "policy_target"}
    with pytest.raises(ConfigError, match="PUCT root's visits"):
        variant("a", policy_target="pruned_keep_better")  # the default root is gumbel
    with pytest.raises(ConfigError, match="dets 0 or 1"):
        variant("a", policy_target="pruned_keep_better", root="puct", dets=2)
    train = {**ALPHAZERO_KEYS, "policy_target": "pruned_keep_better", "root": "puct"}
    assert check_train(train)["policy_target"] == "pruned_keep_better"
    with pytest.raises(ValueError, match="PUCT root's visits"):
        check_train({**train, "root": "gumbel"})
    with pytest.raises(ValueError, match="dets 0 or 1"):
        check_train({**train, "dets": 2})

    import catanrl.train.alphazero as az

    real, flags = az.pruned_visits, []

    def spy(*args, **kwargs):
        flags.append(kwargs.get("keep_better", False))
        kept = real(*args, **kwargs)
        assert np.all(kept >= real(*args, **{**kwargs, "keep_better": False}))  # it only ever keeps more
        return kept

    monkeypatch.setattr(az, "pruned_visits", spy)
    for name, expected in (("pruned", False), ("pruned_keep_better", True)):
        flags.clear()
        play, replay, _ = selfplay(policy_target=name, root="puct", sims=16, fast_sims=4, full_search_prob=1.0)
        rng, stats = np.random.default_rng(1), {"leaves": 0.0, "full": 0.0, "depth": 0.0, "max_depth": 0.0}
        for step in range(4):
            play.step(0, step, rng, replay, stats)
        assert flags and all(flag is expected for flag in flags)


class Sharp(BatchEvaluator):
    """The network with its policy logits scaled up: a saturated prior, like a long-trained PPO
    network's, on which the root's Dirichlet noise decides most of the side visits."""

    def __call__(self, observations: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        logits, values = super().__call__(observations)
        return logits * np.float32(4000.0), values


class Seen:
    """SelfPlay's monitor hook: keeps what each step hands it."""

    def __init__(self) -> None:
        self.steps: list[tuple] = []

    def searched(self, obs, targets, rebuilt=None, pruned=None) -> None:
        self.steps.append((obs.copy(), targets, rebuilt, pruned))


def total_variation(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    return 0.5 * np.abs(p.astype(np.float64) - q).sum(-1)


@pytest.mark.parametrize("dets", [0, 1])
def test_a_pruned_target_drops_noise_visits_and_plays_the_same_moves(dets, monkeypatch):
    """Real PUCT searches with Dirichlet noise from a saturated prior, through SelfPlay.step (true
    game, and one tracker world; several leaves a round). The same seeds under policy_target:
    engine and pruned play the same moves and file the same rows; the pruned targets are
    distributions over the visited legal actions that keep the most visited one, sit closer to
    the network's prior than the visit distributions, and are zero on some actions that the prior
    all but rules out and the noise had the search visit."""
    common = {"root": "puct", "sims": 64, "fast_sims": 8, "pending": 4, "full_search_prob": 0.5, "dets": dets,
              "temperature_moves": 6}
    import catanrl.train.alphazero as az

    monkeypatch.setattr(az, "BatchEvaluator", Sharp)
    plays, seen, boards = {}, {}, {}
    for name in ("engine", "pruned"):
        torch.manual_seed(0)  # the same weights
        play, replay, _ = selfplay(policy_target=name, **common)
        assert play.full_pool.config.dirichlet_alpha > 0 and play.full_pool.config.c_puct == 0.75
        play.monitor = seen[name] = Seen()
        rng, stats = np.random.default_rng(1), {"leaves": 0.0, "full": 0.0, "depth": 0.0, "max_depth": 0.0}
        boards[name] = []
        for step in range(30):
            play.step(0, step, rng, replay, stats)
            boards[name].append(play.buffers["observations"].copy())
        plays[name] = (play, replay)
    for a, b in zip(boards["engine"], boards["pruned"], strict=True):
        assert np.array_equal(a, b)  # the same moves: the next rows are the same
    (play, replay), other = plays["pruned"], plays["engine"][1]
    assert replay.size == other.size > 0 and play.games == plays["engine"][0].games
    for key in ("obs", "has_policy", "value", "present"):
        assert np.array_equal(getattr(replay, key)[: replay.size], getattr(other, key)[: other.size])
    assert all(r is None and p is None for _, _, r, p in seen["engine"].steps)
    obs, raw, pruned, share = (np.concatenate(part) for part in zip(*seen["pruned"].steps, strict=True))
    for (_, engine_raw, _, _), (_, pruned_raw, _, _) in zip(seen["engine"].steps, seen["pruned"].steps, strict=True):
        assert np.array_equal(engine_raw, pruned_raw)  # search/* read the same targets either way
    assert len(obs) > 30
    legal = obs[:, play.mask] > 0
    logits, _ = play.evaluator(obs)
    z = np.where(legal, logits.astype(np.float64), -np.inf)
    prior = np.exp(z - z.max(1, keepdims=True))
    prior /= prior.sum(1, keepdims=True)
    raw, pruned = raw.astype(np.float64), pruned.astype(np.float64)
    assert np.all(pruned[~legal] == 0) and np.allclose(pruned.sum(1), 1.0, atol=2e-3)
    assert np.all(pruned[raw == 0] == 0)  # nothing is added
    rows = np.arange(len(raw))
    top = np.where(raw == raw.max(1, keepdims=True), prior, -1.0).argmax(1)  # most visited, then the larger prior
    assert np.all(pruned[rows, top] >= raw[rows, top])  # keeps its visits
    assert np.all((share >= 0) & (share < 1)) and share.mean() > 0.05
    assert total_variation(pruned, prior).mean() < 0.5 * total_variation(raw, prior).mean()
    noise_only = (raw > 0) & (prior < 1e-6)
    assert noise_only.any() and (pruned[noise_only] == 0).mean() > 0.5
    assert np.all((pruned[noise_only] == 0) | (raw[noise_only] > 0))


def test_a_pruned_target_changes_the_targets_and_nothing_else(monkeypatch):
    """policy_target: pruned leaves the searches and their moves as the engine target's run has them
    (no updates here, which read the targets): every replay row, value target and game. Its targets
    are distributions inside the visit distributions' supports; target/* read them and search/* keep
    reading the searches' own."""
    import catanrl.train.alphazero as az

    monkeypatch.setattr(az, "BatchEvaluator", Sharp)
    common = {"root": "puct", "sims": 32, "pending": 4, "full_search_prob": 1.0, "min_replay": 10**9, "iterations": 1}
    for name in ("engine", "pruned"):
        run(variant(name, policy_target=name, **common))
    states = {name: torch.load(load_experiment(f"az/{name}").path / "trainer_state.pt", weights_only=True)
              for name in ("engine", "pruned")}
    engine, pruned = states["engine"], states["pruned"]
    has = engine["replay"]["has_policy"]
    assert int(has.sum()) > 50 and (pruned["games"], pruned["decisions"]) == (engine["games"], engine["decisions"])
    for key in ("obs", "has_policy", "value", "present"):
        assert torch.equal(pruned["replay"][key], engine["replay"][key])
    visits, kept = engine["replay"]["policy"][has].float(), pruned["replay"]["policy"][has].float()
    assert torch.allclose(kept.sum(1), torch.ones(len(kept)), atol=2e-3) and bool((kept[visits == 0] == 0).all())
    assert not torch.equal(kept, visits)
    metrics = {name: load_experiment(f"az/{name}").metrics() for name in ("engine", "pruned")}
    assert [m["search/target_entropy"] for m in metrics["pruned"]] == [
        m["search/target_entropy"] for m in metrics["engine"]]
    assert [m["search/kl_target_net"] for m in metrics["pruned"]] == [
        m["search/kl_target_net"] for m in metrics["engine"]]
    assert not any(k.startswith("target/") for m in metrics["engine"] for k in m)
    for m in metrics["pruned"]:
        assert 0.0 < m["target/pruned"] < 1.0 and m["target/entropy"] != m["search/target_entropy"]
        assert 0.0 <= m["target/overrule"] <= 1.0 and m["target/kl_net"] >= 0.0


# ---------------------------------------------------------------- tree reuse (train.reuse)


def test_reuse_is_optional_hashed_and_refused_where_it_cannot_work():
    """Absent from ALPHAZERO_KEYS and alphazero.yaml, so configs without it hash as before it
    existed (az-2p-kata's pinned hash); true only on PUCT roots on the true game."""
    assert "reuse" not in ALPHAZERO_KEYS and "reuse" not in check_train(ALPHAZERO_KEYS)
    puct = {**ALPHAZERO_KEYS, "root": "puct"}
    assert check_train({**puct, "reuse": True})["reuse"] is True
    assert check_train({**puct, "reuse": False, "dets": 1})["reuse"] is False
    assert check_train({**puct, "reuse": True, "policy_target": "pruned"})["policy_target"] == "pruned"
    for bad, match in (({"root": "gumbel"}, "root: puct"), ({"dets": 1}, "dets: 0"), ({"reuse": 1}, "true or false"),
                       ({"reuse": "yes"}, "true or false")):
        with pytest.raises(ValueError, match=match):
            check_train({**puct, "reuse": True, **bad})
    plain = variant("plain", root="puct")
    assert "reuse" not in plain.config["train"]
    unset = variant("plain", root="puct", reuse=False)
    assert unset.config_hash == plain.config_hash and unset.config["train"] == plain.config["train"]
    kept = variant("plain", root="puct", reuse=True)
    assert kept.config["train"]["reuse"] is True and kept.config_hash != plain.config_hash
    for bad, match in (({"reuse": True}, "root: puct"), ({"root": "puct", "dets": 1, "reuse": True}, "dets: 0"),
                       ({"root": "puct", "reuse": "yes"}, "expected bool"), ({"root": "puct", "reuses": True}, "reuse")):
        with pytest.raises(ConfigError, match=match):
            variant(**bad)
    kata = load_plan("az-2p-kata").variants[0]
    assert kata.config_hash == "2e3b1866f7a37e4a" and "reuse" not in kata.config["train"]


@pytest.mark.parametrize("target", ["engine", "pruned"])
def test_reuse_with_every_tree_dropped_is_self_play_without_it(target, monkeypatch):
    """A new search under reuse (one pool, each search with its own budget, leaves and noise) is
    the search of the two pools: with the trees dropped before every step the same seeds play the
    same moves and file the same rows and targets. The pruned target then reads the prior from the
    tree instead of the root's logits, which is the same prior up to float32."""
    import catanrl.train.alphazero as az

    monkeypatch.setattr(az, "BatchEvaluator", Sharp)
    common = {"root": "puct", "sims": 32, "fast_sims": 8, "pending": 4, "fast_pending": 2, "full_search_prob": 0.5,
              "policy_target": target, "temperature_moves": 6}
    boards, replays, counts = {}, {}, {}
    for reuse in (False, True):
        torch.manual_seed(0)  # the same weights
        play, replay, _ = selfplay(**common, **({"reuse": True} if reuse else {}))
        assert play.reuse is reuse and len(play.pools) == (1 if reuse else 2)
        rng, stats = np.random.default_rng(1), {"leaves": 0.0, "full": 0.0, "depth": 0.0, "max_depth": 0.0}
        boards[reuse] = []
        for step in range(24):
            play.drop_trees()
            play.step(0, step, rng, replay, stats)
            boards[reuse].append(play.buffers["observations"].copy())
        replays[reuse], counts[reuse] = replay, (stats, play.games, play.decisions)
    for a, b in zip(boards[False], boards[True], strict=True):
        assert np.array_equal(a, b)
    assert counts[True][0].get("reused", 0.0) == 0.0 and counts[True][1:] == counts[False][1:]
    assert all(counts[True][0][key] == counts[False][0][key] for key in ("leaves", "rounds", "full", "depth"))
    off, on = replays[False], replays[True]
    assert on.size == off.size > 0 and int(off.has_policy[: off.size].sum()) > 10
    for key in ("obs", "has_policy", "value", "present"):
        assert np.array_equal(getattr(on, key)[: on.size], getattr(off, key)[: off.size])
    if target == "engine":
        assert np.array_equal(on.policy[: on.size], off.policy[: off.size])
    else:  # float16 targets from priors that agree to float32
        assert np.allclose(on.policy[: on.size].astype(np.float32), off.policy[: off.size].astype(np.float32), atol=1e-3)


def test_reuse_tops_a_kept_tree_up_to_the_visit_cap(monkeypatch):
    """Real self-play with reuse (Dirichlet noise, a saturated prior, pruned targets, short games).
    A search re-roots only where the game moved by exactly the action played, never after a game
    ended; its root's visits end at the cap (``sims``, ``fast_sims``), or stay what they were when
    it carried that many; a new search has the cap's. Every root's clean prior is the network's
    at that very position, noised or carried, so no tree sits on a position that is not its own
    and no earlier noise is left in it; the pruned target is pruned_visits of those totals and the
    engine's is their distribution. Re-rooted full searches still explore by new noise and fast
    ones get none."""
    import catanrl.train.alphazero as az

    monkeypatch.setattr(az, "BatchEvaluator", Sharp)
    torch.manual_seed(0)
    caps = {True: 48, False: 12}
    play, replay, _ = selfplay(root="puct", reuse=True, sims=48, fast_sims=12, pending=4, fast_pending=2,
                               full_search_prob=0.5, policy_target="pruned", temperature_moves=6)
    pool = play.full_pool
    assert play.fast_pool is pool and play.pools == [pool] and play.pool_of(0, True) is play.pool_of(0, False)
    assert [o["dirichlet_alpha"] for o in play.options] == [pool.config.dirichlet_alpha, 0.0]
    assert pool.config.dirichlet_alpha > 0
    play.monitor = seen = Seen()
    started, ended = {}, {}
    search, finish = play._search, play._finish

    def tracked(pool, env, full, seed, stats):  # what each search started with
        kept, was = play.trees.get(env), stats.get("reused", 0.0)
        sid = search(pool, env, full, seed, stats)
        moved = False
        if kept is not None:
            expected = kept[2].copy()
            expected.execute(play.codec.decode(kept[2], kept[3]))
            moved = expected.search_equivalent(play.vec.game(env))
        started[env] = (full, int(pool.visits(sid).sum()), stats.get("reused", 0.0) > was, moved)
        return sid

    def snapshot(replay):  # every search as it ended, before the finished games' trees go
        ended.clear()
        for env, (_, sid, _, chosen) in play.trees.items():
            ended[env] = (np.asarray(pool.visits(sid), np.float64), np.asarray(pool.q(sid), np.float64),
                          pool.root_priors(sid), root_log_priors(pool, sid), chosen)
        finish(replay)

    play._search, play._finish = tracked, snapshot
    rng, stats = np.random.default_rng(1), {"leaves": 0.0, "full": 0.0, "depth": 0.0, "max_depth": 0.0}
    b, over = play.buffers, set()
    rows = []  # (full, re-rooted, carried, visits on actions the prior rules out, new visits)
    for step in range(40):
        acting = np.flatnonzero(b["acting"])
        envs, obs = b["env_index"][acting].tolist(), b["observations"][acting].copy()
        assert sorted(envs) == list(range(4))
        play.step(0, step, rng, replay, stats)
        logits, _ = play.evaluator(obs)
        raw, rebuilt = iter(seen.steps[-1][1]), iter(seen.steps[-1][2])
        for k, env in enumerate(envs):
            full, carried, rerooted, moved = started[env]
            visits, q, priors, log_priors, chosen = ended[env]
            assert not rerooted or (moved and env not in over)
            assert carried == 0 or rerooted
            assert visits.sum() == max(carried, caps[full])
            legal = obs[k, play.mask] > 0
            z = np.where(legal, logits[k].astype(np.float64), -np.inf)
            prior = np.exp(z - z.max()) / np.exp(z - z.max()).sum()
            assert priors.shape == (1, play.vec.action_size) and np.allclose(priors[0], prior, atol=1e-6)
            assert np.array_equal(np.isfinite(log_priors[0]), priors[0] > 0)
            assert visits[~legal].sum() == 0 and legal[chosen]
            if full:
                kept = pruned_visits(logits[k], legal, visits, q, c_puct=pool.config.c_puct)
                assert np.allclose(next(rebuilt), kept / kept.sum(), atol=1e-3)
                assert np.allclose(next(raw), visits / visits.sum(), atol=1e-3)
            rows.append((full, rerooted, carried, visits[legal & (prior < 1e-6)].sum(), visits.sum() - carried))
        over = set(np.flatnonzero(b["terminals"].reshape(-1, play.players)[:, 0]).tolist())
        assert set(play.trees) == set(envs) - over  # a finished game's tree is gone, the others' kept
        assert sorted(pool.ids) == sorted(sid for _, sid, _, _ in play.trees.values()) and pool.pending == 0
    rows = np.array(rows, dtype=np.float64)
    full, rerooted, carried, noise, new = rows.T
    assert play.games > 5 and stats["reused"] == rerooted.sum() > 40
    assert 0 < (rerooted == 0).sum() and carried[rerooted == 0].sum() == 0
    for kind, key in ((1.0, "carried_full"), (0.0, "carried_fast")):  # the share of the cap carried
        cap = caps[bool(kind)]
        assert stats[key] == pytest.approx((np.minimum(carried, cap) / cap)[full == kind].sum())
        assert ((full == kind) & (rerooted == 1) & (carried > 0) & (carried < cap)).sum() > 5
    met = (full == 0) & (carried >= caps[False])
    assert met.sum() > 5 and new[met].sum() == 0  # a fast search that carried its cap runs nothing
    topped = (full == 1) & (rerooted == 1) & (new > 0)
    assert noise[topped].sum() > 0.03 * new[topped].sum()  # new noise at re-rooted roots
    assert noise[full == 0].sum() < 0.25 * noise[topped].sum() / new[topped].sum() * max(new[full == 0].sum(), 1.0)
    has = replay.has_policy[: replay.size]
    targets = replay.policy[: replay.size].astype(np.float32)
    masks = replay.obs[: replay.size].astype(np.float32)[:, play.mask] > 0
    assert has.sum() > 20 and np.allclose(targets[has].sum(1), 1.0, atol=2e-3) and np.all(targets[~masks] == 0)
    play.drop_trees()
    assert not play.trees and len(pool) == 0


class Broken:
    """An evaluator that fails from its ``after``-th call on."""

    def __init__(self, evaluator, after: int) -> None:
        self.evaluator, self.after, self.calls = evaluator, after, 0

    def __getattr__(self, name):
        return getattr(self.evaluator, name)

    def __call__(self, observations):
        self.calls += 1
        if self.calls >= self.after:
            raise RuntimeError("the evaluator broke")
        return self.evaluator(observations)


def test_a_failed_step_keeps_no_tree():
    play, replay, _ = selfplay(root="puct", reuse=True, sims=16, fast_sims=4, pending=2)
    pool, rng = play.full_pool, np.random.default_rng(0)
    stats = {"leaves": 0.0, "full": 0.0, "depth": 0.0, "max_depth": 0.0}
    for step in range(3):
        play.step(0, step, rng, replay, stats)
    assert len(play.trees) == len(pool) == 4
    working, decisions = play.evaluator, play.decisions
    play.evaluator = Broken(working, after=2)
    with pytest.raises(RuntimeError, match="the evaluator broke"):
        play.step(0, 3, rng, replay, stats)
    assert not play.trees and len(pool) == 0 and pool.pending == 0 and play.decisions == decisions
    play.evaluator, reused = working, stats.get("reused", 0.0)
    play.step(0, 4, rng, replay, stats)  # every game searched from an empty tree
    assert stats.get("reused", 0.0) == reused and len(play.trees) == len(pool) == 4


def test_a_reuse_run_drops_its_trees_before_learning_and_logs_them(monkeypatch):
    """Through RunWriter: no tree outlives an iteration (the learning step changes the network that
    built it), the run is as deterministic as one without reuse, and selfplay/reused and
    selfplay/carried_* are logged with reuse only."""
    import catanrl.train.alphazero as az

    plays, learned = [], []
    init, learn = SelfPlay.__init__, az.learn

    def built(self, *args, **kwargs):
        init(self, *args, **kwargs)
        plays.append(self)

    def checked(*args, **kwargs):
        learned.append((dict(plays[-1].trees), len(plays[-1].full_pool)))
        return learn(*args, **kwargs)

    monkeypatch.setattr(SelfPlay, "__init__", built)
    monkeypatch.setattr(az, "learn", checked)
    common = {"root": "puct", "sims": 16, "fast_sims": 4, "pending": 2}
    for name in ("a", "b"):
        run(variant(name, reuse=True, **common))
    assert len(plays) == 2 and all(play.reuse for play in plays) and learned == [({}, 0)] * 4
    shas = [[c.weights_sha256 for c in load_experiment(f"az/{name}").checkpoints()] for name in ("a", "b")]
    assert shas[0] == shas[1] and len(shas[0]) == 3
    for m in load_experiment("az/a").metrics():
        assert 0.0 < m["selfplay/reused"] < 1.0 and m["selfplay/leaves_per_s"] > 0 and m["selfplay/rounds"] > 0
        assert 0.0 < m["selfplay/carried_full"] < 1.0 and 0.0 < m["selfplay/carried_fast"] < 1.0
    run(variant("off", **common))
    off = load_experiment("az/off")
    assert not any(k in m for m in off.metrics() for k in ("selfplay/reused", "selfplay/carried_full"))
    assert off.checkpoints()[-1].weights_sha256 != shas[0][-1] and off.config_hash != load_experiment("az/a").config_hash


# ---------------------------------------------------------------- root exploration (train.forced_playouts,
# train.root_policy_temperature)

EXPLORE = {"forced_playouts": 2.0, "root_policy_temperature": 1.25}
UNSET = {"forced_playouts": 0.0, "root_policy_temperature": 1.0}


def test_root_exploration_is_optional_hashed_and_refused_where_it_cannot_work():
    """Absent from ALPHAZERO_KEYS and alphazero.yaml, so configs without the two keys hash as before
    they existed (az-2p-kata's pinned hash); finite numbers, set only on PUCT roots."""
    assert TRAIN_OPTIONAL["alphazero"] == ALPHAZERO_OPTIONAL and UNSET.items() <= ALPHAZERO_OPTIONAL.items()
    assert not set(UNSET) & set(ALPHAZERO_KEYS) and not set(UNSET) & set(check_train(ALPHAZERO_KEYS))
    puct = {**ALPHAZERO_KEYS, "root": "puct"}
    assert EXPLORE.items() <= check_train({**puct, **EXPLORE}).items()
    assert check_train({**puct, "forced_playouts": 2})["forced_playouts"] == 2
    assert check_train({**ALPHAZERO_KEYS, **UNSET})["root"] == "gumbel"  # unset, spelled out
    for bad, match in (({"forced_playouts": -0.5}, "non-negative"), ({"forced_playouts": float("inf")}, "finite"),
                       ({"forced_playouts": float("nan")}, "finite"), ({"forced_playouts": True}, "number"),
                       ({"forced_playouts": "2"}, "number"), ({"root_policy_temperature": 0.0}, "positive"),
                       ({"root_policy_temperature": -1.0}, "positive"), ({"root_policy_temperature": None}, "number"),
                       ({"root_policy_temperature": float("inf")}, "finite"),
                       ({"root": "gumbel", "forced_playouts": 2.0}, "root: puct"),
                       ({"root": "gumbel", "root_policy_temperature": 1.25}, "root: puct")):
        with pytest.raises(ValueError, match=match):
            check_train({**puct, **bad})
    plain = variant("plain", root="puct")
    assert not set(UNSET) & set(plain.config["train"])
    unset = variant("plain", root="puct", forced_playouts=0, root_policy_temperature=1.0)
    assert unset.config_hash == plain.config_hash and unset.config["train"] == plain.config["train"]
    forced = variant("plain", root="puct", forced_playouts=2)
    assert forced.config["train"]["forced_playouts"] == 2.0 and "root_policy_temperature" not in forced.config["train"]
    assert isinstance(forced.config["train"]["forced_playouts"], float)
    assert forced.config_hash == variant("plain", root="puct", forced_playouts=2.0).config_hash
    both = variant("plain", root="puct", **EXPLORE)
    assert EXPLORE.items() <= both.config["train"].items()
    assert len({plain.config_hash, forced.config_hash, both.config_hash}) == 3
    for bad, match in (({"forced_playouts": 2.0}, "root: puct"), ({"root_policy_temperature": 1.25}, "root: puct"),
                       ({"root": "puct", "forced_playouts": -1}, "non-negative"),
                       ({"root": "puct", "forced_playouts": float("nan")}, "finite"),
                       ({"root": "puct", "root_policy_temperature": 0}, "positive"),
                       ({"root": "puct", "root_policy_temperature": "hot"}, "number"),
                       ({"root": "puct", "forced_playout": 2.0}, "forced_playouts")):
        with pytest.raises(ConfigError, match=match):
            variant(**bad)
    kata = load_plan("az-2p-kata").variants[0]
    assert kata.config_hash == "2e3b1866f7a37e4a" and not set(UNSET) & set(kata.config["train"])


# ---------------------------------------------------------------- collisions (train.collision_retries,
# train.exclude_inflight)

COLLIDE = {"collision_retries": 8, "exclude_inflight": True}
COLLIDE_UNSET = {"collision_retries": 0, "exclude_inflight": False}


def test_collision_options_are_optional_hashed_and_checked():
    """Absent from ALPHAZERO_KEYS and alphazero.yaml, so configs without the two keys hash as before
    they existed (az-2p-kata's pinned hash); a non-negative integer and a bool, for either root."""
    assert COLLIDE_UNSET.items() <= ALPHAZERO_OPTIONAL.items() and COLLIDE_UNSET.items() <= TRAIN_OPTIONAL["alphazero"].items()
    assert not set(COLLIDE_UNSET) & set(ALPHAZERO_KEYS) and not set(COLLIDE_UNSET) & set(check_train(ALPHAZERO_KEYS))
    assert COLLIDE.items() <= check_train({**ALPHAZERO_KEYS, **COLLIDE}).items()  # a Gumbel root too
    assert check_train({**ALPHAZERO_KEYS, **COLLIDE_UNSET})["root"] == "gumbel"  # unset, spelled out
    for bad, match in (({"collision_retries": -1}, "non-negative"), ({"collision_retries": 2.0}, "integer"),
                       ({"collision_retries": True}, "integer"), ({"collision_retries": "8"}, "integer"),
                       ({"exclude_inflight": 1}, "true or false"), ({"exclude_inflight": None}, "true or false")):
        with pytest.raises(ValueError, match=match):
            check_train({**ALPHAZERO_KEYS, **bad})
    plain = variant("plain")
    assert not set(COLLIDE_UNSET) & set(plain.config["train"])
    unset = variant("plain", **COLLIDE_UNSET)
    assert unset.config_hash == plain.config_hash and unset.config["train"] == plain.config["train"]
    retries = variant("plain", collision_retries=8)
    assert retries.config["train"]["collision_retries"] == 8 and "exclude_inflight" not in retries.config["train"]
    both = variant("plain", **COLLIDE)
    assert COLLIDE.items() <= both.config["train"].items()
    assert len({plain.config_hash, retries.config_hash, both.config_hash,
                variant("plain", collision_retries=4).config_hash}) == 4
    for bad, match in (({"collision_retries": -1}, "non-negative"), ({"collision_retries": 1.5}, "integer"),
                       ({"collision_retries": True}, "integer"), ({"exclude_inflight": "yes"}, "bool"),
                       ({"collision_retry": 8}, "collision_retries")):
        with pytest.raises(ConfigError, match=match):
            variant(**bad)
    kata = load_plan("az-2p-kata").variants[0]
    assert kata.config_hash == "2e3b1866f7a37e4a" and not set(COLLIDE_UNSET) & set(kata.config["train"])


@pytest.mark.parametrize("reuse", [False, True])
def test_collision_options_reach_every_pool_and_keep_the_budgets(reuse):
    """Unset, no pool has the options (the engine's defaults: the search as it was). Set, every
    pool has them, the fast searches' too, and self-play runs: each search still makes exactly its
    simulations (a re-rooted one tops its root up), with descents that collided on the way and
    nothing left in flight."""
    common = {"root": "puct", "sims": 96, "fast_sims": 24, "pending": 16, "fast_pending": 4, "full_search_prob": 0.5,
              "forced_playouts": 2.0, **({"reuse": True} if reuse else {})}
    plain = selfplay(**common)[0]
    assert all({key: getattr(pool.config, key) for key in COLLIDE_UNSET} == COLLIDE_UNSET for pool in plain.pools)
    torch.manual_seed(0)
    play, replay, _ = selfplay(**common, **COLLIDE)
    assert all({key: getattr(pool.config, key) for key in COLLIDE} == COLLIDE for pool in play.pools)
    watched, seen = watch(play), []
    for pool in watched:
        def select(sid, temperature, pool=pool):
            stats = pool.pool.stats(sid)
            seen.append((int(pool.pool.visits(sid).sum()), int(stats.simulations), int(stats.collisions),
                         int(stats.in_flight)))
            return pool.pool.select(sid, temperature)
        pool.select = select
    rng, stats = np.random.default_rng(0), {"leaves": 0.0, "full": 0.0, "depth": 0.0, "max_depth": 0.0}
    for step in range(6):
        play.step(0, step, rng, replay, stats)
    visits, simulations, collisions, in_flight = (np.array(column) for column in zip(*seen))
    assert len(seen) >= 16 and (simulations <= visits).all() and (simulations == visits).any()
    if reuse:  # a root topped up to its cap, or played from as it is with more
        assert (visits >= 24).all() and ((visits == 96) | (visits == 24) | (simulations == 0)).all()
    else:  # every tree starts empty
        assert set(visits.tolist()) == {96, 24} and (simulations == visits).all()
    assert collisions.sum() > 0 and not in_flight.any()


class Peaked(BatchEvaluator):
    """The network with its policy logits scaled up, far less than Sharp's: a prior under which PUCT
    alone leaves the root actions it visits well short of the visits forced playouts ask for, and
    some root actions unvisited."""

    def __call__(self, observations: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        logits, values = super().__call__(observations)
        return logits * np.float32(100.0), values


class Watched:
    """One of SelfPlay's pools that notes every search's root as its move is selected, by search
    id: the priors the root selected by, the network's, and its visits."""

    def __init__(self, pool: cpp.SearchPool) -> None:
        self.pool = pool
        self.roots: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def __getattr__(self, name: str):
        return getattr(self.pool, name)

    def __len__(self) -> int:
        return len(self.pool)

    def select(self, sid: int, temperature: float) -> int:
        self.roots[sid] = (self.pool.root_search_priors(sid)[0], self.pool.root_priors(sid)[0],
                           np.asarray(self.pool.visits(sid), np.float64))
        return self.pool.select(sid, temperature)


def watch(play: SelfPlay) -> list[Watched]:
    """``play`` (one search group) searching through :class:`Watched` pools."""
    watched = [Watched(pool) for pool in play.pools]
    play.groups, play.pools = [watched], watched
    return watched


def tempered(prior: np.ndarray, temperature: float) -> np.ndarray:
    """``prior ** (1 / temperature)``, renormalized: the engine's root policy temperature."""
    powered = prior.astype(np.float64) ** (1.0 / temperature)
    return powered / powered.sum()


def forced_short(priors: np.ndarray, visits: np.ndarray, k: float) -> float:
    """The visits that a root's visited actions are short of ``ceil(sqrt(k * prior * N))`` after its
    N simulations. Forced playouts (k) are owed to a visited action only: an unvisited one counts
    for nothing here."""
    wanted = np.ceil(np.sqrt(k * priors.astype(np.float64) * visits.sum()))
    return float(np.maximum(wanted - visits, 0.0)[visits > 0].sum())


@pytest.mark.parametrize("reuse", [False, True])
def test_root_exploration_shapes_the_full_searches_only(reuse, monkeypatch):
    """Self-play on a peaked prior without Dirichlet noise, full and fast searches at one budget,
    with the two pools and with reuse's one (the trees kept). With both keys set a full search's
    root selects by the network's priors at the temperature, a re-rooted root as a new one (from
    the network's priors again, so nothing compounds), and the actions it visited are, on average
    (over the new roots, and over all), less than a visit short of the counts forced playouts ask
    for (:func:`forced_short`), while some full roots keep actions with a prior and no visit:
    forced playouts open none. A fast search's root selects by the network's priors as they are,
    and its visited actions are on average more than five visits short. With the keys unset no
    pool and no search has them."""
    import catanrl.train.alphazero as az

    monkeypatch.setattr(az, "BatchEvaluator", Peaked)
    common = {"root": "puct", "sims": 96, "fast_sims": 96, "pending": 8, "fast_pending": 8, "full_search_prob": 0.5,
              "dirichlet_noise": False, "temperature_moves": 6, **({"reuse": True} if reuse else {})}
    plain = selfplay(**common)[0]
    assert all({key: getattr(pool.config, key) for key in UNSET} == UNSET for pool in plain.pools)
    assert [{key: options[key] for key in UNSET} for options in plain.options] == [UNSET, UNSET]
    torch.manual_seed(0)
    play, replay, _ = selfplay(**common, **EXPLORE)
    assert {key: getattr(play.full_pool.config, key) for key in UNSET} == EXPLORE
    if reuse:  # one pool: the full searches' settings in its config, each search with its own
        assert [{key: options[key] for key in UNSET} for options in play.options] == [EXPLORE, UNSET]
    else:
        assert repr(play.fast_pool.config) == repr(plain.fast_pool.config)
    watched, started, search = watch(play), {}, play._search

    def tracked(pool, env, full, seed, stats):  # reuse: what each search began with
        sid = search(pool, env, full, seed, stats)
        started[sid] = (full, int(pool.visits(sid).sum()))
        return sid

    play._search = tracked
    rng, stats = np.random.default_rng(1), {"leaves": 0.0, "full": 0.0, "depth": 0.0, "max_depth": 0.0}
    rows = []  # (full, carried visits, the priors in use are not the network's, visits short, unvisited actions)
    for step in range(20):
        started.clear()
        for pool in watched:
            pool.roots.clear()
        play.step(0, step, rng, replay, stats)
        for k, pool in enumerate(watched):
            for sid, (used, network, visits) in pool.roots.items():
                full, carried = started[sid] if reuse else (k == 0, 0)
                if full:
                    assert np.allclose(used, tempered(network, 1.25), atol=1e-6)
                else:
                    assert np.array_equal(used, network)
                rows.append((full, carried, not np.array_equal(used, network), forced_short(used, visits, 2.0),
                             ((used > 0) & (visits == 0)).sum()))
    full, carried, moved, short, unvisited = np.array(rows, dtype=np.float64).T
    new = (full == 1) & (carried == 0)
    assert play.games > 5 and (full == 0).sum() > 30 and (full == 1).sum() > 25 and moved[full == 1].sum() > 25
    assert new.sum() > 5 and short[new].mean() < 1.0 and short[full == 1].mean() < 1.0
    assert short[full == 0].mean() > 5.0 and (unvisited[full == 1] > 0).sum() > 2
    assert ((full == 1) & (carried > 0)).sum() > (10 if reuse else -1)  # re-rooted full searches


def test_root_exploration_under_reuse_is_the_two_pools(monkeypatch):
    """With both keys set (and Dirichlet noise) a new search under reuse, the keys its own options,
    is the search of the two pools, the keys the full pool's config: with the trees dropped before
    every step the same seeds play the same moves and file the same rows and targets. They are not
    the targets of the keys unset."""
    import catanrl.train.alphazero as az

    monkeypatch.setattr(az, "BatchEvaluator", Peaked)
    common = {"root": "puct", "sims": 32, "fast_sims": 8, "pending": 4, "fast_pending": 2, "full_search_prob": 0.5,
              "temperature_moves": 6}
    boards, replays = {}, {}
    for name, extra in (("pools", EXPLORE), ("reuse", {**EXPLORE, "reuse": True}), ("unset", {})):
        torch.manual_seed(0)  # the same weights
        play, replay, _ = selfplay(**common, **extra)
        rng, stats = np.random.default_rng(1), {"leaves": 0.0, "full": 0.0, "depth": 0.0, "max_depth": 0.0}
        boards[name] = []
        for step in range(16):
            play.drop_trees()
            play.step(0, step, rng, replay, stats)
            boards[name].append(play.buffers["observations"].copy())
        assert stats.get("reused", 0.0) == 0.0
        replays[name] = replay
    for a, b in zip(boards["pools"], boards["reuse"], strict=True):
        assert np.array_equal(a, b)
    off, on, unset = replays["pools"], replays["reuse"], replays["unset"]
    assert on.size == off.size > 0 and int(off.has_policy[: off.size].sum()) > 10
    for key in ("obs", "has_policy", "value", "present", "policy"):
        assert np.array_equal(getattr(on, key)[: on.size], getattr(off, key)[: off.size])
    assert unset.size != off.size or not np.array_equal(unset.policy[: unset.size], off.policy[: off.size])


def test_pruned_visits_take_forced_playouts_back():
    """A hand-made root of 600 visits at c_puct 0.75 that forced playouts (k = 2) shaped: every
    action but the first sits at the ``ceil(sqrt(2 * P * 600))`` visits they force. Action 0, the
    most visited, keeps its visits and sets the bar. 1 (a worse Q) is cut to the visits its value
    earns; 2 (a Q just under the bar) has earned more than it was forced to and keeps them; 3 (Q
    above the bar) keeps all; 4 and 5 (small priors, worse Qs: forced visits and nothing else)
    lose all."""
    c, k = 0.75, 2.0
    weights = {0: 0.894, 1: 0.05, 2: 0.03, 3: 0.02, 4: 0.004, 5: 0.002}
    q = {0: 0.60, 1: 0.30, 2: 0.59, 3: 0.90, 4: 0.20, 5: 0.55}
    forced = {a: int(np.ceil(np.sqrt(k * weights[a] * 600))) for a in range(1, 6)}
    assert forced == {1: 8, 2: 6, 3: 5, 4: 3, 5: 2}
    visits = {0: 600 - sum(forced.values()), **forced}
    logits, legal, n, values, prior = hand_root(weights, visits, q)

    def score(action: int, count: float) -> float:
        return q[action] + c * prior[action] * np.sqrt(601.0) / (1.0 + count)

    bar = score(0, visits[0])
    kept = pruned_visits(logits, legal, n, values, c_puct=c)
    assert kept[0] == visits[0] == 576
    assert kept[1] == 2 and score(1, 2) <= bar < score(1, 1)
    assert kept[2] == 6 and score(2, 6) > bar  # PUCT was about to visit it anyway
    assert q[3] >= bar and kept[3] == 5
    assert kept[4] == 0 and score(4, 0) < bar and kept[5] == 0 and score(5, 0) < bar  # not worth a visit
    assert kept.sum() == 576 + 2 + 6 + 5


def test_a_pruned_target_drops_forced_playouts_and_keeps_the_most_visited(monkeypatch):
    """Real PUCT searches with forced playouts and nothing else (no Dirichlet noise, no root
    temperature) on a peaked prior, policy_target: pruned, through SelfPlay.step. The forced
    playouts put visits on the visited actions that the same self-play without them leaves several
    short of ``ceil(sqrt(2 * prior * visits))`` (:func:`forced_short`), and open no action: some
    with a prior stay unvisited. The pruned targets keep the most visited action's visits and are
    distributions inside the visit distributions; with forced playouts they cut the visits of far
    more of the other visited actions and take a larger share of the visits out."""
    import catanrl.train.alphazero as az

    monkeypatch.setattr(az, "BatchEvaluator", Peaked)
    common = {"root": "puct", "sims": 96, "fast_sims": 8, "pending": 8, "fast_pending": 8, "full_search_prob": 0.5,
              "dirichlet_noise": False, "policy_target": "pruned", "temperature_moves": 6}
    found = {}
    for name, extra in (("plain", {}), ("forced", {"forced_playouts": 2.0})):
        torch.manual_seed(0)  # the same weights
        play, replay, _ = selfplay(**common, **extra)
        play.monitor = seen = Seen()
        rng, stats = np.random.default_rng(1), {"leaves": 0.0, "full": 0.0, "depth": 0.0, "max_depth": 0.0}
        for step in range(20):
            play.step(0, step, rng, replay, stats)
        obs, raw, pruned, share = (np.concatenate(part) for part in zip(*seen.steps, strict=True))
        assert len(obs) > 25
        legal = obs[:, play.mask] > 0
        logits, _ = play.evaluator(obs)
        z = np.where(legal, logits.astype(np.float64), -np.inf)
        prior = np.exp(z - z.max(1, keepdims=True))
        prior /= prior.sum(1, keepdims=True)
        raw, pruned = raw.astype(np.float64), pruned.astype(np.float64)
        assert np.all(pruned[~legal] == 0) and np.allclose(pruned.sum(1), 1.0, atol=2e-3)
        assert np.all(pruned[raw == 0] == 0)  # nothing is added
        rows = np.arange(len(raw))
        top = np.where(raw == raw.max(1, keepdims=True), prior, -1.0).argmax(1)  # most visited, then the larger prior
        assert np.all(pruned[rows, top] >= raw[rows, top])  # keeps its visits
        assert np.all((share >= 0) & (share < 1))
        visits = np.rint(raw * 96)
        short = np.array([forced_short(p[ok], n[ok], 2.0) for p, n, ok in zip(prior, visits, legal, strict=True)])
        side = (raw > 0) & (np.arange(raw.shape[1]) != top[:, None])  # visited, not the one that sets the bar
        found[name] = (share, short, (pruned[side] < raw[side] - 1e-6).mean(), legal & (prior > 1e-30) & (raw == 0))
    share, short, cut, unvisited = found["forced"]
    plain_share, plain_short, plain_cut, _ = found["plain"]
    assert short.mean() < 1.0 and plain_short.mean() > 5.0  # forced: the visited actions have their counts
    assert unvisited.any(1).sum() > 5  # and no action was opened for them
    assert cut > 0.3 and plain_cut < 0.1  # the forced visits are taken back out of the target
    assert share.mean() > plain_share.mean() + 0.05


def test_a_run_with_root_exploration_trains_and_logs(monkeypatch):
    """Through RunWriter, both keys set (a peaked prior, Dirichlet noise, pruned targets), with the
    two pools and with reuse: the runs finish, their full searches (and only they) carry the keys,
    and the pruned targets and the losses are logged."""
    import catanrl.train.alphazero as az

    monkeypatch.setattr(az, "BatchEvaluator", Peaked)
    plays, init = [], SelfPlay.__init__

    def built(self, *args, **kwargs):
        init(self, *args, **kwargs)
        plays.append(self)

    monkeypatch.setattr(SelfPlay, "__init__", built)
    common = {"root": "puct", "sims": 16, "fast_sims": 4, "pending": 2, "policy_target": "pruned", "iterations": 3}
    for name, extra in (("pools", {}), ("reuse", {"reuse": True})):
        writer = run(variant(name, **common, **EXPLORE, **extra))
        run_ = load_experiment(f"az/{name}")
        assert writer.status == "finished" and [c.epoch for c in run_.checkpoints()] == [0, 1, 2, 3]
        assert EXPLORE.items() <= run_.config["train"].items()
        play = plays[-1]
        assert {key: getattr(play.full_pool.config, key) for key in UNSET} == EXPLORE
        assert [{key: options[key] for key in UNSET} for options in play.options] == [EXPLORE, UNSET]
        assert play.reuse or {key: getattr(play.fast_pool.config, key) for key in UNSET} == UNSET
        metrics = run_.metrics()
        assert [m["epoch"] for m in metrics] == [1, 2, 3] and metrics[-1]["replay"] > 0
        assert all(0.0 < m["target/pruned"] < 1.0 and m["selfplay/leaves_per_s"] > 0 for m in metrics)
        assert "train/policy_loss" in metrics[-1] and np.isfinite(metrics[-1]["train/policy_loss"])
    assert load_experiment("az/pools").config_hash != load_experiment("az/reuse").config_hash

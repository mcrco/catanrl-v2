"""The world model's network, losses and trainer (catanrl.world.model, .features, .losses,
.data, .train): the feature kinds and grids against rows of real games; the model's size
beside graph-m's; the memory (a batch of consecutive steps is those steps one at a time, a
reset starts from zero, nothing of a later step reaches an earlier state); the predictor
(the state itself at the start, any horizon); streams of episodes cut into batches; rollouts
that stop at a game's end; and a tiny run that trains, checkpoints, resumes and reloads."""

from __future__ import annotations

import dataclasses
import json

import cppanatron as cpp
import numpy as np
import pytest
import torch

from catanrl import games
from catanrl.envs.encoding import dims_for
from catanrl.models.rows import canonical_feature_names
from catanrl.world.data import StreamBatcher, episode_tensors, split_games
from catanrl.world.features import GROUPS, binary_features, feature_steps, group_indices
from catanrl.world.gamelog import EpisodeEncoder, HeuristicPolicy, record_games
from catanrl.world.losses import LOSS_DEFAULTS, Stats, Tables, compute, to_device
from catanrl.world.model import WORLD_DEFAULTS, WorldModel
from catanrl.world.train import load_config, load_model, resolve_config, summarize, train

TINY = {"hidden": 32, "global_hidden": 16, "head_hidden": 32, "seat_hidden": 16, "relation_hidden": 4,
        "attention_hidden": 8, "attention_heads": 2, "memory": 16, "event_hidden": 16, "readout_hidden": 16,
        "observer_head_hidden": 16, "belief_hidden": 16, "chance_hidden": 16, "effect_hidden": 8}
GAMES = ("base-2p-fr", "base-4p")


def record(name: str, count: int = 4, seed: int = 5):
    config = games.load_game(name)
    space = cpp.GraphActionSpace(cpp.EncoderDims(**dims_for([config])))
    return record_games(config, HeuristicPolicy(space, epsilon=0.3), range(count), seed=seed, in_flight=4)


@pytest.fixture(scope="module", params=GAMES)
def log(request):
    return record(request.param)


@pytest.fixture(scope="module")
def episodes(log):
    encoder = EpisodeEncoder(log.config, log.meta["dims"])
    return [episode for i in range(len(log)) for episode in encoder.encode(log[i])]


def tiny_model(log, seed: int = 0) -> WorldModel:
    torch.manual_seed(seed)
    return WorldModel({"args": TINY}, log.meta["dims"], {"level": "private"}).eval()


def batch_of(episodes, streams: int, length: int) -> dict[str, torch.Tensor]:
    return to_device(next(StreamBatcher((episode_tensors(e) for e in episodes), streams, length)), "cpu")


# ---------------------------------------------------------------- features


def test_feature_kinds_and_grids_hold_on_real_rows(log, episodes):
    model = tiny_model(log)
    names = model.plain_names
    assert names == canonical_feature_names()
    binary = binary_features(names)
    steps = feature_steps(names, log.config)
    obs = torch.from_numpy(np.concatenate([e["obs"] for e in episodes[:2]]))
    rows = model.encoder.reader.base(obs)
    blocks = {"global": rows.glob, "players": rows.players, "tiles": rows.tiles, "nodes": rows.nodes,
              "edges": rows.edges}
    for block, values in blocks.items():
        flat = values.reshape(-1, values.shape[-1])
        for j, name in enumerate(names[block]):
            column = flat[:, j]
            if binary[block][j]:
                assert set(column.unique().tolist()) <= {0.0, 1.0}, (block, name)
                assert steps[block][j] == 1.0
            elif steps[block][j] > 0:
                counts = column / steps[block][j]
                assert torch.allclose(counts, counts.round(), atol=2e-3), (block, name)
            else:   # a ratio no step moves: constant per entity over a game
                per_game = values[: episodes[0]["obs"].shape[0], ..., j]
                assert (per_game == per_game[:1]).all(), (block, name)
    moved = {name for group, (block, prefixes) in GROUPS.items() for name in names[block] if name.startswith(prefixes)}
    for block, values in blocks.items():   # every feature a game changes is in a reported group
        game = values[: episodes[0]["obs"].shape[0]]
        changed = (game != game[:1]).flatten(0, -2).any(dim=0)
        for j, name in enumerate(names[block]):
            assert not changed[j] or name in moved or name == "turn", (block, name)
    assert set(group_indices(names)) == set(GROUPS)


# ---------------------------------------------------------------- the network


def test_the_model_is_graph_ms_size_at_play():
    dims = {"max_players": 2, "max_tiles": 19, "max_nodes": 54, "max_edges": 72}
    counts = WorldModel({"args": {}}, dims, {"level": "private"}).parameter_counts()
    assert counts["total"] == counts["play"] + counts["predictor"] + counts["heads"]
    graph_m_at_play = 2_331_908      # az-2p-graph-m-uniform's trunk, policy head and value head
    assert abs(counts["play"] / graph_m_at_play - 1.0) < 0.06
    other = WorldModel({"args": {}}, {**dims, "max_players": 4}, {"level": "private"}).parameter_counts()
    assert other == counts            # as the graph networks: no weight depends on the dims
    with pytest.raises(ValueError, match="unknown world model args"):
        WorldModel({"args": {"lstm_hidden": 8}}, dims, {"level": "private"})
    assert set(TINY) <= set(WORLD_DEFAULTS)


def test_a_batch_of_steps_is_the_steps_one_by_one(log, episodes):
    model = tiny_model(log)
    batch = batch_of(episodes, 2, 12)
    state, _, memory = model.encoder(batch["obs"], batch["event"], model.initial_memory(2), batch["reset"])
    stepped = model.initial_memory(2)
    for t in range(12):
        one, _, stepped = model.encoder(batch["obs"][:, t : t + 1], batch["event"][:, t : t + 1], stepped,
                                        batch["reset"][:, t : t + 1])
        for a, b in zip(one.tensors(), state.tensors()):
            assert torch.allclose(a, b.view(2, 12, *b.shape[1:])[:, t], atol=1e-5)
    for a, b in zip(memory, stepped):
        assert torch.allclose(a, b, atol=1e-5)


def test_a_reset_starts_from_zero_and_the_past_is_all_a_state_reads(log, episodes):
    model = tiny_model(log)
    first, second = episodes[0], episodes[1]
    cut = 9
    joined = {key: np.concatenate((first[key][-cut:], second[key][:cut])) for key in ("obs", "event")}
    obs = torch.from_numpy(joined["obs"])[None]
    event = torch.from_numpy(joined["event"])[None]
    reset = torch.zeros(1, 2 * cut, dtype=torch.bool)
    reset[0, cut] = True
    dirty = tuple(torch.randn_like(m) for m in model.initial_memory(1))
    state, _, _ = model.encoder(obs, event, dirty, reset)
    fresh, _, _ = model.encoder(obs[:, cut:], event[:, cut:], model.initial_memory(1),
                                torch.zeros(1, cut, dtype=torch.bool))
    for a, b in zip(state.tensors(), fresh.tensors()):
        assert torch.allclose(a[cut:], b, atol=1e-5)
    changed = obs.clone()
    changed[0, cut + 4 :] = torch.from_numpy(first["obs"][: cut - 4])      # another future
    other, _, _ = model.encoder(changed, event, dirty, reset)
    for a, b in zip(state.tensors(), other.tensors()):
        assert torch.equal(a[: cut + 4], b[: cut + 4])
        assert not torch.equal(a[cut + 4 :], b[cut + 4 :])
    remembered, _, _ = model.encoder(obs, event, dirty, torch.zeros_like(reset))
    assert not torch.allclose(remembered.seats[cut:], state.seats[cut:], atol=1e-5)   # the memory is read


def test_the_predictor_starts_as_the_identity_and_runs_on_its_own_output(log, episodes):
    model = tiny_model(log)
    batch = batch_of(episodes, 2, 8)
    state, emb, _ = model.encoder(batch["obs"], batch["event"], model.initial_memory(2), batch["reset"])
    nxt = batch["next"].flatten(0, 1)
    plain = model.plain_features(emb.rows)
    one, embeddings, readout, features = model.imagine(state, emb.context, emb.relations, plain, nxt)
    for a, b in zip(one.tensors(), state.tensors()):
        assert a.shape == b.shape
        assert (a - b).abs().mean() < 0.05 * b.abs().mean()
    # The readout starts as the row before it: flags by a confident logit, ratios as they are.
    for block, value in features.items():
        assert value.shape == plain[block].shape and not value.requires_grad
        assert torch.allclose(value, plain[block], atol=0.2), block      # a fraction of a count
        binary = model.readout.binary(block)
        assert (readout[block][..., binary].abs() > 5.0).all()
    relations = model.row_relations(features, emb.context)                    # who owns what, from the row
    assert relations.node_from_seat.shape == emb.relations.node_from_seat.shape
    assert torch.allclose(relations.node_from_seat[:, :2], emb.relations.node_from_seat[:, :2], atol=0.05)
    _, embeddings, _, _ = model.imagine(one, emb.context, relations, features, nxt)
    assert model.policy_logits(embeddings, emb.rows.mask).shape == (16, model.num_actions)
    assert model.value_logits(embeddings, emb.context).shape == (16, model.num_players)
    resources, cards, playable = model.belief_head(embeddings, features)
    assert resources.shape == (16, 6, 5, 25) and cards.shape == (16, 6, 5, 8) and playable.shape == (16, 6, 4)


def test_the_belief_reads_a_count_and_how_sure_it_is(log, episodes):
    """A bell over the counts around the head's mean: sharper with more precision."""
    model = tiny_model(log)
    batch = batch_of(episodes, 1, 4)
    state, emb, _ = model.encoder(batch["obs"], batch["event"], model.initial_memory(1), batch["reset"])
    resources, _, _ = model.belief_head(model.embeddings(state, emb.context), model.plain_features(emb.rows))
    probabilities = torch.softmax(resources, dim=-1)
    peak = probabilities.argmax(-1)
    counts = model.belief_head.resource_counts
    mean = (probabilities * counts).sum(-1)
    assert (probabilities.amax(-1) < 0.9).all()                       # about a card either way at the start
    assert ((mean - peak).abs() < 1.5).all()
    left = torch.take_along_dim(probabilities, (peak - 1).clamp_min(0)[..., None], -1)
    assert (left.squeeze(-1) <= probabilities.amax(-1)).all()


def test_a_seat_receives_the_sum_over_its_buildings(log, episodes):
    """The relations a count has to cross are sums: twice the buildings, twice the message."""
    model = tiny_model(log)
    episode = episodes[0]
    obs = torch.from_numpy(episode["obs"][-1:])
    event = torch.from_numpy(episode["event"][-1:])
    emb = model.encoder.embed(obs, event)
    rel = emb.relations
    settlements = rel.node_from_seat[0, 0].sum(dim=0)            # per seat
    assert settlements.max() >= 2
    assert torch.equal(rel.seat_from_node[0, 0].sum(dim=1), settlements)
    assert torch.equal(rel.seat_from_node[0, 1].sum(dim=1), rel.node_from_seat[0, 1].sum(dim=0))
    assert torch.allclose(rel.seat_from_tile[0].sum(dim=1) * 6.0, rel.tile_from_seat[0].sum(dim=0))
    on_network = rel.seat_from_node[0, 2].sum(dim=1)             # the other relations stay means
    assert torch.allclose(on_network[: log.config.num_players], torch.ones(log.config.num_players))


def test_what_an_event_does_through_what_a_seat_owns_is_a_count(log, episodes):
    """The effect a seat receives grows with its buildings on the tiles a roll is on: twice the
    weight on a tile, twice its message (no normalization on the way to the memory)."""
    from catanrl.world.events import ROLL

    model = tiny_model(log)
    episode = episodes[0]
    rolls = np.flatnonzero(episode["event"][:, ROLL] > 0)
    obs = torch.from_numpy(episode["obs"][rolls[-6:]])
    event = torch.from_numpy(episode["event"][rolls[-6:]])
    emb = model.encoder.embed(obs, event)
    assert emb.effect.shape == (6, 6, TINY["effect_hidden"])
    assert not emb.effect[:, log.config.num_players :].any()                 # absent seats receive nothing
    rel = emb.relations
    plain = model.encoder.reader.plain_widths
    flags = {"global": emb.rows.glob[:, plain["global"] :], "tiles": emb.rows.tiles[..., plain["tiles"] :],
             "nodes": emb.rows.nodes[..., plain["nodes"] :]}
    assert flags["tiles"][..., 1].sum() > 0                                   # a roll's tiles are flagged
    doubled = dataclasses.replace(rel, seat_from_tile=2.0 * rel.seat_from_tile,
                                  seat_from_node=2.0 * rel.seat_from_node)
    tiles, nodes = emb.rows.tiles[..., : plain["tiles"]], emb.rows.nodes[..., : plain["nodes"]]
    again = model.encoder.effect(tiles, nodes, flags, doubled)
    assert torch.allclose(again, 2.0 * emb.effect, atol=1e-5)


def test_the_other_seats_move_is_read_in_the_observers_frame(log, episodes):
    model = tiny_model(log)
    batch = batch_of(episodes, 1, 6)
    state, emb, _ = model.encoder(batch["obs"], batch["event"], model.initial_memory(1), batch["reset"])
    embeddings = model.embeddings(state, emb.context)
    nxt = batch["next"].flatten(0, 1).clone()
    logits = model.observer_logits(embeddings, nxt)
    assert logits.shape == (6, model.num_actions) and torch.isfinite(logits).all()
    offset, (tiles, slots) = model.encoder.reader.events.robber_slot.ne(-1).nonzero()[0].item(), (
        log.meta["dims"]["max_tiles"], log.meta["dims"]["max_players"])
    robber = logits[:, offset : offset + tiles * slots].view(6, tiles, slots)
    nxt[:, 0] = 1
    moved = model.observer_logits(embeddings, nxt)[:, offset : offset + tiles * slots].view(6, tiles, slots)
    assert not torch.allclose(robber, moved)                     # nobody's slot follows the actor


# ---------------------------------------------------------------- batches and losses


def test_streams_continue_from_batch_to_batch(episodes):
    stream = StreamBatcher((episode_tensors(e) for e in episodes), 2, 50)
    seen = [[], []]
    resets = [0, 0]
    batches = 0
    for batch in stream:
        batches += 1
        assert batch["obs"].shape[:2] == (2, 50) and batch["outcome"].shape[:2] == (2, 50)
        for s in range(2):
            seen[s].append(batch["obs"][s])
            resets[s] += int(batch["reset"][s].sum())
    rows = [torch.cat(parts) for parts in seen]
    total = sum(e["obs"].shape[0] for e in episodes)
    assert batches == min(len(r) for r in rows) // 50 and sum(len(r) for r in rows) <= total
    first = torch.from_numpy(episodes[0]["obs"])
    assert torch.equal(rows[0][: len(first)], first)             # stream 0 starts with episode 0, in order
    assert sum(resets) == stream.episodes_started or sum(resets) == stream.episodes_started - 1
    train_games, held = split_games(100, 0.05)
    assert len(train_games) == 95 and held.tolist() == [95, 96, 97, 98, 99]
    with pytest.raises(ValueError):
        split_games(1, 0.5)


def test_rollouts_stop_at_a_games_end(log, episodes):
    model = tiny_model(log)
    tables = Tables(model, log.config, torch.device("cpu"))
    short = [{key: (value[-6:] if key not in ("outcome", "final_vp", "present") else value)
              for key, value in episode.items()} for episode in episodes]   # the last 6 states of each game
    batch = to_device(next(StreamBatcher((episode_tensors(e) for e in short), 2, 12)), "cpu")
    batch["reset"][:, 0] = True
    batch["reset"][:, 6] = True
    memory = model.initial_memory(2)
    loss, stats, _, _ = compute(model, model.encoder, batch, memory, memory, tables,
                                {"horizon": 3, "anchors": 1.0}, detail=True)
    assert torch.isfinite(loss)
    # Anchors are the states 0..8 of each stream; a rollout of k steps counts while it stays in
    # its game (states 0..5 and 6..11): 0..5-k of the first, 6..8 of the second.
    stats = Stats(stats.numbers())
    for k, alive in ((1, 5 + 3), (2, 4 + 3), (3, 3 + 3)):
        for name in (f"latent@{k}", f"row@{k}", f"exact/all@{k}", f"copy/all@{k}", f"im_value@{k}",
                     f"im_value@{k}/brier", f"im_belief@{k}", f"im_belief@{k}/hand_exact"):
            assert stats[name][1] == 2 * alive, name
    assert stats["value"][1] == 24
    means = summarize(stats)
    assert 0.0 <= means["belief/hand_exact"] <= 1.0 and "belief/resource_r2" in means
    assert 0.0 <= means["im_belief@2/hand_exact"] <= 1.0 and "im_belief@2/resource_r2" in means
    # A row held to itself is exact in every group, and the rows before a step are not the rows
    # after it (the copy baseline is below 1).
    assert means["copy/all@1"] < 1.0 and means["copy/state@1"] < 1.0
    assert all(0.0 <= means[f"exact/{group}@1"] <= 1.0 for group in ("state", "all", "bank", "own_cards"))


def test_a_row_is_exactly_itself(log, episodes):
    from catanrl.world.losses import row_exact

    model = tiny_model(log)
    tables = Tables(model, log.config, torch.device("cpu"))
    batch = batch_of(episodes, 2, 12)
    _, emb, _ = model.encoder(batch["obs"], batch["event"], model.initial_memory(2), batch["reset"])
    plain = model.plain_features(emb.rows)
    exact = row_exact(model, tables, plain, plain, emb.context)
    assert all(bool(ok.all()) for ok in exact.values()), [group for group, ok in exact.items() if not ok.all()]
    moved = {block: value.clone() for block, value in plain.items()}
    moved["global"][:, model.plain_names["global"].index("bank_wood")] -= 1.0 / 19.0     # one card off
    off = row_exact(model, tables, moved, plain, emb.context)
    assert not off["bank"].any() and not off["state"].any() and not off["all"].any() and off["own_cards"].all()
    assert set(LOSS_DEFAULTS) >= {"horizon", "anchors", "latent", "row"}


def test_the_losses_reach_every_part(log, episodes):
    torch.manual_seed(0)
    model = WorldModel({"args": TINY}, log.meta["dims"], {"level": "private"})
    tables = Tables(model, log.config, torch.device("cpu"))
    batch = batch_of(episodes, 2, 200)        # deep enough into a game for cities, robbers and cards
    memory = model.initial_memory(2)
    loss, stats, new_memory, _ = compute(model, model.encoder, batch, memory, memory, tables,
                                         {"horizon": 2, "anchors": 1.0})
    loss.backward()
    silent = [name for name, p in model.named_parameters() if p.grad is None or not p.grad.abs().sum() > 0]
    assert not silent, silent
    assert all(not m.requires_grad for m in new_memory)
    counts = stats.numbers()
    assert counts["policy"][1] > 0 and counts["observer"][1] > 0 and counts["roll"][1] > 0


def test_the_trackers_belief_is_the_yardstick(log):
    """The tracker's marginals hold the truth; with two seats a counter knows every hand."""
    from catanrl.world.evaluate import _hypergeometric, tracker_marginals, tracker_statistics
    from catanrl.world.gamelog import LogSet, replay

    assert np.allclose(_hypergeometric(10, 4, 3, 6), [1 / 6, 1 / 2, 3 / 10, 1 / 30, 0, 0])
    assert _hypergeometric(0, 0, 0, 4).tolist() == [1, 0, 0, 0]
    config = log.config
    players = config.num_players
    space = cpp.GraphActionSpace(cpp.EncoderDims(**log.meta["dims"]))
    for mode in (cpp.TrackerMode.EXACT, cpp.TrackerMode.POOL):
        trackers = []
        for t, game, before, action in replay(config, log[0], space):
            if t == 0:
                trackers = [cpp.HandTracker(game, observer, mode) for observer in range(players)]
                continue
            for observer, tracker in enumerate(trackers):
                tracker.observe(before, action, game)
                belief = tracker_marginals(tracker, 25)
                assert np.allclose(belief.sum(-1), 1.0)
                for seat, player in enumerate(game.players):
                    held = belief[seat, np.arange(5), list(player.resources)]
                    assert (held > 0).all()
                    if seat == observer or players == 2:
                        assert np.allclose(held, 1.0)
    logs = LogSet([log])
    exact = summarize(tracker_statistics(logs, range(2), mode="exact"))
    pool = summarize(tracker_statistics(logs, range(2), mode="pool"))
    if players == 2:
        assert exact["belief/hand_exact"] == pool["belief/hand_exact"] == 1.0
    else:
        assert 0.3 < pool["belief/hand_exact"] <= exact["belief/hand_exact"] < 1.0
        assert exact["belief/resource_nll"] <= pool["belief/resource_nll"]
        assert exact["belief/resource_r2"] > 0.8


# ---------------------------------------------------------------- the trainer


def test_a_tiny_run_trains_checkpoints_and_resumes(tmp_path):
    log = record("base-2p-fr", count=8)
    log.save(tmp_path / "logs" / "shard-00000.npz")
    config = {"data": {"logs": str(tmp_path / "logs"), "heldout": 0.25}, "model": {"args": TINY},
              "loss": {"horizon": 2},
              "train": {"steps": 4, "streams": 2, "length": 12, "workers": 0, "log_interval": 2, "eval_interval": 4,
                        "eval_batches": 2, "checkpoint_interval": 2, "warmup": 1}}
    lines: list[str] = []
    run = train(config, "tiny", device="cpu", log=lines.append, root=tmp_path / "runs")
    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    assert [row["step"] for row in rows] == [2, 4]
    assert all(np.isfinite(row["loss"]) for row in rows) and "eval/exact/all@1" in rows[-1]
    assert sorted(p.name for p in (run / "checkpoints").iterdir()) == ["step0000002.pt", "step0000004.pt"]
    model, target, header = load_model(run / "checkpoints" / "step0000004.pt")
    assert header["step"] == 4 and header["game"]["name"] == "base-2p-fr"
    assert header["parameters"] == model.parameter_counts()
    latest, _, _ = load_model(run / "state.pt")
    for a, b in zip(model.parameters(), latest.parameters()):
        assert torch.equal(a, b)
    assert any(not torch.equal(a, b) for a, b in zip(target.parameters(), model.encoder.parameters()))
    # A relaunch with more steps resumes; another config under the name is refused.
    longer = {**config, "train": {**config["train"], "steps": 6}}
    with pytest.raises(ValueError, match="another config"):
        train(longer, "tiny", device="cpu", log=lines.append, root=tmp_path / "runs")
    (run / "config.json").write_text(json.dumps(resolve_config(longer), indent=2, sort_keys=True))
    train(longer, "tiny", device="cpu", log=lines.append, root=tmp_path / "runs")
    assert any("resumed tiny at step 4" in line for line in lines)
    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    assert [row["step"] for row in rows] == [2, 4, 6]
    # More steps as a new run from the old one's weights.
    onward = {**config, "data": {**config["data"], "init": str(run / "checkpoints" / "step0000004.pt")},
              "train": {**config["train"], "steps": 1, "log_interval": 1, "eval_interval": 1}}
    second = train(onward, "tiny-onward", device="cpu", log=lines.append, root=tmp_path / "runs")
    assert any("tiny-onward starts from" in line and "(step 4)" in line for line in lines)
    assert load_model(second / "state.pt")[2]["step"] == 1


def test_configs_refuse_what_they_do_not_know(tmp_path):
    path = tmp_path / "run.yaml"
    path.write_text("data: {logs: somewhere}\ntrain: {learning_rate: 3e-4}\n")
    config = load_config(path, {"train.steps": 7, "model.args.memory": 8})
    assert config["train"]["steps"] == 7 and config["model"]["args"]["memory"] == 8
    assert config["train"]["learning_rate"] == 3e-4 and config["obs"] == {"level": "private", "dice_state": False}
    for bad in ({"data": {"logs": "x"}, "trian": {}}, {"data": {"logs": "x"}, "train": {"lr": 1}},
                {"data": {"logs": "x"}, "model": {"args": {"width": 1}}}, {"train": {}}):
        with pytest.raises(ValueError):
            resolve_config(bad)


def test_the_command_line_records_trains_and_measures(tmp_path, capsys):
    """``python -m catanrl.world``: record (resumable by shard), info, train, eval, tracker, in
    the test's own runs directory."""
    import yaml

    from catanrl.world.__main__ import main
    from catanrl.world.train import world_root

    record = ["record", "--game", "base-2p-fr", "--teacher", "heuristic", "--epsilon", "0.3", "--name", "tiny",
              "--games", "6", "--shard", "4", "--in-flight", "4"]
    assert main(record) == 0
    logs = world_root() / "logs" / "tiny"
    assert sorted(p.name for p in logs.iterdir()) == ["shard-00000.npz", "shard-00001.npz"]
    assert main(record) == 0 and "kept (4 games)" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="holds other games"):
        main([*record, "--seed", "1"])
    assert main(["info", "tiny"]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["games"] == 6 and info["policy"] == {"kind": "heuristic", "epsilon": 0.3}
    config = tmp_path / "tiny-run.yaml"
    config.write_text(yaml.safe_dump({
        "data": {"logs": "tiny", "heldout": 0.34}, "model": {"args": TINY}, "loss": {"horizon": 2},
        "train": {"steps": 2, "streams": 2, "length": 10, "workers": 0, "log_interval": 1, "eval_interval": 2,
                  "eval_batches": 1, "checkpoint_interval": 2, "warmup": 1}}))
    assert main(["train", str(config), "--device", "cpu", "--set", "train.seed=3"]) == 0
    run = world_root() / "runs" / "tiny-run"
    assert json.loads((run / "config.json").read_text())["train"]["seed"] == 3
    capsys.readouterr()
    assert main(["eval", "tiny-run", "--device", "cpu", "--streams", "2", "--length", "12", "--workers", "0"]) == 0
    out = capsys.readouterr().out
    result = json.loads((run / "eval.json").read_text())
    assert result["games"] == 2 and result["step"] == 2 and result["horizon"] == 2
    assert "exact/all@2" in result["metrics"] and "belief/resource_r2" in result["metrics"]
    assert "The predictor k steps ahead" in out and "roll" in out
    assert main(["tracker", "tiny", "--heldout", "0.34"]) == 0
    tracked = json.loads(capsys.readouterr().out)
    assert tracked["games"] == 2 and tracked["exact"]["belief/hand_exact"] == 1.0
    assert main(["play", "tiny-run", "--boards", "1", "--against", "heuristic"]) == 0
    assert "tiny-run@2 against heuristic" in capsys.readouterr().out
    played = json.loads((run / "play" / "step0000002-heuristic.json").read_text())
    assert played["games"] == 2 and played["against"] == {"kind": "heuristic", "epsilon": 0.0}
    assert (run / "play" / "step0000002-heuristic.npz").exists()


@pytest.mark.train
def test_the_owned_effect_learns_what_a_roll_pays():
    """What a roll pays is learnable by the path the world model gives it (OwnedEffect: a
    message per tile from its features and the roll's flag, summed over a seat's buildings),
    with no rule given: trained alone on the rolls of 40 games, it has the observer's cards,
    both hand sizes and the bank exactly right after the rolls of 10 other games."""
    from catanrl.models.graph import topology
    from catanrl.models.rows import Rows
    from catanrl.world.events import ROLL
    from catanrl.world.model import OwnedEffect

    log = record("base-2p-fr", count=50, seed=21)
    model = tiny_model(log)
    reader, trunk = model.encoder.reader, model.encoder.trunk
    plain, names = reader.plain_widths, model.plain_names
    cards = [names["players"].index(f"resource_{r}") for r in ("wood", "brick", "sheep", "wheat", "ore")]
    bank = [names["global"].index(f"bank_{r}") for r in ("wood", "brick", "sheep", "wheat", "ore")]
    hand = names["players"].index("hand_size")
    encoder = EpisodeEncoder(log.config, log.meta["dims"])

    def rolls(games_):
        before, after = [], []
        for index in games_:
            episode = encoder.encode(log[index], observers=[0])[0]
            at = np.flatnonzero(episode["event"][1:, ROLL] > 0)          # the state before each roll
            before.append(reader(torch.from_numpy(episode["obs"][at]), torch.from_numpy(episode["event"][at + 1])))
            after.append(reader.base(torch.from_numpy(episode["obs"][at + 1])))
        rows = Rows(*(torch.cat([getattr(r, f.name) for r in before]) for f in dataclasses.fields(Rows)))
        glob_after = torch.cat([r.glob for r in after])
        players_after = torch.cat([r.players for r in after])
        targets = torch.cat((
            (players_after[:, 0, cards] - rows.players[:, 0, cards]) * 19.0,      # the observer's cards
            (players_after[:, :2, hand] - rows.players[:, :2, hand]) * 20.0,      # both hand sizes
            (glob_after[:, bank] - rows.glob[:, bank]) * 19.0), dim=1)            # the bank
        return rows, targets

    def effect_of(module, rows, index):
        tiles, nodes, players = rows.tiles[index], rows.nodes[index], rows.players[index]
        picked = Rows(rows.glob[index], players, tiles, nodes, rows.edges[index], rows.edge_nodes[index],
                      rows.tile_nodes[index], rows.mask[index])
        rel = trunk.relations_from(nodes, picked.edges, tiles, players[..., trunk.present],
                                   topology(picked, trunk.valid))
        flags = {"global": picked.glob[:, plain["global"] :], "tiles": tiles[..., plain["tiles"] :],
                 "nodes": nodes[..., plain["nodes"] :]}
        return module(tiles[..., : plain["tiles"]], nodes[..., : plain["nodes"]], flags, rel)

    torch.manual_seed(0)
    effect = OwnedEffect(plain, reader.events.widths, 16)
    seat = torch.nn.Sequential(torch.nn.Linear(16, 32), torch.nn.ReLU(), torch.nn.Linear(32, 6))
    table = torch.nn.Sequential(torch.nn.Linear(16, 32), torch.nn.ReLU(), torch.nn.Linear(32, 5))

    def predict(rows, index):
        e = effect_of(effect, rows, index)
        by_seat = seat(e)
        return torch.cat((by_seat[:, 0, :5], by_seat[:, :2, 5], table(e.sum(dim=1))), dim=1)

    train_rows, train_targets = rolls(range(40))
    test_rows, test_targets = rolls(range(40, 50))
    optimizer = torch.optim.AdamW([*effect.parameters(), *seat.parameters(), *table.parameters()], lr=2e-3)
    for _ in range(2500):
        index = torch.randint(0, train_targets.shape[0], (256,))
        loss = torch.nn.functional.smooth_l1_loss(predict(train_rows, index), train_targets[index], beta=0.5)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        right = (predict(test_rows, torch.arange(test_targets.shape[0])) - test_targets).abs() < 0.5
    unchanged = (test_targets[:, :5].abs() < 0.5).all(dim=1).float().mean()
    assert unchanged < 0.7                                    # most rolls pay the observer something
    assert right[:, :5].all(dim=1).float().mean() > 0.97      # its five cards
    assert right[:, 5:7].all(dim=1).float().mean() > 0.97     # both hand sizes
    assert right[:, 7:].all(dim=1).float().mean() > 0.95      # the bank

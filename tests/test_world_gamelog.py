"""The world model's events and game logs (catanrl.world.events, catanrl.world.gamelog): a log
survives the disk and replays to the recorded game; recording depends on the seed alone; an
episode's events show a seat exactly what the engine's tracker says that seat sees of each
step (a stolen card to thief and victim, a bought card to its buyer) and index the same
actions in the observer's frame; its rows are the encoder's private rows and its labels the
true cards; event features land on the entity the action touched."""

from __future__ import annotations

import cppanatron as cpp
import numpy as np
import pytest
import torch

from catanrl import games
from catanrl.envs.encoding import HIDDEN_FEATURES, dims_for, hidden_feature_indices, make_encoder
from catanrl.models.rows import canonical_feature_names, feature_names
from catanrl.world.events import (
    ACTION,
    ACTOR,
    CARD,
    HIDDEN,
    NONE,
    ROLL,
    STOLEN,
    ActionFrame,
    EventFeatures,
    EventRowReader,
    null_event,
    step_kinds,
)
from catanrl.world.gamelog import (
    EpisodeEncoder,
    GameLog,
    HeuristicPolicy,
    LogSet,
    ReplayDrift,
    record_games,
    replay,
)

GAMES = ("base-2p-fr", "base-4p")


def record(name: str, count: int = 3, seed: int = 11, in_flight: int = 2, epsilon: float = 0.3) -> GameLog:
    """Games of the engine's F with random moves mixed in (robbers, cards and trades all occur)."""
    config = games.load_game(name)
    space = cpp.GraphActionSpace(cpp.EncoderDims(**dims_for([config])))
    return record_games(config, HeuristicPolicy(space, epsilon=epsilon), range(count), seed=seed, in_flight=in_flight)


@pytest.fixture(scope="module", params=GAMES)
def log(request) -> GameLog:
    return record(request.param)


def test_a_log_survives_the_disk(log, tmp_path):
    path = log.save(tmp_path / "shard-00000.npz")
    loaded = GameLog.load(path)
    assert loaded.meta == log.meta and len(loaded) == len(log) == 3
    for name, array in log.arrays.items():
        assert np.array_equal(loaded.arrays[name], array, equal_nan=True), name
        assert loaded.arrays[name].dtype == array.dtype, name
    log.save(tmp_path / "shard-00001.npz")
    both = LogSet.load(tmp_path)
    assert len(both) == 6 and both.total_steps == 2 * log.total_steps
    assert np.array_equal(both[4].action, log[1].action)


def test_recording_depends_on_the_seed_alone(log):
    name = log.config.name
    again = record(name, in_flight=1)
    for key, array in log.arrays.items():
        assert np.array_equal(again.arrays[key], array, equal_nan=True), key
    other = record(name, seed=12)
    assert not np.array_equal(other.arrays["map_seed"], log.arrays["map_seed"])


def test_a_log_holds_whole_games(log):
    for i in range(len(log)):
        game = log[i]
        assert game.steps > 50 and game.winner >= 0
        assert game.final_vps[game.winner] >= log.config.victory_points_to_win
        rolls = game.dice[:, 0] > 0
        assert rolls.any() and ((game.dice[rolls] >= 1) & (game.dice[rolls] <= 6)).all()
        assert (game.action[rolls] == 0).all()                      # ROLL is the action space's first index
        assert (game.teacher_probs[game.forced] == 0).all()
        assert np.allclose(game.teacher_probs[~game.forced].sum(axis=1), 1.0)
        assert (game.teacher_actions[~game.forced, 0] == game.action[~game.forced]).all()


def test_a_replay_that_ends_elsewhere_is_refused(log):
    config = log.config
    space = cpp.GraphActionSpace(cpp.EncoderDims(**log.meta["dims"]))
    game = log[0]
    assert sum(1 for _ in replay(config, game, space)) == game.steps + 1
    game.final_bank = game.final_bank.copy()
    game.final_bank[0] += 1
    with pytest.raises(ReplayDrift, match="ended at"):
        list(replay(config, game, space))
    game = log[1]
    game.actor = game.actor.copy()
    game.actor[5] = (game.actor[5] + 1) % config.num_players
    with pytest.raises(ReplayDrift, match="is to move"):
        list(replay(config, game, space))


def test_the_observers_frame_is_a_relabelling():
    for players in (2, 3, 4, 6):
        dims = {"max_players": players, "max_tiles": 19, "max_nodes": 54, "max_edges": 72}
        frame = ActionFrame(cpp.GraphActionSpace(cpp.EncoderDims(**dims)).layout())
        actions = np.arange(frame.size)
        for count in range(2, players + 1):
            legal = actions[(frame.robber_slot < count)]            # a game's robber slots are its seats
            for slot in range(count):
                seen = frame.observer_action(legal, slot, count)
                assert sorted(seen) == sorted(legal)
                assert np.array_equal(frame.actor_action(seen, slot, count), legal)
                same = ~frame.is_robber(legal)
                assert np.array_equal(seen[same], legal[same])
            assert np.array_equal(frame.observer_action(legal, 0, count), legal)   # the observer's own moves


def test_events_show_what_the_seat_sees(log):
    """Against the engine's own account of what a seat sees of a step (HandTracker.events)."""
    config = log.config
    players = config.num_players
    encoder = EpisodeEncoder(config, log.meta["dims"])
    frame = encoder.frame
    seen_steal = seen_hidden_steal = seen_card = 0
    for i in range(len(log)):
        game = log[i]
        episodes = encoder.encode(game)
        for t, state, before, action in replay(config, game, encoder.space):
            if t == 0:
                continue
            for observer, episode in enumerate(episodes):
                event = episode["event"][t]
                actor = int(game.actor[t - 1])
                assert event[ACTOR] == (actor - observer) % players
                assert frame.actor_action(event[ACTION], event[ACTOR], players) == game.action[t - 1]
                assert (event[ROLL] > 0) == (action.action_type == cpp.ActionType.ROLL)
                if event[ROLL]:
                    assert event[ROLL] + 1 == int(game.dice[t - 1].sum())
                tracked = cpp.HandTracker.events(before, action, state, observer)
                steals = [e for e in tracked if e.type == cpp.TrackerEventType.STEAL]
                buys = [e for e in tracked if e.type == cpp.TrackerEventType.BUY_DEVELOPMENT_CARD]
                if steals:
                    shown = steals[0].resource
                    assert event[STOLEN] == (HIDDEN if shown is None else shown.value)
                    assert (shown is not None) == (observer in (steals[0].player, steals[0].other))
                    victim = frame.victim_slot(event[ACTION], event[ACTOR])
                    assert (observer + int(victim)) % players == steals[0].other
                    seen_steal += shown is not None
                    seen_hidden_steal += shown is None
                else:
                    assert event[STOLEN] == NONE
                if buys:
                    shown = buys[0].development_card
                    assert event[CARD] == (HIDDEN if shown is None else shown.value)
                    assert (shown is not None) == (observer == actor)
                    seen_card += 1
                else:
                    assert event[CARD] == NONE
    assert seen_steal and seen_card and (players == 2 or seen_hidden_steal)


def test_an_episode_is_the_seats_rows_and_the_true_cards(log):
    config = log.config
    dims = log.meta["dims"]
    players = config.num_players
    encoder = EpisodeEncoder(config, dims)
    private = make_encoder(dims, "private")
    names = list(private.feature_names("players"))
    hidden = hidden_feature_indices(names)
    resources = [names.index(f"resource_{r}") for r in ("wood", "brick", "sheep", "wheat", "ore")]
    offset, (slots, width) = private.layout()["players"]
    game = log[2]
    episodes = encoder.encode(game)
    noop = encoder.frame.noop
    for observer, episode in enumerate(episodes):
        states = game.steps + 1
        assert all(value.shape[0] == states for key, value in episode.items()
                   if key not in ("outcome", "final_vp", "present"))
        assert np.array_equal(episode["event"][0], null_event(noop)) and np.array_equal(episode["next"][-1],
                                                                                         null_event(noop))
        assert np.array_equal(episode["event"][1:], episode["next"][:-1])
        assert episode["has_next"].sum() == game.steps and not episode["has_next"][-1]
        assert np.array_equal(episode["next_forced"][:-1], game.forced)
        assert episode["outcome"].sum() == 1.0 and episode["outcome"][(game.winner - observer) % players] == 1.0
        assert episode["present"].sum() == players
        assert np.array_equal(episode["has_teacher"][:-1], ~game.forced)
        for t, state, _, _ in replay(config, game, encoder.space):
            row = episode["obs"][t]
            assert np.array_equal(row, private.encode(state, observer))
            block = row[offset : offset + slots * width].reshape(slots, width)
            assert not block[1:, hidden].any()                       # no other seat's cards in the row
            for slot in range(players):
                seat = state.players[(observer + slot) % players]
                assert tuple(episode["hands"][t, slot]) == tuple(seat.resources)
                assert tuple(episode["cards"][t, slot]) == tuple(seat.development_cards)
                full = episode["players_full"][t, slot]
                bank = np.array(config.resource_bank, dtype=np.float32)
                assert np.allclose(full[resources] * bank, seat.resources)
            assert np.allclose(episode["odds"][t], state.roll_probabilities())
            assert episode["turns_left"][t] == game.turns - state.num_turns
    assert len(HIDDEN_FEATURES) == len(hidden)


def test_teacher_actions_are_in_the_observers_frame(log):
    """A robber move the teacher weighs for another seat names its victim by the observer's slots."""
    config = log.config
    players = config.num_players
    encoder = EpisodeEncoder(config, log.meta["dims"])
    game = log[0]
    for observer, episode in enumerate(encoder.encode(game)):
        slots = (game.actor.astype(np.int64) - observer) % players
        back = encoder.frame.actor_action(episode["teacher_actions"][:-1], slots[:, None], players)
        assert np.array_equal(back, game.teacher_actions)
        assert np.allclose(episode["teacher_probs"][:-1], game.teacher_probs)


def test_event_features_land_where_the_action_did(log):
    dims = log.meta["dims"]
    space = cpp.GraphActionSpace(cpp.EncoderDims(**dims))
    layout = space.layout()
    features = EventFeatures(layout)
    frame = ActionFrame(layout)
    names = space.names()
    kinds = step_kinds(names)
    assert (kinds[:-1] >= 0).all() and kinds[-1] == -1
    encoder = EpisodeEncoder(log.config, dims)
    episode = encoder.encode(log[0])[-1]
    event = torch.from_numpy(episode["event"])
    out = features(event, tiles=dims["max_tiles"], nodes=dims["max_nodes"], edges=dims["max_edges"])
    assert {name: value.shape[-1] for name, value in out.items()} == features.widths
    assert not any(value[0].any() for name, value in out.items() if name != "global")      # the null event
    assert out["global"][0].sum() == 1 and out["global"][0, frame.num_classes - 1] == 1
    for t in range(1, len(event)):
        action, actor = int(event[t, ACTION]), int(event[t, ACTOR])
        name = names[int(frame.actor_action(action, actor, log.config.num_players))]
        assert out["players"][t, :, 0].tolist() == [float(k == actor) for k in range(6)]
        touched = {"nodes": out["nodes"][t].sum(-1), "edges": out["edges"][t, :, 0], "tiles": out["tiles"][t, :, 0]}
        assert not out["tiles"][t, :, 1].any()                       # no row given: no tile reads as rolled
        where = {"SETTLEMENT@": "nodes", "CITY@": "nodes", "ROAD@": "edges", "ROBBER@": "tiles"}
        block = next((b for prefix, b in where.items() if name.startswith(prefix)), None)
        for b, flags in touched.items():
            assert flags.sum() == (b == block)
        if block is not None:
            assert int(touched[block].argmax()) == int(name.split("@")[1].split("/")[0])
        if name.startswith(("SETTLEMENT@", "CITY@")):
            assert out["nodes"][t].sum(0).tolist() == [float(name[0] == "S"), float(name[0] == "C")]
        victim = int(frame.victim_slot(action, actor))
        assert out["players"][t, :, 1].tolist() == [float(k == victim) for k in range(6)]
        roll = out["global"][t, frame.num_classes : frame.num_classes + 11]
        assert roll.sum() == (event[t, ROLL] > 0) and (not event[t, ROLL] or int(roll.argmax()) == event[t, ROLL] - 1)


def test_the_event_reader_widens_the_rows(log):
    dims = log.meta["dims"]
    encoder = make_encoder(dims, "private")
    layout = {name: (int(o), tuple(int(s) for s in shape)) for name, (o, shape) in encoder.layout().items()}
    reader = EventRowReader(layout, feature_names(dims, "private"), encoder.action_space.layout(),
                            canonical=canonical_feature_names())
    episode = EpisodeEncoder(log.config, dims).encode(log[0])[0]
    obs, event = torch.from_numpy(episode["obs"][:40]), torch.from_numpy(episode["event"][:40])
    plain, wide = reader.base(obs), reader(obs, event)
    for block, width in reader.plain_widths.items():
        attribute = "glob" if block == "global" else block
        a, b = getattr(plain, attribute), getattr(wide, attribute)
        assert b.shape[-1] == reader.widths[block] == width + reader.events.widths[block]
        assert torch.equal(b[..., :width], a)
        assert reader.feature(block, reader.base.canonical[block][3]) == 3
    assert torch.equal(wide.mask, plain.mask) and torch.equal(wide.edge_nodes, plain.edge_nodes)
    assert reader.feature("nodes", "event_city") == reader.plain_widths["nodes"] + 1
    # A roll flags the tiles that carry its total, as the row's own number features say.
    rolled = wide.tiles[..., reader.feature("tiles", "event_rolled")]
    names = reader.base.canonical["tiles"]
    for t in range(len(event)):
        total = int(event[t, ROLL]) + 1 if event[t, ROLL] else 0
        carries = plain.tiles[t, :, names.index(f"number_{total}")] if total not in (0, 7) else torch.zeros(19)
        assert torch.equal(rolled[t], carries)
    assert rolled.sum() > 0

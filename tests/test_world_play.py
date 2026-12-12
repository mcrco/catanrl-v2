"""The world model in a seat (catanrl.world.play): what the player reads while a game is played
is what an episode of the finished game holds for its seat, row for row and event for event;
its decisions are the trained network's on those inputs (the batched encoder over the whole
episode gives the same policy); a match seats every lineup entry in every seat of every board."""

from __future__ import annotations

import cppanatron as cpp
import numpy as np
import pytest
import torch
from test_world_model import TINY

from catanrl import games
from catanrl.envs.encoding import dims_for
from catanrl.world.gamelog import EpisodeEncoder, HeuristicPolicy, lineup_slot, record_games
from catanrl.world.model import WorldModel
from catanrl.world.play import WorldPlayer, play_match


def setup(name: str, seed: int = 0):
    config = games.load_game(name)
    dims = dims_for([config])
    torch.manual_seed(seed)
    model = WorldModel({"args": TINY}, dims, {"level": "private"})
    heuristic = HeuristicPolicy(cpp.GraphActionSpace(cpp.EncoderDims(**dims)), epsilon=0.2)
    return config, dims, model, heuristic


@pytest.mark.parametrize("name", ["base-2p-fr", "base-4p"])
def test_the_player_reads_its_seats_episode(name):
    config, dims, model, heuristic = setup(name)
    players = config.num_players
    world = WorldPlayer(model, config, temperature=1.0, trace=True)
    log, score = play_match(config, [world, *[heuristic] * (players - 1)], boards=1, seed=4, in_flight=3)
    assert len(log) == players == score["games"] and score["boards"] == 1
    assert log.arrays["map_seed"].tolist() == [log.arrays["map_seed"][0]] * players      # one board, every turn
    assert sum(score["wins_by_seat"]) == score["wins"] <= players
    assert log.meta["policy"]["kind"] == "lineup" and log.meta["policy"]["seats"][0]["kind"] == "world"
    encoder = EpisodeEncoder(config, dims)
    for index in range(players):
        game = log[index]
        seat = next(s for s in range(players) if lineup_slot(index, s, players) == 0)
        episode = encoder.encode(game, observers=[seat])[0]              # replays: the log is a real game
        read = world.trace[(index, seat)]
        assert len(read) == game.steps + 1
        assert np.array_equal(np.stack([row for row, _ in read]), episode["obs"])
        assert np.array_equal(np.stack([event for _, event in read]), episode["event"])
        mine = game.actor == seat
        assert (~game.forced[mine]).any() and not world.pending and not world.memory     # all cleaned up
        # Its decisions are the network's on the episode: the batched encoder from an empty
        # memory gives the policy the player logged.
        obs = torch.from_numpy(episode["obs"])[None]
        event = torch.from_numpy(episode["event"])[None]
        reset = torch.zeros(1, obs.shape[1], dtype=torch.bool)
        reset[0, 0] = True
        with torch.no_grad():
            state, emb, _ = model.encoder(obs, event, model.initial_memory(1), reset)
            logits = model.policy_logits(model.embeddings(state, emb.context), emb.rows.mask)
        probabilities = torch.softmax(logits.double(), dim=-1).numpy()
        decided = np.flatnonzero(mine & ~game.forced)
        for step in decided:
            top = int(game.teacher_actions[step, 0])
            assert np.isclose(probabilities[step, top], game.teacher_probs[step, 0], atol=1e-4)
            assert probabilities[step, int(game.action[step])] > 0
            assert np.isfinite(game.teacher_value[step]).all()


def test_a_match_turns_the_lineup_over_every_board():
    config, dims, model, heuristic = setup("base-2p-fr")
    other = HeuristicPolicy(cpp.GraphActionSpace(cpp.EncoderDims(**dims)))
    log, score = play_match(config, [heuristic, other], boards=3, seed=9)
    assert score["games"] == 6 and score["expected"] == 0.5
    assert log.arrays["map_seed"][0] == log.arrays["map_seed"][1] != log.arrays["map_seed"][2]
    winners = log.arrays["winner"]
    first = sum(int(lineup_slot(i, int(w), 2) == 0) for i, w in enumerate(winners) if w >= 0)
    assert score["wins"] == first and 0.0 <= score["interval"][0] <= score["share"] <= score["interval"][1] <= 1.0
    again = record_games(config, [heuristic, other], range(6), seed=9, board=lambda i: i // 2)
    assert np.array_equal(again.arrays["action"], log.arrays["action"])
    with pytest.raises(ValueError, match="names 2 policies"):
        record_games(config, [heuristic], range(2), seed=9)
    world = WorldPlayer(model, config)
    with pytest.raises(ValueError, match="needs the seats' keys"):
        world.decide([], [])

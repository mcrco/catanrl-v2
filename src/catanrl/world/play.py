"""The world model in a seat of a real game.

:class:`WorldPlayer` is a recording policy (:class:`catanrl.world.gamelog.Policy`) that plays
with a trained world model's encoder and policy head. It reads what a player at the table
reads and nothing else: its seat's private row after every step of the game, and the step as
an event (:func:`catanrl.world.gamelog.observer_event`), exactly the rows and events an
episode of the finished game holds for that seat (``tests/test_world_play.py`` compares
them). Between its own decisions the steps queue up; at a decision they go through the
encoder in order, the memory carried along, and the policy head answers on the last state.

:func:`play_match` seats one player against copies of another (or any lineup) on boards each
played once per turn of the lineup, so every entry plays every seat of every board, and
returns the games' log and the first entry's score.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from typing import Any

import cppanatron as cpp
import numpy as np
import torch

from catanrl import games
from catanrl.envs.encoding import dice_state_of, make_encoder
from catanrl.eval.stats import wilson_interval
from catanrl.models.graph import Topology
from catanrl.world.events import ActionFrame, null_event
from catanrl.world.gamelog import (
    TOP_K,
    Decision,
    GameLog,
    Policy,
    Step,
    choose,
    lineup_slot,
    observer_event,
    record_games,
)
from catanrl.world.model import Context, State, WorldModel

Key = tuple[int, int]


class WorldPlayer(Policy):
    """A world model as a seat: its policy head on its encoder's state, the most likely action
    (``temperature`` 0) or a draw from the policy over ``temperature``. ``trace`` keeps every
    row and event the player read, per seat of a game (for tests)."""

    def __init__(self, model: WorldModel, config: games.GameConfig, *, device: str = "cpu",
                 temperature: float = 0.0, name: str | None = None, trace: bool = False) -> None:
        self.model = model.to(device).eval()
        self.device = device
        self.temperature = float(temperature)
        self.name = name
        self.players = config.num_players
        self.encoder = make_encoder(model.dims, model.levels["level"], dice_state_of(model.levels))
        self.frame = ActionFrame(self.encoder.action_space.layout())
        self.null = null_event(self.frame.noop)
        self.pending: dict[Key, list[tuple[np.ndarray, np.ndarray]]] = {}
        self.memory: dict[Key, tuple[torch.Tensor, torch.Tensor] | None] = {}
        self.trace: dict[Key, list[tuple[np.ndarray, np.ndarray]]] | None = {} if trace else None

    def describe(self) -> dict[str, Any]:
        return {"kind": "world", "name": self.name, "temperature": self.temperature,
                "levels": dict(self.model.levels)}

    # ---------------------------------------------------------------- what the seat reads

    def _read(self, key: Key, game: cpp.Game, event: np.ndarray) -> None:
        item = (self.encoder.encode(game, key[1]), event)
        self.pending[key].append(item)
        if self.trace is not None:
            self.trace.setdefault(key, []).append(item)

    def begin(self, key: Key, game: cpp.Game) -> None:
        self.pending[key] = []
        self.memory[key] = None
        self._read(key, game, self.null)

    def saw(self, key: Key, game: cpp.Game, step: Step) -> None:
        self._read(key, game, observer_event(step, key[1], self.players, self.frame))

    def end(self, key: Key) -> None:
        self.pending.pop(key, None)
        self.memory.pop(key, None)

    # ---------------------------------------------------------------- deciding

    @torch.no_grad()
    def _catch_up(self, keys: Sequence[Key]):
        """Run every queued step of ``keys`` through the encoder, in order, and return the
        state, the context and the action mask after each key's last one (in ``keys``' order)."""
        model, device = self.model, self.device
        queues = [self.pending[key] for key in keys]
        zero = model.initial_memory(1, device)
        last: dict[int, tuple] = {}
        for position in range(max(len(queue) for queue in queues)):
            rows = [i for i, queue in enumerate(queues) if position < len(queue)]
            obs = torch.from_numpy(np.stack([queues[i][position][0] for i in rows])).to(device).unsqueeze(1)
            event = torch.from_numpy(np.stack([queues[i][position][1] for i in rows])).to(device).unsqueeze(1)
            fresh = [self.memory[keys[i]] is None for i in rows]
            held = [zero if self.memory[keys[i]] is None else self.memory[keys[i]] for i in rows]
            memory = (torch.cat([m[0] for m in held]), torch.cat([m[1] for m in held]))
            reset = torch.tensor(fresh, device=device).unsqueeze(1)
            state, emb, memory = model.encoder(obs, event, memory, reset)
            for j, i in enumerate(rows):
                self.memory[keys[i]] = (memory[0][j : j + 1], memory[1][j : j + 1])
                if position == len(queues[i]) - 1:
                    pick = torch.tensor([j], device=device)
                    last[i] = (state.index(pick), emb.context.index(pick), emb.rows.mask[j : j + 1])
        for queue in queues:
            queue.clear()
        states, contexts, masks = zip(*(last[i] for i in range(len(keys))))
        state = State(*(torch.cat(parts) for parts in zip(*(s.tensors() for s in states))))
        topo = Topology(*(torch.cat([getattr(c.topo, f.name) for c in contexts]) for f in dataclasses.fields(Topology)))
        return state, Context(topo, torch.cat([c.seated for c in contexts])), torch.cat(masks)

    @torch.no_grad()
    def decide(self, games_, rngs, keys=None):
        if keys is None:
            raise ValueError("the world model plays from what it has seen: decide needs the seats' keys")
        model = self.model
        state, context, mask = self._catch_up(keys)
        embeddings = model.embeddings(state, context)
        logits = (model.policy_logits(embeddings, mask).double() / (self.temperature or 1.0)).cpu().numpy()
        values = torch.sigmoid(model.value_logits(embeddings, context)).float().cpu().numpy()
        out = []
        for i, (game, rng, key) in enumerate(zip(games_, rngs, keys)):
            row = logits[i]
            legal = np.flatnonzero(row > -1e8)
            p = np.exp(row[legal] - row[legal].max())
            p /= p.sum()
            action = choose(legal, p, rng, temperature=self.temperature)
            order = np.argsort(-p, kind="stable")[:TOP_K]
            top_actions = np.zeros(TOP_K, dtype=np.int16)
            top_probs = np.zeros(TOP_K, dtype=np.float32)
            top_actions[: len(order)] = legal[order]
            top_probs[: len(order)] = p[order]
            players = len(game.colors)
            value = np.empty(players, dtype=np.float32)
            value[(key[1] + np.arange(players)) % players] = values[i, :players]   # slot k is seat + k
            out.append(Decision(action, top_actions, top_probs, value))
        return out


def play_match(config: games.GameConfig, lineup: Sequence[Policy], *, boards: int, seed: int,
               turn_limit: int = 1000, in_flight: int = 64, dims: Mapping[str, int] | None = None,
               progress=None) -> tuple[GameLog, dict[str, Any]]:
    """``boards`` boards, each played once per turn of ``lineup`` (so ``boards x players``
    games: every entry in every seat of every board, same board and dice stream). Returns the
    games' log and the score of the lineup's first entry: its wins, the games, its share with
    a Wilson 95% interval, its wins by seat, and the games cut at the turn limit (which count
    for nobody)."""
    players = config.num_players
    count = boards * players
    log = record_games(config, list(lineup), range(count), seed=seed, turn_limit=turn_limit, in_flight=in_flight,
                       dims=dims, board=lambda index: index // players, progress=progress)
    winners = log.arrays["winner"].astype(np.int64)
    index = np.arange(count)
    decided = winners >= 0
    first = decided & (lineup_slot(index, np.where(decided, winners, 0), players) == 0)
    seat_of_first = (-index) % players                       # the seat the first entry plays in game i
    wins = int(first.sum())
    low, high = wilson_interval(wins, count)
    return log, {
        "games": count, "boards": boards, "wins": wins, "share": wins / count, "interval": [low, high],
        "wins_by_seat": [int(first[seat_of_first == seat].sum()) for seat in range(players)],
        "turn_limit": int((~decided).sum()), "mean_steps": float(np.diff(log.arrays["offsets"]).mean()),
        "expected": 1.0 / players,
    }

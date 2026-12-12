"""Episodes as batches of consecutive steps.

The world model's memory runs through a whole game, so it is trained on games in order:
``B`` streams of episodes, each stream one episode after another, cut into batches of ``L``
consecutive states (:class:`StreamBatcher`). The trainer carries each stream's memory from a
batch to the next (truncated backpropagation through time); ``reset`` marks the states that
start an episode, where the memory starts from zero. No state is padding: a stream whose
episode ends takes up the next one in the same batch.

:class:`EpisodeDataset` replays logged games into episodes inside ``DataLoader`` workers (the
engine encodes a 300-step game from both seats in about ten milliseconds), so nothing but the
logs is on disk.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from catanrl.world.gamelog import EpisodeEncoder, LogSet

#: Per-game arrays of an episode, repeated on every state of a batch.
PER_GAME = ("outcome", "final_vp", "present")


def episode_tensors(episode: dict[str, np.ndarray]) -> dict[str, torch.Tensor]:
    """An episode (:meth:`EpisodeEncoder.encode`) as tensors with one entry per state:
    per-game arrays repeated, ``reset`` true on the first state, small integer types."""
    states = episode["obs"].shape[0]
    out: dict[str, torch.Tensor] = {}
    for name, value in episode.items():
        if name in PER_GAME:
            value = np.broadcast_to(value, (states, *value.shape)).copy()
        elif name in ("event", "next", "teacher_actions"):
            value = value.astype(np.int16)
        elif name == "turn":
            continue
        out[name] = torch.from_numpy(np.ascontiguousarray(value))
    reset = torch.zeros(states, dtype=torch.bool)
    reset[0] = True
    out["reset"] = reset
    return out


class EpisodeDataset(IterableDataset):
    """The episodes of logged games ``games`` (indices into the logs under ``path``), every
    seat's of a game in turn, for ``epochs`` passes (None: without end), the games reshuffled
    by ``seed`` each pass. With ``DataLoader`` workers each worker takes every n-th game."""

    def __init__(self, path: str | Path, games: Sequence[int], dims: dict[str, int], *, level: str = "private",
                 dice_state: bool = False, seed: int = 0, epochs: int | None = 1, shuffle: bool = True) -> None:
        super().__init__()
        self.path = str(path)
        self.games = np.asarray(list(games), dtype=np.int64)
        self.dims = dict(dims)
        self.level = level
        self.dice_state = dice_state
        self.seed = int(seed)
        self.epochs = epochs
        self.shuffle = shuffle

    def __iter__(self) -> Iterator[dict[str, torch.Tensor]]:
        info = get_worker_info()
        worker, workers = (info.id, info.num_workers) if info is not None else (0, 1)
        logs = LogSet.load(self.path)
        encoder = EpisodeEncoder(logs.config, self.dims, level=self.level, dice_state=self.dice_state)
        epoch = 0
        while self.epochs is None or epoch < self.epochs:
            order = self.games.copy()
            if self.shuffle:
                np.random.default_rng([self.seed, epoch]).shuffle(order)
            for index in order[worker::workers]:
                for episode in encoder.encode(logs[int(index)]):
                    yield episode_tensors(episode)
            epoch += 1


class StreamBatcher:
    """Batches of ``length`` consecutive states of ``streams`` streams of episodes: every
    tensor ``[streams, length, ...]``. Stream ``i`` continues in row ``i`` of the next batch.
    Stops (dropping a last partial batch) when the episodes run out."""

    def __init__(self, episodes: Iterator[dict[str, torch.Tensor]], streams: int, length: int) -> None:
        self.episodes = iter(episodes)
        self.streams = int(streams)
        self.length = int(length)
        self.current: list[tuple[dict[str, torch.Tensor], int] | None] = [None] * self.streams
        self.episodes_started = 0

    def __iter__(self) -> StreamBatcher:
        return self

    def __next__(self) -> dict[str, torch.Tensor]:
        pieces: list[list[tuple[dict[str, torch.Tensor], int, int]]] = [[] for _ in range(self.streams)]
        for stream in range(self.streams):
            need = self.length
            while need > 0:
                slot = self.current[stream]
                if slot is None or slot[1] >= slot[0]["obs"].shape[0]:
                    slot = (next(self.episodes), 0)   # StopIteration ends the batches
                    self.episodes_started += 1
                episode, cursor = slot
                take = min(need, episode["obs"].shape[0] - cursor)
                pieces[stream].append((episode, cursor, cursor + take))
                self.current[stream] = (episode, cursor + take)
                need -= take
        keys = pieces[0][0][0].keys()
        return {key: torch.stack([torch.cat([episode[key][a:b] for episode, a, b in stream]) for stream in pieces])
                for key in keys}


def split_games(count: int, heldout: float) -> tuple[np.ndarray, np.ndarray]:
    """Game indices for training and held out: the last ``heldout`` share of the games (at
    least one when the share is positive) is held out."""
    held = round(count * heldout)
    held = max(held, 1) if heldout > 0 else 0
    if held >= count:
        raise ValueError(f"holding out {held} of {count} games leaves none to train on")
    return np.arange(count - held), np.arange(count - held, count)


def episode_loader(path: str | Path, games: Sequence[int], dims: dict[str, int], *, workers: int, **options: Any
                   ) -> Iterator[dict[str, torch.Tensor]]:
    """The episodes of :class:`EpisodeDataset`, replayed in ``workers`` processes (0: here)."""
    dataset = EpisodeDataset(path, games, dims, **options)
    if workers <= 0:
        return iter(dataset)
    return iter(DataLoader(dataset, batch_size=None, num_workers=min(workers, max(1, len(dataset.games))),
                           prefetch_factor=4, persistent_workers=False))

"""Game logs: games recorded as replayable steps, and the episodes each seat sees of them.

The engine's VecEnv hands out a row only where a seat decides: forced moves and the other
seats' moves happen inside its step. The world model reads *every* step, so games are played
here by driving ``cpp.Game`` directly (:func:`record_games`), and what is stored is not rows
but the game itself: its seeds and, per step, the acting seat, the action's index and the
chance outcome it drew (:class:`GameLog`, about 60 bytes a step). A log replays through the
engine to the identical game (:func:`replay`; a mismatch with the stored end state raises
:class:`ReplayDrift`), so rows at any information level, labels and tracker beliefs are all
recomputed on demand and cannot drift from the encoder. Replaying and encoding a 300-step
game from one seat takes a few milliseconds.

:class:`EpisodeEncoder` turns one game into one **episode** per observing seat: for each of
the game's states (the start and the state after every step), the observer's row, the event
that led to it (:mod:`catanrl.world.events`), the step that follows it, and labels the engine
knows and the observer does not (every seat's cards, the odds of the next roll), which are
training targets only.

Steps and states: a game of ``T`` steps has states ``0..T``. Step ``s`` takes state ``s`` to
state ``s + 1``; an episode's ``event[t]`` is step ``t - 1`` (the null event at ``t = 0``) and
its ``next[t]`` is step ``t`` (absent at ``t = T``).
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cppanatron as cpp
import numpy as np

from catanrl import games
from catanrl.envs.encoding import check_dims, dims_for, make_encoder
from catanrl.seeding import derive_seed
from catanrl.world.events import HIDDEN, NONE, ActionFrame, null_event

FORMAT = "catanrl.world.gamelog"
VERSION = 1
#: Teacher actions kept per decision (the most likely ones, with their probabilities).
TOP_K = 8
RESOURCES = tuple(sorted(cpp.Resource, key=lambda r: r.value))
CARDS = tuple(sorted(cpp.DevelopmentCard, key=lambda c: c.value))
#: Per-game arrays of a log (one entry a game) and per-step arrays (one entry a step).
GAME_ARRAYS = ("map_seed", "game_seed", "winner", "turns", "final_vps", "final_bank")
STEP_ARRAYS = ("actor", "action", "dice", "stolen", "card", "forced", "teacher_actions", "teacher_probs",
               "teacher_value")


class ReplayDrift(RuntimeError):
    """A log replayed to another game than the one recorded (another engine or rules)."""


# ---------------------------------------------------------------- logs


@dataclass
class GameRecord:
    """One recorded game. Per step (``T`` of them): ``actor`` (seat), ``action`` (the engine's
    index, in the actor's frame), ``dice`` (the two faces of a roll, else zeros), ``stolen``
    (the resource a robber move took, -1 none), ``card`` (the development card bought, -1
    none), ``forced`` (the step was the seat's only legal action) and the teacher's read of a
    decision: its ``TOP_K`` most likely actions and their probabilities (zeros for a forced
    step) and each seat's win probability (NaN where the policy gives none)."""

    map_seed: int
    game_seed: int
    winner: int            # seat, -1 for a game stopped at the turn limit
    turns: int
    final_vps: np.ndarray  # [P] actual victory points, hidden cards counted
    final_bank: np.ndarray  # [5]
    actor: np.ndarray
    action: np.ndarray
    dice: np.ndarray
    stolen: np.ndarray
    card: np.ndarray
    forced: np.ndarray
    teacher_actions: np.ndarray
    teacher_probs: np.ndarray
    teacher_value: np.ndarray

    @property
    def steps(self) -> int:
        return int(self.actor.shape[0])


class GameLog:
    """Recorded games of one game config: ``meta`` (the game, the dims, the policy that played,
    the seed) and the games' arrays, concatenated. ``log[i]`` is game ``i``."""

    def __init__(self, meta: Mapping[str, Any], arrays: Mapping[str, np.ndarray]) -> None:
        if meta.get("format") != FORMAT or meta.get("version") != VERSION:
            raise ValueError(f"not a {FORMAT} v{VERSION} log: {meta.get('format')!r} v{meta.get('version')!r}")
        self.meta = dict(meta)
        self.arrays = {name: np.asarray(arrays[name]) for name in (*GAME_ARRAYS, *STEP_ARRAYS, "offsets")}
        self.config = games.GameConfig.from_dict(self.meta["game"])

    def __len__(self) -> int:
        return int(self.arrays["map_seed"].shape[0])

    @property
    def total_steps(self) -> int:
        return int(self.arrays["offsets"][-1])

    def __getitem__(self, index: int) -> GameRecord:
        a = self.arrays
        if not 0 <= index < len(self):
            raise IndexError(index)
        steps = slice(int(a["offsets"][index]), int(a["offsets"][index + 1]))
        return GameRecord(
            map_seed=int(a["map_seed"][index]), game_seed=int(a["game_seed"][index]), winner=int(a["winner"][index]),
            turns=int(a["turns"][index]), final_vps=a["final_vps"][index], final_bank=a["final_bank"][index],
            **{name: a[name][steps] for name in STEP_ARRAYS},
        )

    @classmethod
    def from_records(cls, meta: Mapping[str, Any], records: Sequence[GameRecord]) -> GameLog:
        if not records:
            raise ValueError("a log needs at least one game")
        arrays: dict[str, np.ndarray] = {
            "map_seed": np.array([r.map_seed for r in records], dtype=np.int64),
            "game_seed": np.array([r.game_seed for r in records], dtype=np.int64),
            "winner": np.array([r.winner for r in records], dtype=np.int8),
            "turns": np.array([r.turns for r in records], dtype=np.int32),
            "final_vps": np.stack([r.final_vps for r in records]).astype(np.int8),
            "final_bank": np.stack([r.final_bank for r in records]).astype(np.int8),
            "offsets": np.concatenate(([0], np.cumsum([r.steps for r in records]))).astype(np.int64),
        }
        for name in STEP_ARRAYS:
            arrays[name] = np.concatenate([getattr(r, name) for r in records])
        return cls(meta, arrays)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp.npz")
        np.savez_compressed(tmp, meta=np.array(json.dumps(self.meta, sort_keys=True)), **self.arrays)
        tmp.replace(path)
        return path

    @classmethod
    def load(cls, path: str | Path) -> GameLog:
        with np.load(Path(path), allow_pickle=False) as data:
            return cls(json.loads(str(data["meta"])), {name: data[name] for name in data.files if name != "meta"})


class LogSet:
    """Several logs of one game config read as one: ``logs[i]`` is game ``i`` over all of them
    (a directory of ``*.npz`` shards, in name order)."""

    def __init__(self, logs: Sequence[GameLog]) -> None:
        if not logs:
            raise ValueError("no logs")
        self.logs = list(logs)
        first = self.logs[0]
        for log in self.logs[1:]:
            if log.meta["game"] != first.meta["game"] or log.meta["dims"] != first.meta["dims"]:
                raise ValueError("the logs differ in game or dims")
        self.meta = first.meta
        self.config = first.config
        self.starts = np.concatenate(([0], np.cumsum([len(log) for log in self.logs])))

    @classmethod
    def load(cls, path: str | Path) -> LogSet:
        path = Path(path)
        files = sorted(path.glob("*.npz")) if path.is_dir() else [path]
        if not files:
            raise FileNotFoundError(f"no game logs (*.npz) under {path}")
        return cls([GameLog.load(f) for f in files])

    def __len__(self) -> int:
        return int(self.starts[-1])

    @property
    def total_steps(self) -> int:
        return sum(log.total_steps for log in self.logs)

    def __getitem__(self, index: int) -> GameRecord:
        if not 0 <= index < len(self):
            raise IndexError(index)
        shard = int(np.searchsorted(self.starts, index, side="right") - 1)
        return self.logs[shard][index - int(self.starts[shard])]


# ---------------------------------------------------------------- playing


@dataclass
class Step:
    """One step of a game being played: the acting seat, the action's index for that seat, the
    two dice of a roll (else zeros), the resource a robber took (-1 none) and the development
    card bought (-1 none), each as it happened (not as any one seat saw it)."""

    actor: int
    action: int
    dice: tuple[int, int]
    stolen: int
    card: int
    forced: bool


@dataclass
class Decision:
    """What a policy answers at a decision: the action it plays (the engine's index for the
    seat to move) and, for the log, its ``TOP_K`` most likely actions with their probabilities
    and every seat's win probability (by seat; NaN when it has none)."""

    action: int
    top_actions: np.ndarray
    top_probs: np.ndarray
    value: np.ndarray


class Policy:
    """Plays the decisions of recorded games. ``decide`` answers a batch of games, each at a
    decision of its seat to move (more than one legal action), with one random stream a game.

    A policy that keeps something between a seat's decisions (the world model's memory) is told
    of every step: ``begin`` when a game starts with it in a seat, ``saw`` after every step of
    that game (any seat's, forced ones included), ``end`` when the game is over. ``key`` names
    the seat of the game, ``(game index, seat)``, and comes with each decision."""

    def describe(self) -> dict[str, Any]:
        raise NotImplementedError

    def decide(self, games_: Sequence[cpp.Game], rngs: Sequence[np.random.Generator],
               keys: Sequence[tuple[int, int]] | None = None) -> list[Decision]:
        raise NotImplementedError

    def begin(self, key: tuple[int, int], game: cpp.Game) -> None:
        """A game starts with this policy in seat ``key[1]``."""

    def saw(self, key: tuple[int, int], game: cpp.Game, step: Step) -> None:
        """``step`` was just played in the game (``game`` is the state after it)."""

    def end(self, key: tuple[int, int]) -> None:
        """The game is over."""


def _decision(action: int, players: int, *, certain: bool) -> Decision:
    """A decision with no distribution of its own: ``action`` with probability 1 (``certain``),
    or nothing logged (a forced step)."""
    top_actions = np.zeros(TOP_K, dtype=np.int16)
    top_probs = np.zeros(TOP_K, dtype=np.float32)
    if certain:
        top_actions[0], top_probs[0] = action, 1.0
    return Decision(action, top_actions, top_probs, np.full(players, np.nan, dtype=np.float32))


class HeuristicPolicy(Policy):
    """The engine's F (Catanatron's ValueFunctionPlayer), or with ``epsilon`` a uniformly random
    legal action that often. No network: for tests and for games off the teacher's play."""

    def __init__(self, space: cpp.GraphActionSpace, *, epsilon: float = 0.0) -> None:
        self.space = space
        self.epsilon = float(epsilon)

    def describe(self) -> dict[str, Any]:
        return {"kind": "heuristic", "epsilon": self.epsilon}

    def decide(self, games_, rngs, keys=None):
        out = []
        for game, rng in zip(games_, rngs):
            actions = game.playable_actions
            if self.epsilon and rng.random() < self.epsilon:
                action = actions[int(rng.integers(len(actions)))]
            else:
                action = cpp.value_action(game)
            out.append(_decision(int(self.space.index(game, action)), len(game.colors), certain=True))
        return out


def choose(legal: np.ndarray, probabilities: np.ndarray, rng: np.random.Generator, *, temperature: float,
           epsilon: float = 0.0) -> int:
    """An action among ``legal`` by its ``probabilities``: a draw, the most likely one when
    ``temperature`` is 0, or with ``epsilon`` a uniformly random one that often."""
    if epsilon and rng.random() < epsilon:
        return int(legal[int(rng.integers(len(legal)))])
    if not temperature:
        return int(legal[int(np.argmax(probabilities))])
    return int(legal[min(int(np.searchsorted(np.cumsum(probabilities), rng.random())), len(legal) - 1)])


class NetworkPolicy(Policy):
    """A network's raw policy: each decision a draw from the softmax of its masked logits over
    ``temperature`` (as PPO's rollouts and self-play's fast moves draw; 0: its most likely
    action), or with ``epsilon`` a uniformly random legal action that often (the network's
    distribution is logged either way). The network reads the true game at its own level, as in
    its self-play."""

    def __init__(self, model, *, device: str = "cpu", temperature: float = 1.0, epsilon: float = 0.0,
                 ref: str | None = None) -> None:
        import torch

        from catanrl.envs.encoding import dice_state_of

        if getattr(model, "recurrent", False) or getattr(model, "has_critic_block", False):
            raise ValueError("the teacher must be a stateless network without a critic block")
        self.torch = torch
        self.model = model.to(device).eval()
        self.device = device
        self.temperature = float(temperature)
        self.epsilon = float(epsilon)
        self.ref = ref
        self.encoder = make_encoder(model.dims, model.levels["level"], dice_state_of(model.levels))
        self.rows = np.zeros((0, self.encoder.size), dtype=np.float32)

    def describe(self) -> dict[str, Any]:
        return {"kind": "network", "ref": self.ref, "levels": dict(self.model.levels),
                "temperature": self.temperature, "epsilon": self.epsilon}

    def decide(self, games_, rngs, keys=None):
        torch = self.torch
        count = len(games_)
        if self.rows.shape[0] < count:
            self.rows = np.zeros((count, self.encoder.size), dtype=np.float32)
        for i, game in enumerate(games_):
            self.encoder.encode_into(game, game.current_player_index, self.rows[i])
        with torch.inference_mode():
            obs = torch.from_numpy(self.rows[:count]).to(self.device)
            logits, values, present = self.model.heads(obs)
            logits = (logits.double() / (self.temperature or 1.0)).cpu().numpy()
            values = (torch.sigmoid(values) * present).float().cpu().numpy()
        out = []
        for i, (game, rng) in enumerate(zip(games_, rngs)):
            row = logits[i]
            legal = np.flatnonzero(row > -1e8)
            p = np.exp(row[legal] - row[legal].max())
            p /= p.sum()
            action = choose(legal, p, rng, temperature=self.temperature, epsilon=self.epsilon)
            order = np.argsort(-p, kind="stable")[:TOP_K]
            top_actions = np.zeros(TOP_K, dtype=np.int16)
            top_probs = np.zeros(TOP_K, dtype=np.float32)
            top_actions[: len(order)] = legal[order]
            top_probs[: len(order)] = p[order]
            players = len(game.colors)
            seat = game.current_player_index
            value = np.empty(players, dtype=np.float32)
            value[(seat + np.arange(players)) % players] = values[i, :players]  # slot k is seat + k
            out.append(Decision(action, top_actions, top_probs, value))
        return out


def _draw_dice(game: cpp.Game, rng: np.random.Generator) -> tuple[int, int]:
    """A roll for the seat to move, from the game's own odds (2d6, or the balanced deck's)."""
    odds = np.asarray(game.roll_probabilities(), dtype=np.float64)
    total = 2 + min(int(np.searchsorted(np.cumsum(odds / odds.sum()), rng.random())), 10)
    dice = game.balanced_dice
    if dice is not None:  # every card of a total is the same draw to the deck's odds
        first, second = dice.card_for_total(total)
        return int(first), int(second)
    first = int(rng.integers(max(1, total - 6), min(6, total - 1) + 1))
    return first, total - first


class _Playing:
    """One game in flight and its steps so far."""

    def __init__(self, config: games.GameConfig, index: int, seed: int, space: cpp.GraphActionSpace, *,
                 board: int) -> None:
        self.index = index
        self.map_seed = derive_seed(seed, "world", "map", board)
        self.game_seed = derive_seed(seed, "world", "game", board)
        self.rng = np.random.default_rng(derive_seed(seed, "world", "play", board))
        self.game = config.cppanatron_game(self.map_seed, self.game_seed)
        self.space = space
        self.players = len(self.game.colors)
        self.steps: list[tuple[Step, Decision]] = []

    def play(self, action: cpp.Action, index: int, decision: Decision | None) -> Step:
        """Play ``action`` (the engine's ``index``): a policy's ``decision``, or None for a forced step."""
        game = self.game
        actor = game.current_player_index
        before = game.copy()
        dice = (0, 0)
        if action.action_type == cpp.ActionType.ROLL:
            dice = _draw_dice(game, self.rng)
            game.execute(action, dice=dice)
        else:
            game.execute(action)
        stolen = card = -1
        if action.action_type in (cpp.ActionType.MOVE_ROBBER, cpp.ActionType.BUY_DEVELOPMENT_CARD):
            # The actor sees its own steal and its own card: read them from its events.
            for event in cpp.HandTracker.events(before, action, game, actor):
                if event.type == cpp.TrackerEventType.STEAL and event.resource is not None:
                    stolen = int(event.resource.value)
                elif event.type == cpp.TrackerEventType.BUY_DEVELOPMENT_CARD and event.development_card is not None:
                    card = int(event.development_card.value)
        forced = decision is None
        step = Step(actor, index, dice, stolen, card, forced)
        self.steps.append((step, _decision(index, self.players, certain=False) if forced else decision))
        return step

    def record(self) -> GameRecord:
        game = self.game
        winner = game.winning_player_index
        steps = self.steps
        return GameRecord(
            map_seed=self.map_seed, game_seed=self.game_seed, winner=-1 if winner is None else int(winner),
            turns=int(game.num_turns),
            final_vps=np.array([p.actual_victory_points for p in game.players], dtype=np.int8),
            final_bank=np.array(game.resource_bank, dtype=np.int8),
            actor=np.array([s.actor for s, _ in steps], dtype=np.uint8),
            action=np.array([s.action for s, _ in steps], dtype=np.uint16),
            dice=np.array([s.dice for s, _ in steps], dtype=np.uint8).reshape(-1, 2),
            stolen=np.array([s.stolen for s, _ in steps], dtype=np.int8),
            card=np.array([s.card for s, _ in steps], dtype=np.int8),
            forced=np.array([s.forced for s, _ in steps], dtype=bool),
            teacher_actions=np.stack([d.top_actions for _, d in steps]).astype(np.int16),
            teacher_probs=np.stack([d.top_probs for _, d in steps]).astype(np.float32),
            teacher_value=np.stack([d.value for _, d in steps]).astype(np.float32),
        )


def log_meta(config: games.GameConfig, dims: Mapping[str, int], policy: Policy | Sequence[Policy], *, seed: int,
             turn_limit: int) -> dict[str, Any]:
    described = policy.describe() if isinstance(policy, Policy) else {
        "kind": "lineup", "seats": [p.describe() for p in policy],
        "rotation": "game i seats lineup[(seat + i) % players]"}
    return {"format": FORMAT, "version": VERSION, "game": config.to_dict(), "dims": check_dims(dims),
            "policy": described, "seed": int(seed), "turn_limit": int(turn_limit), "top_k": TOP_K,
            "engine": dict(cpp.build_info())}


def lineup_slot(index: int, seat: int, players: int) -> int:
    """The lineup entry that plays ``seat`` in game ``index``: the lineup turns by one seat a
    game, so over ``players`` games in a row every entry plays every seat once."""
    return (seat + index) % players


def record_games(config: games.GameConfig, policy: Policy | Sequence[Policy], indices: Sequence[int], *,
                 seed: int, turn_limit: int = 1000, in_flight: int = 256, dims: Mapping[str, int] | None = None,
                 board: Callable[[int], int] | None = None,
                 progress: Callable[[int, int], None] | None = None) -> GameLog:
    """Play game ``i`` of seed ``seed`` for every ``i`` in ``indices``, ``in_flight`` games at a
    time, and return their log (in ``indices``' order).

    ``policy`` plays every seat, or it is a lineup of one policy per seat count: game ``i``
    seats ``lineup[(seat + i) % players]`` (:func:`lineup_slot`), each told of every step.
    Game ``i``'s board, its random stream and the stream its rolls and action draws come from
    are derived from ``(seed, board(i))`` alone (``board``: the identity, or one that gives
    several games the same board and streams, one for each turn of a lineup). A step with one
    legal action is played without a policy (``forced``); a game past ``turn_limit`` turns
    stops with no winner."""
    dims = check_dims(dims or dims_for([config]))
    space = cpp.GraphActionSpace(cpp.EncoderDims(**dims))
    players = config.num_players
    lineup = [policy] * players if isinstance(policy, Policy) else list(policy)
    if len(lineup) != players:
        raise ValueError(f"a lineup for {config.name} names {players} policies, not {len(lineup)}")
    todo = list(indices)[::-1]
    playing: list[_Playing] = []
    done: dict[int, GameRecord] = {}
    total = len(todo)

    def over(game: cpp.Game) -> bool:
        return game.winning_color is not None or game.num_turns >= turn_limit

    def seated(state: _Playing, seat: int) -> Policy:
        return lineup[lineup_slot(state.index, seat, players)]

    def play(state: _Playing, action: cpp.Action, index: int, decision: Decision | None) -> None:
        step = state.play(action, index, decision)
        for seat in range(players):
            seated(state, seat).saw((state.index, seat), state.game, step)

    while todo or playing:
        while todo and len(playing) < in_flight:
            index = todo.pop()
            state = _Playing(config, index, seed, space, board=index if board is None else board(index))
            for seat in range(players):
                seated(state, seat).begin((index, seat), state.game)
            playing.append(state)
        deciding: dict[int, tuple[Policy, list[_Playing]]] = {}
        for state in playing:
            game = state.game
            while not over(game):
                actions = game.playable_actions
                if len(actions) > 1:
                    mover = seated(state, game.current_player_index)
                    deciding.setdefault(id(mover), (mover, []))[1].append(state)
                    break
                play(state, actions[0], int(space.index(game, actions[0])), None)
        for mover, states in deciding.values():
            decisions = mover.decide([s.game for s in states], [s.rng for s in states],
                                     [(s.index, s.game.current_player_index) for s in states])
            for state, decision in zip(states, decisions):
                play(state, space.decode(state.game, decision.action), decision.action, decision)
        still = []
        for state in playing:
            if not over(state.game):
                still.append(state)
                continue
            for seat in range(players):
                seated(state, seat).end((state.index, seat))
            done[state.index] = state.record()
            if progress is not None:
                progress(len(done), total)
        playing = still
    return GameLog.from_records(log_meta(config, dims, policy, seed=seed, turn_limit=turn_limit),
                                [done[i] for i in indices])


# ---------------------------------------------------------------- replaying


def replay(config: games.GameConfig, record: GameRecord, space: cpp.GraphActionSpace, *,
           check: bool = True) -> Iterator[tuple[int, cpp.Game, cpp.Game | None, cpp.Action | None]]:
    """The recorded game again: yields ``(t, game, before, action)`` for every state ``t`` =
    0..T, ``game`` at that state (the live game: read it before the next item), ``before`` a
    copy of the previous state and ``action`` the step between them (None at 0). With
    ``check`` the end state must be the recorded one, else :class:`ReplayDrift`."""
    game = config.cppanatron_game(record.map_seed, record.game_seed)
    yield 0, game, None, None
    for s in range(record.steps):
        if game.current_player_index != int(record.actor[s]):
            raise ReplayDrift(f"step {s}: seat {game.current_player_index} is to move, not {int(record.actor[s])}")
        try:
            action = space.decode(game, int(record.action[s]))
        except (IndexError, ValueError) as error:
            raise ReplayDrift(f"step {s}: action {int(record.action[s])} is not playable") from error
        before = game.copy()
        first, second = (int(x) for x in record.dice[s])
        stolen, card = int(record.stolen[s]), int(record.card[s])
        try:
            game.execute(action, dice=(first, second) if first else None,
                         development_card=CARDS[card] if card >= 0 else None,
                         stolen_resource=RESOURCES[stolen] if stolen >= 0 else None)
        except ValueError as error:
            raise ReplayDrift(f"step {s}: {error}") from error
        yield s + 1, game, before, action
    if check:
        winner = game.winning_player_index
        end = (-1 if winner is None else int(winner), int(game.num_turns),
               [p.actual_victory_points for p in game.players], list(game.resource_bank))
        recorded = (record.winner, record.turns, [int(x) for x in record.final_vps],
                    [int(x) for x in record.final_bank])
        if end != recorded:
            raise ReplayDrift(f"the replay ended at {end}, the record at {recorded}")


# ---------------------------------------------------------------- episodes


def observer_event(step: Step, observer: int, players: int, frame: ActionFrame) -> np.ndarray:
    """One step as ``observer`` sees it: an event (:data:`EVENT_FIELDS`), as
    :func:`observer_events` gives it for a recorded game."""
    record = GameRecord(
        map_seed=0, game_seed=0, winner=-1, turns=0, final_vps=np.zeros(players), final_bank=np.zeros(5),
        actor=np.array([step.actor]), action=np.array([step.action]), dice=np.array([step.dice]),
        stolen=np.array([step.stolen]), card=np.array([step.card]), forced=np.array([step.forced]),
        teacher_actions=np.zeros((1, TOP_K)), teacher_probs=np.zeros((1, TOP_K)),
        teacher_value=np.zeros((1, players)))
    return observer_events(record, observer, players, frame)[0]


def observer_events(record: GameRecord, observer: int, players: int, frame: ActionFrame) -> np.ndarray:
    """The game's steps as ``observer`` sees them: [T, 5] events (:data:`EVENT_FIELDS`)."""
    actor = record.actor.astype(np.int64)
    action = record.action.astype(np.int64)
    slot = (actor - observer) % players
    robbed = frame.robber_slot[action]                      # the actor's frame: 0 nobody, k seats after it
    victim = np.where(robbed > 0, (actor + robbed) % players, -1)
    stolen = record.stolen.astype(np.int64)
    card = record.card.astype(np.int64)
    sees_steal = (actor == observer) | (victim == observer)
    events = np.empty((record.steps, 5), dtype=np.int64)
    events[:, 0] = slot
    events[:, 1] = frame.observer_action(action, slot, players)
    events[:, 2] = np.where(record.dice[:, 0] > 0, record.dice.astype(np.int64).sum(axis=1) - 1, 0)
    events[:, 3] = np.where(stolen < 0, NONE, np.where(sees_steal, stolen, HIDDEN))
    events[:, 4] = np.where(card < 0, NONE, np.where(actor == observer, card, HIDDEN))
    return events


class EpisodeEncoder:
    """Replays recorded games into episodes: what each observing seat sees, and the labels.

    ``encode(record)`` gives one dict of arrays per observer, over the game's states 0..T
    (``P`` = the dims' seats, slots relative to the observer, absent slots zero):

    * ``obs`` [T+1, D]: the observer's row at ``level`` (``private`` by default: no other
      seat's cards), with the dice input only if ``dice_state``;
    * ``event`` [T+1, 5]: the step that led to the state (the null event at 0);
    * ``next`` [T+1, 5]: the step that follows (the null event at T), ``has_next`` [T+1] and
      ``next_forced`` [T+1] (the step was the mover's only legal action);
    * ``teacher_actions`` / ``teacher_probs`` [T+1, K]: the recording policy's most likely
      actions for the step that follows (observer's frame) and their probabilities, zeros
      where the step was forced; ``teacher_value`` [T+1, P]: its win probabilities by slot
      (NaN where it gave none); ``has_teacher`` [T+1];
    * ``players_full`` [T+1, P, Fp]: the players block at the ``full`` level (every seat's
      cards in the encoder's scale); ``hands`` / ``cards`` [T+1, P, 5]: every seat's resource
      cards and development cards in hand, as counts;
    * ``odds`` [T+1, 11]: the engine's odds of the next roll's total (2..12);
    * ``turn`` [T+1], ``turns_left`` [T+1] and, per game, ``outcome`` [P] (1 for the winner;
      1/n each when the game stopped at the turn limit), ``final_vp`` [P] (final actual
      victory points over the points to win) and ``present`` [P].

    Everything but ``obs``, ``event`` and ``next`` is a label: the observer never reads it.
    """

    def __init__(self, config: games.GameConfig, dims: Mapping[str, int], *, level: str = "private",
                 dice_state: bool = False, check: bool = True) -> None:
        self.config = config
        self.dims = check_dims(dims)
        if config.num_players > self.dims["max_players"]:
            raise ValueError(f"{config.name} seats {config.num_players}, the dims {self.dims['max_players']}")
        self.encoder = make_encoder(self.dims, level, dice_state)
        self.full = make_encoder(self.dims, "full")
        self.space = self.encoder.action_space
        self.frame = ActionFrame(self.space.layout())
        self.check = check
        self.player_width = len(self.full.feature_names("players"))
        self.vps_to_win = float(config.victory_points_to_win)

    def encode(self, record: GameRecord, observers: Sequence[int] | None = None) -> list[dict[str, np.ndarray]]:
        players = self.config.num_players
        slots = self.dims["max_players"]
        observers = list(range(players)) if observers is None else list(observers)
        states = record.steps + 1
        obs = [np.empty((states, self.encoder.size), dtype=np.float32) for _ in observers]
        full = [np.zeros((states, slots, self.player_width), dtype=np.float32) for _ in observers]
        hands = np.zeros((states, players, 5), dtype=np.int8)   # by seat; rotated per observer below
        cards = np.zeros((states, players, 5), dtype=np.int8)
        odds = np.empty((states, 11), dtype=np.float32)
        turn = np.empty(states, dtype=np.int32)
        for t, game, _, _ in replay(self.config, record, self.space, check=self.check):
            for i, observer in enumerate(observers):
                self.encoder.encode_into(game, observer, obs[i][t])
                full[i][t] = self.full.encode_players(game, observer).reshape(slots, self.player_width)
            for seat, player in enumerate(game.players):
                hands[t, seat] = player.resources
                cards[t, seat] = player.development_cards
            odds[t] = game.roll_probabilities()
            turn[t] = game.num_turns
        noop = self.frame.noop
        outcome_by_seat = (np.full(players, 1.0 / players, dtype=np.float32) if record.winner < 0
                           else np.eye(players, dtype=np.float32)[record.winner])
        out = []
        for i, observer in enumerate(observers):
            seats = (observer + np.arange(players)) % players   # the seat in each slot

            def by_slot(by_seat: np.ndarray, axis: int, seats: np.ndarray = seats) -> np.ndarray:
                """``by_seat`` (the game's seats along ``axis``) by the observer's slots, padded
                with zeros to the dims' seats."""
                taken = np.take(by_seat, seats, axis=axis)
                pad = [(0, 0)] * taken.ndim
                pad[axis] = (0, slots - players)
                return np.pad(taken, pad)

            steps = observer_events(record, observer, players, self.frame)
            null = null_event(noop)[None]
            teacher_actions = np.zeros((states, record.teacher_actions.shape[1]), dtype=np.int64)
            teacher_probs = np.zeros((states, record.teacher_probs.shape[1]), dtype=np.float32)
            teacher_value = np.full((states, slots), np.nan, dtype=np.float32)
            if record.steps:
                teacher_actions[:-1] = self.frame.observer_action(record.teacher_actions.astype(np.int64),
                                                                  steps[:, :1], players)
                teacher_probs[:-1] = record.teacher_probs
                teacher_value[:-1, :players] = record.teacher_value[:, seats]
            has_next = np.arange(states) < record.steps
            next_forced = np.zeros(states, dtype=bool)
            next_forced[:-1] = record.forced
            present = np.zeros(slots, dtype=np.float32)
            present[:players] = 1.0
            out.append({
                "obs": obs[i],
                "event": np.concatenate((null, steps)),
                "next": np.concatenate((steps, null)),
                "has_next": has_next,
                "next_forced": next_forced,
                "teacher_actions": teacher_actions,
                "teacher_probs": teacher_probs,
                "teacher_value": teacher_value,
                "has_teacher": has_next & ~next_forced & (teacher_probs.sum(axis=1) > 0),
                "players_full": full[i],
                "hands": by_slot(hands, 1),
                "cards": by_slot(cards, 1),
                "odds": odds,
                "turn": turn,
                "turns_left": (record.turns - turn).astype(np.float32),
                "outcome": by_slot(outcome_by_seat, 0),
                "final_vp": by_slot(record.final_vps.astype(np.float32) / self.vps_to_win, 0),
                "present": present,
            })
        return out

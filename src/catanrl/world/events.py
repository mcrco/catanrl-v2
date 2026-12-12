"""Events: what one seat sees of each step of a game, and how a network reads it.

A game is a sequence of steps: one action by one seat, and the chance outcome it drew (a roll's
total, the card a robber took, the development card bought). The engine's rows are snapshots
that say nothing of the step that led to them, so the world model (:mod:`catanrl.world`) reads
the step as well: an **event**, five integers in the observer's frame (:data:`EVENT_FIELDS`):

* ``actor``: the acting seat's slot relative to the observer (0 = the observer itself);
* ``action``: the action's index in the engine's action space (``cpp.GraphActionSpace``), in
  the observer's frame (:func:`observer_action`); the no-op for the null event that starts a
  game;
* ``roll``: 0 for no roll, else the total less one (1..11 for totals 2..12);
* ``stolen``: the resource the robber moved (0..4) when the observer is the thief or the
  victim, :data:`HIDDEN` when a card moved between two other seats, :data:`NONE` otherwise;
* ``card``: the development card bought (0..4) when the observer bought it, :data:`HIDDEN`
  when another seat did, :data:`NONE` otherwise.

That is everything a player at the table sees of a step and nothing the engine worked out
from it: no gains per seat after a roll, no costs, no legal moves. What a roll hands out is
left for the network to learn from the rows that follow.

**The observer's frame.** Every action index means the same for every seat but the robber's,
whose victim is a seat slot relative to the *actor* (slot 0: nobody). In the observer's frame
the victim's slot is relative to the observer, and "nobody" is the actor's own slot (a seat
never robs itself), so the observer's own robber moves keep the engine's indices.

:class:`EventFeatures` turns a batch of events into per-block feature columns (the action's
class, the roll, the cards; a flag on the node, edge or tile the action touched, and on the
tiles that carry a roll's total; a flag on the actor's and the victim's seat), and
:class:`EventRowReader` appends them to the rows a
:class:`~catanrl.models.rows.RowReader` reads, under ``event_*`` names: the seat-set trunk
(:mod:`catanrl.models.seat`) then reads an event as it reads any feature.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch
from torch import nn

from catanrl.envs.encoding import FEATURE_BLOCKS, MAX_PLAYERS
from catanrl.models.rows import RowReader, Rows

#: The fields of an event, in the order of its integers.
EVENT_FIELDS = ("actor", "action", "roll", "stolen", "card")
ACTOR, ACTION, ROLL, STOLEN, CARD = range(5)
#: ``stolen`` / ``card``: one moved, its kind not shown to this observer.
HIDDEN = 5
#: ``stolen`` / ``card``: none moved.
NONE = 6
#: Totals of a roll (2..12).
ROLL_TOTALS = 11
#: Kinds of resource and of development card.
KINDS = 5
#: Action classes after the engine's global actions: where a board action lands, and the null event.
BOARD_CLASSES = ("settlement", "city", "road", "robber", "null")


def roll_code(total: int) -> int:
    """The ``roll`` field of a total (2..12), or 0 for no roll."""
    return 0 if not total else int(total) - 1


class ActionFrame:
    """The action space's blocks for one row shape, and the observer's frame over them."""

    def __init__(self, action_layout: Mapping[str, Any]) -> None:
        layout = {name: (int(offset), tuple(int(s) for s in shape)) for name, (offset, shape) in action_layout.items()}
        self.layout = layout
        self.num_globals = layout["globals"][1][0]
        self.robber_offset, (self.tiles, self.slots) = layout["robber"]
        self.noop = layout["noop"][0]
        self.size = self.noop + 1
        #: Per action index: its class (a global action's own index, then BOARD_CLASSES).
        self.action_class = np.full(self.size, self.num_globals + BOARD_CLASSES.index("null"), dtype=np.int64)
        self.action_class[: self.num_globals] = np.arange(self.num_globals)
        #: Per action index: the node, edge or tile slot it touches (-1: none).
        self.target = np.full(self.size, -1, dtype=np.int64)
        for name in ("settlement", "city", "road"):
            offset, (count,) = layout[name]
            self.action_class[offset : offset + count] = self.num_globals + BOARD_CLASSES.index(name)
            self.target[offset : offset + count] = np.arange(count)
        robber = slice(self.robber_offset, self.robber_offset + self.tiles * self.slots)
        self.action_class[robber] = self.num_globals + BOARD_CLASSES.index("robber")
        self.target[robber] = np.repeat(np.arange(self.tiles), self.slots)
        #: Per action index: the robber's seat slot (-1: not a robber move).
        self.robber_slot = np.full(self.size, -1, dtype=np.int64)
        self.robber_slot[robber] = np.tile(np.arange(self.slots), self.tiles)
        self.num_classes = self.num_globals + len(BOARD_CLASSES)

    def is_robber(self, action):
        return (action >= self.robber_offset) & (action < self.robber_offset + self.tiles * self.slots)

    def observer_action(self, action, actor_slot, num_players):
        """``action`` (an index in the actor's frame, as the engine gives it; scalars or arrays)
        in the frame of the observer the actor sits ``actor_slot`` seats after."""
        action = np.asarray(action, dtype=np.int64)
        rel = action - self.robber_offset
        slot = (np.asarray(actor_slot, dtype=np.int64) + rel % self.slots) % np.asarray(num_players, dtype=np.int64)
        return np.where(self.is_robber(action), self.robber_offset + (rel // self.slots) * self.slots + slot, action)

    def actor_action(self, action, actor_slot, num_players):
        """The inverse of :meth:`observer_action`: the engine's index for the actor."""
        action = np.asarray(action, dtype=np.int64)
        rel = action - self.robber_offset
        slot = (rel % self.slots - np.asarray(actor_slot, dtype=np.int64)) % np.asarray(num_players, dtype=np.int64)
        return np.where(self.is_robber(action), self.robber_offset + (rel // self.slots) * self.slots + slot, action)

    def victim_slot(self, action, actor_slot):
        """The robbed seat's slot in the observer's frame, for observer-frame ``action``; -1
        when the action robs nobody (the actor's own slot) or is not a robber move."""
        action = np.asarray(action, dtype=np.int64)
        slot = (action - self.robber_offset) % self.slots
        return np.where(self.is_robber(action) & (slot != np.asarray(actor_slot)), slot, -1)


#: Kinds of step the evaluation reports by, and the prefixes of the engine's action names
#: (``GraphActionSpace.names``) each covers.
STEP_KINDS: dict[str, tuple[str, ...]] = {
    "roll": ("ROLL",),
    "end_turn": ("END_TURN",),
    "buy_card": ("BUY_DEVELOPMENT_CARD",),
    "play_card": ("PLAY_", "MONOPOLY_", "YEAR_OF_PLENTY_"),
    "discard": ("DISCARD_",),
    "trade": ("MARITIME_",),
    "settlement": ("SETTLEMENT@",),
    "city": ("CITY@",),
    "road": ("ROAD@",),
    "robber": ("ROBBER@",),
}


def step_kinds(names: Sequence[str]) -> np.ndarray:
    """Per action index, its position in :data:`STEP_KINDS` (-1 for the no-op), from the
    engine's action names."""
    kinds = list(STEP_KINDS.items())
    out = np.full(len(names), -1, dtype=np.int64)
    for index, name in enumerate(names):
        for kind, (_, prefixes) in enumerate(kinds):
            if name.startswith(prefixes):
                out[index] = kind
                break
        else:
            if name != "NOOP":
                raise ValueError(f"action {name!r} is of no step kind")
    return out


def null_event(noop: int) -> np.ndarray:
    """The event before a game's first step."""
    return np.array([0, noop, 0, NONE, NONE], dtype=np.int64)


#: The feature columns an event adds to each block of a row, by name (``{}`` formats an index).
def event_feature_names(num_classes: int) -> dict[str, list[str]]:
    return {
        "global": [
            *(f"event_action_{i}" for i in range(num_classes)),
            *(f"event_roll_{t}" for t in range(2, 2 + ROLL_TOTALS)),
            *(f"event_stolen_{r}" for r in range(KINDS)), "event_stolen_hidden",
            *(f"event_card_{c}" for c in range(KINDS)), "event_card_hidden",
        ],
        "players": ["event_actor", "event_victim"],
        "tiles": ["event_robber", "event_rolled"],
        "nodes": ["event_settlement", "event_city"],
        "edges": ["event_road"],
    }


class EventFeatures(nn.Module):
    """Events [B, 5] (long, :data:`EVENT_FIELDS`) as feature columns per block.

    ``forward`` gives ``{"global": [B, G], "players": [B, 6, 2], "tiles": [B, T, 2],
    "nodes": [B, N, 2], "edges": [B, E, 1]}`` for a board of ``T`` tiles, ``N`` nodes and ``E``
    edges (the rows' padded dims): one-hots of the action's class, the roll and the cards on
    the global block; a flag on the actor's seat and the victim's; a flag on the tile, node or
    edge the action touched. A roll touches the tiles that carry its total, as the board shows
    them: with the row's ``tiles`` block (and ``tile_names``, its features) those tiles are
    flagged ``event_rolled``. Which of them pays whom (the robber, the buildings, the bank) is
    not in the flag. The null event is all zeros but its class.
    """

    def __init__(self, action_layout: Mapping[str, Any], tile_names: Sequence[str] | None = None) -> None:
        super().__init__()
        frame = ActionFrame(action_layout)
        # Per total 2..12, the tiles feature that says a tile carries it (none for 7).
        names = list(tile_names or ())
        numbers = [names.index(f"number_{total}") if f"number_{total}" in names else -1
                   for total in range(2, 2 + ROLL_TOTALS)]
        self.reads_numbers = any(index >= 0 for index in numbers)
        self.register_buffer("number_index", torch.tensor([max(index, 0) for index in numbers]), persistent=False)
        self.register_buffer("number_valid", torch.tensor([float(index >= 0) for index in numbers]),
                             persistent=False)
        self.num_classes = frame.num_classes
        self.noop = frame.noop
        self.names = event_feature_names(frame.num_classes)
        self.widths = {block: len(names) for block, names in self.names.items()}

        def table(values: np.ndarray) -> torch.Tensor:
            return torch.from_numpy(values.astype(np.int64))

        self.register_buffer("action_class", table(frame.action_class), persistent=False)
        self.register_buffer("target", table(frame.target), persistent=False)
        self.register_buffer("robber_slot", table(frame.robber_slot), persistent=False)
        base = frame.num_globals
        self.settlement, self.city, self.road, self.robber = (base + BOARD_CLASSES.index(name)
                                                              for name in ("settlement", "city", "road", "robber"))

    def forward(self, event: torch.Tensor, *, tiles: int, nodes: int, edges: int,
                tile_features: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        """``tile_features``: the row's plain ``tiles`` block [B, T, Ft], for ``event_rolled``."""
        event = event.long()
        actor, action = event[:, ACTOR], event[:, ACTION]
        cls = self.action_class[action]
        target = self.target[action]
        real = (action != self.noop).float().unsqueeze(-1)

        def one_hot(index: torch.Tensor, size: int, offset: int = 0) -> torch.Tensor:
            # Indices outside [offset, offset + size) are all zeros.
            index = index - offset
            valid = (index >= 0) & (index < size)
            return torch.nn.functional.one_hot(index.clamp(0, size - 1), size).float() * valid.unsqueeze(-1)

        def hidden(index: torch.Tensor) -> torch.Tensor:
            return (index == HIDDEN).float().unsqueeze(-1)

        glob = torch.cat(
            (
                one_hot(cls, self.num_classes),
                one_hot(event[:, ROLL], ROLL_TOTALS, offset=1),
                one_hot(event[:, STOLEN], KINDS), hidden(event[:, STOLEN]),
                one_hot(event[:, CARD], KINDS), hidden(event[:, CARD]),
            ),
            dim=1,
        )
        slot = self.robber_slot[action]
        victim = torch.where((slot >= 0) & (slot != actor), slot, torch.full_like(slot, -1))
        players = torch.stack((one_hot(actor, MAX_PLAYERS) * real, one_hot(victim, MAX_PLAYERS)), dim=-1)

        def at(kind: int, size: int) -> torch.Tensor:
            return one_hot(torch.where(cls == kind, target, torch.full_like(target, -1)), size)

        roll = one_hot(event[:, ROLL], ROLL_TOTALS, offset=1)                                  # [B, 11]
        if tile_features is not None and self.reads_numbers:
            carries = tile_features.index_select(-1, self.number_index).float() * self.number_valid  # [B, T, 11]
            rolled = (carries * roll.unsqueeze(1)).sum(dim=-1)
        else:
            rolled = glob.new_zeros(glob.shape[0], tiles)
        return {
            "global": glob,
            "players": players,
            "tiles": torch.stack((at(self.robber, tiles), rolled), dim=-1),
            "nodes": torch.stack((at(self.settlement, nodes), at(self.city, nodes)), dim=-1),
            "edges": at(self.road, edges).unsqueeze(-1),
        }


class EventRowReader(nn.Module):
    """A :class:`~catanrl.models.rows.RowReader` whose rows end each block with the event's
    columns (:class:`EventFeatures`): what a trunk needs of a reader (``widths``,
    ``canonical``, ``feature``), and ``forward(obs, event)`` for the widened
    :class:`~catanrl.models.rows.Rows`. ``base`` reads the plain rows."""

    def __init__(self, layout: Mapping[str, Any], names: Mapping[str, Sequence[str]], action_layout: Mapping[str, Any],
                 *, canonical: Mapping[str, Sequence[str]] | None = None) -> None:
        super().__init__()
        self.base = RowReader(layout, names, canonical=canonical)
        self.events = EventFeatures(action_layout, self.base.canonical["tiles"])
        self.num_players = self.base.num_players
        self.canonical = {block: [*self.base.canonical[block], *self.events.names[block]] for block in FEATURE_BLOCKS}
        self.widths = {block: len(self.canonical[block]) for block in FEATURE_BLOCKS}
        #: Per block, the width of the plain rows' features (the event's columns follow them).
        self.plain_widths = dict(self.base.widths)

    def feature(self, block: str, name: str) -> int:
        """Position of a feature in the widened canonical order of ``block``."""
        return self.canonical[block].index(name)

    def widen(self, rows: Rows, event: torch.Tensor) -> Rows:
        """``rows`` (plain) with the event's columns appended to every feature block."""
        extra = self.events(event, tiles=rows.tiles.shape[1], nodes=rows.nodes.shape[1], edges=rows.edges.shape[1],
                            tile_features=rows.tiles)
        return Rows(
            glob=torch.cat((rows.glob, extra["global"]), dim=-1),
            players=torch.cat((rows.players, extra["players"]), dim=-1),
            tiles=torch.cat((rows.tiles, extra["tiles"]), dim=-1),
            nodes=torch.cat((rows.nodes, extra["nodes"]), dim=-1),
            edges=torch.cat((rows.edges, extra["edges"]), dim=-1),
            edge_nodes=rows.edge_nodes,
            tile_nodes=rows.tile_nodes,
            mask=rows.mask,
        )

    def forward(self, obs: torch.Tensor, event: torch.Tensor) -> Rows:
        return self.widen(self.base(obs), event)

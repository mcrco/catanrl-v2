"""The world model's network.

Three parts, on the seat-set graph network's pieces (:mod:`catanrl.models.seat`):

**The encoder** (what plays). Per step it reads the observer's private row and the event that
led to it (:mod:`catanrl.world.events`), and keeps a **memory**: a vector per seat and one for
the table, carried from step to step and reset when a game starts. In order:

1. the seat-set trunk on the row with the event's columns (``layers`` message-passing layers;
   no memory, so every step of a batch runs at once);
2. the memory's step: each seat's cell reads that seat's token, the global vector, the mean
   of the other seats' memories and what the event did to the seat through what it owns; the
   table's cell reads the global vector, the observer's own token and the event's global
   columns (:class:`BeliefMemory`; the only part that runs step after step);
3. the memory joins the tokens (each seat's into its token, the table's into every node, tile
   and edge), ``post_layers`` more message-passing layers, and the global vector is rebuilt
   from the table's memory and the seats' tokens.

The result is the **state** (:class:`State`): a vector per node, tile, edge and seat and one
global vector, the shape every head reads.

**The predictor** (the transition model). It takes a state and the *next* event to the next
state with no new row. The row the state stands for (the real one, then the readout's) and
the event are written onto the tokens: each entity's own features; the event's class, roll
and cards for everyone; a flag and the actor's token on the node, edge or tile the action
touched; a flag on the tiles a roll's total is on; the touched entity's token on the actor.
A seat is also told what the event does to it through what it owns (:class:`OwnedEffect`: a
message per tile and per node from its features and the event, summed over the seat's tiles
and buildings; a count, passed on as it is; the encoder's memory reads the same). Then ``predictor_layers`` message-passing layers on that working copy, and
every token of the state moves by a change of any sign read from it. Fed its own output it looks further ahead.
Message passing needs who owns what: at the first step that is read from the real row, after
it from the predicted one (:meth:`WorldModel.row_relations`).

**The heads**, on a state from either part: today's policy head and per-seat value head (and
outcome head), and new ones: the other seats' move (:class:`ObserverPolicyHead`), their cards
(:class:`BeliefHead`), and the next roll, the card a robber takes and the development card
bought (:class:`ChanceHeads`).

**The row readout** (:class:`RowReadout`: the "next board") reads a predicted step as the row
it leads to, as a change of the row before it: the real row under the first predicted step,
its own output under the later ones. It reads the predictor's working tokens (the row and the
event written in, the messages passed) and what the step added to each, where what the step
does is plain. So a rollout carries two things forward, the state and the predicted row, and
what the readout has to learn is what a step changes.

A seat receives the *sum* of its settlements', cities' and tiles' messages where the seat-set
network takes their mean (:class:`WorldTrunk`): what a roll pays a seat is a count over its
buildings, and a mean forgets how many there are.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from catanrl import games
from catanrl.envs.encoding import MAX_PLAYERS, dice_state_of, make_encoder
from catanrl.models.graph import (
    HIDDEN_GAIN,
    Embeddings,
    GraphOutcomeHead,
    GraphPolicyHead,
    GraphValueHead,
    Topology,
    _masked_mean,
    _mlp,
)
from catanrl.models.rows import Rows, canonical_feature_names, feature_names, orthogonal_
from catanrl.models.seat import (
    DISTANCE_NEAR,
    DISTANCE_ON,
    DISTANCE_ONE,
    Relations,
    SeatLayer,
    SeatTrunk,
    _seat_mean,
)
from catanrl.world.events import ACTOR, KINDS, ROLL_TOTALS, EventFeatures, EventRowReader
from catanrl.world.features import binary_features, feature_steps

WORLD_DEFAULTS: dict[str, Any] = {
    # The trunk: entity width, global width, the heads' hidden width (graph-m's).
    "hidden": 192,
    "global_hidden": 96,
    "head_hidden": 256,
    # The seats: token width, the width of a seat <-> board message, seat-to-seat attention.
    "seat_hidden": 96,
    "relation_hidden": 8,
    "attention": True,
    "attention_hidden": 24,
    "attention_heads": 4,
    # Message-passing layers before the memory and after it.
    "layers": 2,
    "post_layers": 1,
    # The memory: each seat's vector and the table's.
    "memory": 64,
    # The predictor: its layers and the width of an event's vector.
    "predictor_layers": 2,
    "event_hidden": 64,
    # The width of what an event does to a seat through what it owns (:class:`OwnedEffect`).
    "effect_hidden": 32,
    # The new heads' widths.
    "readout_hidden": 96,
    "observer_head_hidden": 64,
    "belief_hidden": 128,
    "chance_hidden": 64,
    # The belief head's classes: a seat holds 0..belief_resources of a resource and
    # 0..belief_cards of a kind of development card (larger counts are clamped).
    "belief_resources": 24,
    "belief_cards": 7,
    # The outcome head (final victory points, turns left), training only.
    "outcome": True,
}
OUTPUT_GAIN = 0.01
#: The row readout starts from the row before: a flag keeps its value with this logit, a ratio
#: keeps its value, and the readout's own output is added, times a scale: an output of 1 flips
#: a flag four times over, or moves a ratio by COUNT_SCALE counts of its grid (a ratio's step
#: under the base game's rules, :func:`catanrl.world.features.feature_steps`; a ratio no step
#: moves has no scale and stays what it was). The scales are there because a last layer's
#: weights move by about the learning rate a step: without them a card's worth of output takes
#: thousands of steps to reach. The last layers start at READOUT_GAIN, small beside them.
COPY_LOGIT = 8.0
FLAG_SCALE = 4.0 * COPY_LOGIT
COUNT_SCALE = 4.0
READOUT_GAIN = 0.02
#: The memory cells' update-gate bias before training (a GRU's gate at 0 mixes old and new half
#: and half; at this it keeps about four fifths of what it held).
KEEP_BIAS = 1.5
#: The belief head's precision before training: softplus of this (about a card either way).
PRECISION_BIAS = -0.5
#: The belief head's linear read of the row is multiplied by this: its weights have to reach
#: about a bank's size over the head's count scale, which small weights do in few steps only
#: with a scale on them.
LINEAR_READ_SCALE = 10.0
#: The sum a seat receives over its tiles is weighted by the row's ``buildings_<k>`` feature as
#: it is ((settlements + 2 x cities) / 6), not by the buildings: sums stay small.
TILE_SUM_SCALE = 1.0 / 6.0


@dataclass
class State:
    """One latent state per row: what the encoder makes of a step and the predictor of the next."""

    nodes: torch.Tensor   # [B, N, H]
    tiles: torch.Tensor   # [B, T, H]
    edges: torch.Tensor   # [B, E, H]
    seats: torch.Tensor   # [B, 6, Hs]
    glob: torch.Tensor    # [B, Hg]

    def index(self, rows: torch.Tensor) -> State:
        return State(*(getattr(self, f.name).index_select(0, rows) for f in dataclasses.fields(self)))

    def tensors(self) -> tuple[torch.Tensor, ...]:
        return tuple(getattr(self, f.name) for f in dataclasses.fields(self))


@dataclass
class Context:
    """What a state's row fixes and no step changes: the board's topology and the seats."""

    topo: Topology
    seated: torch.Tensor   # [B, 6] 1.0 where the slot holds a player

    def index(self, rows: torch.Tensor) -> Context:
        topo = Topology(*(getattr(self.topo, f.name).index_select(0, rows) for f in dataclasses.fields(Topology)))
        return Context(topo, self.seated.index_select(0, rows))


def index_relations(rel: Relations, rows: torch.Tensor) -> Relations:
    return Relations(*(getattr(rel, f.name).index_select(0, rows) for f in dataclasses.fields(Relations)))


@dataclass(frozen=True)
class HeadShape:
    """What the graph heads read of a trunk: its widths."""

    hidden: int
    seat_hidden: int
    pooled_dim: int


class WorldTrunk(SeatTrunk):
    """The seat-set trunk, with relations whose counts reach the seats: a seat receives the sum
    (not the mean) of its settlements', its cities' and its tiles' messages."""

    def relations_from(self, nodes: torch.Tensor, edges: torch.Tensor, tiles: torch.Tensor, seated: torch.Tensor,
                       topo: Topology) -> Relations:
        """:meth:`SeatTrunk.relations` from feature blocks (a row's, or predicted ones in the
        same canonical order: only the ownership and distance channels are read)."""
        count = seated.sum(dim=1).round().long().clamp(0, MAX_PLAYERS)
        seat = seated.unsqueeze(1)                                                     # [B, 1, 6]
        distance = nodes.index_select(-1, self.node_distance)
        near = (distance >= DISTANCE_ONE) & (distance < DISTANCE_NEAR)
        node_seat = torch.stack(
            (
                nodes.index_select(-1, self.node_settlement),
                nodes.index_select(-1, self.node_city),
                (distance < DISTANCE_ON).float(),
                ((distance >= DISTANCE_ON) & (distance < DISTANCE_ONE)).float(),
                near.float() * (1.0 - distance),
            ),
            dim=1,
        ) * (topo.node_valid * seat).unsqueeze(1)                                      # [B, R, N, 6]
        edge_seat = edges.index_select(-1, self.edge_road) * topo.edge_valid * seat
        buildings = tiles.index_select(-1, self.tile_buildings) * topo.tile_valid * seat
        tile_seat = buildings * 6.0
        present = seated.unsqueeze(-1)
        seat_from_node = _seat_mean(node_seat)
        seat_from_node = torch.cat((node_seat[:, :2].transpose(-1, -2), seat_from_node[:, 2:]), dim=1)
        return Relations(
            present=present,
            count=count,
            absent=(seated <= 0)[:, None, None, :],
            others=(seated.sum(dim=1, keepdim=True).unsqueeze(-1) - present).clamp_min(1.0),
            order=self.turn_order[count],
            node_from_seat=node_seat,
            seat_from_node=seat_from_node,
            edge_from_seat=edge_seat,
            seat_from_edge=_seat_mean(edge_seat),
            tile_from_seat=tile_seat,
            seat_from_tile=(tile_seat * TILE_SUM_SCALE).transpose(1, 2),
        )

    def relations(self, rows: Rows, topo: Topology) -> Relations:
        relations = self.relations_from(rows.nodes, rows.edges, rows.tiles, rows.players[..., self.present], topo)
        self.latest_relations = relations     # the forward pass's, for its caller (Encoder.embed)
        return relations


def _fuse(inputs: int, outputs: int) -> nn.Sequential:
    module = nn.Sequential(nn.Linear(inputs, outputs), nn.LayerNorm(outputs), nn.ReLU())
    orthogonal_(module[0], HIDDEN_GAIN)
    return module


def _other_seats(seats: torch.Tensor, present: torch.Tensor, others: torch.Tensor) -> torch.Tensor:
    """Per seat, the mean of the other present seats' vectors. [B, 6, X]"""
    seats = seats * present
    return (seats.sum(dim=1, keepdim=True) - seats) / others


class OwnedEffect(nn.Module):
    """What an event does to each seat through what the seat owns.

    A message per tile and per node from its row features and the event's columns (the flag on
    the tiles a roll's total is on, the event's class), summed over the seat's tiles (by its
    buildings on them), its settlements and its cities. The sum is a count: what a roll pays a
    seat is one, over its buildings on the tiles that were rolled. It is handed on as it is,
    not normalized, to the memory's cells (the encoder) and to the seat's token and the
    table's summary (the predictor). Which message means "pays a wheat" is learned; nothing
    here knows the rules."""

    def __init__(self, widths: Mapping[str, int], event_widths: Mapping[str, int], width: int) -> None:
        super().__init__()
        event = event_widths["global"]
        self.tiles = nn.Sequential(nn.Linear(widths["tiles"] + event_widths["tiles"] + event, width), nn.ReLU())
        self.nodes = nn.Sequential(nn.Linear(widths["nodes"] + event_widths["nodes"] + event, width), nn.ReLU())
        self.seats = nn.Linear(3 * width, width, bias=False)
        for module in self.modules():
            orthogonal_(module, HIDDEN_GAIN)

    def forward(self, tiles: torch.Tensor, nodes: torch.Tensor, flags: Mapping[str, torch.Tensor],
                rel: Relations) -> torch.Tensor:
        """[B, 6, W] from the row's plain ``tiles`` and ``nodes`` blocks, the event's columns
        per block (``flags``: ``global``, ``tiles``, ``nodes``) and who owns what."""
        everywhere = flags["global"].unsqueeze(1)
        of_tiles = self.tiles(torch.cat((tiles, flags["tiles"], everywhere.expand(-1, tiles.shape[1], -1)), dim=-1))
        of_nodes = self.nodes(torch.cat((nodes, flags["nodes"], everywhere.expand(-1, nodes.shape[1], -1)), dim=-1))
        dtype = of_tiles.dtype
        by_building = torch.matmul(rel.seat_from_node[:, :2].to(dtype), of_nodes.unsqueeze(1))      # [B, 2, 6, W]
        owned = torch.cat((torch.bmm(rel.seat_from_tile.to(dtype), of_tiles),
                           by_building.transpose(1, 2).flatten(2)), dim=-1)                          # [B, 6, 3 W]
        return self.seats(owned) * rel.present


class BeliefMemory(nn.Module):
    """What the encoder carries between steps: a vector per seat (what that seat holds and has
    done, as far as the observer can tell) and one for the table (the dice, the deck).

    One step: each seat's cell reads the seat's token, the global vector, the mean of the
    other seats' memories and what the event did to the seat through what it owns
    (:class:`OwnedEffect`); the table's cell reads the global vector, the observer's token, the
    event's global columns as they are (the roll's total, the action's class) and the seats'
    effects summed.
    """

    def __init__(self, seat_hidden: int, global_hidden: int, memory: int, event: int, effect: int) -> None:
        super().__init__()
        self.size = memory
        self.seat_cell = nn.GRUCell(seat_hidden + global_hidden + memory + effect, memory)
        self.table_cell = nn.GRUCell(global_hidden + seat_hidden + event + effect, memory)
        for cell in (self.seat_cell, self.table_cell):
            # A memory is for keeping: the update gate starts mostly closed to the new value.
            with torch.no_grad():
                cell.bias_hh[memory : 2 * memory].fill_(KEEP_BIAS)

    def initial(self, rows: int, device=None, dtype=torch.float32) -> tuple[torch.Tensor, torch.Tensor]:
        """The zero memory of ``rows`` games: (seats [rows, 6, M], table [rows, M])."""
        return (torch.zeros(rows, MAX_PLAYERS, self.size, device=device, dtype=dtype),
                torch.zeros(rows, self.size, device=device, dtype=dtype))

    def forward(self, seats: torch.Tensor, glob: torch.Tensor, event: torch.Tensor, effect: torch.Tensor,
                memory: tuple[torch.Tensor, torch.Tensor], present: torch.Tensor, others: torch.Tensor
                ) -> tuple[torch.Tensor, torch.Tensor]:
        seat_memory, table_memory = memory
        batch = seats.shape[0]
        inputs = torch.cat(
            (seats, glob.unsqueeze(1).expand(-1, MAX_PLAYERS, -1), _other_seats(seat_memory, present, others),
             effect), dim=-1)
        seat_memory = self.seat_cell(inputs.flatten(0, 1), seat_memory.flatten(0, 1).to(inputs.dtype))
        seat_memory = seat_memory.view(batch, MAX_PLAYERS, -1) * present
        table_memory = self.table_cell(torch.cat((glob, seats[:, 0], event, effect.sum(dim=1)), dim=-1),
                                       table_memory.to(glob.dtype))
        return seat_memory, table_memory


@dataclass
class Embedded:
    """The trunk's output for a batch of steps, before the memory."""

    nodes: torch.Tensor
    tiles: torch.Tensor
    edges: torch.Tensor
    seats: torch.Tensor
    glob: torch.Tensor
    effect: torch.Tensor  # [B, 6, W] what the event did to each seat through what it owns
    context: Context
    relations: Relations
    rows: Rows            # the plain rows with the event's columns


class Encoder(nn.Module):
    """Rows and events to states, with a memory (see the module docstring)."""

    def __init__(self, reader: EventRowReader, args: Mapping[str, Any]) -> None:
        super().__init__()
        hidden, seat_hidden, global_hidden = args["hidden"], args["seat_hidden"], args["global_hidden"]
        self.reader = reader
        seat_args = {"seat_hidden": seat_hidden, "relation_hidden": args["relation_hidden"],
                     "attention": bool(args["attention"]), "attention_hidden": args["attention_hidden"],
                     "attention_heads": args["attention_heads"]}
        self.trunk = WorldTrunk(reader, hidden=hidden, global_hidden=global_hidden, layers=args["layers"], **seat_args)
        self.effect = OwnedEffect(reader.plain_widths, reader.events.widths, args["effect_hidden"])
        self.memory = BeliefMemory(seat_hidden, global_hidden, args["memory"], reader.events.widths["global"],
                                   args["effect_hidden"])
        self.seat_fuse = _fuse(seat_hidden + args["memory"], seat_hidden)
        self.board_fuse = nn.ModuleDict({name: nn.Linear(args["memory"], hidden, bias=False)
                                         for name in ("nodes", "tiles", "edges")})
        for module in self.board_fuse.values():
            orthogonal_(module, HIDDEN_GAIN)
        self.post = nn.ModuleList(SeatLayer(hidden, seat_hidden, args["relation_hidden"],
                                            attention=bool(args["attention"]),
                                            attention_hidden=args["attention_hidden"],
                                            attention_heads=args["attention_heads"])
                                  for _ in range(args["post_layers"]))
        for module in self.post.modules():
            orthogonal_(module, HIDDEN_GAIN)
        self.glob_fuse = _fuse(global_hidden + args["memory"] + 2 * seat_hidden, global_hidden)

    def embed(self, obs: torch.Tensor, event: torch.Tensor) -> Embedded:
        """The trunk on rows [R, D] and their events [R, 5]: every step at once, no memory."""
        rows = self.reader(obs, event)
        emb = self.trunk(obs, rows)
        trunk = self.trunk
        glob = emb.pooled[:, 3 * trunk.hidden : 3 * trunk.hidden + trunk.global_hidden]
        context = Context(emb.topo, rows.players[..., trunk.present])
        relations, trunk.latest_relations = trunk.latest_relations, None
        plain = self.reader.plain_widths
        flags = {"global": rows.glob[:, plain["global"] :], "tiles": rows.tiles[..., plain["tiles"] :],
                 "nodes": rows.nodes[..., plain["nodes"] :]}
        effect = self.effect(rows.tiles[..., : plain["tiles"]], rows.nodes[..., : plain["nodes"]], flags, relations)
        return Embedded(emb.nodes, emb.tiles, emb.edges, emb.players, glob, effect, context, relations, rows)

    def remember(self, emb: Embedded, memory: tuple[torch.Tensor, torch.Tensor], reset: torch.Tensor
                 ) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """The memory over ``reset`` [B, L] steps of B games (``emb`` holds them game by game,
        B x L rows): the seats' and the table's memory after every step ([B x L, 6, M] and
        [B x L, M]) and the memory to carry on. A step with ``reset`` starts from zero."""
        batch, length = reset.shape
        seats = emb.seats.view(batch, length, *emb.seats.shape[1:])
        glob = emb.glob.view(batch, length, -1)
        event = emb.rows.glob[:, self.reader.plain_widths["global"] :].to(glob.dtype).view(batch, length, -1)
        effect = emb.effect.to(glob.dtype).view(batch, length, MAX_PLAYERS, -1)
        present = emb.relations.present.view(batch, length, MAX_PLAYERS, 1)
        others = emb.relations.others.view(batch, length, MAX_PLAYERS, 1)
        keep = (~reset.bool()).to(seats.dtype)
        seat_steps, table_steps = [], []
        for t in range(length):
            k = keep[:, t]
            memory = (memory[0] * k[:, None, None], memory[1] * k[:, None])
            memory = self.memory(seats[:, t], glob[:, t], event[:, t], effect[:, t], memory, present[:, t],
                                 others[:, t])
            seat_steps.append(memory[0])
            table_steps.append(memory[1])
        return (torch.stack(seat_steps, dim=1).flatten(0, 1), torch.stack(table_steps, dim=1).flatten(0, 1), memory)

    def fuse(self, emb: Embedded, seat_memory: torch.Tensor, table_memory: torch.Tensor) -> State:
        """The states of steps whose memory is known: every step at once."""
        topo, rel = emb.context.topo, emb.relations
        seats = self.seat_fuse(torch.cat((emb.seats, seat_memory.to(emb.seats.dtype)), dim=-1)) * rel.present
        table = table_memory.to(emb.nodes.dtype)
        nodes = (emb.nodes + self.board_fuse["nodes"](table).unsqueeze(1)) * topo.node_valid
        tiles = (emb.tiles + self.board_fuse["tiles"](table).unsqueeze(1)) * topo.tile_valid
        edges = (emb.edges + self.board_fuse["edges"](table).unsqueeze(1)) * topo.edge_valid
        for layer in self.post:
            nodes, tiles, edges, seats = layer(nodes, tiles, edges, seats, topo, rel)
        others = _other_seats(seats, rel.present, rel.others)[:, 0]
        glob = self.glob_fuse(torch.cat((emb.glob, table, seats[:, 0], others), dim=-1))
        return State(nodes, tiles, edges, seats, glob)

    def forward(self, obs: torch.Tensor, event: torch.Tensor, memory: tuple[torch.Tensor, torch.Tensor],
                reset: torch.Tensor) -> tuple[State, Embedded, tuple[torch.Tensor, torch.Tensor]]:
        """``obs`` [B, L, D] and ``event`` [B, L, 5] (L steps of B games in order, ``reset``
        [B, L] where a game starts) from ``memory``: the states of the B x L steps (game by
        game), the trunk's output and the memory after the last step."""
        emb = self.embed(obs.flatten(0, 1), event.flatten(0, 1))
        seat_memory, table_memory, memory = self.remember(emb, memory, reset)
        return self.fuse(emb, seat_memory, table_memory), emb, memory


class _Write(nn.Module):
    """A token, its entity's row features and what the event says to it, as the token the
    predictor's layers work on. The event is the shared context vector, what lands on this
    entity, and the event's global columns as they are (its class, the roll, the cards).
    Besides a linear read of all of it, a product of a read of the features and a read of the
    event: what a step does to an entity is mostly a conjunction of the two (this seat, and a
    road was bought; this tile's resource, and its number was rolled), which a product states
    directly."""

    def __init__(self, token: int, features: int, width: int, event: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(token)
        self.linear = nn.Linear(token + features + 2 * width + event, token)
        self.of_features = nn.Linear(features, token, bias=False)
        self.of_event = nn.Linear(2 * width + event, token)

    def forward(self, tokens: torch.Tensor, features: torch.Tensor, every: torch.Tensor, touch: torch.Tensor
                ) -> torch.Tensor:
        event = torch.cat((every.expand(-1, tokens.shape[1], -1), touch), dim=-1)
        inputs = torch.cat((self.norm(tokens), features, event), dim=-1)
        return tokens + torch.relu(self.linear(inputs) + self.of_features(features) * self.of_event(event))


class _Change(nn.Module):
    """A worked token as the change of the state's token: any sign, near zero at the start."""

    def __init__(self, token: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(token)
        self.linear = nn.Linear(token, token)

    def forward(self, working: torch.Tensor) -> torch.Tensor:
        return self.linear(self.norm(working))


class Predictor(nn.Module):
    """A state and the next event to the next state (see the module docstring).

    Every token's next value is its value plus a change of any sign (the message-passing
    layers work on a copy and only add to it, as the trunk's do; a card spent has to be able
    to lower what a token holds). The changes start near zero: at first the next state is the
    state."""

    def __init__(self, events: EventFeatures, widths: Mapping[str, int], args: Mapping[str, Any]) -> None:
        super().__init__()
        hidden, seat_hidden, global_hidden = args["hidden"], args["seat_hidden"], args["global_hidden"]
        width = args["event_hidden"]
        self.events = events
        # What every token learns of the event: its class, the roll and the cards, read with the
        # global vector and the row's global features.
        self.context = nn.Sequential(
            nn.Linear(global_hidden + widths["global"] + events.widths["global"], width), nn.ReLU())
        # What the touched tokens learn: the event's flags, and across the touch the actor's
        # token (on the node, edge or tile) and the touched entity's (on the actor).
        self.node_flags = nn.Linear(events.widths["nodes"], width, bias=False)
        self.tile_flags = nn.Linear(events.widths["tiles"], width, bias=False)
        self.edge_flags = nn.Linear(events.widths["edges"], width, bias=False)
        self.seat_flags = nn.Linear(events.widths["players"], width, bias=False)
        self.actor_to_board = nn.Linear(seat_hidden, width, bias=False)
        self.board_to_actor = nn.Linear(hidden, width, bias=False)
        event = events.widths["global"]
        # What the event does to a seat through what it owns (a count, read as it is).
        effect = args["effect_hidden"]
        self.effect = OwnedEffect(widths, events.widths, effect)
        self.effect_write = nn.Linear(effect, width, bias=False)
        self.node_write = _Write(hidden, widths["nodes"], width, event)
        self.tile_write = _Write(hidden, widths["tiles"], width, event)
        self.edge_write = _Write(hidden, widths["edges"], width, event)
        self.seat_write = _Write(seat_hidden, widths["players"], width, event)
        self.layers = nn.ModuleList(SeatLayer(hidden, seat_hidden, args["relation_hidden"],
                                              attention=bool(args["attention"]),
                                              attention_hidden=args["attention_hidden"],
                                              attention_heads=args["attention_heads"])
                                    for _ in range(args["predictor_layers"]))
        self.node_change = _Change(hidden)
        self.tile_change = _Change(hidden)
        self.edge_change = _Change(hidden)
        self.seat_change = _Change(seat_hidden)
        summary = global_hidden + width + 2 * seat_hidden + 3 * hidden
        self.summary_norm = nn.LayerNorm(summary)
        self.glob_summary = nn.Sequential(nn.Linear(summary + effect, global_hidden), nn.ReLU())
        self.glob_change = nn.Linear(global_hidden, global_hidden)
        for module in self.modules():
            orthogonal_(module, HIDDEN_GAIN)
        for change in (self.node_change.linear, self.tile_change.linear, self.edge_change.linear,
                       self.seat_change.linear, self.glob_change):
            orthogonal_(change, OUTPUT_GAIN)

    def forward(self, state: State, context: Context, rel: Relations, features: Mapping[str, torch.Tensor],
                event: torch.Tensor) -> tuple[State, State, State, torch.Tensor]:
        """``(next state, working state, working change, effect)`` from a state, who owns what
        in it (``rel``), its row's plain ``features`` per block and the next ``event``. The
        working state holds the tokens the layers worked on (the row and the event written in,
        messages passed) and the global summary; the working change is what the write and the
        layers added to each token (and the summary again); the effect is what the event does
        to each seat through what it owns ([B, 6, We]). The row readout reads the step's
        changes from the three."""
        topo = context.topo
        dtype = state.nodes.dtype
        row = {name: value.to(dtype) for name, value in features.items()}
        flags = self.events(event, tiles=state.tiles.shape[1], nodes=state.nodes.shape[1], edges=state.edges.shape[1],
                            tile_features=row["tiles"])
        flags = {name: value.to(dtype) for name, value in flags.items()}
        context = self.context(torch.cat((state.glob, row["global"], flags["global"]), dim=-1))
        every = torch.cat((context, flags["global"]), dim=-1).unsqueeze(1)                     # [B, 1, W + G]
        actor = flags["players"][..., :1]                                                      # [B, 6, 1]
        on_node = flags["nodes"].sum(dim=-1, keepdim=True)
        on_tile, on_edge = flags["tiles"][..., :1], flags["edges"]          # the robber's tile; a road's edge
        actor_token = self.actor_to_board((state.seats * actor).sum(dim=1)).unsqueeze(1)       # [B, 1, W]
        touched = ((state.nodes * on_node).sum(dim=1) + (state.tiles * on_tile).sum(dim=1)
                   + (state.edges * on_edge).sum(dim=1))
        nodes = self.node_write(state.nodes, row["nodes"], every,
                                self.node_flags(flags["nodes"]) + on_node * actor_token)
        tiles = self.tile_write(state.tiles, row["tiles"], every,
                                self.tile_flags(flags["tiles"]) + on_tile * actor_token)
        edges = self.edge_write(state.edges, row["edges"], every,
                                self.edge_flags(flags["edges"]) + on_edge * actor_token)
        effect = self.effect(row["tiles"], row["nodes"], flags, rel)                           # [B, 6, We]
        seats = self.seat_write(
            state.seats, row["players"], every,
            self.seat_flags(flags["players"]) + actor * self.board_to_actor(touched).unsqueeze(1)
            + self.effect_write(effect))
        nodes, tiles, edges, seats = (nodes * topo.node_valid, tiles * topo.tile_valid, edges * topo.edge_valid,
                                      seats * rel.present)
        for layer in self.layers:
            nodes, tiles, edges, seats = layer(nodes, tiles, edges, seats, topo, rel)
        others = _other_seats(seats, rel.present, rel.others)[:, 0]
        gathered = self.summary_norm(torch.cat(
            (state.glob, context, seats[:, 0], others, _masked_mean(nodes, topo.node_valid),
             _masked_mean(tiles, topo.tile_valid), _masked_mean(edges, topo.edge_valid)), dim=-1))
        summary = self.glob_summary(torch.cat((gathered, effect.sum(dim=1)), dim=-1))
        after = State(
            nodes=(state.nodes + self.node_change(nodes)) * topo.node_valid,
            tiles=(state.tiles + self.tile_change(tiles)) * topo.tile_valid,
            edges=(state.edges + self.edge_change(edges)) * topo.edge_valid,
            seats=(state.seats + self.seat_change(seats)) * rel.present,
            glob=state.glob + self.glob_change(summary),
        )
        change = State(nodes - state.nodes, tiles - state.tiles, edges - state.edges, seats - state.seats, summary)
        return after, State(nodes, tiles, edges, seats, summary), change, effect


class ObserverPolicyHead(GraphPolicyHead):
    """The policy head for a move that is not the observer's: the next action of the seat in
    slot ``actor``, as logits over the action space in the observer's frame
    (:meth:`catanrl.world.events.ActionFrame.observer_action`). The robber's victim is a seat's
    slot relative to the observer and the actor's own slot stands for nobody; the pooled state
    it reads ends with the actor's token. Nothing is masked: which actions the other seat may
    play depends on cards the observer does not see."""

    def forward(self, emb: Embeddings, actor: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        batch = emb.nodes.shape[0]
        slots = torch.nn.functional.one_hot(actor, MAX_PLAYERS).to(emb.players.dtype).unsqueeze(-1)   # [B, 6, 1]
        pooled = torch.cat((emb.pooled, (emb.players * slots).sum(dim=1)), dim=-1)
        other = self.other(pooled)
        settlement = self.settlement(emb.nodes).squeeze(-1)
        city = self.city(emb.nodes).squeeze(-1)
        ends = torch.bmm(emb.topo.edge_ends, emb.nodes)
        road = self.road(torch.cat((emb.edges, ends), dim=-1)).squeeze(-1)
        victims = emb.players * (1.0 - slots) + self.nobody.to(emb.players.dtype) * slots
        hidden = torch.relu(
            self.robber_tile(emb.tiles).unsqueeze(2) + self.robber_victim(victims[:, : self.robber_slots]).unsqueeze(1))
        robber = self.robber_output(hidden).squeeze(-1).flatten(1)
        return torch.cat((other, settlement, city, road, robber, other.new_zeros(batch, 1)), dim=1).float()


class BeliefHead(nn.Module):
    """Every seat's hidden cards, as the observer's belief: per seat and resource a
    distribution over the count held (0..``resources``), per seat and kind of development card
    one over the count in hand (0..``cards``), per seat and playable kind a logit that one is
    playable this turn.

    A count's distribution is a rounded bell: logits ``-precision x (count - mean)^2`` over
    the counts, from a mean and a precision per seat and kind. So the head learns a number of
    cards and how sure it is, and a belief split between "has it" and "lost it to the robber"
    is a mean between two counts with a low precision. The mean is a linear read of the row's
    features (the global block, the observer's own and the seat's: with two seats the other
    hand is the bank's and the observer's own, subtracted) plus what the pooled state and the
    seat's token add; the row's features are the real row's under a real state and the
    readout's under a predicted one.

    Slot 0 is the observer's own hand, which its row shows: trained and read for the other
    seats only."""

    def __init__(self, shape: HeadShape, widths: Mapping[str, int], *, head_hidden: int, resources: int,
                 cards: int) -> None:
        super().__init__()
        self.resources, self.cards = resources + 1, cards + 1
        features = widths["global"] + 2 * widths["players"]
        self.linear = nn.Linear(features, 2 * KINDS)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)
        self.mlp = _mlp(shape.pooled_dim + shape.seat_hidden + features, head_hidden, 4 * KINDS + 4, 2, OUTPUT_GAIN)
        scale = torch.cat((torch.full((KINDS,), float(resources)), torch.full((KINDS,), float(cards))))
        self.register_buffer("scale", scale, persistent=False)
        self.register_buffer("resource_counts", torch.arange(self.resources, dtype=torch.float32), persistent=False)
        self.register_buffer("card_counts", torch.arange(self.cards, dtype=torch.float32), persistent=False)

    def forward(self, emb: Embeddings, features: Mapping[str, torch.Tensor]
                ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(resources [B, 6, 5, R+1], cards [B, 6, 5, C+1], playable [B, 6, 4]) logits.
        ``features``: the row's plain ``global`` [B, G] and ``players`` [B, 6, Fp] blocks."""
        players = features["players"].to(emb.players.dtype)
        glob = features["global"].to(emb.players.dtype).unsqueeze(1).expand(-1, MAX_PLAYERS, -1)
        row = torch.cat((glob, players[:, :1].expand(-1, MAX_PLAYERS, -1), players), dim=-1)
        pooled = emb.pooled.unsqueeze(1).expand(-1, MAX_PLAYERS, -1)
        out = self.mlp(torch.cat((pooled, emb.players, row), dim=-1)).float()
        mean = (LINEAR_READ_SCALE * self.linear(row).float() + out[..., : 2 * KINDS]) * self.scale   # in cards
        precision = torch.nn.functional.softplus(out[..., 2 * KINDS : 4 * KINDS] + PRECISION_BIAS)
        resources = -precision[..., :KINDS, None] * (self.resource_counts - mean[..., :KINDS, None]) ** 2
        cards = -precision[..., KINDS:, None] * (self.card_counts - mean[..., KINDS:, None]) ** 2
        return resources, cards, out[..., -4:]


class ChanceHeads(nn.Module):
    """What chance does next, as the observer expects it: the next roll's total (from the
    pooled state), the resource a robber takes from a seat (from the pooled state and the
    thief's and the victim's tokens) and the development card the observer buys (from the
    pooled state)."""

    def __init__(self, shape: HeadShape, *, hidden: int) -> None:
        super().__init__()
        self.roll = _mlp(shape.pooled_dim, hidden, ROLL_TOTALS, 1, OUTPUT_GAIN)
        self.steal = _mlp(shape.pooled_dim + 2 * shape.seat_hidden, hidden, KINDS, 1, OUTPUT_GAIN)
        self.card = _mlp(shape.pooled_dim, hidden, KINDS, 1, OUTPUT_GAIN)

    def steal_logits(self, emb: Embeddings, thief: torch.Tensor, victim: torch.Tensor) -> torch.Tensor:
        def token(slot: torch.Tensor) -> torch.Tensor:
            return emb.players.gather(1, slot.clamp(0, MAX_PLAYERS - 1)[:, None, None].expand(
                -1, 1, emb.players.shape[-1])).squeeze(1)

        return self.steal(torch.cat((emb.pooled, token(thief), token(victim)), dim=-1)).float()


class RowReadout(nn.Module):
    """A predicted step read as the row it leads to, given the row before it.

    Every feature block of the observer's plain row (canonical order, no event columns): per
    feature, the logit of a binary feature and the value of any other
    (:mod:`catanrl.world.features`). The row before sets the start (a flag keeps its value with
    logit :data:`COPY_LOGIT`, a ratio keeps its value) and the readout adds the change, read
    from the predictor's working state (the tokens with the event written in and the
    messages passed, :meth:`Predictor.forward`), from what the step added to each token and
    from what the event does to each seat through what it owns: nodes, tiles and edges from
    their tokens, each seat's features from the pooled state, its token and its effect, the
    global features from the pooled state, the step's summary and the seats' effects summed.
    ``features`` turns the output into the feature values the next step starts from."""

    def __init__(self, shape: HeadShape, widths: Mapping[str, int], binary: Mapping[str, list[bool]],
                 steps: Mapping[str, list[float]], *, hidden: int, global_hidden: int, effect: int) -> None:
        super().__init__()

        def blind(layer: nn.Linear, width: int) -> None:
            """Start a layer blind to its last ``width`` inputs (the working change, which is
            not normalized): the readout begins as a read of the normalized tokens."""
            with torch.no_grad():
                layer.weight[:, -width:].zero_()

        def linear(outputs: int) -> nn.Linear:
            module = nn.Linear(2 * shape.hidden, outputs)
            orthogonal_(module, READOUT_GAIN)
            blind(module, shape.hidden)
            return module

        self.token_norm = nn.ModuleDict({name: nn.LayerNorm(shape.hidden) for name in ("nodes", "tiles", "edges")})
        self.nodes = linear(widths["nodes"])
        self.tiles = linear(widths["tiles"])
        self.edges = linear(widths["edges"])
        self.pooled_norm = nn.LayerNorm(shape.pooled_dim)
        self.seat_norm = nn.LayerNorm(shape.seat_hidden)
        self.players = _mlp(shape.pooled_dim + 2 * shape.seat_hidden + effect, hidden, widths["players"], 1,
                            READOUT_GAIN)
        self.glob = _mlp(shape.pooled_dim + global_hidden + effect, hidden, widths["global"], 1, READOUT_GAIN)
        blind(self.players[0], shape.seat_hidden)
        blind(self.glob[0], global_hidden)
        for block, flags in binary.items():
            self.register_buffer(f"binary_{block}", torch.tensor(flags, dtype=torch.bool), persistent=False)
            # What an output of 1 adds: FLAG_SCALE logits to a flag, COUNT_SCALE grid steps to a ratio.
            scale = torch.where(torch.tensor(flags), torch.tensor(FLAG_SCALE),
                                COUNT_SCALE * torch.tensor(steps[block], dtype=torch.float32))
            self.register_buffer(f"scale_{block}", scale, persistent=False)

    def binary(self, block: str) -> torch.Tensor:
        return getattr(self, f"binary_{block}")

    def forward(self, emb: Embeddings, added: State, effect: torch.Tensor,
                previous: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """``emb``: the predictor's working state as embeddings; ``added``: its working change
        (what the step added to each token, at its own scale: a count is a size, which a
        normalized token only keeps in proportion); ``effect``: what the event does to each
        seat through what it owns ([B, 6, We], a count too: each seat's features read its own,
        the global features their sum); ``previous``: the feature values of the row before,
        per block (flags as probabilities)."""
        pooled = self.pooled_norm(emb.pooled)
        seats = torch.cat((pooled.unsqueeze(1).expand(-1, MAX_PLAYERS, -1), self.seat_norm(emb.players),
                           effect, added.seats), dim=-1)

        def tokens(name: str, working: torch.Tensor, change: torch.Tensor) -> torch.Tensor:
            return getattr(self, name)(torch.cat((self.token_norm[name](working), change), dim=-1))

        change = {
            "global": self.glob(torch.cat((pooled, effect.sum(dim=1), added.glob), dim=-1)),
            "players": self.players(seats),
            "tiles": tokens("tiles", emb.tiles, added.tiles),
            "nodes": tokens("nodes", emb.nodes, added.nodes),
            "edges": tokens("edges", emb.edges, added.edges),
        }
        out = {}
        for block, value in change.items():
            before = previous[block].float()
            start = torch.where(self.binary(block), COPY_LOGIT * (2.0 * before - 1.0), before)
            out[block] = start + getattr(self, f"scale_{block}") * value.float()
        return out

    def features(self, out: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """The readout as feature values: a probability for a binary feature, the value clamped
        to the encoder's range [0, 1] for any other. No gradient: what the next step starts
        from is given to it."""
        return {block: torch.where(self.binary(block), torch.sigmoid(value), value.clamp(0.0, 1.0)).detach()
                for block, value in out.items()}


class WorldModel(nn.Module):
    """The encoder, the predictor and the heads, for rows of ``dims`` at ``levels``.

    ``parts`` names the parameters by role: ``play`` (the encoder with its memory, the policy
    head and the value head: what a seat would run to act), ``predictor`` and ``heads`` (the
    rest: training targets, and what a search in the model would add).
    """

    def __init__(self, spec: Mapping[str, Any], dims: Mapping[str, int], levels: Mapping[str, Any]) -> None:
        super().__init__()
        unknown = set(spec.get("args", {})) - set(WORLD_DEFAULTS)
        if unknown:
            raise ValueError(f"unknown world model args {sorted(unknown)}; expected {sorted(WORLD_DEFAULTS)}")
        args = {**WORLD_DEFAULTS, **spec.get("args", {})}
        self.spec = {"class": "world", "args": args}
        self.dims = {key: int(value) for key, value in dims.items()}
        self.levels = dict(levels)
        dice = dice_state_of(levels)
        encoder = make_encoder(self.dims, levels["level"], dice)
        layout = {name: (int(offset), tuple(int(s) for s in shape)) for name, (offset, shape) in encoder.layout().items()}
        self.layout = layout
        self.obs_size = int(encoder.size)
        action_layout = encoder.action_space.layout()
        self.num_actions = int(encoder.action_space.size)
        self.noop = self.num_actions - 1
        self.num_players = self.dims["max_players"]
        canonical = canonical_feature_names(levels["level"], dice)
        reader = EventRowReader(layout, feature_names(self.dims, levels["level"], dice), action_layout,
                                canonical=canonical)
        self.encoder = Encoder(reader, args)
        self.predictor = Predictor(EventFeatures(action_layout, reader.base.canonical["tiles"]),
                                   reader.plain_widths, args)
        trunk = self.encoder.trunk
        shape = HeadShape(trunk.hidden, trunk.seat_hidden, trunk.pooled_dim)
        self.shape = shape
        self.policy_head = GraphPolicyHead(shape, action_layout, head_hidden=args["head_hidden"])
        self.value_head = GraphValueHead(shape, head_hidden=args["head_hidden"], num_players=self.num_players)
        self.outcome_head = (GraphOutcomeHead(shape, head_hidden=args["head_hidden"], num_players=self.num_players)
                             if args["outcome"] else None)
        self.observer_head = ObserverPolicyHead(
            HeadShape(shape.hidden, shape.seat_hidden, shape.pooled_dim + shape.seat_hidden), action_layout,
            head_hidden=args["observer_head_hidden"])
        self.belief_head = BeliefHead(shape, reader.plain_widths, head_hidden=args["belief_hidden"],
                                      resources=args["belief_resources"], cards=args["belief_cards"])
        self.chance_heads = ChanceHeads(shape, hidden=args["chance_hidden"])
        self.plain_names = {block: list(names) for block, names in reader.base.canonical.items()}
        base_game = games.GameConfig(name="base", num_players=self.num_players)
        self.readout = RowReadout(shape, reader.plain_widths, binary_features(self.plain_names),
                                  feature_steps(self.plain_names, base_game), hidden=args["readout_hidden"],
                                  global_hidden=args["global_hidden"], effect=args["effect_hidden"])
        self.parts = {
            "play": ["encoder.", "policy_head.", "value_head."],
            "predictor": ["predictor."],
            "heads": ["outcome_head.", "observer_head.", "belief_head.", "chance_heads.", "readout."],
        }

    # ---------------------------------------------------------------- states

    def initial_memory(self, rows: int, device=None) -> tuple[torch.Tensor, torch.Tensor]:
        return self.encoder.memory.initial(rows, device)

    def embeddings(self, state: State, context: Context) -> Embeddings:
        """``state`` as the graph heads read it."""
        topo = context.topo
        pooled = torch.cat(
            (_masked_mean(state.nodes, topo.node_valid), _masked_mean(state.tiles, topo.tile_valid),
             _masked_mean(state.edges, topo.edge_valid), state.glob, state.seats[:, 0]), dim=1)
        return Embeddings(state.nodes, state.tiles, state.edges, state.seats, pooled, topo)

    def plain_features(self, rows: Rows) -> dict[str, torch.Tensor]:
        """The plain row's feature blocks (canonical order) of the encoder's widened rows: what
        the row readout predicts and starts from."""
        widths = self.encoder.reader.plain_widths
        return {"global": rows.glob[:, : widths["global"]], "players": rows.players[..., : widths["players"]],
                "tiles": rows.tiles[..., : widths["tiles"]], "nodes": rows.nodes[..., : widths["nodes"]],
                "edges": rows.edges[..., : widths["edges"]]}

    def row_relations(self, features: Mapping[str, torch.Tensor], context: Context) -> Relations:
        """Who owns what in a predicted row (``features``: :meth:`RowReadout.features`): the
        relations the predictor's next step passes its messages along."""
        dtype = context.topo.node_valid.dtype
        return self.encoder.trunk.relations_from(features["nodes"].to(dtype), features["edges"].to(dtype),
                                                 features["tiles"].to(dtype), context.seated, context.topo)

    def imagine(self, state: State, context: Context, relations: Relations, features: Mapping[str, torch.Tensor],
                event: torch.Tensor) -> tuple[State, Embeddings, dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """One predicted step: from ``state``, its ``relations`` and its row's ``features``
        through ``event`` [B, 5] to the next ``(state, embeddings, readout, features)``. Start
        from an encoder's state with ``Embedded.relations`` and :meth:`plain_features`; go on
        with ``row_relations(features, context)``."""
        state, working, added, effect = self.predictor(state, context, relations, features, event)
        readout = self.readout(self.embeddings(working, context), added, effect, features)
        return state, self.embeddings(state, context), readout, self.readout.features(readout)

    # ---------------------------------------------------------------- heads

    def policy_logits(self, emb: Embeddings, mask: torch.Tensor) -> torch.Tensor:
        """The observer's own move: today's policy head (illegal actions masked)."""
        return self.policy_head(emb, mask)

    def value_logits(self, emb: Embeddings, context: Context) -> torch.Tensor:
        return self.value_head(emb, context.seated[:, : self.num_players])

    def observer_logits(self, emb: Embeddings, event: torch.Tensor) -> torch.Tensor:
        """The move of the seat in ``event``'s actor slot (the step that follows the state)."""
        return self.observer_head(emb, event[:, ACTOR].long())

    def parameter_counts(self) -> dict[str, int]:
        counts = {part: 0 for part in self.parts}
        for name, parameter in self.named_parameters():
            part = next((p for p, prefixes in self.parts.items() if name.startswith(tuple(prefixes))), None)
            if part is None:
                raise RuntimeError(f"{name} is in no part")
            counts[part] += parameter.numel()
        counts["total"] = sum(counts.values())
        return counts


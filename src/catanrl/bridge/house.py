"""The house: keep tables open on a catanatron-server for people to play our bots.

A *table* is one kind of game (a room config and an agent spec). For each
table the house keeps exactly one room waiting, with our bots in every seat
but one (or in ``bots`` seats), so a person who arrives always finds a free
seat; when every seat is taken and the game starts, the house opens the next
room at once. A table with ``add_bots`` lets the people seated in its room
ask for more bots (the server's ``add_bot``): the house joins one to an open
seat per request, so a room opened with one bot fills with people, bots or
both. Rooms in
play count against the table's ``max_games`` (the waiting one included), so
the house never runs more games than the server and this machine can carry::

    tables = [Table("ppo-4p", "POLICY:ckpt=ppo-4p/main@best",
                    {"name": "4p vs ppo-4p", "config": {"num_players": 4}}, max_games=4)]
    asyncio.run(House("wss://catan.marcoya.ng", tables, state_dir="/var/lib/catanrl").run())

Every seat of a table is played by one shared :class:`ViewAgent` (one copy of
the network, a tracker per game and seat), each seat with its own client,
key and verified transcript. On a server in house mode the house shows its
token (``CATANATRON_HOUSE_TOKEN``), which is what lets it open rooms there
and keeps people to one seat per room.

Bots answer after at least ``think_s`` (half that for a forced move), so the
person can follow the game.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import secrets
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from catanrl.bridge.agent import ViewAgent
from catanrl.bridge.server_bot import room_url

logger = logging.getLogger(__name__)

#: Boards of a table's ``map`` generator the server must accept at startup (about 5-15 ms each).
MAP_CHECK_SEEDS = 16


@dataclass
class Table:
    """One kind of game the house keeps open."""

    name: str
    #: An agent spec (or a ViewAgent, playing every seat of the table).
    spec: Any
    #: ``{"name": ..., "config": {...}}``: the room to open (every seat open).
    room: Mapping[str, Any]
    #: Rooms at once, the waiting one included.
    max_games: int = 4
    #: Seats our bots take when the room opens (default: all but one).
    bots: int | None = None
    #: People seated may ask for more bots, one per open seat (the server's ``add_bot``).
    add_bots: bool = False
    #: A display name for the bots' seats (default: the table's name).
    label: str | None = None
    #: A ``catanrl.maps`` generator (e.g. ``{"type": "blob", "land_tiles": [15, 30]}``): every
    #: room gets a fresh board from it, sent as the room config's explicit ``map``. None: the
    #: room config's own ``map`` or ``map_type``.
    map: Mapping[str, Any] | None = None
    #: Domestic trades: ``True`` or the :class:`~catanrl.bridge.trading.TradeJudge` keywords.
    #: The rooms allow them (config ``trades``) and the bots answer, confirm and propose them.
    trades: Any = None
    #: The network's evaluator mode: ``"strict"`` (one row a forward, reproducible) or
    #: ``"fast"`` (a search's pending leaves in one forward: several times faster on the CPU).
    mode: str = "strict"
    #: Run the network in ONNX Runtime on the CPU: its threads, or ``{"threads": n,
    #: "quantize": "int8"}`` (:class:`~catanrl.bridge.analysis.OnnxEvaluator`). None: torch.
    onnx: Any = None

    def room_config(self, seed: int) -> dict:
        """The config of the next room: ``room.config``, with a board drawn by ``seed``."""
        config = dict(self.room.get("config") or {})
        if self.trades:
            config["trades"] = True
        if self.map is not None:
            from catanrl import maps

            config["map"] = maps.generate(self.map, seed)
        return config

    @property
    def num_players(self) -> int:
        return int(dict(self.room.get("config") or {}).get("num_players", 4))

    @property
    def bot_seats(self) -> int:
        return self.num_players - 1 if self.bots is None else int(self.bots)

    @property
    def max_bot_seats(self) -> int:
        """Seats our bots may hold in one room (every seat but a person's, given ``add_bots``)."""
        return self.num_players - 1 if self.add_bots else self.bot_seats


@dataclass
class TableState:
    table: Table
    agent: ViewAgent | None = None
    games: set = field(default_factory=set)
    failures: int = 0
    stats: dict = field(default_factory=lambda: {"opened": 0, "played": 0, "void": 0, "house_won": 0})


class House:
    def __init__(self, url: str, tables: Sequence[Table], *, state_dir: str | os.PathLike = "house",
                 server_key: str | None = None, think_s: float = 0.8, device: str = "cpu",
                 keep_transcripts: int = 3000, house_token: str | None = None) -> None:
        self.url = url
        self.states = [TableState(t) for t in tables]
        self.state_dir = Path(state_dir)
        self.server_key = server_key
        self.think_s = float(think_s)
        self.device = device
        self.keep_transcripts = int(keep_transcripts)
        #: Shown to the server (None: CATANATRON_HOUSE_TOKEN).
        self.house_token = house_token

    # ------------------------------------------------------------ running

    async def run(self) -> None:
        for state in self.states:
            t = state.table
            if not 1 <= t.bot_seats < t.num_players:
                raise ValueError(f"table {t.name}: {t.bot_seats} bot seats of {t.num_players}")
            if t.map is not None:  # a generator the server would refuse fails here, not per room
                from catanatron.server.config import GameConfig

                for seed in range(MAP_CHECK_SEEDS):  # several boards: a land_tiles range has many sizes
                    try:
                        GameConfig.from_json(t.room_config(seed))
                    except (KeyError, TypeError, ValueError) as error:
                        message = f"table {t.name}: map {dict(t.map)}, seed {seed}: {error}"
                        raise ValueError(message) from error
            # One network per table, loaded once, shared by every seat.
            state.agent = t.spec if isinstance(t.spec, ViewAgent) else ViewAgent(
                t.spec, device=self.device, max_games=8 * t.max_games * t.max_bot_seats, trades=t.trades,
                mode=t.mode)
            if t.onnx and not isinstance(t.spec, ViewAgent):
                from catanrl.bridge.analysis import _use_onnx

                onnx = t.onnx if isinstance(t.onnx, Mapping) else {"threads": t.onnx}
                _use_onnx(state.agent.native, int(onnx.get("threads", 2)), onnx.get("quantize"))
            logger.info("table %s: %s, %d bot seats%s, up to %d games", t.name, state.agent.label, t.bot_seats,
                        f" (up to {t.max_bot_seats} on request)" if t.add_bots else "", t.max_games)
        await asyncio.gather(*(self._keep_open(state) for state in self.states))

    async def _keep_open(self, state: TableState) -> None:
        """Keep one room of this table waiting, while there is room for it."""
        table = state.table
        while True:
            if len(state.games) >= table.max_games:
                await asyncio.wait(state.games, return_when=asyncio.FIRST_COMPLETED)
                continue
            started = asyncio.Event()
            game = asyncio.create_task(self._game(state, started))
            state.games.add(game)
            game.add_done_callback(state.games.discard)
            waiter = asyncio.create_task(started.wait())
            await asyncio.wait({game, waiter}, return_when=asyncio.FIRST_COMPLETED)
            waiter.cancel()
            if started.is_set():
                state.failures = 0
                continue
            # The room ended without a game: the server went away, refused
            # us, or a seat could not be taken. Try again, more slowly.
            state.failures += 1
            delay = min(60.0, 2.0 ** min(state.failures, 6))
            logger.warning("table %s: no game (%s); opening again in %.0f s", table.name,
                           _error_of(game), delay)
            await asyncio.sleep(delay)

    async def _game(self, state: TableState, started: asyncio.Event) -> None:
        from catanatron.server.client import GameClient, Refused, create_room

        table = state.table
        assert state.agent is not None
        agent = state.agent
        config = table.room_config(secrets.randbits(63))  # a fresh board per room, given a map
        room = await create_room(self.url, config, [None] * table.num_players,
                                 name=str(table.room.get("name", table.name)), house_token=self.house_token,
                                 bots_on_request=table.add_bots)
        state.stats["opened"] += 1
        url = room_url(self.url, room["id"])
        transcripts = self.state_dir / "transcripts" / table.name
        transcripts.mkdir(parents=True, exist_ok=True)
        decide = self._decide_fn(agent)
        seats: list[tuple[Any, asyncio.Task]] = []
        grew = asyncio.Event()
        requests = 0  # bot requests answered (the room's bot_requests only grows)
        keys = 0  # key files handed out: a seat dropped unseated never lends its key to a seated one

        def seat_bot(on_request: bool = False) -> None:
            nonlocal keys
            client = GameClient(url, name=table.label or table.name, server_key=self.server_key,
                                key_path=str(self.state_dir / f"{table.name}-{keys}.key"),
                                transcript_dir=str(transcripts), house_token=self.house_token)
            keys += 1
            client.on_message = on_message
            client.on_request = on_request
            seats.append((client, asyncio.create_task(client.play(decide))))
            grew.set()

        def on_message(body: dict) -> None:
            nonlocal requests
            kind = body.get("type")
            if kind == "commitments":
                started.set()  # every seat is taken
            elif kind == "room" and table.add_bots:
                wanted = int((body.get("room") or {}).get("bot_requests") or 0)
                while requests < wanted and len(seats) < table.max_bot_seats:
                    requests += 1
                    seat_bot(on_request=True)
                    logger.info("table %s: room %s: a bot on request (%d seats)", table.name, room["id"],
                                len(seats))
            agent.observe(body)

        for _ in range(table.bot_seats):
            seat_bot()
        logger.info("table %s: room %s open", table.name, room["id"])
        try:
            while True:
                grew.clear()
                tasks = [task for _, task in seats]
                waiter = asyncio.create_task(grew.wait())
                done, _ = await asyncio.wait([*tasks, waiter], return_when=asyncio.FIRST_COMPLETED)
                waiter.cancel()
                failed = [(c, t) for c, t in seats if t.done() and not t.cancelled() and t.exception() is not None]
                # A bot sent on request that found the seats gone (a person took the last one): no seat lost.
                late = [(c, t) for c, t in failed
                        if c.on_request and c.seat is None and isinstance(t.exception(), Refused)]
                seats[:] = [s for s in seats if s not in late]
                if len(failed) > len(late):
                    break  # a seat failed: the room cannot be played
                if all(task.done() for _, task in seats):
                    break
        except asyncio.CancelledError:
            for _, task in seats:
                task.cancel()
            raise
        pending = [task for _, task in seats if not task.done()]
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        errors = [t.exception() for _, t in seats if t.done() and not t.cancelled() and t.exception() is not None]
        if errors:
            raise errors[0]
        self._record(state, room, [task.result() for _, task in seats])
        self._prune(transcripts)

    def _decide_fn(self, agent: ViewAgent):
        think = self.think_s

        async def decide(view, playable_actions):
            start = time.monotonic()
            action = await asyncio.to_thread(agent.decide, view, playable_actions)
            pause = (think if len(playable_actions) > 1 else think / 2) - (time.monotonic() - start)
            if pause > 0:
                await asyncio.sleep(pause)
            return action

        return decide

    # ------------------------------------------------------------ records

    def _record(self, state: TableState, room: Mapping[str, Any], results: list) -> None:
        first = results[0]
        if first.game_id is None:
            return  # void before any game (the server went away): no game to record
        ours = {r.color for r in results}
        if first.aborted:
            state.stats["void"] += 1
        else:
            state.stats["played"] += 1
            state.stats["house_won"] += int(first.winning_color in ours)
        line = {
            "time": time.time(), "table": state.table.name, "room_id": room["id"], "game_id": first.game_id,
            "house_colors": sorted(c for c in ours if c), "winning_color": first.winning_color,
            "aborted": (first.aborted or {}).get("reason"), "verified": all(r.verified for r in results),
        }
        logger.info("table %s: %s", state.table.name, json.dumps(line))
        with open(self.state_dir / "games.jsonl", "a") as file:
            file.write(json.dumps(line) + "\n")

    def _prune(self, directory: Path) -> None:
        files = sorted(directory.glob("*.json"), key=lambda p: p.stat().st_mtime)
        for path in files[: max(0, len(files) - self.keep_transcripts)]:
            path.unlink(missing_ok=True)


def _error_of(task: asyncio.Task) -> str:
    if task.cancelled():
        return "cancelled"
    error = task.exception()
    return f"{type(error).__name__}: {error}"[:200] if error else "ended"


def load_tables(path: str | os.PathLike) -> tuple[dict, list[Table]]:
    """(settings, tables) from a YAML file: ``server``, ``server_key``,
    ``think_s`` and a list of ``tables`` (``name``, ``spec``, ``room``,
    ``max_games``, optional ``bots``, ``add_bots``, ``label``, ``map``,
    ``trades``, ``mode`` and ``onnx``)."""
    import yaml

    data = yaml.safe_load(Path(path).read_text())
    tables = [Table(**entry) for entry in data.pop("tables")]
    return data, tables

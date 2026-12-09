"""Engine-neutral names for actions and states, shared by the match driver and the Clairo worker.

Our engine and Clairo's simulator are two builds of ``cppanatron`` with the same Python
names (``Action(color, action_type, value)``, ``Game.player``, ``Board.robber_coordinate``),
so one duck-typed function serves both. A key is ``[seat, type name, value]`` with enums as
names, colours as seats and a road's two nodes sorted; ``dumps`` makes it a dictionary key.
Nothing here imports either engine: the worker runs in Clairo's own environment.
"""

from __future__ import annotations

import json
from typing import Any


def canon(value: Any, colors: list) -> Any:
    if value is None:
        return None
    kind = type(value)
    if hasattr(kind, "__members__"):  # an engine enum
        if kind.__name__ == "Color":
            return {"seat": colors.index(value)}
        return value.name
    if isinstance(value, bool):
        return bool(value)
    if isinstance(value, int):
        return int(value)
    if isinstance(value, (tuple, list)):
        return [canon(v, colors) for v in value]
    raise TypeError(f"no neutral form for {value!r} ({kind.__name__})")


def action_key(action: Any, colors: list) -> list:
    name = action.action_type.name
    value = canon(action.value, colors)
    if name == "BUILD_ROAD":
        value = sorted(value)
    return [colors.index(action.color), name, value]


def dumps(key: Any) -> str:
    return json.dumps(key, sort_keys=True, separators=(",", ":"))


def legal_keys(game: Any) -> dict[str, Any]:
    """``{key string: action}`` of the game's playable actions."""
    colors = list(game.colors)
    return {dumps(action_key(a, colors)): a for a in game.playable_actions}


FULL_DICE_DECK = [1, 2, 3, 4, 5, 6, 5, 4, 3, 2, 1]


def dice_deck(left: list[int]) -> list[int]:
    """Cards left per total 2..12 for the next roll: a deck under 13 cards is refilled before the
    draw (our engine shows the refill at once, Clairo's at the draw)."""
    left = [int(n) for n in left]
    return list(FULL_DICE_DECK) if sum(left) < 13 else left


def state_view(cpp: Any, game: Any, me: int, dice_left: list[int]) -> dict:
    """What seat ``me`` can see of ``game``: everything but the other seat's unplayed cards."""
    resources = list(cpp.Resource.__members__)
    cards = list(cpp.DevelopmentCard.__members__)
    colors = list(game.colors)
    seats = []
    for i in range(len(colors)):
        p = game.player(i)
        seat = {
            "resources": dict(zip(resources, (int(n) for n in p.resources))),
            "public_vp": int(p.victory_points),
            "settlements": sorted(int(n) for n in p.settlements),
            "cities": sorted(int(n) for n in p.cities),
            "roads": sorted(sorted((int(a), int(b))) for a, b in p.roads),
            "played": dict(zip(cards, (int(n) for n in p.played_development_cards))),
            "cards_held": int(sum(p.development_cards)),
            "has_road": bool(p.has_road),
            "has_army": bool(p.has_army),
            "road_length": int(p.longest_road_length),
        }
        if i == me:
            seat["cards"] = dict(zip(cards, (int(n) for n in p.development_cards)))
        seats.append(seat)
    over = game.winning_color is not None
    return {
        "seats": seats,
        "bank": dict(zip(resources, (int(n) for n in game.resource_bank))),
        "deck": int(game.development_cards_remaining),
        "robber": [int(n) for n in game.board.robber_coordinate],
        "to_move": int(game.current_player_index),
        "prompt": game.current_prompt.name,
        "dice_left": dice_deck(dice_left),
        "legal": [] if over else sorted(legal_keys(game)),
    }


def first_difference(a: Any, b: Any, path: str = "") -> str | None:
    """Where two state views first differ (``None`` when equal)."""
    if isinstance(a, dict) and isinstance(b, dict):
        for key in sorted(set(a) | set(b)):
            if key not in a or key not in b:
                return f"{path}/{key}: only one side has it"
            found = first_difference(a[key], b[key], f"{path}/{key}")
            if found:
                return found
        return None
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b) and path.endswith(("/seats",)):
        for i, (x, y) in enumerate(zip(a, b)):
            found = first_difference(x, y, f"{path}/{i}")
            if found:
                return found
        return None
    if a != b:
        return f"{path}: {json.dumps(a)[:300]} != {json.dumps(b)[:300]}"
    return None

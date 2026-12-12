"""What kind of number each row feature is, and which features belong together.

The world model's readout predicts a row's feature blocks (canonical six-seat order, as
:class:`~catanrl.models.rows.RowReader` gives them). A feature is **binary** (a flag, trained
with a logistic loss and read as a probability) or a **ratio** (a count over a rules' total, a
capped length, ...: regressed in the encoder's scale). :func:`binary_features` says which,
by name; ``tests/test_world_model.py`` checks it against rows of real games.

:data:`GROUPS` names the features the evaluation reports on (does the predicted row have the
right cards, the right buildings, ...). A group is a block and name prefixes; a feature that
no game changes (a tile's resource, a node's port) is in none of them.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

#: Per block, name prefixes of binary features; in ``edges`` every feature is one.
BINARY: dict[str, tuple[str, ...]] = {
    "global": ("prompt_", "road_building", "friendly_robber", "players_"),
    "players": ("present", "acting", "turn_owner", "over_discard_limit", "dev_playable_", "played_dev_this_turn",
                "longest_road", "largest_army", "has_rolled", "port_"),
    "tiles": ("valid", "resource_", "desert", "number_", "robber"),
    "nodes": ("valid", "settlement_", "city_", "port_", "robber", "open", "buildable"),
    "edges": ("",),
}

#: Feature groups the evaluation reports: ``name -> (block, name prefixes)``.
GROUPS: dict[str, tuple[str, tuple[str, ...]]] = {
    # what a roll, a trade, a build or a steal moves
    "own_cards": ("players", ("resource_",)),            # slot 0 only (the others' are hidden: zeros)
    "hand_sizes": ("players", ("hand_size",)),
    "bank": ("global", ("bank_",)),
    # the board
    "buildings": ("nodes", ("settlement_", "city_")),
    "roads": ("edges", ("road_",)),
    "robber": ("tiles", ("robber",)),
    # whose move and what kind
    "prompt": ("global", ("prompt_", "road_building")),
    "seats": ("players", ("acting", "turn_owner", "has_rolled", "discards_left", "over_discard_limit")),
    # points, pieces and development cards on the table
    "points": ("players", ("public_vps", "longest_road", "largest_army", "road_length", "roads_left",
                           "settlements_left", "cities_left")),
    "cards_public": ("players", ("dev_hand_size", "played_", "dev_knight", "dev_year_of_plenty", "dev_monopoly",
                                 "dev_road_building", "dev_victory_point", "dev_playable_", "actual_vps")),
    "deck": ("global", ("deck",)),
    # what the engine derives from the board
    "derived_seats": ("players", ("production_", "port_")),
    "derived_board": ("nodes", ("open", "buildable", "distance_", "robber", "pips_")),
    "derived_edges": ("edges", ("buildable",)),
    "tile_buildings": ("tiles", ("buildings_",)),
}


#: The groups that hold the game's state proper (cards, pieces, whose move); the rest is what
#: the engine derives from it for the network's convenience (distances, production, where one
#: may build). A row whose state groups are all exact has the game right.
STATE_GROUPS = ("own_cards", "hand_sizes", "bank", "buildings", "roads", "robber", "prompt", "seats", "points",
                "cards_public", "deck")


#: The groups of what the engine derives from the state; the row loss can weigh them down.
DERIVED_GROUPS = ("derived_seats", "derived_board", "derived_edges", "tile_buildings")


def binary_features(names: Mapping[str, Sequence[str]]) -> dict[str, list[bool]]:
    """Per block, whether each feature of ``names`` is binary (:data:`BINARY`)."""
    return {block: [name.startswith(BINARY[block]) for name in names[block]] for block in BINARY}


def group_indices(names: Mapping[str, Sequence[str]]) -> dict[str, tuple[str, list[int]]]:
    """:data:`GROUPS` as ``name -> (block, feature positions)`` in ``names``."""
    out = {}
    for group, (block, prefixes) in GROUPS.items():
        index = [i for i, name in enumerate(names[block]) if name.startswith(prefixes)]
        if not index:
            raise ValueError(f"feature group {group} matches nothing in the {block} block")
        out[group] = (block, index)
    return out


#: Ratio features by block and name prefix, as ``(prefix, rule)``: ``rule`` names the total the
#: encoder divides a count by (``GraphEncoder``), a number or a key of :func:`rule_totals`. The
#: first matching prefix decides; a ratio feature that matches none never changes in a game.
RATIOS: dict[str, tuple[tuple[str, str | float], ...]] = {
    "global": (("bank_", "bank"), ("deck", "deck"), ("turn", 500.0)),
    "players": (
        ("public_vps", "vps"), ("actual_vps", "vps"), ("resource_", "bank"), ("hand_size", 20.0),
        ("discards_left", 10.0), ("dev_hand_size", 10.0), ("dev_knight", "knight"),
        ("dev_year_of_plenty", "year_of_plenty"), ("dev_monopoly", "monopoly"),
        ("dev_road_building", "road_building"), ("dev_victory_point", "victory_point"),
        ("played_knight", "knight"), ("played_year_of_plenty", "year_of_plenty"), ("played_monopoly", "monopoly"),
        ("played_road_building", "road_building"), ("road_length", 15.0), ("roads_left", "roads"),
        ("settlements_left", "settlements"), ("cities_left", "cities"), ("production_", 15.0),
    ),
    "tiles": (("buildings_", 6.0),),
    "nodes": (("pips_", 13.0), ("distance_", 6.0)),
    "edges": (),
}


def rule_totals(config) -> dict[str, float]:
    """The totals of a game's rules that the encoder's ratios divide by (``config``: a
    :class:`catanrl.games.GameConfig` with one bank size for every resource)."""
    from catanrl.games import DEVELOPMENT_CARD_NAMES

    if len(set(config.resource_bank)) != 1:
        raise ValueError("the feature grid needs one bank size for every resource")
    return {
        "bank": float(config.resource_bank[0]), "deck": float(sum(config.development_deck)),
        "vps": float(config.victory_points_to_win), "roads": float(config.roads_per_player),
        "settlements": float(config.settlements_per_player), "cities": float(config.cities_per_player),
        **{name: float(count) for name, count in zip(DEVELOPMENT_CARD_NAMES, config.development_deck)},
    }


def feature_steps(names: Mapping[str, Sequence[str]], config) -> dict[str, list[float]]:
    """Per block and feature, the step of the feature's grid: 1 for a binary feature, 1 / the
    total its count is divided by for a ratio, 0 for a ratio no rule here moves. A predicted
    value within half a step of the truth reads as the right count."""
    totals = rule_totals(config)
    binary = binary_features(names)
    out: dict[str, list[float]] = {}
    for block, block_names in names.items():
        if block not in RATIOS:
            continue
        steps = []
        for name, flag in zip(block_names, binary[block]):
            if flag:
                steps.append(1.0)
                continue
            rule = next((r for prefix, r in RATIOS[block] if name.startswith(prefix)), None)
            steps.append(0.0 if rule is None else 1.0 / (totals[rule] if isinstance(rule, str) else float(rule)))
        out[block] = steps
    return out


def derived_features(names: Mapping[str, Sequence[str]]) -> dict[str, list[bool]]:
    """Per block, whether each feature is one the engine derives from the state (:data:`DERIVED_GROUPS`)."""
    groups = group_indices(names)
    out = {block: [False] * len(block_names) for block, block_names in names.items()}
    for group in DERIVED_GROUPS:
        block, index = groups[group]
        for j in index:
            out[block][j] = True
    return out

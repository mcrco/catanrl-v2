"""What a trained world model knows, as tables.

:func:`report` formats the statistics of :func:`catanrl.world.train.evaluate` (``python -m
catanrl.world eval``): the heads on the encoder's states, the predictor ``k`` steps ahead, and
one step ahead by the kind of step. An "exact" row is one whose predicted features all read
as the true counts and flags (within half a grid step, :func:`catanrl.world.features.feature_steps`);
"copy" is the same test on the last real row, the baseline of a model that predicts no change.
"state" is the game's state proper (cards, pieces, whose move: ``features.STATE_GROUPS``), "all"
adds what the engine derives from it (distances, production, where one may build).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from catanrl.world.events import STEP_KINDS

#: Feature groups in the order the tables show them, with their headings.
COLUMNS = (("state", "state"), ("all", "all"), ("own_cards", "own cards"), ("hand_sizes", "hand sizes"), ("bank", "bank"),
           ("buildings", "buildings"), ("roads", "roads"), ("robber", "robber"), ("prompt", "prompt"),
           ("seats", "seats"), ("points", "points"), ("cards_public", "dev cards"), ("derived_seats", "production"),
           ("derived_board", "board, derived"))


def _pct(value: float | None) -> str:
    return "   -  " if value is None else f"{100.0 * value:6.2f}"


def _num(value: float | None, digits: int = 4) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def _table(header: list[str], rows: list[list[str]]) -> str:
    widths = [max(len(header[i]), *(len(row[i]) for row in rows)) for i in range(len(header))]
    lines = ["  ".join(cell.rjust(width) if i else cell.ljust(width) for i, (cell, width) in
                       enumerate(zip(header, widths)))]
    lines += ["  ".join(cell.rjust(width) if i else cell.ljust(width) for i, (cell, width) in
                        enumerate(zip(row, widths))) for row in rows]
    return "\n".join(lines)


def report(result: Mapping[str, Any]) -> str:
    """The evaluation's tables as text."""
    m = result["metrics"]
    horizon = int(result["horizon"])
    get = m.get
    title = (f"{result['run']} at step {result['step']}: {result['games']} games, {result['states']:.0f} states; "
             f"parameters at play {result['parameters']['play']:,}, in all {result['parameters']['total']:,}")
    out = [title, ""]
    out.append("On the real state (the encoder: private row, event, memory)")
    out.append(_table(["", "value"], [
        ["policy: top move is the recording policy's", _pct(get("policy/top1")) + " %"],
        ["policy: cross-entropy to its distribution", _num(get("policy"))],
        ["value: Brier score against the result", _num(get("value/brier"))],
        ["another seat's move: the move it played", _pct(get("observer/played")) + " %"],
        ["another seat's move: where it had a choice", _pct(get("observer/played_choice")) + " %"],
        ["belief: another seat's five resource counts all right", _pct(get("belief/hand_exact")) + " %"],
        ["belief: a resource count right", _pct(get("belief/resource_acc")) + " %"],
        ["belief: R2 of the expected resource count", _num(get("belief/resource_r2"))],
        ["belief: a development card count right", _pct(get("belief/card_acc")) + " %"],
        ["belief: a playable flag right", _pct(get("belief/playable_acc")) + " %"],
        ["next roll: KL(engine's odds || head)", _num(get("roll/kl_engine"))],
        ["next roll: KL(engine's odds || two fair dice)", _num(get("roll/kl_engine_fair"))],
        ["next roll: log loss, head / engine / fair", (f"{_num(get('roll'), 3)} / {_num(get('roll/nll_engine'), 3)} / "
                                                      f"{_num(get('roll/nll_fair'), 3)}")],
        ["stolen card: log loss (seen steals)", _num(get("steal"), 3)],
        ["bought card: log loss (own cards)", _num(get("card"), 3)],
    ]))
    out += ["", "The predictor k steps ahead: exact rows by feature group, % (copy: the last real row unchanged)"]
    header = ["k", *(title for _, title in COLUMNS)]
    rows = []
    for k in range(1, horizon + 1):
        rows.append([str(k), *(_pct(get(f"exact/{group}@{k}")) for group, _ in COLUMNS)])
        rows.append([f"{k} copy", *(_pct(get(f"copy/{group}@{k}")) for group, _ in COLUMNS)])
    out.append(_table(header, rows))
    out += ["", "The predictor k steps ahead: the heads on the predicted state"]
    out.append(_table(
        ["k", "hand exact %", "resource right %", "R2", "value Brier", "policy top %", "latent"],
        [["0 (real)", _pct(get("belief/hand_exact")), _pct(get("belief/resource_acc")), _num(get("belief/resource_r2")),
          _num(get("value/brier")), _pct(get("policy/top1")), "-"]]
        + [[str(k), _pct(get(f"im_belief@{k}/hand_exact")), _pct(get(f"im_belief@{k}/resource_acc")),
            _num(get(f"im_belief@{k}/resource_r2")), _num(get(f"im_value@{k}/brier")),
            _pct(get(f"im_policy@{k}/top1")), _num(get(f"latent@{k}"))] for k in range(1, horizon + 1)]))
    out += ["", "One step ahead by kind of step: exact rows %, model / copy"]
    shown = [c for c in COLUMNS if c[0] in ("state", "own_cards", "hand_sizes", "bank", "buildings", "roads", "robber",
                                             "points", "derived_seats")]
    rows = []
    for kind in STEP_KINDS:
        if get(f"exact/all@1/{kind}") is None:
            continue
        rows.append([kind, *((f"{_pct(get(f'exact/{group}@1/{kind}'))} /"
                              f"{_pct(get(f'copy/{group}@1/{kind}'))}") for group, _ in shown)])
    out.append(_table(["step", *(title for _, title in shown)], rows))
    return "\n".join(out)


# ---------------------------------------------------------------- the tracker's belief


def _hypergeometric(population: int, marked: int, draws: int, size: int) -> np.ndarray:
    """P(k marked cards among ``draws`` drawn from ``population`` holding ``marked``), k = 0..size-1."""
    out = np.zeros(size)
    total = math.comb(population, draws) if 0 <= draws <= population else 0
    if total == 0:
        out[0] = 1.0
        return out
    for k in range(min(size - 1, marked, draws) + 1):
        if draws - k <= population - marked:
            out[k] = math.comb(marked, k) * math.comb(population - marked, draws - k) / total
    return out / out.sum()


def tracker_marginals(tracker, size: int) -> np.ndarray:
    """The hand tracker's belief as the belief head gives its own: [seats, 5, size], P(the seat
    holds k of the resource), k = 0..size-1. An exact tracker's hypotheses give it directly; a
    pool tracker (and an exact one that fell back) deals the unknown pool uniformly, so a seat's
    unknown cards of a kind are hypergeometric."""
    seats = tracker.num_players
    out = np.zeros((seats, 5, size))
    if tracker.exact:
        for weight, hands in tracker.hypotheses:
            for seat in range(seats):
                for r in range(5):
                    out[seat, r, min(hands[seat][r], size - 1)] += weight
        return out / out.sum(axis=-1, keepdims=True)
    pool = tracker.unknown_pool
    population = sum(pool)
    for seat in range(seats):
        known = tracker.known_resources(seat)
        unknown = tracker.unknown_count(seat)
        for r in range(5):
            extra = _hypergeometric(population, pool[r], unknown, size)
            shifted = np.zeros(size)
            shifted[min(known[r], size - 1):] = extra[: size - min(known[r], size - 1)]
            out[seat, r] = shifted / shifted.sum()
    return out


def tracker_statistics(logs, games: Sequence[int], *, mode: str = "exact", size: int = 25):
    """The belief statistics of :func:`catanrl.world.losses.belief_loss` (``belief/*``) for the
    engine's hand tracker in ``mode`` (``exact`` or ``pool``) in place of the belief head, on
    every state of every seat's view of ``games``: what a perfect card counter knows (``exact``)
    and what the default tracker does, the yardsticks for the head's resource counts."""
    import cppanatron as cpp

    from catanrl.world.gamelog import replay
    from catanrl.world.losses import Stats

    config = logs.config
    players = config.num_players
    space = cpp.GraphActionSpace(cpp.EncoderDims(**logs.meta["dims"]))
    tracker_mode = {"exact": cpp.TrackerMode.EXACT, "pool": cpp.TrackerMode.POOL}[mode]
    stats = Stats()
    counts = np.arange(size)
    for index in games:
        record = logs[int(index)]
        trackers: list = []
        for t, game, before, action in replay(config, record, space):
            if t == 0:
                trackers = [cpp.HandTracker(game, observer, tracker_mode) for observer in range(players)]
            else:
                for tracker in trackers:
                    tracker.observe(before, action, game)
            truth = np.array([p.resources for p in game.players])                       # [seats, 5]
            for observer, tracker in enumerate(trackers):
                belief = tracker_marginals(tracker, size)
                others = [seat for seat in range(players) if seat != observer]
                p_true = np.take_along_axis(belief[others], np.minimum(truth[others], size - 1)[..., None],
                                            axis=-1).squeeze(-1)                        # [others, 5]
                hit = belief[others].argmax(-1) == truth[others]
                expected = (belief[others] * counts).sum(-1)
                stats.add("belief/resource_nll", -np.log(np.maximum(p_true, 1e-12)).mean(), 1)
                stats.add("belief/resource_acc", hit.mean(), 1)
                stats.add("belief/hand_exact", hit.all(axis=1).mean(), 1)
                stats.add("belief/resource_se", ((expected - truth[others]) ** 2).mean(), 1)
                stats.add("belief/resource_sum", truth[others].mean(), 1)
                stats.add("belief/resource_sq", (truth[others] ** 2).mean(), 1)
    return stats

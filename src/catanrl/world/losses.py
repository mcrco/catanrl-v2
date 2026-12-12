"""The world model's losses and measurements on a batch of consecutive steps.

A batch holds ``L`` consecutive states of ``B`` streams of episodes (:mod:`catanrl.world.data`):
every array is ``[B, L, ...]``, and ``reset`` marks the states that start an episode.
:func:`compute` runs the model over it and returns the loss, the memory to carry to the
stream's next batch, and **statistics**: ``{name: (sum, count)}`` pairs that add up over
batches (a term's mean is ``sum / count``), which training logs and evaluation totals.

**At every state** (the encoder's state, from the row, the event and the memory):

* ``policy``: cross-entropy of the policy head to the recording policy's distribution, where
  the observer moves next and has a choice;
* ``observer``: cross-entropy of the observer head (unmasked) to the move another seat makes
  next (its recorded distribution where it had a choice, the move where it was forced);
* ``value``: per-seat binary cross-entropy to the game's result, blended with the recording
  policy's own win probabilities where it gave them (``value_blend``);
* ``outcome_vp`` / ``outcome_turns``: the outcome head's Huber losses (final points, turns left);
* ``belief``: cross-entropy of the belief head to the other seats' true cards (the count of
  each resource, the count of each development card, the playable flags);
* ``roll`` / ``steal`` / ``card``: cross-entropy of the chance heads to what chance did next,
  where the observer saw it.

**In imagination**: from a random subset of the states (``anchors``), the predictor is rolled
``horizon`` steps on its own output through the events that really followed; after ``k`` steps
its state stands for state ``t + k`` and is held to it:

* ``latent``: smooth-L1 between the layer-normalized tokens of the predicted state and of the
  target encoder's state of the real step (a slow copy of the encoder, no gradient);
* ``row``: the row readout against the real row (a logistic loss per flag; per ratio,
  smooth-L1 of the error in the feature's own counts, so a card miscounted costs what a turn
  miscounted does; summed over a row's features: with the readout starting from the row
  before, what is left to pay for is what the step changed; a feature the engine derives
  from the state weighs ``derived``);
* ``im_belief``, ``im_value``, ``im_policy``: the belief, value and policy losses above, on the
  predicted state against the real step's labels.

A rollout that would cross the end of its game or of the batch stops counting there.

With ``detail`` the statistics also hold what the evaluation reports (exact rows by feature
group, per horizon and per kind of step; the belief's exact hands; the roll head against the
engine's odds; a copy-the-last-row baseline). ``@k`` marks horizon ``k``.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from catanrl.envs.encoding import HIDDEN_FEATURES
from catanrl.models.graph import OUTCOME_TURNS, Embeddings, Topology
from catanrl.world.events import ACTION, ACTOR, CARD, KINDS, ROLL, STEP_KINDS, STOLEN, step_kinds
from catanrl.world.features import STATE_GROUPS, derived_features, feature_steps, group_indices
from catanrl.world.model import Context, State, WorldModel, index_relations

LOSS_DEFAULTS: dict[str, Any] = {
    # Rollouts: how many steps ahead, and the share of a batch's states they start from.
    "horizon": 5,
    "anchors": 0.25,
    # The value target: this share of the recording policy's own value, the rest the result.
    "value_blend": 0.5,
    # Weights of the terms at every state ...
    "policy": 1.0,
    "observer": 0.25,
    "value": 1.0,
    "outcome_vp": 0.5,
    "outcome_turns": 0.5,
    "belief": 1.0,
    "roll": 0.5,
    "steal": 0.25,
    "card": 0.25,
    # ... and of the terms on predicted states (each a mean over the horizon).
    "latent": 1.0,
    "row": 0.2,
    # Within the row term, the weight of the features the engine derives from the state
    # (distances, production, where one may build) beside the state's own (cards, pieces, turns).
    "derived": 0.25,
    "im_belief": 1.0,
    "im_value": 0.5,
    "im_policy": 0.5,
}
#: The row readout's ratio loss is smooth-L1 of the error in counts (the error over the
#: feature's grid step) with this beta: half a count off, where a prediction stops reading as
#: the right count, is where the loss turns linear.
COUNT_BETA = 0.5
#: The grid step taken for a ratio no step of a game moves (so its error still costs something),
#: and how far such a ratio may be off and still read as right.
STILL_STEP = 0.05
STILL_TOLERANCE = 1e-4
FAIR_DICE = (1, 2, 3, 4, 5, 6, 5, 4, 3, 2, 1)


class Stats(dict):
    """``{name: (sum, count)}`` that adds up. Sums and counts stay tensors on their device
    until :meth:`means` (or :meth:`numbers`) reads them: adding a statistic never waits for
    the GPU."""

    def add(self, name: str, total, count) -> None:
        if isinstance(total, torch.Tensor):
            total = total.detach()
        if isinstance(count, torch.Tensor):
            count = count.detach()
        old = self.get(name)
        self[name] = (total, count) if old is None else (old[0] + total, old[1] + count)

    def weighted(self, name: str, values: torch.Tensor, weights: torch.Tensor) -> None:
        """Add per-row ``values`` with per-row ``weights``."""
        self.add(name, (values * weights).sum(), weights.sum())

    def merge(self, other: Mapping[str, tuple[Any, Any]]) -> None:
        for name, (total, count) in other.items():
            self.add(name, total, count)

    def numbers(self) -> dict[str, tuple[float, float]]:
        """Every ``(sum, count)`` as floats."""
        return {name: (float(total), float(count)) for name, (total, count) in self.items()}

    def means(self) -> dict[str, float]:
        return {name: total / count for name, (total, count) in sorted(self.numbers().items()) if count > 0}


@dataclass
class Tables:
    """Lookup tables of one model and game config for :func:`compute` (built once)."""

    model: WorldModel
    config: Any
    device: torch.device
    playable_index: torch.Tensor = field(init=False)
    kinds: torch.Tensor = field(init=False)
    robber_slot: torch.Tensor = field(init=False)
    groups: dict = field(init=False)
    tolerance: dict = field(init=False)
    flags: dict = field(init=False)
    ratios: dict = field(init=False)
    ratio_step: dict = field(init=False)
    flag_derived: dict = field(init=False)
    ratio_derived: dict = field(init=False)
    fair: torch.Tensor = field(init=False)

    def __post_init__(self) -> None:
        import cppanatron as cpp

        from catanrl.envs.encoding import make_encoder

        model = self.model
        names = list(make_encoder(model.dims, "full").feature_names("players"))
        playable = [names.index(name) for name in HIDDEN_FEATURES if name.startswith("dev_playable_")]
        self.playable_index = torch.tensor(playable, device=self.device)
        space = cpp.GraphActionSpace(cpp.EncoderDims(**model.dims))
        self.kinds = torch.from_numpy(step_kinds(space.names())).to(self.device)
        self.robber_slot = model.encoder.reader.events.robber_slot
        plain = model.plain_names
        self.groups = {name: (block, torch.tensor(index, device=self.device))
                       for name, (block, index) in group_indices(plain).items()}
        # A prediction within half a grid step reads as the right count; a feature no step moves
        # has to stay what it was.
        steps = {block: torch.tensor(values, device=self.device)
                 for block, values in feature_steps(plain, self.config).items()}
        self.tolerance = {block: torch.where(value > 0, value / 2.0, torch.full_like(value, STILL_TOLERANCE))
                          for block, value in steps.items()}
        # Per block, the positions of its flags and of its ratios (index tensors: a boolean mask
        # would make every use wait for the GPU) and each ratio's grid step.
        self.flags, self.ratios, self.ratio_step, self.flag_derived, self.ratio_derived = {}, {}, {}, {}, {}
        derived = derived_features(plain)
        for block, value in steps.items():
            binary = model.readout.binary(block)
            self.flags[block] = binary.nonzero().squeeze(1)
            self.ratios[block] = (~binary).nonzero().squeeze(1)
            step = torch.where(value > 0, value, torch.full_like(value, STILL_STEP))
            self.ratio_step[block] = step.index_select(0, self.ratios[block])
            is_derived = torch.tensor(derived[block], device=self.device, dtype=torch.float32)
            self.flag_derived[block] = is_derived.index_select(0, self.flags[block])
            self.ratio_derived[block] = is_derived.index_select(0, self.ratios[block])
        self.fair = torch.tensor(FAIR_DICE, device=self.device, dtype=torch.float32) / 36.0


# ---------------------------------------------------------------- pieces


def _index_blocks(blocks: Mapping[str, torch.Tensor], rows: torch.Tensor) -> dict[str, torch.Tensor]:
    return {name: value.index_select(0, rows) for name, value in blocks.items()}


def _entity_masks(context: Context) -> dict[str, torch.Tensor]:
    """Per block, which entities a row has: [B, X] (the global block: [B, 1])."""
    topo = context.topo
    return {"global": torch.ones_like(context.seated[:, :1]), "players": context.seated,
            "tiles": topo.tile_valid.squeeze(-1), "nodes": topo.node_valid.squeeze(-1),
            "edges": topo.edge_valid.squeeze(-1)}


def row_loss(model: WorldModel, tables: Tables, out: Mapping[str, torch.Tensor],
             target: Mapping[str, torch.Tensor], context: Context, derived: float = 1.0) -> torch.Tensor:
    """The row readout's loss per row [B]: a logistic loss per flag and, per ratio, smooth-L1
    of the error in the feature's counts, summed over the features of the row's entities, a
    feature the engine derives from the state weighing ``derived``."""
    masks = _entity_masks(context)
    total = out["global"].new_zeros(out["global"].shape[0])
    for block, value in out.items():
        truth = target[block].float()
        flag, ratio = tables.flags[block], tables.ratios[block]
        flags = F.binary_cross_entropy_with_logits(value.index_select(-1, flag), truth.index_select(-1, flag),
                                                   reduction="none")
        counts = (value.index_select(-1, ratio) - truth.index_select(-1, ratio)) / tables.ratio_step[block]
        ratios = F.smooth_l1_loss(counts, torch.zeros_like(counts), reduction="none", beta=COUNT_BETA)
        flags = flags * (1.0 + (derived - 1.0) * tables.flag_derived[block])
        ratios = ratios * (1.0 + (derived - 1.0) * tables.ratio_derived[block])
        per_entity = flags.sum(dim=-1) + ratios.sum(dim=-1)
        total = total + (per_entity if block == "global" else (per_entity * masks[block]).sum(dim=1))
    return total


def row_exact(model: WorldModel, tables: Tables, features: Mapping[str, torch.Tensor],
              target: Mapping[str, torch.Tensor], context: Context) -> dict[str, torch.Tensor]:
    """Per feature group, whether a row's predicted features (:meth:`RowReadout.features`, or
    another row's own features for a baseline) all read as the true ones: [B] bool. Also
    ``state`` (every group of the game's state proper) and ``all`` (every feature of the row)."""
    masks = _entity_masks(context)
    right = {}
    for block, value in features.items():
        truth = target[block].float()
        binary = model.readout.binary(block)
        ok = torch.where(binary, (value > 0.5) == (truth > 0.5), (value - truth).abs() < tables.tolerance[block])
        right[block] = ok if block == "global" else ok | (masks[block].unsqueeze(-1) <= 0)
    out = {}
    for group, (block, index) in tables.groups.items():
        ok = right[block].index_select(-1, index)
        if group == "own_cards":      # the other seats' cards are zeros in a private row
            ok = ok[:, :1]
        out[group] = ok.flatten(1).all(dim=1)
    out["state"] = torch.stack([out[group] for group in STATE_GROUPS], dim=1).all(dim=1)
    out["all"] = torch.stack([right[block].flatten(1).all(dim=1) for block in right], dim=1).all(dim=1)
    return out


def belief_targets(batch: Mapping[str, torch.Tensor], tables: Tables, model: WorldModel, rows: torch.Tensor | None
                   ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """(resources [R, P, 5], cards [R, P, 5], playable [R, P, 4], asked [R, P]): the true hidden
    cards as the belief head's classes, and the seats it is asked about (the other seats)."""
    def take(name: str) -> torch.Tensor:
        value = batch[name].flatten(0, 1)
        return value if rows is None else value.index_select(0, rows)

    head = model.belief_head
    resources = take("hands").long().clamp(0, head.resources - 1)
    cards = take("cards").long().clamp(0, head.cards - 1)
    playable = take("players_full").index_select(-1, tables.playable_index)
    asked = take("present").clone()
    asked[:, 0] = 0.0
    return resources, cards, playable, asked


def belief_loss(model: WorldModel, emb: Embeddings, features: Mapping[str, torch.Tensor], targets,
                detail: bool) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """The belief head's loss per row [R] (a mean over the asked seats of: the mean
    cross-entropy over the five resources, plus that over the five kinds of card, plus the
    playable flags' logistic loss) and, with ``detail``, per-row measurements by name."""
    resources, cards, playable, asked = targets
    seats = asked.shape[1]
    res_logits, card_logits, play_logits = (x[:, :seats] for x in model.belief_head(emb, features))
    res_ce = F.cross_entropy(res_logits.flatten(0, 2), resources.flatten(), reduction="none").view_as(resources)
    card_ce = F.cross_entropy(card_logits.flatten(0, 2), cards.flatten(), reduction="none").view_as(cards)
    play_ce = F.binary_cross_entropy_with_logits(play_logits, playable, reduction="none")
    count = asked.sum(dim=1).clamp_min(1.0)

    def per_row(per_seat: torch.Tensor) -> torch.Tensor:
        return (per_seat * asked).sum(dim=1) / count

    loss = per_row(res_ce.mean(-1) + card_ce.mean(-1) + play_ce.mean(-1))
    if not detail:
        return loss, {}
    res_hit = res_logits.argmax(-1) == resources
    card_hit = card_logits.argmax(-1) == cards
    expected = (torch.softmax(res_logits, dim=-1) * model.belief_head.resource_counts).sum(-1)
    truth = resources.float()
    return loss, {
        "resource_nll": per_row(res_ce.mean(-1)), "resource_acc": per_row(res_hit.float().mean(-1)),
        "hand_exact": per_row(res_hit.all(-1).float()), "card_nll": per_row(card_ce.mean(-1)),
        "card_acc": per_row(card_hit.float().mean(-1)), "cards_exact": per_row(card_hit.all(-1).float()),
        "playable_acc": per_row(((play_logits > 0) == (playable > 0.5)).float().mean(-1)),
        # the expected count against the truth, for an R^2 in cards
        "resource_se": per_row(((expected - truth) ** 2).mean(-1)), "resource_sum": per_row(truth.mean(-1)),
        "resource_sq": per_row((truth ** 2).mean(-1)),
    }


def policy_ce(logits: torch.Tensor, actions: torch.Tensor, probs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per row: the cross-entropy of ``logits`` [R, A] to a distribution given as its
    ``actions`` [R, K] with ``probs`` [R, K], and whether the top logit is its first action."""
    log_probs = torch.log_softmax(logits.float(), dim=-1).gather(1, actions)
    return -(probs * log_probs.clamp_min(-30.0)).sum(dim=1), (logits.argmax(dim=-1) == actions[:, 0]).float()


def value_targets(batch: Mapping[str, torch.Tensor], blend: float) -> torch.Tensor:
    """[B x L, P]: the game's result, mixed with the recording policy's win probabilities
    where it gave them."""
    outcome = batch["outcome"].flatten(0, 1)
    teacher = batch["teacher_value"].flatten(0, 1)
    given = torch.isfinite(teacher)
    return torch.where(given, (1.0 - blend) * outcome + blend * teacher.nan_to_num(0.0), outcome)


def value_bce(logits: torch.Tensor, target: torch.Tensor, present: torch.Tensor, outcome: torch.Tensor
              ) -> tuple[torch.Tensor, torch.Tensor]:
    """Per row: the mean over the seated slots of the value's binary cross-entropy to
    ``target``, and of its squared error to the game's result (the Brier score)."""
    logits = logits.float()
    seats = present.sum(dim=1).clamp_min(1.0)
    bce = (F.binary_cross_entropy_with_logits(logits, target, reduction="none") * present).sum(dim=1) / seats
    brier = (((torch.sigmoid(logits) - outcome) ** 2) * present).sum(dim=1) / seats
    return bce, brier


def latent_distance(predicted: State, target: State, context: Context) -> torch.Tensor:
    """Per row [B]: smooth-L1 between the layer-normalized tokens of two states, a mean over
    each kind of token's present entities, summed over the kinds."""
    masks = _entity_masks(context)

    def term(a: torch.Tensor, b: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        a, b = a.float(), b.float()
        d = F.smooth_l1_loss(F.layer_norm(a, a.shape[-1:]), F.layer_norm(b, b.shape[-1:]), reduction="none").mean(-1)
        if mask is None:
            return d
        return (d * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)

    return (term(predicted.nodes, target.nodes, masks["nodes"]) + term(predicted.tiles, target.tiles, masks["tiles"])
            + term(predicted.edges, target.edges, masks["edges"])
            + term(predicted.seats, target.seats, masks["players"]) + term(predicted.glob, target.glob, None))


def _stack(parts: list[Embeddings]) -> Embeddings:
    """Embeddings of several steps of the same rows as one batch (step after step)."""
    topo = Topology(*(torch.cat([getattr(part.topo, f.name) for part in parts]) for f in dataclasses.fields(Topology)))
    return Embeddings(*(torch.cat([getattr(part, name) for part in parts])
                        for name in ("nodes", "tiles", "edges", "players", "pooled")), topo)


# ---------------------------------------------------------------- the batch


def compute(model: WorldModel, target_encoder, batch: Mapping[str, torch.Tensor], memory, target_memory,
            tables: Tables, options: Mapping[str, Any], *, generator: torch.Generator | None = None,
            detail: bool = False):
    """One batch: ``(loss, stats, memory, target_memory)``. ``memory`` / ``target_memory``: the
    encoder's and the target encoder's memory from the streams' previous batch, returned for
    their next (no gradient). ``target_encoder`` None leaves the latent term out."""
    opt = {**LOSS_DEFAULTS, **options}
    stats = Stats()
    obs, event, reset = batch["obs"], batch["event"], batch["reset"]
    num_streams, length = reset.shape
    state, emb, memory = model.encoder(obs, event, memory, reset)
    memory = tuple(m.detach().float() for m in memory)
    context = emb.context
    target_state = None
    if target_encoder is not None:
        with torch.no_grad():
            target_state, _, target_memory = target_encoder(obs, event, target_memory, reset)
        target_memory = tuple(m.detach().float() for m in target_memory)
    embeddings = model.embeddings(state, context)
    plain = model.plain_features(emb.rows)
    mask = emb.rows.mask
    present = batch["present"].flatten(0, 1)
    players = present.shape[1]
    nxt = batch["next"].flatten(0, 1)
    has_next = batch["has_next"].flatten(0, 1)
    has_teacher = batch["has_teacher"].flatten(0, 1)
    own = has_next & (nxt[:, ACTOR] == 0)
    ones = torch.ones(num_streams * length, device=obs.device)
    loss = obs.new_zeros(())

    def term(name: str, values: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """A weighted mean of per-row values, logged under ``name``."""
        stats.weighted(name, values, weights)
        return (values * weights).sum() / weights.sum().clamp_min(1.0)

    # ---- the policy and the other seats' moves
    teacher_actions = batch["teacher_actions"].flatten(0, 1)
    teacher_probs = batch["teacher_probs"].flatten(0, 1)
    policy_rows = (own & has_teacher).float()
    ce, top = policy_ce(model.policy_logits(embeddings, mask), teacher_actions, teacher_probs)
    loss = loss + opt["policy"] * term("policy", ce, policy_rows)
    stats.weighted("policy/top1", top, policy_rows)
    other = (has_next & (nxt[:, ACTOR] != 0)).float()
    played = torch.zeros_like(teacher_actions)
    played[:, 0] = nxt[:, ACTION]
    certain = torch.zeros_like(teacher_probs)
    certain[:, 0] = 1.0
    use_teacher = has_teacher[:, None]
    observer_logits = model.observer_logits(embeddings, nxt)
    ce, top = policy_ce(observer_logits, torch.where(use_teacher, teacher_actions, played),
                        torch.where(use_teacher, teacher_probs, certain))
    loss = loss + opt["observer"] * term("observer", ce, other)
    if detail:
        hit = (observer_logits.argmax(-1) == nxt[:, ACTION]).float()
        stats.weighted("observer/played", hit, other)
        stats.weighted("observer/played_choice", hit, other * has_teacher)

    # ---- the value and the outcome
    values = value_targets(batch, opt["value_blend"])[:, :players]
    outcome = batch["outcome"].flatten(0, 1)
    bce, brier = value_bce(model.value_logits(embeddings, context), values, present, outcome)
    loss = loss + opt["value"] * term("value", bce, ones)
    stats.weighted("value/brier", brier, ones)
    if model.outcome_head is not None:
        final_vp, turns_left = model.outcome_head(embeddings)
        vp = (F.huber_loss(final_vp, batch["final_vp"].flatten(0, 1), reduction="none") * present).sum(dim=1)
        turns = F.huber_loss(turns_left, batch["turns_left"].flatten() / OUTCOME_TURNS, reduction="none")
        loss = loss + opt["outcome_vp"] * term("outcome_vp", vp / present.sum(dim=1).clamp_min(1.0), ones)
        loss = loss + opt["outcome_turns"] * term("outcome_turns", turns, ones)

    # ---- the belief (the row it may read is the real one)
    row_features = {name: plain[name] for name in ("global", "players")}
    per_row, measures = belief_loss(model, embeddings, row_features, belief_targets(batch, tables, model, None), detail)
    loss = loss + opt["belief"] * term("belief", per_row, ones)
    for name, value in measures.items():
        stats.weighted(f"belief/{name}", value, ones)

    # ---- chance
    chance = model.chance_heads
    rolled = (has_next & (nxt[:, ROLL] > 0)).float()
    total = (nxt[:, ROLL] - 1).clamp_min(0)
    roll_logits = chance.roll(embeddings.pooled).float()
    loss = loss + opt["roll"] * term("roll", F.cross_entropy(roll_logits, total, reduction="none"), rolled)
    if detail:
        odds = batch["odds"].flatten(0, 1).clamp_min(1e-9)
        odds = odds / odds.sum(dim=1, keepdim=True)
        log_model = torch.log_softmax(roll_logits, dim=-1)
        stats.weighted("roll/kl_engine", (odds * (odds.log() - log_model)).sum(-1), rolled)
        stats.weighted("roll/kl_engine_fair", (odds * (odds.log() - tables.fair.log())).sum(-1), rolled)
        stats.weighted("roll/nll_engine", -odds.gather(1, total[:, None]).squeeze(1).log(), rolled)
        stats.weighted("roll/nll_fair", -tables.fair.log()[total], rolled)
    stolen = (has_next & (nxt[:, STOLEN] < KINDS)).float()
    victim = tables.robber_slot[nxt[:, ACTION]].clamp_min(0)
    steal_ce = F.cross_entropy(chance.steal_logits(embeddings, nxt[:, ACTOR], victim),
                               nxt[:, STOLEN].clamp(0, KINDS - 1), reduction="none")
    loss = loss + opt["steal"] * term("steal", steal_ce, stolen)
    bought = (has_next & (nxt[:, CARD] < KINDS)).float()
    card_ce = F.cross_entropy(chance.card(embeddings.pooled).float(), nxt[:, CARD].clamp(0, KINDS - 1),
                              reduction="none")
    loss = loss + opt["card"] * term("card", card_ce, bought)

    # ---- imagination
    horizon = int(opt["horizon"])
    if horizon > 0 and length > horizon:
        starts = torch.arange(num_streams * length, device=obs.device).view(num_streams, length)[:, : length - horizon]
        starts = starts.flatten()
        keep = max(1, round(float(opt["anchors"]) * starts.numel()))
        if keep < starts.numel():
            starts = starts[torch.randperm(starts.numel(), generator=generator, device=starts.device)[:keep]]
            starts, _ = torch.sort(starts)
        reset_flat = reset.flatten().bool()
        event_flat = event.flatten(0, 1)
        current = state.index(starts)
        ctx = context.index(starts)
        relations = index_relations(emb.relations, starts)
        anchor = _index_blocks(plain, starts)
        features = anchor
        alive = torch.ones(starts.numel(), dtype=torch.bool, device=obs.device)
        steps, weights, imagined, read = [], [], [], []
        row_term = obs.new_zeros(())
        for k in range(1, horizon + 1):
            rows = starts + k
            alive = alive & ~reset_flat[rows]
            weight = alive.float()
            step_event = event_flat[rows]
            current, step_embeddings, readout, features = model.imagine(current, ctx, relations, features, step_event)
            relations = model.row_relations(features, ctx)
            truth = _index_blocks(plain, rows)
            row_term = row_term + term(f"row@{k}", row_loss(model, tables, readout, truth, ctx, opt["derived"]),
                                       weight)
            if target_state is not None:
                distance = latent_distance(current, target_state.index(rows), ctx)
                loss = loss + opt["latent"] / horizon * term(f"latent@{k}", distance, weight)
            if detail:
                exact = row_exact(model, tables, features, truth, ctx)
                copied = row_exact(model, tables, anchor, truth, ctx)
                kind = tables.kinds[step_event[:, ACTION]]
                for group, ok in exact.items():
                    stats.weighted(f"exact/{group}@{k}", ok.float(), weight)
                    stats.weighted(f"copy/{group}@{k}", copied[group].float(), weight)
                    if k == 1:
                        for index, name in enumerate(STEP_KINDS):
                            of_kind = weight * (kind == index)
                            stats.weighted(f"exact/{group}@1/{name}", ok.float(), of_kind)
                            stats.weighted(f"copy/{group}@1/{name}", copied[group].float(), of_kind)
            steps.append(rows)
            weights.append(weight)
            imagined.append(step_embeddings)
            read.append({name: features[name] for name in ("global", "players")})
        loss = loss + opt["row"] / horizon * row_term
        # The heads on every predicted state at once (step after step along the batch).
        rows = torch.cat(steps)
        weight = torch.cat(weights)
        every = _stack(imagined)
        count = starts.numel()

        def by_step(name: str, values: torch.Tensor, row_weights: torch.Tensor, suffix: str = "") -> torch.Tensor:
            """Log per-row values per horizon (``name@k`` + suffix); the mean of the steps' means."""
            total = values.new_zeros(())
            for k in range(horizon):
                piece = slice(k * count, (k + 1) * count)
                total = total + term(f"{name}@{k + 1}{suffix}", values[piece], row_weights[piece])
            return total / horizon

        row_features = {name: torch.cat([r[name] for r in read]) for name in ("global", "players")}
        per_row, measures = belief_loss(model, every, row_features, belief_targets(batch, tables, model, rows), detail)
        loss = loss + opt["im_belief"] * by_step("im_belief", per_row, weight)
        for name, value in measures.items():
            by_step("im_belief", value, weight, f"/{name}")
        seated = ctx.seated[:, :players].repeat(horizon, 1)
        bce, brier = value_bce(model.value_head(every, seated), values[rows], present[rows], outcome[rows])
        loss = loss + opt["im_value"] * by_step("im_value", bce, weight)
        by_step("im_value", brier, weight, "/brier")
        ce, top = policy_ce(model.policy_logits(every, mask[rows]), teacher_actions[rows], teacher_probs[rows])
        loss = loss + opt["im_policy"] * by_step("im_policy", ce, policy_rows[rows] * weight)
        by_step("im_policy", top, policy_rows[rows] * weight, "/top1")
    stats.add("loss", loss.detach(), 1)
    return loss, stats, memory, target_memory


def to_device(batch: Mapping[str, Any], device: torch.device | str) -> dict[str, torch.Tensor]:
    """A batch of :mod:`catanrl.world.data` on ``device``, with the dtypes :func:`compute` reads."""
    out = {}
    for name, value in batch.items():
        tensor = torch.as_tensor(np.asarray(value)) if not isinstance(value, torch.Tensor) else value
        tensor = tensor.to(device, non_blocking=True)
        if name in ("hands", "cards", "event", "next", "teacher_actions"):
            tensor = tensor.long()
        elif tensor.dtype == torch.float64:
            tensor = tensor.float()
        out[name] = tensor
    return out

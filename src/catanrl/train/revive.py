"""Dead ReLU units of a graph network: counting them (``units/*``) and reviving them
(``train.revive_dead_units``), for the AlphaZero trainer.

A hidden ReLU unit whose pre-activation is never above 0 gives the layer after it a constant 0
and gets no gradient through its incoming weights, so it stays dead: weight decay only shrinks
it. A long run collects them (``2p-graph-m-3`` after 1,800 iterations: more than half of the
policy head's first hidden layer, most of the soft policy head's second), and the width the
preset pays for at every forward is then not in use.

**Sites.** A site is one layer of hidden units whose output exactly one Linear reads, so a unit
is a row of the incoming weights (and a bias) and a column of the outgoing ones:

* the hidden layers of every head MLP: the policy head's ``other``, ``settlement``, ``city``
  and ``road``, the value head's, the outcome head's ``vp`` and ``turns``, the soft policy
  head's (a second policy head);
* a policy head's robber block, ``relu(robber_tile(tiles) + robber_victim(victims))`` read by
  ``robber_output``: a unit is the matching rows of both Linears and ``robber_tile``'s bias;
* the trunk's node, tile and edge input projections, read by the first ``hidden`` input columns
  of the matching injection's Linear. A tile unit also has a row of ``tile_dice_projection``
  (the dice input, ``obs.dice_state``), which a revived unit starts at 0 as a new network does.

Left alone: the message-passing layers (their units add into the residual stream, which every
later layer and head reads; :func:`dead_units` counts them as ``units/dead_trunk`` all the
same), the injections (the stream's start, for the same reason), the global and player
projections (several readers each) and the aux head (no training forward of the AlphaZero
trainer runs it). Only the graph network (``model.class: graph``, shared trunk or separate
actor and critic networks) has its sites listed: :func:`sites` refuses the others and
:func:`dead_units` logs nothing for them.

**Dead.** A unit is dead on a set of positions when its pre-activation is at or below 0 on every
position and every valid entity of it: board slots a map does not have and seats a game does
not have are padding and do not count (their rows are masked or multiplied by 0 downstream).
The pooled sites (``other``, ``turns``) have one entity per position, the node, tile and edge
sites the valid nodes, tiles and edges, the seat sites (value, ``vp``) the seated slots, the
robber block the valid tiles times the victim slots (nobody, and each seated opponent).

**Reviving** (:func:`revive`) is a function-preserving restart of the dead units. Each gets

* a new incoming row: a standard normal draw from a generator seeded by the given seed and the
  site's name (the global RNG streams are not touched), scaled to the median L2 norm of the rows
  of that Linear's live units. Its entries on columns this revival sets to 0 (a revived unit of
  the layer before) are 0 from the start;
* a bias that makes it fire on a share of the sample's valid entities equal to the median firing
  share of the site's live units, clamped to :data:`SHARE_RANGE`: minus the matching quantile of
  the new row's pre-activations on the sample (:func:`_threshold`: where the row takes few
  distinct values, the nearest level that leaves it firing). A site without a live unit takes
  the median norm of all its rows and the upper end of the range;
* an outgoing column of exactly 0, so the network's outputs are what they were: the unit fires
  and its reader does not listen yet. The first update moves the outgoing weights (their
  gradient is the unit's activation times the reader's), the second the incoming ones.

The optimizer's moments of every changed entry (the rows and biases, the columns) describe
weights that are gone: ``exp_avg`` is set to 0 and ``exp_avg_sq`` to the median of the same
tensor's unchanged entries, so the first steps are neither frozen by a dead unit's tiny second
moment nor thrown by a stale first one. A tensor with no unchanged entry keeps its second
moments.

The outputs before and after are compared on the same sample (masked policy logits, value
logits of the seated slots, the outcome head's outputs, the soft policy head's logits); a
difference above :data:`TOLERANCE` raises. The trainer samples :data:`SAMPLE_ROWS` positions
evenly spaced over the replay (:func:`sample`), in float32 on the model's device.

:func:`dead_units` is the health check every AlphaZero run logs at its checkpoints: one
no-grad forward of the monitors' probe positions and the never-firing units per group. It
reads the network and changes nothing.

Both read pre-activations with forward hooks for the length of a forward, so the model classes
stay as they are (and a checkpoint's code hash with them).
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Self

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from catanrl.seeding import derive_seed

#: Positions of the replay a revival finds its dead units on (fewer if the replay holds fewer).
SAMPLE_ROWS = 8192
#: Rows per forward of both checks.
CHUNK_ROWS = 512
#: The firing share a revived unit starts at is its site's median live share, kept in this range.
SHARE_RANGE = (0.05, 0.5)
#: The largest change of any output a revival may make on its sample.
TOLERANCE = 1e-5
#: The site groups, in the order of the logs (``revive/{group}``, ``units/dead_{group}``).
GROUPS = ("inputs", "policy", "value", "outcome", "soft_policy")
#: Bytes of new pre-activations kept at a time while the biases are set: the sites share forwards
#: of the sample up to this much (the node and edge sites of a wide head hold ~0.5 GB each).
PASS_BYTES = 1 << 29


@dataclass(eq=False)
class Site:
    """One layer of hidden ReLU units with a single reader.

    ``incoming``: the Linears whose rows are the units' incoming weights (the first holds their
    bias; the robber block has two, summed over tiles and victims). ``zeroed``: Linears that add
    into the same pre-activation and whose rows a revived unit starts at 0 (the tile dice
    projection). ``outgoing``: the reader; its column j reads unit j. ``kind`` names the
    entities the units are computed on (``rows``: one per position), ``trunk`` the trunk whose
    row reader says which are valid."""

    name: str
    group: str
    kind: str
    incoming: tuple[nn.Linear, ...]
    outgoing: nn.Linear
    trunk: nn.Module
    zeroed: tuple[nn.Linear, ...] = ()
    slots: int = 0  # the robber block: its victim slots

    @property
    def units(self) -> int:
        return int(self.incoming[0].out_features)


@dataclass
class Revival:
    """What :func:`revive` did. ``rows``: per site its name, group, units, ``dead`` (on the
    sample), ``revived`` and ``share`` (the firing share the revived started at; None with
    none). ``index``: the revived units of each site that has some. ``diffs``: the largest
    absolute change of each output on the sample."""

    rows: list[dict[str, Any]]
    index: dict[str, torch.Tensor]
    diffs: dict[str, float]
    positions: int
    groups: tuple[str, ...] = field(default=GROUPS)

    @property
    def units(self) -> int:
        return sum(row["revived"] for row in self.rows)

    @property
    def max_diff(self) -> float:
        return max(self.diffs.values(), default=0.0)

    def logs(self) -> dict[str, float]:
        """``revive/*``: the units revived, in all and per group the network has, the largest
        output change and the positions of the sample."""
        out: dict[str, float] = {"revive/units": self.units}
        for group in self.groups:
            if any(row["group"] == group for row in self.rows):
                out[f"revive/{group}"] = sum(row["revived"] for row in self.rows if row["group"] == group)
        out.update({"revive/max_output_diff": self.max_diff, "revive/positions": self.positions})
        return out

    def summary(self) -> str:
        """One line for the launch log."""
        logs = self.logs()
        parts = ", ".join(f"{group} {int(logs[f'revive/{group}'])}" for group in self.groups
                          if f"revive/{group}" in logs)
        return (f"revived {self.units} dead units on {self.positions} replay positions ({parts}); "
                f"largest output change {self.max_diff:.1e}")


# ---------------------------------------------------------------- sites


def is_graph(model: nn.Module) -> bool:
    """Whether ``model`` is the graph network itself (not a subclass on another trunk)."""
    from catanrl.models import GraphModel
    from catanrl.models.graph.model import GraphNetwork

    return isinstance(model, GraphModel) and model.network is GraphNetwork


def _networks(model: nn.Module) -> list[tuple[str, nn.Module, dict[str, nn.Module | None]]]:
    """(input sites' prefix, trunk, heads by group) of each of the model's networks."""
    if model.shared:
        return [("", model.backbone, {
            "policy": model.policy_head, "value": model.value_head,
            "outcome": getattr(model, "outcome_head", None), "soft_policy": getattr(model, "soft_policy_head", None)})]
    return [("actor.", model.actor.trunk, {"policy": model.actor.policy}),
            ("critic.", model.critic.trunk, {"value": model.critic.value})]


def _mlp_sites(name: str, group: str, kind: str, mlp: nn.Sequential, trunk: nn.Module) -> list[Site]:
    """The hidden layers of a head MLP (Linear, ReLU, ..., Linear), numbered from 1."""
    modules = list(mlp)
    shape = [nn.Linear if i % 2 == 0 else nn.ReLU for i in range(len(modules))]
    if len(modules) % 2 == 0 or any(not isinstance(m, kind_) for m, kind_ in zip(modules, shape)):
        raise ValueError(f"{name} is not a Linear/ReLU stack ending in a Linear: its units are not listed")
    return [Site(f"{name}.{layer + 1}", group, kind, (modules[2 * layer],), modules[2 * layer + 2], trunk)
            for layer in range(len(modules) // 2)]


def sites(model: nn.Module) -> list[Site]:
    """Every site of a graph network (the module doc), inputs first, then head by head."""
    if not is_graph(model):
        raise ValueError(f"the units of a {model.spec['class']} network are not listed: dead units are found "
                         "in the graph network (model.class: graph)")
    out: list[Site] = []
    for prefix, trunk, _ in _networks(model):
        dice = trunk.tile_dice_projection
        for kind, projection, injection, zeroed in (
                ("nodes", trunk.node_projection, trunk.node_injection, ()),
                ("tiles", trunk.tile_projection, trunk.tile_injection, () if dice is None else (dice,)),
                ("edges", trunk.edge_projection, trunk.edge_injection, ())):
            out.append(Site(f"inputs.{prefix}{kind}", "inputs", kind, (projection,), injection[0], trunk,
                            zeroed=zeroed))
    for _, trunk, heads in _networks(model):
        for group in ("policy", "soft_policy"):
            head = heads.get(group)
            if head is None:
                continue
            for name, kind in (("other", "rows"), ("settlement", "nodes"), ("city", "nodes"), ("road", "edges")):
                out += _mlp_sites(f"{group}.{name}", group, kind, getattr(head, name), trunk)
            out.append(Site(f"{group}.robber", group, "robber", (head.robber_tile, head.robber_victim),
                            head.robber_output, trunk, slots=int(head.robber_slots)))
        if heads.get("value") is not None:
            out += _mlp_sites("value.mlp", "value", "seats", heads["value"].mlp, trunk)
        if heads.get("outcome") is not None:
            out += _mlp_sites("outcome.vp", "outcome", "seats", heads["outcome"].vp, trunk)
            out += _mlp_sites("outcome.turns", "outcome", "rows", heads["outcome"].turns, trunk)
    for site in out:
        if site.incoming[0].bias is None or site.outgoing.in_features < site.units:
            raise ValueError(f"{site.name}: not a layer of biased units with one reader")
    return out


# ---------------------------------------------------------------- forwards


class _Tap:
    """Forward hooks that keep what the given modules read and gave at the last forward."""

    def __init__(self, modules: Sequence[nn.Module]) -> None:
        self.seen: dict[nn.Module, tuple[tuple, Any]] = {}
        self.handles = [module.register_forward_hook(self._keep) for module in modules]

    def _keep(self, module: nn.Module, inputs: tuple, output: Any) -> None:
        self.seen[module] = (inputs, output)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        for handle in self.handles:
            handle.remove()
        self.seen.clear()


def _chunks(obs: Any, device: torch.device) -> Iterator[torch.Tensor]:
    """``obs`` (rows of a numpy array or a tensor, float16 or float32) in float32 on ``device``."""
    for start in range(0, len(obs), CHUNK_ROWS):
        chunk = obs[start : start + CHUNK_ROWS]
        if isinstance(chunk, np.ndarray):
            chunk = torch.from_numpy(np.ascontiguousarray(chunk))
        yield chunk.to(device=device, dtype=torch.float32)


def _outputs(model: nn.Module, obs: torch.Tensor) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """The training forward's outputs by name, and which seat slots are seated [B, P]. The value
    logits and final victory points of the other slots are padding, read as 0 here."""
    if getattr(model, "outcome", False) or getattr(model, "soft_policy", False):
        logits, values, present, extras = model.training_heads(obs)
    else:
        (logits, values, present), extras = model.heads(obs), {}
    seated = present > 0
    out = {"policy": logits.float(), "value": torch.where(seated, values.float(), 0.0)}
    if "final_vp" in extras:
        out["outcome"] = torch.cat((torch.where(seated, extras["final_vp"].float(), 0.0),
                                    extras["turns_left"].float().unsqueeze(1)), dim=1)
    if "soft_policy" in extras:
        out["soft_policy"] = extras["soft_policy"].float()
    return out, seated


class _Valid:
    """Which entities of a chunk count for a site: [B, ...] bools, or None for one per position."""

    def __init__(self, obs: torch.Tensor, seated: torch.Tensor) -> None:
        self.obs, self.seated = obs, seated
        self.rows: dict[nn.Module, Any] = {}

    def __call__(self, site: Site) -> torch.Tensor | None:
        if site.kind == "rows":
            return None
        if site.kind == "seats":
            return self.seated
        trunk = site.trunk
        if trunk not in self.rows:
            self.rows[trunk] = trunk.reader(self.obs)
        rows = self.rows[trunk]
        if site.kind == "robber":
            tiles = rows.tiles[..., trunk.valid["tiles"]] > 0
            victims = rows.players[:, : site.slots, trunk.present] > 0
            victims[:, 0] = True  # slot 0 steals from nobody
            return tiles.unsqueeze(2) & victims.unsqueeze(1)
        return getattr(rows, site.kind)[..., trunk.valid[site.kind]] > 0


def _spread(site: Site, parts: Sequence[torch.Tensor]) -> torch.Tensor:
    """A site's pre-activations [B, ..., units] from its Linears' outputs."""
    if site.kind == "robber":
        return parts[0].unsqueeze(2) + parts[1].unsqueeze(1)  # [B, T, P, units]
    return sum(parts[1:], parts[0])


@dataclass
class _Census:
    fired: dict[str, torch.Tensor]  # per site: on how many valid entities each unit fired
    valid: dict[str, int]           # per site: the valid entities of the positions
    outputs: dict[str, torch.Tensor] | None
    trunk: list[torch.Tensor]       # per message-passing layer: which of its 3 * hidden units fired
    positions: int


def _census(model: nn.Module, found: Sequence[Site], obs: Any, *, outputs: bool = False,
            layers: bool = False) -> _Census:
    """One forward of ``obs`` in chunks: the firing counts of every site's units, the outputs
    (``outputs``) and which units of the message-passing layers fired (``layers``)."""
    device = next(model.parameters()).device
    linears = [linear for site in found for linear in (*site.incoming, *site.zeroed)]
    stacks = [layer for _, trunk, _ in _networks(model) for layer in trunk.layers] if layers else []
    fired = {site.name: torch.zeros(site.units, dtype=torch.long, device=device) for site in found}
    valid = {site.name: 0 for site in found}
    kept: dict[str, list[torch.Tensor]] = {}
    trunk = [torch.zeros(3 * layer.node_self.out_features, dtype=torch.bool, device=device) for layer in stacks]
    with torch.no_grad(), _Tap([*linears, *stacks]) as tap:
        for chunk in _chunks(obs, device):
            out, seated = _outputs(model, chunk)
            if outputs:
                for name, values in out.items():
                    kept.setdefault(name, []).append(values.cpu())
            mask = _Valid(chunk, seated)
            for site in found:
                pre = _spread(site, [tap.seen[linear][1] for linear in (*site.incoming, *site.zeroed)])
                on = mask(site)
                active = pre > 0 if on is None else (pre > 0) & on.unsqueeze(-1)
                fired[site.name] += active.flatten(0, -2).sum(dim=0)
                valid[site.name] += len(chunk) if on is None else int(on.sum())
            for seen, layer in zip(trunk, stacks):
                # a layer gives (x + relu(update)) * valid per stream: what it added is the relu
                inputs, after = tap.seen[layer]
                topo = inputs[3]
                added = [((after[i] - inputs[i]) > 0) & (on > 0) for i, on in
                         enumerate((topo.node_valid, topo.tile_valid, topo.edge_valid))]
                seen |= torch.cat([stream.flatten(0, 1).any(dim=0) for stream in added])
    return _Census(fired, valid, {name: torch.cat(values) for name, values in kept.items()} if outputs else None,
                   trunk, len(obs))


# ---------------------------------------------------------------- the health check


def dead_units(model: nn.Module, obs: Any) -> dict[str, float]:
    """``units/dead_*``: the units that never fire on ``obs`` (rows, float16 or float32), per
    group of sites the network has (``inputs``, ``policy``, ``value``, ``outcome``,
    ``soft_policy``) and ``units/dead_trunk`` for the message-passing layers (3 * hidden units
    each: what a layer adds to its node, tile and edge streams). One no-grad forward in chunks
    of :data:`CHUNK_ROWS`; nothing is drawn or changed. Empty for a network that is not the
    graph network, or without rows."""
    if obs is None or len(obs) == 0 or not is_graph(model):
        return {}
    found = sites(model)
    census = _census(model, found, obs, layers=True)
    out: dict[str, float] = {"units/dead_trunk": sum(int((~seen).sum()) for seen in census.trunk)}
    for group in GROUPS:
        counts = [int((census.fired[site.name] == 0).sum()) for site in found if site.group == group]
        if counts:
            out[f"units/dead_{group}"] = sum(counts)
    return out


# ---------------------------------------------------------------- reviving


def sample(obs: Any, size: int, rows: int = SAMPLE_ROWS) -> Any:
    """Up to ``rows`` positions evenly spaced over the first ``size`` of ``obs`` (a replay's
    rows, oldest first)."""
    if size < 1:
        raise ValueError("no replay positions to find dead units on")
    index = np.unique(np.linspace(0, size - 1, num=min(int(rows), int(size))).round().astype(np.int64))
    return obs[index]


@dataclass(eq=False)
class _Plan:
    site: Site
    dead: torch.Tensor           # the units to revive
    weights: list[torch.Tensor]  # their new rows, per incoming Linear
    share: float                 # the share of valid entities they start firing on
    entities: int                # the sample's valid entities
    bias: torch.Tensor | None = None


def _plans(found: Sequence[Site], census: _Census, seed: int) -> list[_Plan]:
    """The dead units of each site and their new rows (the module doc), from the network as it
    is: no site's draw depends on another's."""
    dead = {site: torch.nonzero(census.fired[site.name] == 0).flatten() for site in found
            if census.valid[site.name] > 0}  # no valid entity in the sample: nothing is known
    cleared = {site.outgoing: index for site, index in dead.items() if len(index)}
    plans = []
    for site, index in dead.items():
        if not len(index):
            continue
        live = census.fired[site.name] > 0
        generator = torch.Generator().manual_seed(derive_seed(seed, "revive", site.name))
        weights = []
        for linear in site.incoming:
            rows = torch.randn(len(index), linear.in_features, generator=generator).to(linear.weight)
            if linear in cleared:
                rows[:, cleared[linear]] = 0.0  # it reads units revived with it: their columns are set to 0
            norms = linear.weight.norm(dim=1)
            scale = norms[live].median() if bool(live.any()) else norms.median()
            weights.append(rows * (scale / rows.norm(dim=1, keepdim=True).clamp_min(1e-12)))
        shares = census.fired[site.name][live].double() / census.valid[site.name]
        share = float(shares.median()) if bool(live.any()) else SHARE_RANGE[1]
        plans.append(_Plan(site, index, weights, min(max(share, SHARE_RANGE[0]), SHARE_RANGE[1]),
                           census.valid[site.name]))
    return plans


def _threshold(values: torch.Tensor, share: float) -> torch.Tensor:
    """Per column of ``values`` [entities, units] the level that ``share`` of the entities are
    above: halfway between the (1 - share) quantile and the next value up, so a unit's own
    forward (the same sums in another order) lands on the same side. Rows of few distinct
    inputs (an edge's) tie: when the quantile is the column's largest value the level goes
    under it instead, and the unit fires on all of the tie rather than on nothing. A constant
    column has no such level (its own value comes back: the unit stays dead on these rows)."""
    ordered = values.T.contiguous().sort(dim=1).values  # [units, entities]
    count = ordered.shape[1]
    rank = min(max(math.ceil((1.0 - share) * count), 1), count)
    low = ordered[:, rank - 1 : rank].contiguous()
    above = torch.searchsorted(ordered, low, right=True)  # the first value over the quantile
    top = above >= count
    below = (torch.searchsorted(ordered, low, right=False) - 1).clamp_min(0)  # the last value under it
    high = torch.where(top, low, ordered.gather(1, above.clamp_max(count - 1)))
    low = torch.where(top, ordered.gather(1, below), low)
    return ((low + high) / 2).squeeze(1)


def _set_biases(model: nn.Module, plans: Sequence[_Plan], obs: Any) -> None:
    """Each plan's biases: minus the level (:func:`_threshold`) that its share of the sample's
    valid entities is above, in its new rows' pre-activations. The sites share a forward of the
    sample while their pre-activations fit :data:`PASS_BYTES`."""
    device = next(model.parameters()).device
    batches: list[list[_Plan]] = []
    room = 0
    for plan in plans:
        size = 4 * plan.entities * len(plan.dead)
        if not batches or size > room:
            batches.append([])
            room = PASS_BYTES
        batches[-1].append(plan)
        room -= size
    for batch in batches:
        kept: dict[_Plan, list[torch.Tensor]] = {plan: [] for plan in batch}
        with torch.no_grad(), _Tap([linear for plan in batch for linear in plan.site.incoming]) as tap:
            for chunk in _chunks(obs, device):
                _, seated = _outputs(model, chunk)
                mask = _Valid(chunk, seated)
                for plan in batch:
                    pre = _spread(plan.site, [F.linear(tap.seen[linear][0][0], rows)
                                              for linear, rows in zip(plan.site.incoming, plan.weights)])
                    on = mask(plan.site)
                    kept[plan].append((pre if on is None else pre[on]).float().cpu())
        for plan in batch:
            plan.bias = -_threshold(torch.cat(kept.pop(plan)), plan.share).to(device)


def _settle(optimizer: torch.optim.Optimizer, changed: Mapping[nn.Parameter, torch.Tensor]) -> None:
    """The Adam moments of the changed entries: no first moment, the second moment of a typical
    unchanged entry of the same tensor (the module doc)."""
    for parameter, mask in changed.items():
        state = optimizer.state.get(parameter)
        if not state or "exp_avg" not in state:
            continue  # no step taken yet, or not an Adam: nothing stored for the old weights
        state["exp_avg"][mask] = 0.0
        if not bool(mask.all()):
            state["exp_avg_sq"][mask] = state["exp_avg_sq"][~mask].median()


def revive(model: nn.Module, optimizer: torch.optim.Optimizer | None, obs: Any, *, seed: int) -> Revival:
    """Revive the units of ``model`` that are dead on ``obs`` (rows, float16 or float32; see
    :func:`sample`), in place, and settle ``optimizer``'s moments of the changed weights (None:
    the weights only). Deterministic in the weights, the rows and ``seed``. Raises if an output
    moved by more than :data:`TOLERANCE` on the rows."""
    found = sites(model)
    census = _census(model, found, obs, outputs=True)
    plans = _plans(found, census, seed)
    _set_biases(model, plans, obs)
    changed: dict[nn.Parameter, torch.Tensor] = {}

    def mark(parameter: nn.Parameter) -> torch.Tensor:
        return changed.setdefault(parameter, torch.zeros_like(parameter, dtype=torch.bool))

    with torch.no_grad():
        for plan in plans:
            for linear, rows in zip(plan.site.incoming, plan.weights):
                linear.weight[plan.dead] = rows
                mark(linear.weight)[plan.dead] = True
            first = plan.site.incoming[0]
            first.bias[plan.dead] = plan.bias.to(first.bias)
            mark(first.bias)[plan.dead] = True
            for linear in plan.site.zeroed:
                linear.weight[plan.dead] = 0.0
                mark(linear.weight)[plan.dead] = True
        for plan in plans:  # after every row: a column may cross rows written above
            plan.site.outgoing.weight[:, plan.dead] = 0.0
            mark(plan.site.outgoing.weight)[:, plan.dead] = True
    if optimizer is not None:
        _settle(optimizer, changed)
    after = _census(model, found, obs, outputs=True)
    diffs = {name: float((after.outputs[name] - values).abs().max()) for name, values in census.outputs.items()}
    worst = max(diffs.values())
    if not worst <= TOLERANCE:
        raise RuntimeError(f"reviving changed the network's outputs by up to {worst:.3g} (above {TOLERANCE:g}) on "
                           f"its sample: {diffs}")
    by_site = {plan.site.name: plan for plan in plans}
    rows = [{"name": site.name, "group": site.group, "units": site.units,
             "dead": int((census.fired[site.name] == 0).sum()),
             "revived": len(by_site[site.name].dead) if site.name in by_site else 0,
             "share": by_site[site.name].share if site.name in by_site else None,
             "firing": int((after.fired[site.name] > 0).sum())} for site in found]
    groups = tuple(group for group in GROUPS if any(site.group == group for site in found))
    return Revival(rows, {name: plan.dead.cpu() for name, plan in by_site.items()}, diffs, census.positions, groups)

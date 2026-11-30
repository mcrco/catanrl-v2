"""Widening a graph network without changing what it computes (``train.widen_from_parent``),
for the AlphaZero trainer.

A network that has stopped improving at its width can go on as a wider one: the wide network
starts as the same function (every output of the narrow one, on every position), and training
then has more units to work with. :func:`widen` grows the three widths of a shared-trunk graph
network (``model.args.hidden``, ``global_hidden`` and ``head_hidden``; the layers and every
other argument stay) and checks the outputs before and after.

**Copies.** A wide layer of ``new`` units is made of copies of the narrow layer's ``old``
units: wide unit i is a copy of narrow unit ``i % old`` (:func:`source`). Two rules make the
copies compute what the narrow network computed.

* *The incoming side.* A copy takes its source's incoming weights and bias, so it computes its
  source's value: the rows of a Linear follow the map (as do a LayerNorm's weight and bias, and
  the policy heads' ``nobody`` vector, which stands in for a seat embedding).
* *The outgoing side.* A Linear that read narrow unit j through the column ``W[:, j]`` reads its
  k copies through k columns ``f_c * W[:, j]`` whose factors sum to 1, so the k products add up
  to the one it had. The factors are drawn for every weight on its own (each row of the reader
  has its own): two copies get ``(0.5 + u, 0.5 - u)`` with u uniform in ±:data:`SPREAD`, more
  get ``(1 + u_c) / k`` with the ``u_c`` uniform in the same range and their mean subtracted, one
  keeps the weight. An even split would leave the copies of a unit with the same gradient
  forever (the same network at twice the cost); with their own factors the copies' incoming
  rows get different gradients from the first step. The rows of a wide Linear are copies too
  (when its outputs are widened), and each draws its own factors: the copies of a unit compute
  the same value at the start, through different weights.

A Linear that reads a concatenation splits each block by its own width's map: the injections
read ``cat(x, glob)`` (trunk, global), the heads the pooled state ``cat(nodes, tiles, edges,
glob)`` (three times the trunk, then the global), the value head and the outcome head's ``vp``
the pooled state and a seat embedding (trunk), the road head an edge and its ends (twice the
trunk). The first projections read the row's raw features: their columns stay and their rows
are copied (identical rows; their readers' columns are not). Sums of streams of one width
(the residual stream, ``robber_tile + robber_victim``, the dice input's projections beside the
global and tile ones), masks and means need nothing: a copy of a sum is the sum of the copies.

**The trunk grows by a whole multiple.** Its streams go through LayerNorms (every
message-passing layer, every injection), which normalise by the mean and variance over the
units: those are the narrow stream's only when every unit has the same number of copies. So
``hidden`` goes from 192 to 384 or 576, not to 300 (:func:`check_widths` refuses, and says
why). Nothing normalises the global state or the heads' hidden layers: ``global_hidden`` and
``head_hidden`` may take any width at or above the old one (the first ``new - old`` units, or
all of them several times, get one more copy than the rest).

**Precision.** The split weights are computed in float64 and rounded to the network's float32
once, at the end; the generator of each tensor is seeded by the given seed and the tensor's
name (the global RNG streams are not touched). Rounding moves each column by half a unit in its
last place, so the float32 network is the narrow one to rounding, not to the bit. :func:`widen`
therefore checks twice on the same positions (masked policy logits, value logits of the seated
slots, the outcome head's outputs, the soft policy head's logits, as a revival does):

* in float64, the split weights before the rounding against the narrow weights, both networks
  run in float64: the mathematics, to :data:`PRECISE_TOLERANCE` of each output's scale (the
  raw outputs of every head, read before they are masked or cast);
* in float32, the two networks as training and search run them: to :data:`TOLERANCE`.

Either above its bound raises. The float64 forwards run on double copies of the two networks
with forward hooks that hand them double rows and incidence matrices and keep the heads' raw
outputs, so the model classes stay as they are (and a checkpoint's code hash with them).

Only the graph network on a shared trunk (``model.class: graph``, ``model.args.shared: true``,
no aux head) is widened: :func:`widen` refuses the others, and a parameter it has no rule for.
"""

from __future__ import annotations

import copy
import dataclasses
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from catanrl.seeding import derive_seed
from catanrl.train import revive

#: The three widths :func:`widen` grows (``model.args``); every other argument stays.
WIDTHS = ("hidden", "global_hidden", "head_hidden")
TRUNK, GLOBAL, HEAD = WIDTHS
#: Half the range of the draw that splits a weight between a unit's copies: two copies of a unit
#: are read with between a quarter and three quarters of its weight each.
SPREAD = 0.25
#: The largest difference between the narrow and the wide network's float32 outputs on the
#: sample. It is rounding, and grows with the outputs' size: 2p-graph-m-3 (policy logits up to
#: 62) came out at most 1.2e-4 from itself over seven widenings (docs/experiments-implementation.md).
TOLERANCE = 1e-3
#: The same in float64 with the split weights before their rounding to float32, as a share of
#: each raw output's largest absolute value on the chunk (at least 1).
PRECISE_TOLERANCE = 1e-9


@dataclass
class Widening:
    """What :func:`widen` did. ``before`` / ``after``: the three widths. ``diffs``: the largest
    absolute difference of each output between the narrow and the wide network in float32 on
    the sample; ``precise``: the same in float64 before the weights' rounding, over the output's
    scale. ``same_move``: the share of the positions where both prefer the same action."""

    before: dict[str, int]
    after: dict[str, int]
    params_before: int
    params_after: int
    diffs: dict[str, float]
    precise: dict[str, float]
    same_move: float
    positions: int

    @property
    def max_diff(self) -> float:
        return max(self.diffs.values(), default=0.0)

    @property
    def max_precise(self) -> float:
        return max(self.precise.values(), default=0.0)

    def logs(self) -> dict[str, float]:
        """``widen/*``: the parameters before and after, the largest float32 output difference,
        the float64 one, the share of positions with the same best move, and the positions."""
        return {"widen/params_before": self.params_before, "widen/params_after": self.params_after,
                "widen/max_output_diff": self.max_diff, "widen/precise_output_diff": self.max_precise,
                "widen/same_move": self.same_move, "widen/positions": self.positions}

    def summary(self) -> str:
        """One line for the launch log."""
        widths = ", ".join(f"{key} {self.before[key]} -> {self.after[key]}" for key in WIDTHS)
        return (f"widened the parent's network ({widths}; {self.params_before:,} -> {self.params_after:,} "
                f"parameters) on {self.positions} replay positions: largest output difference "
                f"{self.max_diff:.1e} in float32, {self.max_precise:.1e} of the scale in float64, the same "
                f"best move on {100.0 * self.same_move:.2f}%")

    def check(self) -> None:
        """Raise if the wide network is not the narrow one on the sample."""
        if not self.max_precise <= PRECISE_TOLERANCE:
            raise RuntimeError(f"widening changed the network's float64 outputs by up to {self.max_precise:.3g} "
                               f"of their scale (above {PRECISE_TOLERANCE:g}) on its sample: {self.precise}")
        if not self.max_diff <= TOLERANCE:
            raise RuntimeError(f"widening changed the network's outputs by up to {self.max_diff:.3g} (above "
                               f"{TOLERANCE:g}) on its sample: {self.diffs}")


# ---------------------------------------------------------------- widths


def check_widths(old: Mapping[str, Any], new: Mapping[str, Any]) -> None:
    """Refuse ``model.args`` that :func:`widen` cannot reach from ``old``: an argument other
    than the three widths that differs, a width that shrinks, a trunk that does not grow by a
    whole multiple, or no width that grows."""
    for key in sorted(set(old) | set(new)):
        if key not in WIDTHS and old.get(key) != new.get(key):
            raise ValueError(f"model.args.{key}: widening changes the widths only ({', '.join(WIDTHS)}), and "
                             f"{key} differs from the parent's ({old.get(key)!r} -> {new.get(key)!r})")
    for key in WIDTHS:
        if int(new[key]) < int(old[key]):
            raise ValueError(f"model.args.{key}: widening grows a width ({old[key]} -> {new[key]}): a "
                             "narrower network cannot be made of copies of the parent's units")
    if int(new[TRUNK]) % int(old[TRUNK]):
        raise ValueError(f"model.args.{TRUNK}: the trunk grows by a whole multiple ({old[TRUNK]} -> "
                         f"{2 * int(old[TRUNK])}, {3 * int(old[TRUNK])}, ...), not {old[TRUNK]} -> {new[TRUNK]}: "
                         "its LayerNorms keep their outputs only when every unit has the same number of copies")
    if all(int(new[key]) == int(old[key]) for key in WIDTHS):
        raise ValueError(f"model.args: nothing to widen: {', '.join(WIDTHS)} are the parent's "
                         f"({', '.join(str(old[key]) for key in WIDTHS)})")


def widths(model: nn.Module) -> dict[str, int]:
    """The three widths of a shared-trunk graph network, read from its modules."""
    return {TRUNK: int(model.backbone.hidden), GLOBAL: int(model.backbone.global_hidden),
            HEAD: int(model.policy_head.robber_output.in_features)}


def state_widths(state: Mapping[str, torch.Tensor]) -> dict[str, int]:
    """The three widths of the network a state dict was saved from (a shared-trunk graph
    network's: the trainer state a fork copied from its parent)."""
    keys = {TRUNK: "backbone.node_projection.weight", GLOBAL: "backbone.global_projection.weight",
            HEAD: "policy_head.robber_tile.weight"}
    missing = [key for key in keys.values() if key not in state]
    if missing:
        raise ValueError(f"widening reads a shared-trunk graph network's weights; the state has no {missing[0]}")
    return {width: int(state[key].shape[0]) for width, key in keys.items()}


def parent_spec(spec: Mapping[str, Any], state: Mapping[str, torch.Tensor]) -> dict[str, Any]:
    """The model spec of the network ``state`` was saved from, for a run whose own is ``spec``:
    ``spec`` at the three widths the state's tensors have."""
    return {**spec, "args": {**spec["args"], **state_widths(state)}}


def _check_model(model: nn.Module, role: str) -> None:
    if not revive.is_graph(model):
        raise ValueError(f"widening grows the graph network (model.class: graph); the {role} network is a "
                         f"{getattr(model, 'spec', {}).get('class', type(model).__name__)} network")
    if not model.shared:
        raise ValueError("widening grows a graph network on a shared trunk (model.args.shared: true); the "
                         f"{role} network has separate actor and critic networks")
    if model.aux:
        raise ValueError(f"widening has no rule for the aux head (model.args.aux) of the {role} network")


# ---------------------------------------------------------------- the wide weights


def source(new: int, old: int) -> torch.Tensor:
    """The narrow unit each of ``new`` wide units is a copy of: ``arange(new) % old``."""
    return torch.arange(int(new)) % int(old)


def factors(rows: int, new: int, old: int, generator: torch.Generator) -> torch.Tensor:
    """[rows, new] float64: the share of narrow column ``source(new, old)[c]``'s weight that wide
    column c takes, drawn for every row on its own. The shares of a narrow column's copies sum
    to 1 in every row: one copy takes 1, two take ``(0.5 + u, 0.5 - u)``, more take
    ``(1 + u_c - mean u) / k``, every u uniform in ±:data:`SPREAD`."""
    index = source(new, old)
    copies = torch.bincount(index, minlength=int(old))
    u = (torch.rand(rows, int(new), generator=generator, dtype=torch.float64) * 2.0 - 1.0) * SPREAD
    mean = torch.zeros(rows, int(old), dtype=torch.float64).index_add_(1, index, u) / copies
    out = (1.0 + u - mean[:, index]) / copies[index]
    first = (copies[index] == 2) & (torch.arange(int(new)) < int(old))
    second = (copies[index] == 2) & ~first
    out[:, first] = 0.5 + u[:, first]
    out[:, second] = 0.5 - u[:, index[second]]
    out[:, copies[index] == 1] = 1.0
    return out


def _layout(model: nn.Module) -> dict[str, tuple[str | None, tuple[str | None, ...] | None]]:
    """Per parameter of a shared-trunk graph network: the width its rows (a vector's entries)
    follow and, for a weight, the widths of the blocks its columns read in order. None is a
    side that stays: raw features, or a head's outputs."""
    out: dict[str, tuple[str | None, tuple[str | None, ...] | None]] = {}

    def linear(name: str, rows: str | None, columns: tuple[str | None, ...]) -> None:
        out[f"{name}.weight"] = (rows, columns)
        if model.get_submodule(name).bias is not None:
            out[f"{name}.bias"] = (rows, None)

    def norm(name: str) -> None:
        out[f"{name}.weight"] = out[f"{name}.bias"] = (TRUNK, None)

    def mlp(name: str, inputs: tuple[str | None, ...]) -> None:
        linears = [str(i) for i, module in enumerate(model.get_submodule(name)) if isinstance(module, nn.Linear)]
        for i in linears:
            linear(f"{name}.{i}", None if i == linears[-1] else HEAD, inputs if i == linears[0] else (HEAD,))

    trunk = model.backbone
    linear("backbone.global_projection", GLOBAL, (None,))
    for name in ("player", "node", "tile", "edge"):
        linear(f"backbone.{name}_projection", TRUNK, (None,))
    if trunk.dice_projection is not None:
        linear("backbone.dice_projection", GLOBAL, (None,))
        linear("backbone.tile_dice_projection", TRUNK, (None,))
    for name in ("node", "tile", "edge"):
        linear(f"backbone.{name}_injection.0", TRUNK, (TRUNK, GLOBAL))  # cat(x, glob)
        norm(f"backbone.{name}_injection.1")
    for i, layer in enumerate(trunk.layers):
        for name, module in layer.named_children():
            if isinstance(module, nn.LayerNorm):
                norm(f"backbone.layers.{i}.{name}")
            else:
                linear(f"backbone.layers.{i}.{name}", TRUNK, (TRUNK,))
    pooled = (TRUNK, TRUNK, TRUNK, GLOBAL)  # cat(mean nodes, mean tiles, mean edges, glob)
    for head in ("policy_head", "soft_policy_head"):
        if getattr(model, head, None) is None:
            continue
        mlp(f"{head}.other", pooled)
        mlp(f"{head}.settlement", (TRUNK,))
        mlp(f"{head}.city", (TRUNK,))
        mlp(f"{head}.road", (TRUNK, TRUNK))  # cat(edge, the sum of its ends)
        linear(f"{head}.robber_tile", HEAD, (TRUNK,))
        linear(f"{head}.robber_victim", HEAD, (TRUNK,))  # seat embeddings, and nobody
        linear(f"{head}.robber_output", None, (HEAD,))
        out[f"{head}.nobody"] = (TRUNK, None)
    mlp("value_head.mlp", (*pooled, TRUNK))  # cat(pooled, seat embedding)
    if getattr(model, "outcome_head", None) is not None:
        mlp("outcome_head.vp", (*pooled, TRUNK))
        mlp("outcome_head.turns", pooled)
    return out


def widened_state(narrow: nn.Module, wide: nn.Module, *, seed: int) -> dict[str, torch.Tensor]:
    """The weights that make ``wide`` compute what ``narrow`` computes, as a state dict of
    ``wide`` in float64 on the CPU (the module docstring has the rules). Nothing is changed;
    deterministic in the narrow weights, the widths and ``seed``."""
    _check_model(narrow, "narrow")
    _check_model(wide, "wide")
    old, new = widths(narrow), widths(wide)
    check_widths({**narrow.spec["args"], **old}, {**wide.spec["args"], **new})
    layout = _layout(narrow)
    unknown = sorted({name for name, _ in narrow.named_parameters()} ^ set(layout))
    if unknown:
        raise ValueError(f"widening has no rule for the parameter {unknown[0]}")
    index = {key: source(new[key], old[key]) for key in WIDTHS}
    target = wide.state_dict()
    out: dict[str, torch.Tensor] = {}
    for name, tensor in narrow.state_dict().items():
        value = tensor.detach().to("cpu", copy=True)
        if name in layout:
            rows, columns = layout[name]
            value = value.double()
            if rows is not None:
                value = value[index[rows]]
            if columns is not None:
                generator = torch.Generator().manual_seed(derive_seed(seed, "widen", name))
                known = sum(old[kind] for kind in columns if kind is not None)
                blocks, start = [], 0
                for kind in columns:
                    width = tensor.shape[1] - known if kind is None else old[kind]
                    block = value[:, start : start + width]
                    if kind is not None and new[kind] != old[kind]:
                        block = block[:, index[kind]] * factors(len(value), new[kind], old[kind], generator)
                    blocks.append(block)
                    start += width
                if start != tensor.shape[1]:
                    raise ValueError(f"widening expected {start} input columns of {name}, not {tensor.shape[1]}")
                value = torch.cat(blocks, dim=1)
        out[name] = value
    wrong = sorted(set(out) ^ set(target)) or [name for name in out if out[name].shape != target[name].shape]
    if wrong:
        raise ValueError(f"widening gave {wrong[0]} another shape than the wide network's "
                         f"({tuple(out[wrong[0]].shape) if wrong[0] in out else None} for "
                         f"{tuple(target[wrong[0]].shape) if wrong[0] in target else None})")
    return out


# ---------------------------------------------------------------- the check


#: The modules of a head whose outputs are the head's raw outputs (before the mask or a cast).
_RAW = {"policy": ("policy_head", ("other", "settlement", "city", "road", "robber_output")),
        "value": ("value_head", ("mlp",)), "outcome": ("outcome_head", ("vp", "turns")),
        "soft_policy": ("soft_policy_head", ("other", "settlement", "city", "road", "robber_output"))}


class _Precise:
    """A float64 copy of a network (with ``state``: on those weights) whose forward runs in
    float64 throughout: the row reader's blocks and the trunk's incidence matrices, float32 in
    the model, are cast by hooks, and ``raw`` keeps every head's raw outputs of the last forward
    by output name (the heads cast what they return to float32)."""

    def __init__(self, model: nn.Module, state: Mapping[str, torch.Tensor] | None = None) -> None:
        self.model = copy.deepcopy(model).double()
        if state is not None:
            self.model.load_state_dict(state)
        self.raw: dict[str, list[torch.Tensor]] = {}
        raw = self.raw  # (the hooks hold the dict, not this object: no cycle keeps the copy alive)
        trunk = self.model.backbone
        trunk.reader.register_forward_hook(lambda module, inputs, rows: _double(rows))
        for layer in trunk.layers:
            layer.register_forward_pre_hook(lambda module, inputs: (*inputs[:3], _double(inputs[3])))
        trunk.register_forward_hook(
            lambda module, inputs, emb: dataclasses.replace(emb, topo=_double(emb.topo)))
        for name, (head, parts) in _RAW.items():
            if getattr(self.model, head, None) is not None:
                for part in parts:
                    getattr(self.model, head).get_submodule(part).register_forward_hook(
                        lambda module, inputs, output, name=name: raw[name].append(output))

    def __call__(self, obs: torch.Tensor) -> dict[str, list[torch.Tensor]]:
        self.raw.clear()
        self.raw.update({name: [] for name, (head, _) in _RAW.items() if getattr(self.model, head, None) is not None})
        revive._outputs(self.model, obs)
        return self.raw


def _double(block: Any) -> Any:
    """A dataclass of tensors (``Rows``, ``Topology``) with its floating tensors in float64."""
    return dataclasses.replace(block, **{
        f.name: getattr(block, f.name).double() for f in dataclasses.fields(block)
        if getattr(block, f.name).is_floating_point()})


def compare(narrow: nn.Module, wide: nn.Module, precise: Mapping[str, torch.Tensor], obs: Any) -> Widening:
    """The two networks' outputs on ``obs`` (rows, float16 or float32): in float32 as they are,
    and in float64 with ``wide`` on the ``precise`` weights (:func:`widened_state`'s). Nothing
    is changed and nothing raises: :meth:`Widening.check` has the bounds."""
    device = next(wide.parameters()).device
    exact = (_Precise(narrow), _Precise(wide, {name: value.to(device) for name, value in precise.items()}))
    diffs: dict[str, float] = {}
    relative: dict[str, float] = {}
    same = positions = 0
    with torch.no_grad():
        for chunk in revive._chunks(obs, device):
            (before, _), (after, _) = revive._outputs(narrow, chunk), revive._outputs(wide, chunk)
            for name, values in before.items():
                diffs[name] = max(diffs.get(name, 0.0), float((after[name] - values).abs().max()))
            same += int((before["policy"].argmax(dim=1) == after["policy"].argmax(dim=1)).sum())
            positions += len(chunk)
            raw = exact[0](chunk)
            for name, parts in exact[1](chunk).items():
                for a, b in zip(raw[name], parts, strict=True):
                    scale = max(float(a.abs().max()), 1.0)
                    relative[name] = max(relative.get(name, 0.0), float((b - a).abs().max()) / scale)
    count = lambda model: sum(parameter.numel() for parameter in model.parameters())
    return Widening(widths(narrow), widths(wide), count(narrow), count(wide), diffs, relative,
                    same / max(positions, 1), positions)


def widen(narrow: nn.Module, wide: nn.Module, obs: Any, *, seed: int) -> Widening:
    """Give ``wide`` (a shared-trunk graph network with larger widths, on ``narrow``'s device)
    the weights that make it compute what ``narrow`` computes, in place, and check both on
    ``obs`` (rows, float16 or float32; see :func:`catanrl.train.revive.sample`). Deterministic in
    the narrow weights, the widths and ``seed``. Raises if the outputs differ by more than the
    bounds (:data:`PRECISE_TOLERANCE` in float64, :data:`TOLERANCE` in float32)."""
    precise = widened_state(narrow, wide, seed=seed)
    reference = wide.state_dict()
    wide.load_state_dict({name: value.to(reference[name]) for name, value in precise.items()})
    result = compare(narrow, wide, precise, obs)
    result.check()
    return result

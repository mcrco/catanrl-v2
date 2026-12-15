"""The graph network's message passing over neighbour tables (``model.args.message_passing``).

:mod:`catanrl.models.graph` aggregates with dense per-sample incidence matrices and ``bmm``.
A hex board's incidences are few and of bounded fan-in (a node has at most three neighbours,
edges and tiles, a tile six corners, an edge two ends), so each aggregation is also a gather
over a table of neighbour slots. This module has the tables and the two ways of using them:

``gather``
    the dense layer's own structure (each message weight on the side it is applied on there),
    with every ``bmm`` replaced by :func:`aggregate` in pure PyTorch: autograd and
    ``torch.compile`` do the rest. :data:`FORMULATION` picks how the gather is written.

``kernel``
    the layer as :class:`~catanrl.models.graph_kernels.FusedGraph` runs it: each message
    weight after its mean, a type's inputs side by side (``[n | mean of neighbour nodes | of
    tiles | of edges]``) and one stacked GEMM per entity type, the inputs assembled by one
    CUDA kernel (``graph_train_kernels.cu``) whose backward is hand-written (the transposed
    gathers of the gradient: no gathered tensor is materialised, in either direction). The
    injections apply their global-state columns once per row instead of once per entity. On a
    device or dtype the kernels do not run (CPU, float64, autocast's half, a hidden that is
    not a multiple of 32) the same operators run their PyTorch reference.

Both read the parameters of the dense network (same ``state_dict``) and compute its function
up to float rounding (the summation order; ``kernel`` also applies each message weight after
the mean where the dense layer applies it before).

**The tables** (:func:`sparse_topology`, built per minibatch from the row's ``edge_nodes`` and
``tile_nodes`` on the device, without a host sync: two stable sorts of a few hundred keys per
row). An aggregation ``dst <- src`` is a :class:`Gather`: ``idx`` [B * dst, K] the flat row
of each neighbour in the ``[B * src, H]`` embeddings (the batch offset included; 0 offset
where there is none) and ``w`` [B * dst, K] its weight (``1 / degree`` for a mean, 1 for a
sum, 0 where there is no neighbour), which is the dense incidence matrix row by row, in its
order. Every aggregation's transpose is another table (node <- node its own, node <- tile
with tile <- node, node <- edge with edge <- node), so the gradient of a gather is a gather
of the gradient over ``t_idx`` with weights ``t_w``: no scatter-add, no atomics, and the same
bits on every run.

**More than three** neighbours, edges or tiles on a node (no hex board; the tables hold
three, as the search's kernels do): the row's embeddings are multiplied by NaN, so its
logits and values are NaN and nothing downstream can use them quietly, and
:func:`check_fanin` (the PPO trainer calls it on its first rows) raises with the reason.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from dataclasses import dataclass

import torch
from torch import Tensor

from catanrl.models.rows import Rows

#: ``model.args.message_passing``: the first is the unset value (absent from the spec).
MESSAGE_PASSING = ("dense", "gather", "kernel")
MAXD = 3      # a node's neighbours, edges and tiles (hex boards; graph_kernels.cu's MAXD)
CORNERS = 6   # a tile's corners
#: How ``gather`` writes an aggregation (:data:`FORMULATIONS`); picked by measurement
#: (tools/ppo_update_profile.py --message-passing gather --formulation ...).
FORMULATION = "transpose"


@dataclass
class Gather:
    """One aggregation ``dst <- src`` and its transpose (see the module's docstring)."""

    idx: Tensor    # [B * dst, K] int64 flat rows of the neighbours in [B * src, H]
    w: Tensor      # [B * dst, K] their weights (0: none)
    t_idx: Tensor  # [B * src, K'] the transposed table: the rows of [B * dst, H] a source feeds
    t_w: Tensor    # [B * src, K'] the weights of those entries

    # A dataclass of tensors to catanrl.train.widen._double (the float64 comparison).
    def is_floating_point(self) -> bool:
        return True

    def double(self) -> Gather:
        return dataclasses.replace(self, w=self.w.double(), t_w=self.t_w.double())


@dataclass
class SparseTopology:
    """:class:`catanrl.models.graph.Topology` as neighbour tables (``gather``)."""

    node_valid: Tensor  # [B, N, 1]
    tile_valid: Tensor  # [B, T, 1]
    edge_valid: Tensor  # [B, E, 1]
    node_from_node: Gather  # mean
    node_from_tile: Gather  # mean
    node_from_edge: Gather  # mean
    tile_from_node: Gather  # mean
    edge_from_node: Gather  # mean of the two ends
    edge_ends: Gather       # sum of the two ends
    poison: Tensor      # [B, 1, 1]: 1, or NaN for a row the tables cannot hold


@dataclass
class KernelTopology(SparseTopology):
    """The same tables for ``kernel``: the layers and the road head run the custom operators."""


def _reverse(keys: Tensor, values: Tensor, slots: int, most: int) -> tuple[Tensor, Tensor]:
    """The table of a relation given as incidences: ``keys`` [B, J] the slot each incidence
    belongs to (outside 0..slots-1: none), ``values`` [B, J] what it lists there. Returns
    (table [B, slots, most] of the values in incidence order, 0 past a slot's count; count
    [B, slots] of every incidence of the slot, which may exceed ``most``)."""
    batch, incidences = keys.shape
    keys = torch.where((keys >= 0) & (keys < slots), keys, slots)
    order = torch.argsort(keys, dim=1, stable=True)
    ordered = keys.gather(1, order)
    position = torch.arange(incidences, device=keys.device).expand(batch, -1)
    rank = position - torch.searchsorted(ordered, ordered)  # within its slot's run, in incidence order
    # Column `most` and row `slots` take what does not fit and what belongs nowhere.
    table = keys.new_zeros(batch, (slots + 1) * (most + 1))
    table.scatter_(1, ordered * (most + 1) + rank.clamp_max(most), values.gather(1, order))
    count = keys.new_zeros(batch, slots + 1).scatter_add_(1, keys, torch.ones_like(keys))
    return table.view(batch, slots + 1, most + 1)[:, :slots, :most], count[:, :slots]


def _flat(table: Tensor, per_row: int) -> Tensor:
    """[B, D, K] slots within a row -> [B * D, K] flat rows of [B * per_row, H]."""
    batch = table.shape[0]
    offsets = torch.arange(batch, device=table.device).view(batch, 1, 1) * per_row
    return (table + offsets).reshape(batch * table.shape[1], table.shape[2])


def sparse_topology(rows: Rows, valid: Mapping[str, int], kernel: bool = False) -> SparseTopology:
    """The neighbour tables of a batch of rows: the incidences of
    :func:`catanrl.models.graph.topology`, entry for entry."""
    batch, nodes = rows.nodes.shape[0], rows.nodes.shape[1]
    tiles, edges = rows.tiles.shape[1], rows.edges.shape[1]
    dtype = rows.nodes.dtype
    ends = rows.edge_nodes.round().long()                      # [B, E, 2]
    corners = rows.tile_nodes.round().long()                   # [B, T, 6]
    end_ok = (ends >= 0) & (ends < nodes)
    corner_ok = (corners >= 0) & (corners < nodes)
    edge_ids = torch.arange(edges, device=ends.device).view(1, edges, 1).expand(batch, edges, 2).reshape(batch, -1)
    tile_ids = torch.arange(tiles, device=ends.device).view(1, tiles, 1).expand(batch, tiles, CORNERS)
    tile_ids = tile_ids.reshape(batch, -1)
    both = (end_ok[..., 0] & end_ok[..., 1]).unsqueeze(-1)     # adjacency needs both ends
    # node <- its edges, node <- the other end of each (both in edge order, first end then second),
    # node <- its tiles (in tile order).
    ne, ne_count = _reverse(ends.reshape(batch, -1), edge_ids, nodes, MAXD)
    nn, nn_count = _reverse(torch.where(both, ends, nodes).reshape(batch, -1), ends.flip(-1).reshape(batch, -1),
                            nodes, MAXD)
    nt, nt_count = _reverse(corners.reshape(batch, -1), tile_ids, nodes, MAXD)
    overflow = ((ne_count > MAXD) | (nn_count > MAXD) | (nt_count > MAXD)).any(dim=1)
    poison = torch.where(overflow, float("nan"), 1.0).to(dtype).view(batch, 1, 1)

    slot = torch.arange(MAXD, device=ends.device)

    def node_side(table: Tensor, count: Tensor, per_row: int) -> tuple[Tensor, Tensor, Tensor]:
        mask = (slot < count.unsqueeze(-1)).to(dtype).reshape(batch * nodes, MAXD)
        scale = 1.0 / count.to(dtype).clamp_min(1.0).reshape(batch * nodes, 1)
        return _flat(table, per_row), mask, scale

    nn_i, nn_m, nn_s = node_side(nn, nn_count, nodes)
    nt_i, nt_m, nt_s = node_side(nt, nt_count, tiles)
    ne_i, ne_m, ne_s = node_side(ne, ne_count, edges)
    tn_i = _flat(corners.clamp(0, nodes - 1) * corner_ok, nodes)
    tn_m = corner_ok.to(dtype).reshape(batch * tiles, CORNERS)
    tn_s = 1.0 / tn_m.sum(dim=1, keepdim=True).clamp_min(1.0)
    en_i = _flat(ends.clamp(0, nodes - 1) * end_ok, nodes)
    en_m = end_ok.to(dtype).reshape(batch * edges, 2)
    en_s = 1.0 / en_m.sum(dim=1, keepdim=True).clamp_min(1.0)

    def at(scale: Tensor, index: Tensor) -> Tensor:  # a destination's scale at each entry of its transpose
        return scale.reshape(-1).index_select(0, index.reshape(-1)).view_as(index)

    cls = KernelTopology if kernel else SparseTopology
    return cls(
        node_valid=rows.nodes[..., valid["nodes"]].unsqueeze(-1),
        tile_valid=rows.tiles[..., valid["tiles"]].unsqueeze(-1),
        edge_valid=rows.edges[..., valid["edges"]].unsqueeze(-1),
        # (its own transpose; a copy, because torch.compile does not trace an autograd.Function
        # given one tensor twice)
        node_from_node=Gather(nn_i, nn_m * nn_s, nn_i.clone(), nn_m * at(nn_s, nn_i)),
        node_from_tile=Gather(nt_i, nt_m * nt_s, tn_i, tn_m * at(nt_s, tn_i)),
        node_from_edge=Gather(ne_i, ne_m * ne_s, en_i, en_m * at(ne_s, en_i)),
        tile_from_node=Gather(tn_i, tn_m * tn_s, nt_i, nt_m * at(tn_s, nt_i)),
        edge_from_node=Gather(en_i, en_m * en_s, ne_i, ne_m * at(en_s, ne_i)),
        edge_ends=Gather(en_i, en_m, ne_i, ne_m),
        poison=poison,
    )


def check_fanin(model, obs: Tensor) -> None:
    """Raise if a row of ``obs`` has a node with more than :data:`MAXD` neighbours, edges or
    tiles and ``model`` (any :class:`~catanrl.models.CatanModel`) passes messages over the
    neighbour tables. One host sync: for a trainer's first rows, not for every forward."""
    for trunk in (m for m in model.modules() if getattr(m, "message_passing", "dense") != "dense"):
        topo = sparse_topology(trunk.reader(obs), trunk.valid)
        if bool(torch.isnan(topo.poison).any()):
            raise ValueError(f"model.args.message_passing: {trunk.message_passing} holds at most {MAXD} neighbours, "
                             f"edges and tiles per node, and a row's board has a node with more: train it with "
                             "message_passing: dense")
        return


# ------------------------------------------------------------------ gather: pure PyTorch


def _sum(x: Tensor, idx: Tensor, w: Tensor) -> Tensor:
    """``out[d] = sum_k w[d, k] * x[idx[d, k]]``, a neighbour at a time: [D, K, H] never exists."""
    out = x.index_select(0, idx[:, 0]) * w[:, 0:1]
    for k in range(1, idx.shape[1]):
        out = out + x.index_select(0, idx[:, k]) * w[:, k:k + 1]
    return out


class _GatherSum(torch.autograd.Function):
    """:func:`_sum` whose gradient is the same sum of the gradient over the transposed table."""

    @staticmethod
    def forward(ctx, x, idx, w, t_idx, t_w):
        ctx.save_for_backward(t_idx, t_w)
        return _sum(x, idx, w)

    @staticmethod
    def backward(ctx, grad):
        t_idx, t_w = ctx.saved_tensors
        return _sum(grad, t_idx, t_w), None, None, None, None


def _formulation_transpose(x: Tensor, g: Gather) -> Tensor:
    return _GatherSum.apply(x, g.idx, g.w, g.t_idx, g.t_w)


def _formulation_select(x: Tensor, g: Gather) -> Tensor:
    return _sum(x, g.idx, g.w)


def _formulation_index(x: Tensor, g: Gather) -> Tensor:
    return (x[g.idx] * g.w.unsqueeze(-1)).sum(dim=1)


def _formulation_take(x: Tensor, g: Gather) -> Tensor:
    rows, most = g.idx.shape
    index = g.idx.reshape(-1, 1).expand(-1, x.shape[1])
    return (torch.take_along_dim(x, index, dim=0).view(rows, most, -1) * g.w.unsqueeze(-1)).sum(dim=1)


def _formulation_gather(x: Tensor, g: Gather) -> Tensor:
    rows, most = g.idx.shape
    index = g.idx.reshape(-1, 1).expand(-1, x.shape[1])
    return (torch.gather(x, 0, index).view(rows, most, -1) * g.w.unsqueeze(-1)).sum(dim=1)


#: The candidates: ``transpose`` (an index_select per neighbour, accumulated; the gradient is
#: the same over the transposed table), ``select`` (the same forward, autograd's scatter-add
#: backward), ``index`` (advanced indexing with the flat rows, then a weighted sum over K),
#: ``take`` / ``gather`` (``take_along_dim`` / ``torch.gather`` with the index expanded over H).
FORMULATIONS = {"transpose": _formulation_transpose, "select": _formulation_select, "index": _formulation_index,
                "take": _formulation_take, "gather": _formulation_gather}


def aggregate(x: Tensor, g: Gather) -> Tensor:
    """[B, src, H] -> [B, dst, H]: the weighted sum of each destination's neighbours
    (``torch.bmm(incidence, x)`` of the dense network)."""
    batch, _, hidden = x.shape
    out = FORMULATIONS[FORMULATION](x.reshape(-1, hidden), g)
    return out.view(batch, -1, hidden)


def gather_layer(layer, nodes: Tensor, tiles: Tensor, edges: Tensor, topo: SparseTopology):
    """:meth:`catanrl.models.graph.HeteroLayer.forward` with gathers for its ``bmm``."""
    n = layer.node_norm(nodes)
    t = layer.tile_norm(tiles)
    e = layer.edge_norm(edges)
    node_update = (
        layer.node_self(n)
        + layer.node_from_node(aggregate(n, topo.node_from_node))
        + aggregate(layer.node_from_tile(t), topo.node_from_tile)
        + layer.node_from_edge(aggregate(e, topo.node_from_edge))
    )
    tile_update = layer.tile_self(t) + layer.tile_from_node(aggregate(n, topo.tile_from_node))
    edge_update = layer.edge_self(e) + aggregate(layer.edge_from_node(n), topo.edge_from_node)
    nodes = (nodes + torch.relu(node_update)) * topo.node_valid
    tiles = (tiles + torch.relu(tile_update)) * topo.tile_valid
    edges = (edges + torch.relu(edge_update)) * topo.edge_valid
    return nodes, tiles, edges


# ------------------------------------------------------------------ kernel: custom operators


def _kernels(x: Tensor):
    """The CUDA extension for ``x`` (float32 on CUDA, a width the kernels are built at), or
    None: the operator then runs its PyTorch reference."""
    hidden = x.shape[1]
    if not x.is_cuda or x.dtype != torch.float32 or hidden % 32 or hidden < 32:
        return None
    from catanrl.models.graph_kernels import train_kernels_for

    return train_kernels_for(hidden)



@torch.library.custom_op("catanrl::gather_sum", mutates_args=())
def gather_sum(x: Tensor, idx: Tensor, w: Tensor, t_idx: Tensor, t_w: Tensor) -> Tensor:
    """``out[d] = sum_k w[d, k] * x[idx[d, k]]`` ([S, H] -> [D, H]); ``t_idx`` / ``t_w`` are
    the transposed table, which the gradient is gathered over."""
    K = _kernels(x)
    if K is None:
        return _sum(x, idx, w)
    return K.gather_sum(x.contiguous(), idx.contiguous(), w.contiguous())


@gather_sum.register_fake
def _(x, idx, w, t_idx, t_w):
    return x.new_empty(idx.shape[0], x.shape[1])


def _gather_sum_setup(ctx, inputs, output):
    _, ctx.idx, ctx.w, ctx.t_idx, ctx.t_w = inputs


def _gather_sum_backward(ctx, grad):
    return gather_sum(grad, ctx.t_idx, ctx.t_w, ctx.idx, ctx.w), None, None, None, None


gather_sum.register_autograd(_gather_sum_backward, setup_context=_gather_sum_setup)


@torch.library.custom_op("catanrl::assemble", mutates_args=())
def assemble(n: Tensor, t: Tensor, e: Tensor, nn: Tensor, nt: Tensor, ne: Tensor, tn: Tensor, en: Tensor,
             w_nn: Tensor, w_nt: Tensor, w_ne: Tensor, w_tn: Tensor, w_en: Tensor,
             t_nn: Tensor, t_nt: Tensor, t_ne: Tensor, t_tn: Tensor, t_en: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """A layer's GEMM inputs from the normalized embeddings ``n`` [B*N, H], ``t`` [B*T, H],
    ``e`` [B*E, H]: ``[n | mean of neighbour nodes | of tiles | of edges]`` [B*N, 4H],
    ``[t | mean of corners]`` [B*T, 2H] and ``[e | mean of ends]`` [B*E, 2H]. ``nn`` ... ``en``
    are the five tables' ``idx``, ``w_*`` their weights and ``t_*`` their transposes' weights
    (``t_nt`` lies on ``tn``'s entries, ``t_tn`` on ``nt``'s, ``t_ne`` on ``en``'s, ``t_en`` on
    ``ne``'s), read by the gradient alone."""
    K = _kernels(n)
    if K is None:
        return (torch.cat((n, _sum(n, nn, w_nn), _sum(t, nt, w_nt), _sum(e, ne, w_ne)), dim=1),
                torch.cat((t, _sum(n, tn, w_tn)), dim=1), torch.cat((e, _sum(n, en, w_en)), dim=1))
    c = lambda x: x.contiguous()
    return tuple(K.assemble(c(n), c(t), c(e), c(nn), c(nt), c(ne), c(tn), c(en),
                            c(w_nn), c(w_nt), c(w_ne), c(w_tn), c(w_en)))


@assemble.register_fake
def _(n, t, e, nn, nt, ne, tn, en, w_nn, w_nt, w_ne, w_tn, w_en, t_nn, t_nt, t_ne, t_tn, t_en):
    hidden = n.shape[1]
    return (n.new_empty(n.shape[0], 4 * hidden), n.new_empty(t.shape[0], 2 * hidden),
            n.new_empty(e.shape[0], 2 * hidden))


@torch.library.custom_op("catanrl::assemble_backward", mutates_args=())
def assemble_backward(gn: Tensor, gt: Tensor, ge: Tensor, nn: Tensor, nt: Tensor, ne: Tensor, tn: Tensor,
                      en: Tensor, t_nn: Tensor, t_nt: Tensor, t_ne: Tensor, t_tn: Tensor, t_en: Tensor
                      ) -> tuple[Tensor, Tensor, Tensor]:
    """:func:`assemble`'s gradient: from the gradients of its three outputs ([B*N, 4H],
    [B*T, 2H], [B*E, 2H]) those of ``n``, ``t`` and ``e``, each a sum of its own columns and
    of gathers over the transposed tables."""
    hidden = gn.shape[1] // 4
    K = _kernels(gn.narrow(1, 0, hidden))
    if K is None:
        h = hidden
        return (gn[:, :h] + _sum(gn[:, h:2 * h], nn, t_nn) + _sum(gt[:, h:], nt, t_tn) + _sum(ge[:, h:], ne, t_en),
                gt[:, :h] + _sum(gn[:, 2 * h:3 * h], tn, t_nt),
                ge[:, :h] + _sum(gn[:, 3 * h:], en, t_ne))
    c = lambda x: x.contiguous()
    return tuple(K.assemble_backward(c(gn), c(gt), c(ge), c(nn), c(nt), c(ne), c(tn), c(en),
                                     c(t_nn), c(t_nt), c(t_ne), c(t_tn), c(t_en)))


@assemble_backward.register_fake
def _(gn, gt, ge, nn, nt, ne, tn, en, t_nn, t_nt, t_ne, t_tn, t_en):
    hidden = gn.shape[1] // 4
    return (gn.new_empty(gn.shape[0], hidden), gn.new_empty(gt.shape[0], hidden), gn.new_empty(ge.shape[0], hidden))


def _assemble_setup(ctx, inputs, output):
    ctx.tables = inputs[3:8]
    ctx.transposed = inputs[13:18]


def _assemble_backward(ctx, gn, gt, ge):
    grads = assemble_backward(gn, gt, ge, *ctx.tables, *ctx.transposed)
    return (*grads, *([None] * 15))


assemble.register_autograd(_assemble_backward, setup_context=_assemble_setup)


def kernel_sum(x: Tensor, g: Gather) -> Tensor:
    """[B, src, H] -> [B, dst, H] through :func:`gather_sum` (the road head's sum of both ends)."""
    batch, _, hidden = x.shape
    return gather_sum(x.reshape(-1, hidden), g.idx, g.w, g.t_idx, g.t_w).view(batch, -1, hidden)


def kernel_layer(layer, nodes: Tensor, tiles: Tensor, edges: Tensor, topo: SparseTopology):
    """:meth:`catanrl.models.graph.HeteroLayer.forward` as the search's kernels run it: every
    message weight after its mean, one stacked GEMM per entity type on :func:`assemble`'s
    inputs."""
    batch, _, hidden = nodes.shape
    n = layer.node_norm(nodes).reshape(-1, hidden)
    t = layer.tile_norm(tiles).reshape(-1, hidden)
    e = layer.edge_norm(edges).reshape(-1, hidden)
    nn, nt, ne, tn, en = (topo.node_from_node, topo.node_from_tile, topo.node_from_edge, topo.tile_from_node,
                          topo.edge_from_node)
    xn, xt, xe = assemble(n, t, e, nn.idx, nt.idx, ne.idx, tn.idx, en.idx, nn.w, nt.w, ne.w, tn.w, en.w,
                          nn.t_w, nt.t_w, ne.t_w, tn.t_w, en.t_w)
    linear = torch.nn.functional.linear
    node_update = linear(xn, torch.cat((layer.node_self.weight, layer.node_from_node.weight,
                                        layer.node_from_tile.weight, layer.node_from_edge.weight), dim=1),
                         layer.node_self.bias)
    tile_update = linear(xt, torch.cat((layer.tile_self.weight, layer.tile_from_node.weight), dim=1),
                         layer.tile_self.bias)
    edge_update = linear(xe, torch.cat((layer.edge_self.weight, layer.edge_from_node.weight), dim=1),
                         layer.edge_self.bias)
    nodes = (nodes + torch.relu(node_update).view(batch, -1, hidden)) * topo.node_valid
    tiles = (tiles + torch.relu(tile_update).view(batch, -1, hidden)) * topo.tile_valid
    edges = (edges + torch.relu(edge_update).view(batch, -1, hidden)) * topo.edge_valid
    return nodes, tiles, edges

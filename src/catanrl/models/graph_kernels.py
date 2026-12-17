"""The shared-trunk graph network's forward on custom CUDA kernels (inference only).

:class:`FusedGraph` computes what :class:`~catanrl.models.GraphModel` computes (masked
logits and ``sigmoid(value logits) * present``) from the same weights, restructured for a
GPU running small batches of whole boards:

* the row reader's feature remapping is folded into the first projections' weights, so
  the raw blocks are read once (the topology kernel copies them contiguous); the dice
  input's features (``obs.dice_state``), when the rows have them, are two small GEMMs
  of their own beside the global and the tile projections;
* the dense per-row incidence matrices become neighbour lists (a hex board's node has at
  most three neighbours, edges and tiles; a tile six corners) and each aggregation a
  gather; since the message weights are linear, each is applied after its mean, and a
  layer's four node inputs (self, nodes, tiles, edges) are one GEMM with stacked weights;
* LayerNorm, the residual, the padding mask and the neighbour means are one kernel each
  per layer for all three entity types; the matrix products stay in cuBLAS (``torch.mm``,
  whose bias-free GEMMs run about twice as fast here as ``addmm``'s at these shapes);
* the one- and two-output head layers (settlement, city, road, robber) are warp dot
  products in the kernel that assembles the logits.

On a GTX 1080, 64 search rows of a base board take 1.31 ms against 3.24 ms for the
PyTorch module (both CUDA graphs). The outputs differ from the module's in the last bits
(summation order: logits within 1e-3 at a scale of 1e3, values within 1e-6), so an agent
using the kernels keys them (``MctsParams.kernels``). Built on first use with
``torch.utils.cpp_extension`` (nvcc on PATH; cached under ``~/.cache/torch_extensions``).

The trunk's width is a constant of the build (a warp lane holds hidden / 32 units), its depth
and the heads' widths are not: :func:`kernels` is the extension at hidden 96 (graph-s) and
:func:`kernels_for` one of its own per other width, from the same source (graph-m's 192:
``catanrl_graph_kernels_h192``), each built on first use and cached beside the others. On an
RTX 2070 Super a 512-row forward of graph-m (hidden 192, four layers) takes 33.9 ms on the
PyTorch module, 20.2 ms on :class:`FusedGraph` and 10.3 ms on :class:`FusedGraph16` (CUDA
graphs; graph-s on :class:`FusedGraph16`: 4.3 ms), within the bounds above of the module
(``tests/test_graph_kernels.py``, ``tools/kernels_check.py``).

:class:`FusedGraph16` runs the same forward with its large GEMMs in half precision, for
self-play search (``train.kernels: fused16``) and for an MCTS agent whose spec says
``kernels=fused16``: its outputs are within half's rounding of these, not their bits, so
that agent has a key of its own, and an agent with ``kernels=fused`` (the stored records,
the deployed search) stays on :class:`FusedGraph`.

A seat-set network (model class ``seat``) runs on :mod:`catanrl.models.seat_kernels`
(``FusedSeat`` / ``FusedSeat16``): these kernels for the board and the heads, with kernels of
its own for the seats. :func:`fused_forward` picks the class.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F

#: The trunk width ``graph_kernels.cu`` is written at (graph-s): :func:`kernels`' build.
HIDDEN = 96
_KERNELS: dict[int, object] = {}


def kernels():
    """The compiled extension at hidden 96 (built on first use, then cached by torch)."""
    return _build(HIDDEN)


def kernels_for(hidden: int):
    """The compiled extension for a trunk of ``hidden`` units: :func:`kernels` at 96, and a build
    of its own per other width (the same source with the width defined; built on first use,
    then cached by torch under its own name). A warp lane holds hidden / 32 units, so the
    width is a multiple of 32."""
    if hidden == HIDDEN:
        return kernels()
    if hidden < 32 or hidden % 32:
        raise ValueError(f"the graph kernels are built for a hidden that is a multiple of 32, not {hidden}")
    return _build(hidden)


def _build(hidden: int):
    if hidden not in _KERNELS:
        from torch.utils.cpp_extension import load

        source = Path(__file__).with_name("graph_kernels.cu")
        # Hidden 96 keeps the name and the flags it was always built with: the source's own width.
        name, flags = "catanrl_graph_kernels", ["-O3"]
        if hidden != HIDDEN:
            name, flags = f"{name}_h{hidden}", [*flags, f"-DCATANRL_HPL={hidden // 32}"]
        try:
            _KERNELS[hidden] = load(name=name, sources=[str(source)], extra_cuda_cflags=flags, verbose=False)
        except (OSError, RuntimeError) as error:
            raise RuntimeError(f"could not build the graph kernels ({error}); they need nvcc on PATH "
                               "(or play with kernels=torch)") from error
    return _KERNELS[hidden]


def _fold(weight: torch.Tensor, index: torch.Tensor, raw_width: int) -> torch.Tensor:
    """A weight on canonical features (the raw block padded with a zero column, then
    ``index_select``-ed) as a weight on the raw block: [out, raw_width]."""
    out = weight.new_zeros(weight.shape[0], raw_width + 1)
    out.index_add_(1, index, weight)
    return out[:, :raw_width]


def fused_forward(model, kernels: str = "fused"):
    """The fused forward of ``model`` for ``kernels`` (``fused`` or ``fused16``), by its class:
    :class:`FusedGraph` / :class:`FusedGraph16`, or for a seat-set network (model class
    ``seat``) :class:`~catanrl.models.seat_kernels.FusedSeat` / ``FusedSeat16``. Each refuses
    what it does not run."""
    half = kernels == "fused16"
    if kernels == "fast16":  # a PPO rollout's own (train.luck_kernels, train.rollout_kernels)
        from catanrl.models.graph_fast import FastGraph16

        return FastGraph16(model)
    if getattr(model, "spec", {}).get("class") == "seat":
        from catanrl.models.seat_kernels import FusedSeat, FusedSeat16

        return (FusedSeat16 if half else FusedSeat)(model)
    return (FusedGraph16 if half else FusedGraph)(model)


_TRAIN_KERNELS: dict[int, object] = {}


def train_kernels_for(hidden: int):
    """The compiled training kernels (``graph_train_kernels.cu``: the gathers of
    ``model.args.message_passing: kernel`` and their backward, :mod:`catanrl.models.graph_sparse`)
    for a trunk of ``hidden`` units, a multiple of 32: an extension of its own per width, built
    on first use and cached by torch like :func:`kernels_for`'s, which it leaves untouched."""
    if hidden < 32 or hidden % 32:
        raise ValueError(f"the graph kernels are built for a hidden that is a multiple of 32, not {hidden}")
    if hidden not in _TRAIN_KERNELS:
        from torch.utils.cpp_extension import load

        source = Path(__file__).with_name("graph_train_kernels.cu")
        try:
            _TRAIN_KERNELS[hidden] = load(name=f"catanrl_graph_train_kernels_h{hidden}", sources=[str(source)],
                                          extra_cuda_cflags=["-O3", f"-DCATANRL_HPL={hidden // 32}"], verbose=False)
        except (OSError, RuntimeError) as error:
            raise RuntimeError(f"could not build the graph training kernels ({error}); they need nvcc on PATH "
                               "(or train with model.args.message_passing: gather)") from error
    return _TRAIN_KERNELS[hidden]


class FusedGraph:
    """The forward of a shared-trunk :class:`~catanrl.models.GraphModel` (no aux head,
    hidden a multiple of 32, :func:`kernels_for`; an outcome head, ``model.args.outcome``, and a soft policy head,
    ``model.args.soft_policy``, are training only and are left out: the
    kernels read the trunk, the policy head and the value head, so the logits and values are
    those of the same weights without them) on a CUDA device: ``forward(obs)`` is (logits, values, overflow), the last
    a [1] int32 tensor set when a node has more than three neighbours, edges or tiles (a
    board the neighbour lists cannot hold; :class:`~catanrl.search.evaluator.BatchEvaluator`
    raises on it)."""

    def __init__(self, model) -> None:
        if getattr(model, "spec", {}).get("class") == "seat":
            raise ValueError("FusedGraph runs the graph class's networks: a seat-set network (model class seat) "
                             "runs on catanrl.models.seat_kernels.FusedSeat (graph_kernels.fused_forward picks)")
        if getattr(model, "spec", {}).get("class") != "graph" or not getattr(model, "shared", False) or model.aux:
            raise ValueError("kernels=fused runs shared-trunk graph networks without an aux head (model.args.aux; "
                             "an outcome head and a soft policy head are accepted: no kernel runs them)")
        trunk = model.backbone
        K = self.K = kernels_for(trunk.hidden)
        if trunk.hidden != K.hidden:
            raise ValueError(f"the graph kernels are built for hidden {K.hidden}, not {trunk.hidden}")
        reader = trunk.reader
        d = lambda t: t.detach()
        c = lambda t: t.detach().contiguous()
        idx = {b: getattr(reader, f"index_{b}") for b in reader.widths}
        raw = {b: reader.spans[b][1][-1] for b in reader.widths}
        canon = reader.widths
        sp = self.spans = reader.spans
        self.P, self.H = reader.num_players, trunk.hidden
        self.N, self.T, self.E = sp["nodes"][1][0], sp["tiles"][1][0], sp["edges"][1][0]
        valid = {b: int(idx[b][trunk.valid[b]]) for b in ("nodes", "tiles", "edges")}
        self.present = int(idx["players"][trunk.present])
        self.layout = [self.N, self.T, self.E, sp["nodes"][0], sp["tiles"][0], sp["edges"][0],
                       raw["nodes"], raw["tiles"], raw["edges"], valid["nodes"], valid["tiles"], valid["edges"],
                       sp["edge_nodes"][0], sp["tile_nodes"][0]]
        # The global projection reads [global | players] (adjacent in the row).
        if sp["players"][0] != sp["global"][0] + raw["global"]:
            raise ValueError("the kernels expect the players block right after the global block")
        wg = d(trunk.global_projection.weight)
        G, Fp = trunk.plain_globals, canon["players"]
        # The dice input (obs.dice_state) ends the global block and each tile's features, in the
        # raw row as in the canonical order. Its weights stay GEMMs of their own, added to the
        # plain projections' pre-activations, and the plain GEMMs read exactly the plain columns:
        # a network warm-started with zero dice weights (init_from.zero_new_inputs) then runs
        # its source's GEMMs on its source's inputs and adds exact zeros.
        self.dice = trunk.dice_projection is not None
        plain = {b: raw[b] for b in raw}
        if self.dice:
            for b, n in (("global", G), ("tiles", trunk.plain_tiles)):
                plain[b] = int((idx[b][:n] < raw[b]).sum())
                if int(idx[b][:n][idx[b][:n] < raw[b]].max()) >= plain[b]:
                    raise ValueError(f"the kernels expect the dice inputs at the end of the raw {b} features")
        self.plain = plain
        parts = [_fold(wg[:, :G], idx["global"][:G], raw["global"])[:, : plain["global"]]]
        parts += [_fold(wg[:, G + k * Fp: G + (k + 1) * Fp], idx["players"], raw["players"]) for k in range(self.P)]
        self.g_span = (sp["global"][0], sp["global"][0] + raw["global"] + self.P * raw["players"])
        self.wgT, self.bg = c(torch.cat(parts, dim=1).T), d(trunk.global_projection.bias)
        if self.dice:
            fold = lambda lin, b, n: c(_fold(d(lin.weight), idx[b][n:], raw[b])[:, plain[b]:].T)
            self.g_dice = fold(trunk.dice_projection, "global", G)
            self.t_dice = fold(trunk.tile_dice_projection, "tiles", trunk.plain_tiles)
        wp = d(trunk.player_projection.weight)
        self.wp = _fold(wp[:, :Fp], idx["players"], raw["players"])
        self.bp = d(trunk.player_projection.bias) + wp[:, Fp:].T[: self.P]  # the slot one-hot, per slot
        self.proj, wig, bi = {}, [], []
        for b in ("nodes", "tiles", "edges"):
            lin, inj = getattr(trunk, f"{b[:-1]}_projection"), getattr(trunk, f"{b[:-1]}_injection")
            wi = d(inj[0].weight)
            wig.append(wi[:, self.H:])
            bi.append(d(inj[0].bias))
            self.proj[b] = {"wT": c(_fold(d(lin.weight), idx[b][: lin.weight.shape[1]], raw[b])[:, : plain[b]].T),
                            "b": d(lin.bias),
                            "wiT": c(wi[:, : self.H].T), "ln": (d(inj[1].weight), d(inj[1].bias), inj[1].eps)}
        self.wigT, self.bi = c(torch.cat(wig).T), torch.cat(bi)
        self.layers = []
        for layer in trunk.layers:
            w = lambda m: d(m.weight)
            self.layers.append({
                "ln": {k: (d(getattr(layer, f"{k}_norm").weight), d(getattr(layer, f"{k}_norm").bias),
                           getattr(layer, f"{k}_norm").eps) for k in ("node", "tile", "edge")},
                # node update = [n | mean of neighbour nodes | of tiles | of edges] @ stacked W
                "wnT": c(torch.cat([w(layer.node_self), w(layer.node_from_node), w(layer.node_from_tile),
                                    w(layer.node_from_edge)], dim=1).T), "bn": d(layer.node_self.bias),
                "wtT": c(torch.cat([w(layer.tile_self), w(layer.tile_from_node)], dim=1).T),
                "bt": d(layer.tile_self.bias),
                "weT": c(torch.cat([w(layer.edge_self), w(layer.edge_from_node)], dim=1).T),
                "be": d(layer.edge_self.bias),
            })
        self._head_weights(model)

    def _head_weights(self, model) -> None:
        """The policy and value heads' weights (those of every graph-headed class)."""
        policy, value = model.policy_head, model.value_head
        d = lambda t: t.detach()
        c = lambda t: t.detach().contiguous()
        sp, raw = self.spans, self.spans["players"][1][-1]
        lin = lambda m: (c(m.weight.T), d(m.bias))
        self.other = [lin(policy.other[i]) for i in (0, 2, 4)]
        self.sc1 = (c(torch.cat([policy.settlement[0].weight, policy.city[0].weight]).T),
                    torch.cat([policy.settlement[0].bias, policy.city[0].bias]).detach())
        self.sc_out = (c(policy.settlement[2].weight[0]), c(policy.city[2].weight[0]),
                       torch.cat([policy.settlement[2].bias, policy.city[2].bias]).detach())
        self.road = [lin(policy.road[i]) for i in (0, 2)]
        self.road_out = (c(policy.road[4].weight[0]), c(policy.road[4].bias))
        self.rt = lin(policy.robber_tile)
        self.rvT = c(policy.robber_victim.weight.T)
        self.robber_out = (c(policy.robber_output.weight[0]), c(policy.robber_output.bias))
        self.nobody, self.robber_slots = d(policy.nobody), policy.robber_slots
        self.value = [lin(value.mlp[i]) for i in (0, 2, 4)]
        self.vP = value.num_players
        self.alayout = [model.mask_offset, model.num_actions, policy.num_globals, self.N, self.T, self.E,
                        self.robber_slots, policy.robber_tile.weight.shape[0], self.vP,
                        sp["players"][0], raw, self.present]

    @staticmethod
    def _mlp(x: torch.Tensor, layers) -> torch.Tensor:
        for i, (wT, b) in enumerate(layers):
            x = torch.addmm(b, x, wT)
            if i < len(layers) - 1:
                x = torch.relu_(x)
        return x

    def _first(self, obs: torch.Tensor, xn: torch.Tensor, xt: torch.Tensor, xe: torch.Tensor):
        """The first projections (float32 in both precisions): the global state after its relu,
        and each entity type's projection through its injection's own weights."""
        pre = [torch.addmm(self.proj[b]["b"], r, self.proj[b]["wT"]) for b, r in (("nodes", xn), ("edges", xe))]
        if not self.dice:
            glob = torch.addmm(self.bg, obs[:, self.g_span[0]: self.g_span[1]], self.wgT)
            tiles = torch.addmm(self.proj["tiles"]["b"], xt, self.proj["tiles"]["wT"])
        else:
            g0, g1 = self.g_span[0], self.g_span[0] + self.plain["global"]  # the plain global features
            p0 = self.spans["players"][0]
            glob = torch.addmm(self.bg, torch.cat((obs[:, g0:g1], obs[:, p0: self.g_span[1]]), dim=1), self.wgT)
            glob.add_(torch.mm(obs[:, g1:p0], self.g_dice))
            n = self.plain["tiles"]
            tiles = torch.addmm(self.proj["tiles"]["b"], xt[:, :n].contiguous(), self.proj["tiles"]["wT"])
            tiles.add_(torch.mm(xt[:, n:].contiguous(), self.t_dice))
        us = [torch.mm(torch.relu_(x), self.proj[b]["wiT"])
              for b, x in (("nodes", pre[0]), ("tiles", tiles), ("edges", pre[1]))]
        return torch.relu_(glob), us

    def refresh(self, model) -> None:
        """Fold ``model``'s weights of this moment again, in place of the copies made when this
        was built (a trainer's weights move at every update; most of what the kernels read are
        copies: transposed, stacked, folded or rounded). No kernel is built: the extension is
        :func:`kernels_for`'s cached one, and the folding is some hundred small tensor
        operations on the device (tools/luck_rows_bench.py times it)."""
        self.__init__(model)

    @torch.inference_mode()
    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        obs = obs.float().contiguous()
        nodes, tiles, edges, pooled, en, enc, overflow = self._trunk(obs)
        logits, values = self._heads(obs, nodes, tiles, edges, pooled, None, en, enc)
        return logits, values, overflow

    @torch.inference_mode()
    def value_only(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(values, overflow) without the policy head: the trunk, the pooling and the value head
        (:meth:`_values`). The values are :meth:`forward`'s up to the last bits (the sigmoid
        is torch's here, the assembling kernel's there)."""
        obs = obs.float().contiguous()
        _, _, _, pooled, _, _, overflow = self._trunk(obs)
        return self._values(obs, pooled), overflow

    def _values(self, obs: torch.Tensor, pooled: torch.Tensor) -> torch.Tensor:
        """The value head alone, as the assembling kernel finishes it: ``present x
        sigmoid(value logit + prior)`` per slot, the prior ``-log(max(seats, 2) - 1)``."""
        B = obs.shape[0]
        players = self._players(obs)
        vin = torch.cat((pooled.unsqueeze(1).expand(-1, self.vP, -1), players[:, : self.vP]), -1)
        vl = self._mlp(vin.reshape(B * self.vP, -1), self.value).reshape(B, self.vP)
        start, width = self.spans["players"][0], self.spans["players"][1][-1]
        present = obs[:, start: start + self.vP * width].reshape(B, self.vP, width)[..., self.present]
        prior = -torch.log(present.sum(dim=1, keepdim=True).clamp_min(2.0) - 1.0)
        return present * torch.sigmoid(vl + prior)

    def _trunk(self, obs: torch.Tensor):
        """The trunk on float32 contiguous rows: the final embeddings (nodes, tiles, edges), the
        pooled state, the edges' end lists (the road head's) and the topology's overflow flag."""
        K = self.K
        B, H, N, T, E = obs.shape[0], self.H, self.N, self.T, self.E
        (xn, xt, xe, vn, vt, ve, nn, nnc, ne, nec, nt, ntc, tn, tnc, en, enc, overflow) = K.topo(obs, self.layout)
        glob, us = self._first(obs, xn, xt, xe)
        gb = torch.addmm(self.bi, glob, self.wigT)  # each type's injection: the glob part, bias in
        types = ("nodes", "tiles", "edges")
        x = [obs.new_empty(B * n, H) for n in (N, T, E)]
        XN, XT, XE = obs.new_empty(B * N, 4 * H), obs.new_empty(B * T, 2 * H), obs.new_empty(B * E, 2 * H)
        Z, zs = [XN, XT, XE], [4 * H, 2 * H, 2 * H]
        valid, per_row = [vn, vt, ve], [N, T, E]
        names = ("node", "tile", "edge")

        def norms(i):
            ln = [self.layers[i]["ln"][k] for k in names]
            return [a[0] for a in ln], [a[1] for a in ln], [a[2] for a in ln]

        # Injection, then layer 0's LayerNorm into the first H columns of each GEMM input.
        K.entities(x, us, [None] * 3, [gb.narrow(1, k * H, H) for k in range(3)], [3 * H] * 3,
                   [self.proj[b]["ln"][0] for b in types], [self.proj[b]["ln"][1] for b in types],
                   [self.proj[b]["ln"][2] for b in types], valid, Z, zs, *norms(0), per_row)
        for i, L in enumerate(self.layers):
            # Neighbour means of the normalized embeddings into the inputs' other columns.
            K.gathers([XN, XT, XE, XN, XN], [4 * H, 2 * H, 2 * H, 4 * H, 4 * H], [N, T, E, N, N],
                      [XN.narrow(1, H, H), XN.narrow(1, 2 * H, H), XN.narrow(1, 3 * H, H), XT.narrow(1, H, H),
                       XE.narrow(1, H, H)], [4 * H, 4 * H, 4 * H, 2 * H, 2 * H], [N, N, N, T, E],
                      [nn, nt, ne, tn, en], [nnc, ntc, nec, tnc, enc], [1] * 5)
            u = [torch.mm(XN, L["wnT"]), torch.mm(XT, L["wtT"]), torch.mm(XE, L["weT"])]
            last = i == len(self.layers) - 1
            g, bt, eps = ([None] * 3, [None] * 3, [0.0] * 3) if last else norms(i + 1)
            K.entities(x, u, [L["bn"], L["bt"], L["be"]], [None] * 3, [0] * 3, [None] * 3, [None] * 3, [0.0] * 3,
                       valid, [None] * 3 if last else Z, zs, g, bt, eps, per_row)
        nodes, tiles, edges = x
        pooled = K.pool(nodes, tiles, edges, vn, vt, ve, glob, N, T, E)
        return nodes, tiles, edges, pooled, en, enc, overflow

    def _players(self, obs: torch.Tensor) -> torch.Tensor:
        """The seat embeddings the heads read, [B, P, H]: the player projection of each slot."""
        B = obs.shape[0]
        players_raw = obs[:, self.spans["players"][0]: self.spans["players"][0] + self.P * self.spans["players"][1][1]]
        players_raw = players_raw.reshape(B, self.P, -1)
        present = players_raw[..., self.present]
        return torch.relu(F.linear(players_raw, self.wp) + self.bp) * present.unsqueeze(-1)

    def _heads(self, obs, nodes, tiles, edges, pooled, players, en, enc) -> tuple[torch.Tensor, torch.Tensor]:
        """(logits, values) from the final embeddings (float32). ``players``: the seat embeddings
        [B, P, width], or None for :meth:`_players`' (computed where the forward always did)."""
        K = self.K
        B, H, N, E = obs.shape[0], self.H, self.N, self.E
        other = self._mlp(pooled, self.other)
        sch = torch.relu_(torch.addmm(self.sc1[1], nodes, self.sc1[0]))
        XR = obs.new_empty(B * E, 2 * H)  # the road head's input: [edge | sum of its two ends]
        XR[:, :H].copy_(edges)
        K.gathers([nodes], [H], [N], [XR.narrow(1, H, H)], [2 * H], [E], [en], [enc], [0])
        roadh = torch.relu_(self._mlp(XR, self.road))
        rt = torch.addmm(self.rt[1], tiles, self.rt[0])
        if players is None:
            players = self._players(obs)
        victims = torch.cat((self.nobody.expand(B, 1, -1), players[:, 1: self.robber_slots]), 1)
        rv = torch.matmul(victims, self.rvT).contiguous()
        vin = torch.cat((pooled.unsqueeze(1).expand(-1, self.vP, -1), players[:, : self.vP]), -1)
        vl = self._mlp(vin.reshape(B * self.vP, -1), self.value)
        logits, values = K.assemble(obs, self.alayout, other.contiguous(), sch, *self.sc_out, roadh, *self.road_out,
                                    rt, rv, *self.robber_out, vl)
        return logits, values



class FusedGraph16(FusedGraph):
    """:class:`FusedGraph` with its large GEMMs in half precision (cuBLAS's tensor-core
    kernels), for self-play search and ``kernels=fused16`` agents: float32 logits and values in the same conventions, within
    rounding of :class:`FusedGraph`'s. On 26,000 self-play rows each of two base-2p networks
    (logits reaching 290 and 1,090): mean KL of the masked policies 1.6e-6 and 3.8e-6, the
    same best action on 99.98% and 99.97% of rows, legal logits within 0.09 and 0.49, values
    within 1.5e-3 and 1e-3. On an RTX 2070 Super beside a training run a row of 512 takes
    about 16 us against 25 (CUDA graphs; the graph's replay alone 12 against 21). The weights
    are the float32 ones, rounded when this is built.

    Half are the layers' GEMMs (their inputs, the LayerNorm outputs and neighbour means, are
    of order 1 to 10, and their outputs, the updates, of order 100) and the settlement, city,
    road and robber heads' hidden layers (hidden units up to about 1e3). Float32 are:

    * the residual stream: it carries every layer's sum, so its rounding would add up, and the
      pooled state and the value head read it;
    * LayerNorm's mean and variance, the neighbour means, the pooling and each head's last
      dot product (sums of many terms, some cancelling), in the kernels;
    * the logits, their masks and the values' sigmoid: a logit near 1e3 has a half spacing of
      0.5, and the masks' -1e9 is past half's range;
    * what runs once per row (the global projection, the injections' global part, the
      ``other`` head, the players and the value head) and the first projections of the raw
      features with their injection GEMMs (in half they would add as much error as two more
      layers to save a twentieth of the forward).

    A half cannot hold more than 65504 (the networks above stay under 1,100). The kernels flag
    (bit 2 of ``overflow``; bit 1 is the topology's) any half that is not finite, read from a
    GEMM or written by them, and any legal logit or value that is not: such a forward is not
    to be used, and :meth:`exact` is the float32 one (BatchEvaluator runs it for that batch).
    """

    def __init__(self, model) -> None:
        super().__init__(model)
        self._halves()

    def _halves(self) -> None:
        """The half GEMMs' weights, rounded from the float32 ones."""
        h = lambda t: t.half()
        self.layers16 = [{k: h(L[k]) for k in ("wnT", "wtT", "weT")} for L in self.layers]
        pair = lambda layer: (h(layer[0]), h(layer[1]))
        self.sc1h, self.roadh, self.rth = pair(self.sc1), [pair(layer) for layer in self.road], pair(self.rt)

    def exact(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The float32 forward (:class:`FusedGraph`'s) of the same weights."""
        return super().forward(obs)

    @torch.inference_mode()
    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        obs = obs.float().contiguous()
        nodes, tiles, XR, pooled, en, enc, overflow = self._trunk16(obs)
        logits, values = self._heads16(obs, nodes, tiles, XR, pooled, None, en, enc, overflow)
        return logits, values, overflow

    @torch.inference_mode()
    def value_only(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(values, overflow) without the policy head, on the half trunk: the last layer writes
        no half embeddings for the heads, and the pooling and the value head are float32 as in
        :meth:`forward`. ``overflow`` flags a half GEMM's output that is not finite; a value
        that is not is the caller's to check (:meth:`forward`'s assembling kernel is not run)."""
        obs = obs.float().contiguous()
        _, _, _, pooled, _, _, overflow = self._trunk16(obs, heads=False)
        return self._values(obs, pooled), overflow

    def exact_value_only(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The float32 :meth:`value_only` (:class:`FusedGraph`'s) of the same weights."""
        return super().value_only(obs)

    def _trunk16(self, obs: torch.Tensor, heads: bool = True):
        """The trunk with its layers' GEMMs in half, on float32 contiguous rows: the heads' half
        inputs (the nodes, the tiles and the road head's [edge | ...]; None without ``heads``),
        the pooled state (float32), the edges' end lists and the overflow flag."""
        K = self.K
        B, H, N, T, E = obs.shape[0], self.H, self.N, self.T, self.E
        (xn, xt, xe, vn, vt, ve, nn, nnc, ne, nec, nt, ntc, tn, tnc, en, enc, overflow) = K.topo(obs, self.layout)
        glob, us = self._first(obs, xn, xt, xe)
        gb = torch.addmm(self.bi, glob, self.wigT)
        types = ("nodes", "tiles", "edges")
        x = [obs.new_empty(B * n, H) for n in (N, T, E)]
        half = lambda *shape: torch.empty(*shape, dtype=torch.half, device=obs.device)
        XN, XT, XE = half(B * N, 4 * H), half(B * T, 2 * H), half(B * E, 2 * H)
        Z, zs = [XN, XT, XE], [4 * H, 2 * H, 2 * H]
        valid, per_row = [vn, vt, ve], [N, T, E]
        names = ("node", "tile", "edge")
        none = [None] * 3

        def norms(i):
            ln = [self.layers[i]["ln"][k] for k in names]
            return [a[0] for a in ln], [a[1] for a in ln], [a[2] for a in ln]

        K.entities16(x, none, us, none, [gb.narrow(1, k * H, H) for k in range(3)], [3 * H] * 3,
                     [self.proj[b]["ln"][0] for b in types], [self.proj[b]["ln"][1] for b in types],
                     [self.proj[b]["ln"][2] for b in types], valid, Z, zs, *norms(0), per_row, overflow)
        # The heads' half inputs, written by the last layer: the nodes, the tiles and the road
        # head's [edge | sum of its two ends].
        nodes, tiles, XR = (half(B * N, H), half(B * T, H), half(B * E, 2 * H)) if heads else none
        for i, (L, L16) in enumerate(zip(self.layers, self.layers16)):
            K.gathers16([XN, XT, XE, XN, XN], [4 * H, 2 * H, 2 * H, 4 * H, 4 * H], [N, T, E, N, N],
                        [XN.narrow(1, H, H), XN.narrow(1, 2 * H, H), XN.narrow(1, 3 * H, H), XT.narrow(1, H, H),
                         XE.narrow(1, H, H)], [4 * H, 4 * H, 4 * H, 2 * H, 2 * H], [N, N, N, T, E],
                        [nn, nt, ne, tn, en], [nnc, ntc, nec, tnc, enc], [1] * 5, overflow)
            u = [torch.mm(XN, L16["wnT"]), torch.mm(XT, L16["wtT"]), torch.mm(XE, L16["weT"])]
            bias = [L["bn"], L["bt"], L["be"]]
            if i < len(self.layers) - 1:
                K.entities16(x, u, none, bias, none, [0] * 3, none, none, [0.0] * 3, valid, Z, zs, *norms(i + 1),
                             per_row, overflow)
            else:
                K.entities16(x, u, none, bias, none, [0] * 3, none, none, [0.0] * 3, valid, [nodes, tiles, XR],
                             [H, H, 2 * H], none, none, [0.0] * 3, per_row, overflow)
        pooled = K.pool(*x, vn, vt, ve, glob, N, T, E)
        return nodes, tiles, XR, pooled, en, enc, overflow

    def _heads16(self, obs, nodes, tiles, XR, pooled, players, en, enc, overflow) -> tuple[torch.Tensor, torch.Tensor]:
        """:meth:`_heads` on the half embeddings the last layer wrote: the nodes, the tiles and
        the road head's input with its edge half filled (the ends' sum is gathered here)."""
        K = self.K
        B, H, N, E = obs.shape[0], self.H, self.N, self.E
        other = self._mlp(pooled, self.other)
        sch = torch.addmm(self.sc1h[1], nodes, self.sc1h[0])  # the hidden layers' relus: in assemble16
        K.gathers16([nodes], [H], [N], [XR.narrow(1, H, H)], [2 * H], [E], [en], [enc], [0], overflow)
        roadh = torch.addmm(self.roadh[1][1], torch.relu_(torch.addmm(self.roadh[0][1], XR, self.roadh[0][0])),
                            self.roadh[1][0])
        rt = torch.addmm(self.rth[1], tiles, self.rth[0])
        if players is None:
            players = self._players(obs)
        victims = torch.cat((self.nobody.expand(B, 1, -1), players[:, 1: self.robber_slots]), 1)
        rv = torch.matmul(victims, self.rvT).contiguous()
        vin = torch.cat((pooled.unsqueeze(1).expand(-1, self.vP, -1), players[:, : self.vP]), -1)
        vl = self._mlp(vin.reshape(B * self.vP, -1), self.value)
        logits, values = K.assemble16(obs, self.alayout, other.contiguous(), sch, *self.sc_out, roadh, *self.road_out,
                                      rt, rv, *self.robber_out, vl, overflow)
        return logits, values

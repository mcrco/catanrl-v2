"""``fast16``: the graph network's half-precision forward for a PPO rollout's own rows
(``train.luck_kernels`` / ``train.rollout_kernels``), moving fewer bytes than
:class:`~catanrl.models.graph_kernels.FusedGraph16`.

That forward is bound by the device's memory, not its arithmetic (a third of its time is
matrix products), so this one changes what is written and read:

* **The product first, the messages after.** A layer's update of a node is
  ``n W_self + mean(n' W_nn) + mean(t W_nt) + mean(e W_ne)``, the means over its neighbours.
  ``FusedGraph16`` writes the neighbours' means beside ``n`` and multiplies the four-wide row;
  here ``n`` alone is multiplied by the four matrices it is read through, and the residual step
  gathers the products. The same function and the same multiplications, one memory pass less.
* **The embeddings between the layers are half**, not float32.
* **The injections' products are half.**

So its outputs are further from the float32 network's than ``fused16``'s, which the search and
the stored match records keep: this class is for training rollouts only. There the luck rows'
critic may be any function of the row (the correction stays unbiased,
:mod:`catanrl.train.luck`), and the policy's stored log-probabilities are those it sampled from.
``exact`` / ``exact_value_only`` are the float32 kernels for a batch whose half overflowed.
"""

from __future__ import annotations

from pathlib import Path

import torch

from catanrl.models.graph_kernels import FusedGraph16

_KERNELS: dict[int, object] = {}


def fast_kernels_for(hidden: int):
    """The compiled ``graph_fast_kernels.cu`` at a trunk width (built on first use, cached by torch)."""
    if hidden not in _KERNELS:
        from torch.utils.cpp_extension import load

        source = Path(__file__).with_name("graph_fast_kernels.cu")
        try:
            _KERNELS[hidden] = load(name=f"catanrl_graph_fast_kernels_h{hidden}", sources=[str(source)],
                                    extra_cuda_cflags=["-O3", f"-DCATANRL_HPL={hidden // 32}"], verbose=False)
        except (OSError, RuntimeError) as error:
            raise RuntimeError(f"could not build the fast16 kernels ({error}); they need nvcc on PATH "
                               "(or use fused16)") from error
    return _KERNELS[hidden]


class FastGraph16(FusedGraph16):
    """See the module. ``forward``, ``value_only``, ``exact``, ``refresh``: as :class:`FusedGraph16`."""

    def _halves(self) -> None:
        super()._halves()
        self.F = fast_kernels_for(self.H)
        H, h = self.H, lambda t: t.half().contiguous()
        self.push = []
        for L in self.layers:
            n, t, e = L["wnT"], L["wtT"], L["weT"]  # [4H, H]: self | node | tile | edge; [2H, H]: self | node
            self.push.append((h(torch.cat((n[:H], n[H: 2 * H], t[H:], e[H:]), dim=1)),
                              h(torch.cat((t[:H], n[2 * H: 3 * H]), dim=1)),
                              h(torch.cat((e[:H], n[3 * H:]), dim=1))))
        self.proj16 = {b: h(p["wiT"]) for b, p in self.proj.items()}
        wide = self.road[0][0]  # [2H, Hr]: the edge, then the sum of its ends
        self.road_edge = h(wide[:H])
        self.node_heads = h(torch.cat((self.sc1[0], wide[H:]), dim=1))  # settlement | city | the road's ends

    def _first16(self, obs, xn, xt, xe, overflow):
        """:meth:`_first` with the injections' products in half."""
        F, types = self.F, ("nodes", "tiles", "edges")
        # float32: cuBLAS' half kernel for the edges' four input columns is eight times slower
        u = F.relu_bias([torch.mm(x, self.proj[b]["wT"]) for b, x in zip(types, (xn, xt, xe))],
                        [self.proj[b]["b"] for b in types], overflow)
        glob = torch.relu_(torch.addmm(self.bg, obs[:, self.g_span[0]: self.g_span[1]], self.wgT))
        return glob, [torch.mm(x, self.proj16[b]) for b, x in zip(types, u)]

    def _trunk16(self, obs: torch.Tensor, heads: bool = True):
        F = self.F
        B, H, N, T, E = obs.shape[0], self.H, self.N, self.T, self.E
        (xn, xt, xe, vn, vt, ve, nn, nnc, ne, nec, nt, ntc, tn, tnc, en, enc, overflow) = self.K.topo(obs, self.layout)
        if self.dice:  # the dice inputs' own products: the float32 projections
            glob, us = self._first(obs, xn, xt, xe)
            us = [u.half() for u in us]
        else:
            glob, us = self._first16(obs, xn, xt, xe, overflow)
        gb = torch.addmm(self.bi, glob, self.wigT)
        per_row, valid = [N, T, E], [vn, vt, ve]
        half = lambda: [torch.empty(B * n, H, dtype=torch.half, device=obs.device) for n in per_row]
        x, z = half(), half()
        lists = [nn, nnc, nt, ntc, ne, nec, tn, tnc, en, enc]
        inj = [self.proj[b]["ln"] for b in ("nodes", "tiles", "edges")]

        def norms(i):
            if i == len(self.layers):
                return [], [], []
            ln = [self.layers[i]["ln"][k] for k in ("node", "tile", "edge")]
            return [a[0] for a in ln], [a[1] for a in ln], [a[2] for a in ln]

        F.inject(x, us, gb, [a[0] for a in inj], [a[1] for a in inj], [a[2] for a in inj], valid, z, *norms(0),
                 per_row, overflow)
        for i, (L, W) in enumerate(zip(self.layers, self.push)):
            F.step(x, [torch.mm(a, w) for a, w in zip(z, W)], [L["bn"], L["bt"], L["be"]], valid, z, *norms(i + 1),
                   per_row, lists, overflow)
        return *x, F.pool(x, valid, glob, per_row), en, enc, overflow

    def _heads16(self, obs, nodes, tiles, edges, pooled, players, en, enc, overflow):
        """:class:`FusedGraph16`'s heads; the nodes go through their three first layers at once."""
        B, N, E, two = obs.shape[0], self.N, self.E, self.sc1[0].shape[1]
        other = self._mlp(pooled, self.other)
        y = torch.mm(nodes, self.node_heads)
        sch = y[:, :two].add(self.sc1h[1])
        roadh = torch.mm(edges, self.road_edge)
        self.F.road(roadh, y, two, self.road[0][1], en, enc, E, N, overflow)
        roadh = torch.addmm(self.roadh[1][1], roadh, self.roadh[1][0])
        rt = torch.addmm(self.rth[1], tiles, self.rth[0])
        if players is None:
            players = self._players(obs)
        victims = torch.cat((self.nobody.expand(B, 1, -1), players[:, 1: self.robber_slots]), 1)
        rv = torch.matmul(victims, self.rvT).contiguous()
        vin = torch.cat((pooled.unsqueeze(1).expand(-1, self.vP, -1), players[:, : self.vP]), -1)
        vl = self._mlp(vin.reshape(B * self.vP, -1), self.value)
        return self.K.assemble16(obs, self.alayout, other.contiguous(), sch.contiguous(), *self.sc_out, roadh,
                                 *self.road_out, rt, rv, *self.robber_out, vl, overflow)

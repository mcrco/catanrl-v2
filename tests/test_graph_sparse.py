"""model.args.message_passing: the graph network's messages over neighbour tables
(catanrl.models.graph.sparse). ``gather`` (pure PyTorch, every formulation) and ``kernel`` (the
custom operators: their PyTorch reference on the CPU, the CUDA kernels under ``-m gpu``) have the
dense network's parameters, outputs and gradients up to float rounding on real rows of several
maps and player counts, padded dims included; the tables are the dense incidence matrices entry
for entry and each one's transpose is its transposed table; the option is absent from the spec
and the config hash when unset and refused by the other classes; a board the tables cannot hold
gives NaN and is refused by the trainer's check; a seeded PPO run trains with it."""

from __future__ import annotations

import dataclasses
import math
import shutil

import pytest
import torch
from run_helpers import train
from test_graph_kernels import GRAPH_S, rows, shared_model, wide_model, wide_rows
from train_configs import tiny_ppo

from catanrl.checkpoint import Checkpoint
from catanrl.config import config_hash, resolve
from catanrl.models import resolve_spec
from catanrl.models.graph import model as graph
from catanrl.models.graph import sparse as graph_sparse
from catanrl.models.graph.sparse import FORMULATIONS, sparse_topology
from catanrl.models.rows import RowReader
from catanrl.train import puffer

needs_kernels = pytest.mark.skipif(not torch.cuda.is_available() or shutil.which("nvcc") is None,
                                   reason="needs CUDA and nvcc (the kernels build on first use)")
CASES = [
    (["base-2p"], "base-2p"),
    (["base-2p", "random-4p"], "base-2p"),     # a small board padded to larger dims
    (["base-2p", "random-4p"], "random-4p"),
    (["base-4p", "extension-6p"], "extension-6p"),
]
IDS = ["2p", "2p-padded", "random-4p", "6p"]
# kernel: the fused layer (the default), and PyTorch's LayerNorm and arithmetic around the gathers.
MODES = [("gather", name) for name in FORMULATIONS] + [("kernel", None), ("kernel", "unfused")]
MODE_IDS = [f"gather-{name}" for name in FORMULATIONS] + ["kernel", "kernel-unfused"]


@pytest.fixture
def formulation(monkeypatch):
    def use(name):
        if name == "unfused":
            monkeypatch.setattr(graph_sparse, "FUSED_LAYER", False)
        elif name is not None:
            monkeypatch.setattr(graph_sparse, "FORMULATION", name)
    return use


def twin(model, mode, scenarios=None, wide=False, **args):
    """``model``'s network with ``message_passing: mode`` and the same weights."""
    other = (wide_model(message_passing=mode, **args) if wide
             else shared_model(scenarios, message_passing=mode, **args))
    assert list(other.state_dict()) == list(model.state_dict())
    other.load_state_dict(model.state_dict())
    return other


@pytest.fixture(autouse=True)
def _dense_topology_in_the_rows_dtype(monkeypatch):
    """The dense incidence matrices are float32 whatever the rows: float64 rows (:func:`double`)
    get them in float64."""
    original = graph.topology

    def followed(rows_, valid):
        topo = original(rows_, valid)
        if rows_.nodes.dtype == torch.float32:
            return topo
        fields = {f.name: getattr(topo, f.name).double() for f in dataclasses.fields(topo)}
        for name, matrix in fields.items():  # the means' weights (1 / degree) at float64's precision
            if "_from_" in name:
                fields[name] = matrix / matrix.sum(-1, keepdim=True).clamp_min(1e-30)
        return dataclasses.replace(topo, **fields)

    monkeypatch.setattr(graph, "topology", followed)


def double(model):
    """``model`` in float64 (the row reader casts its rows to float32: a hook casts them back)."""
    for module in model.modules():
        if isinstance(module, RowReader):
            module.register_forward_hook(lambda module, inputs, out: dataclasses.replace(
                out, **{f.name: getattr(out, f.name).double() for f in dataclasses.fields(out)}))
    return model.double()


def loss_of(model, obs, seed=0):
    """A scalar every output feeds: random weights on the legal logits and the value logits."""
    logits, values, present = model.heads(obs)
    legal = logits > -1e8
    generator = torch.Generator().manual_seed(seed)
    wl = torch.randn(logits.shape, generator=generator, dtype=torch.float64).to(logits)
    wv = torch.randn(values.shape, generator=generator, dtype=torch.float64).to(values)
    return (torch.where(legal, logits, 0.0) * wl).sum() / legal.sum() + (values * wv * present).mean(), logits, values


def outputs_and_gradients(model, obs):
    model.zero_grad()
    loss, logits, values = loss_of(model, obs)
    loss.backward()
    grads = {name: p.grad.detach().clone() for name, p in model.named_parameters()}
    assert all(g is not None for g in grads.values())
    return logits.detach(), values.detach(), grads


def differences(got, want):
    """(largest logit difference over the logits' scale, largest value-logit difference,
    largest gradient difference over that parameter's largest gradient)."""
    legal = want[0] > -1e8
    assert torch.equal(got[0] > -1e8, legal) and torch.equal(got[0][~legal], want[0][~legal])
    scale = max(1.0, float(want[0][legal].abs().max()))
    logit = float((got[0][legal] - want[0][legal]).abs().max()) / scale
    value = float((got[1] - want[1]).abs().max())
    grad = max(float((got[2][name] - g).abs().max()) / max(float(g.abs().max()), 1e-30)
               for name, g in want[2].items())
    return logit, value, grad


# ---------------------------------------------------------------- the option


def test_the_option_is_optional_and_only_the_graph_classs():
    plain = resolve_spec({"class": "graph", "args": dict(GRAPH_S)})
    assert "message_passing" not in plain["args"]
    assert resolve_spec({"class": "graph", "args": {**GRAPH_S, "message_passing": "dense"}}) == plain
    for mode in ("gather", "kernel"):
        spec = resolve_spec({"class": "graph", "args": {**GRAPH_S, "message_passing": mode}})
        assert spec["args"]["message_passing"] == mode
        assert {k: v for k, v in spec["args"].items() if k != "message_passing"} == plain["args"]
    for bad in ("sparse", True, 1):
        with pytest.raises(ValueError, match="message_passing is one of"):
            resolve_spec({"class": "graph", "args": {**GRAPH_S, "message_passing": bad}})
    for cls in ("seat", "lstm", "mlp", "cnn"):  # the recurrent network (lstm) among them
        with pytest.raises(ValueError, match="message_passing is the graph class's"):
            resolve_spec({"class": cls, "args": {"message_passing": "gather"}})


def test_the_config_hash_moves_only_when_the_option_is_set():
    def resolved(**args):
        config = tiny_ppo()
        config["model"] = {"preset": "graph-tiny", "args": args}
        return resolve(config, experiment="test", variant="v")

    plain = resolve(tiny_ppo(), experiment="test", variant="v")
    assert config_hash(resolved()) == config_hash(plain)
    unset = resolved(message_passing="dense")
    assert config_hash(unset) == config_hash(plain) and unset["model"] == plain["model"]
    hashes = {config_hash(resolved(message_passing=mode)) for mode in ("gather", "kernel")}
    assert len(hashes) == 2 and config_hash(plain) not in hashes


# ---------------------------------------------------------------- the tables


def dense_of(g, sources, batch):
    """The [B, dst, src] matrix a table's (idx, w) is, and the one its transpose is."""
    def build(idx, w, per_dst, per_src):
        rows_, most = idx.shape
        out = torch.zeros(batch, rows_ // batch, per_src, dtype=w.dtype)
        b = torch.arange(rows_).div(rows_ // batch, rounding_mode="floor").unsqueeze(1).expand(-1, most)
        d = (torch.arange(rows_) % (rows_ // batch)).unsqueeze(1).expand(-1, most)
        assert torch.equal(idx.div(per_src, rounding_mode="floor")[w != 0], b[w != 0])  # never another row's
        assert int(idx.min()) >= 0 and int(idx.max()) < batch * per_src
        out.index_put_((b, d, idx % per_src), w, accumulate=True)
        return out

    forward = build(g.idx, g.w, g.idx.shape[0] // batch, sources)
    transposed = build(g.t_idx, g.t_w, sources, g.idx.shape[0] // batch)
    return forward, transposed


@pytest.mark.parametrize("scenarios,scenario", CASES, ids=IDS)
def test_the_tables_are_the_dense_incidence_matrices(scenarios, scenario):
    model = shared_model(scenarios)
    obs = torch.from_numpy(rows(model, scenario, count=12))
    trunk = model.backbone
    read = trunk.reader(obs)
    dense, sparse = graph.topology(read, trunk.valid), sparse_topology(read, trunk.valid)
    batch = obs.shape[0]
    sizes = {"node": read.nodes.shape[1], "tile": read.tiles.shape[1], "edge": read.edges.shape[1]}
    assert torch.equal(sparse.poison, torch.ones(batch, 1, 1))
    for name in ("node_from_node", "node_from_tile", "node_from_edge", "tile_from_node", "edge_from_node",
                 "edge_ends"):
        source = "node" if name == "edge_ends" else name.split("_")[2]
        forward, transposed = dense_of(getattr(sparse, name), sizes[source], batch)
        want = getattr(dense, name)
        assert want.abs().sum() > 0
        assert torch.allclose(forward, want, rtol=0, atol=1e-7), name
        assert torch.allclose(transposed, want.transpose(1, 2), rtol=0, atol=1e-7), name
    for name in ("node_valid", "tile_valid", "edge_valid"):
        assert torch.equal(getattr(sparse, name), getattr(dense, name))


def test_a_node_with_four_edges_is_nan_and_refused_by_the_check():
    model = shared_model(["base-2p"])
    obs = rows(model, "base-2p", count=3)
    offset, _ = model.layout["edge_nodes"]
    for e in range(4):  # node 0 on four edges
        obs[1, offset + 2 * e: offset + 2 * e + 2] = (0, 10 + e)
    obs = torch.from_numpy(obs)
    for mode in ("gather", "kernel"):
        other = twin(model, mode, ["base-2p"])
        graph_sparse.check_fanin(other, obs[:1])
        graph_sparse.check_fanin(other, obs[2:])
        with pytest.raises(ValueError, match="at most 3 neighbours"):
            graph_sparse.check_fanin(other, obs)
        with torch.no_grad():
            logits, values, _ = other.heads(obs)
            want = model.heads(obs[[0, 2]])
        legal = logits > -1e8
        assert torch.isnan(logits[1][legal[1]]).all() and torch.isnan(values[1]).all()
        assert torch.isfinite(logits[[0, 2]]).all() and torch.isfinite(values[[0, 2]]).all()
        assert torch.allclose(logits[[0, 2]], want[0], rtol=1e-4, atol=1e-4)  # the other rows are untouched
    graph_sparse.check_fanin(model, obs)  # the dense network holds any board


# ---------------------------------------------------------------- outputs and gradients


@pytest.mark.parametrize("scenarios,scenario", CASES, ids=IDS)
@pytest.mark.parametrize("mode,name", MODES, ids=MODE_IDS)
def test_outputs_and_gradients_are_the_dense_networks(scenarios, scenario, mode, name, formulation):
    """Float64: the same function and gradients to 1e-9. Float32: within rounding, which is
    measured for the outputs (the dense network's own are as far from the float64 ones)."""
    formulation(name)
    model = shared_model(scenarios)
    obs = torch.from_numpy(rows(model, scenario, count=24))
    other = twin(model, mode, scenarios)
    dense32, sparse32 = outputs_and_gradients(model, obs), outputs_and_gradients(other, obs)
    logit, value, grad = differences(sparse32, dense32)
    assert logit <= 2e-5 and value <= 1e-4 and grad <= 3e-2, (logit, value, grad)
    model, other = double(model), double(other)
    truth = outputs_and_gradients(model, obs.double())
    logit, value, grad = differences(outputs_and_gradients(other, obs.double()), truth)
    assert logit <= 1e-11 and value <= 1e-10 and grad <= 1e-9, (logit, value, grad)
    cast = lambda out: (out[0].double(), out[1].double(), {k: g.double() for k, g in out[2].items()})
    rounding, error = differences(cast(dense32), truth), differences(cast(sparse32), truth)
    # The outputs are as near the float64 ones as the dense network's. Not so the gradients: a
    # unit whose pre-activation rounds to the other side of its relu changes them by a step
    # (some 1e-3 of a layer's gradient on these rows), in either network.
    assert all(e <= 4.0 * r + 1e-6 for e, r in zip(error[:2], rounding[:2])), (error, rounding)


@pytest.mark.parametrize("mode", ["gather", "kernel"])
def test_a_separate_actor_and_critic_run_on_the_tables(mode):
    from catanrl.envs.encoding import action_size, dims_for, row_layout
    from catanrl.models import build_model

    dims = dims_for(["base-2p"])

    def build(**more):
        torch.manual_seed(0)
        return double(build_model({"class": "graph", "args": {**GRAPH_S, "shared": False, **more}}, dims=dims,
                           levels={"level": "private"}, num_actions=action_size(dims),
                           layout=row_layout(dims, "private")))

    model, other = build(), build(message_passing=mode)
    other.load_state_dict(model.state_dict())
    assert [m.message_passing for m in (other.actor.trunk, other.critic.trunk)] == [mode, mode]
    obs = torch.from_numpy(rows(shared_model(["base-2p"]), "base-2p", count=8)).double()
    for got, want in zip(other.heads(obs), model.heads(obs)):
        assert torch.allclose(got, want, rtol=1e-9, atol=1e-9)


# ---------------------------------------------------------------- the custom operators


def small_tables(count=2):
    model = shared_model(["base-2p"])
    obs = torch.from_numpy(rows(model, "base-2p", count=count))
    read = model.backbone.reader(obs)
    read = dataclasses.replace(read, **{f.name: getattr(read, f.name).double() for f in dataclasses.fields(read)})
    return sparse_topology(read, model.backbone.valid), read


def test_the_operators_pass_gradcheck():
    """float64, the operators' PyTorch reference: each analytic gradient (the transposed
    gathers) against finite differences."""
    topo, read = small_tables()
    hidden = 2
    generator = torch.Generator().manual_seed(0)
    sizes = [read.nodes.shape[0] * read.nodes.shape[1], read.tiles.shape[0] * read.tiles.shape[1],
             read.edges.shape[0] * read.edges.shape[1]]
    n, t, e = (torch.randn(size, hidden, generator=generator, dtype=torch.float64, requires_grad=True)
               for size in sizes)
    for name, x in (("node_from_node", n), ("node_from_tile", t), ("node_from_edge", e), ("tile_from_node", n),
                    ("edge_from_node", n), ("edge_ends", n)):
        g = getattr(topo, name)
        assert torch.autograd.gradcheck(lambda x: graph_sparse.gather_sum(x, g.idx, g.w, g.t_idx, g.t_w), (x,))
        assert torch.autograd.gradcheck(lambda x: graph_sparse._GatherSum.apply(x, g.idx, g.w, g.t_idx, g.t_w), (x,))
    nn, nt, ne, tn, en = (topo.node_from_node, topo.node_from_tile, topo.node_from_edge, topo.tile_from_node,
                          topo.edge_from_node)

    def assemble(n, t, e):
        return graph_sparse.assemble(n, t, e, nn.idx, nt.idx, ne.idx, tn.idx, en.idx, nn.w, nt.w, ne.w, tn.w, en.w,
                                     nn.t_w, nt.t_w, ne.t_w, tn.t_w, en.t_w)

    assert torch.autograd.gradcheck(assemble, (n, t, e))
    tables = (nn.idx, nt.idx, ne.idx, tn.idx, en.idx, nn.w, nt.w, ne.w, tn.w, en.w,
              nn.t_w, nt.t_w, ne.t_w, tn.t_w, en.t_w)
    hidden = 4  # LayerNorm of two units is a sign: four for a gradient worth checking
    leaf = lambda *shape: torch.randn(*shape, generator=generator, dtype=torch.float64, requires_grad=True)
    y = [leaf(size, hidden) for size in sizes]
    norms = [leaf(hidden) for _ in range(6)]
    assert torch.autograd.gradcheck(
        lambda *inputs: graph_sparse.norm_assemble(*inputs, *tables, eps=1e-5), (*y, *norms))
    u, bias = [leaf(size, hidden) for size in sizes], [leaf(hidden) for _ in range(3)]
    valid = [(torch.rand(size, generator=generator) > 0.2).double() for size in sizes]
    assert torch.autograd.gradcheck(lambda *inputs: graph_sparse.residual(*inputs, *valid), (*y, *u, *bias))


def test_the_fused_layer_is_the_unfused_one(monkeypatch):
    """The two operators of the fused layer against PyTorch's own LayerNorm, relu and
    arithmetic, outputs and gradients (float64)."""
    model = double(shared_model(["base-2p"], message_passing="kernel"))
    obs = torch.from_numpy(rows(model, "base-2p", count=8)).double()
    fused = outputs_and_gradients(model, obs)
    monkeypatch.setattr(graph_sparse, "FUSED_LAYER", False)
    logit, value, grad = differences(fused, outputs_and_gradients(model, obs))
    assert logit <= 1e-11 and value <= 1e-10 and grad <= 1e-9, (logit, value, grad)


# ---------------------------------------------------------------- training


def sparse_ppo(mode, epochs=4):
    config = tiny_ppo(epochs=epochs)
    config["model"] = {"preset": "graph-tiny", "args": ({"message_passing": mode} if mode else {})}
    return config


@pytest.mark.train
@pytest.mark.parametrize("mode", ["gather", "kernel"])
def test_a_seeded_ppo_run_trains_like_the_dense_one(mode):
    """The same seed, the same rollouts up to rounding: the first epoch's losses agree closely,
    the later ones within the noise rounding grows into; the run is seeded."""
    dense = train(puffer.train_ppo, sparse_ppo(None), "dense")
    sparse = train(puffer.train_ppo, sparse_ppo(mode), mode)
    assert dense.status == sparse.status == "finished" and len(sparse.rows) == len(dense.rows)
    loaded = Checkpoint.load(sparse.saved[-1].path).model("all")  # the checkpoint rebuilds the network it trained
    assert {m.message_passing for m in loaded.modules() if hasattr(m, "message_passing")} == {mode}
    keys = ("losses/policy_loss", "losses/value_loss", "losses/entropy")
    for index, (got, want) in enumerate(zip(sparse.rows, dense.rows)):
        for key in keys:
            assert math.isfinite(got[key])
            bound = 1e-3 if index == 0 else 0.25
            assert abs(got[key] - want[key]) <= bound * max(1.0, abs(want[key])), (index, key, got[key], want[key])
    again = train(puffer.train_ppo, sparse_ppo(mode), mode + "-again")
    assert [ref.weights_sha256 for ref in again.saved] == [ref.weights_sha256 for ref in sparse.saved]


# ---------------------------------------------------------------- the CUDA kernels


@pytest.mark.gpu
@needs_kernels
def test_the_kernels_are_their_reference():
    """Each operator on CUDA float32 (the kernels) against its PyTorch reference in float64."""
    topo, read = small_tables(count=16)
    hidden = 96
    generator = torch.Generator().manual_seed(0)
    sizes = [read.nodes.shape[0] * read.nodes.shape[1], read.tiles.shape[0] * read.tiles.shape[1],
             read.edges.shape[0] * read.edges.shape[1]]
    n, t, e = (torch.randn(size, hidden, generator=generator, dtype=torch.float64) for size in sizes)
    cuda = lambda x: x.cuda().float() if x.is_floating_point() else x.cuda()
    close = lambda got, want: torch.allclose(got.double().cpu(), want, rtol=1e-5, atol=1e-5)
    for name, x in (("node_from_node", n), ("node_from_tile", t), ("node_from_edge", e), ("tile_from_node", n),
                    ("edge_from_node", n), ("edge_ends", n)):
        g = getattr(topo, name)
        args = (g.idx, g.w, g.t_idx, g.t_w)
        assert graph_sparse._kernels(cuda(x)) is not None
        assert close(graph_sparse.gather_sum(*map(cuda, (x, *args))), graph_sparse.gather_sum(x, *args)), name
    nn, nt, ne, tn, en = (topo.node_from_node, topo.node_from_tile, topo.node_from_edge, topo.tile_from_node,
                          topo.edge_from_node)
    tables = (nn.idx, nt.idx, ne.idx, tn.idx, en.idx)
    weights, transposed = (nn.w, nt.w, ne.w, tn.w, en.w), (nn.t_w, nt.t_w, ne.t_w, tn.t_w, en.t_w)
    want = graph_sparse.assemble(n, t, e, *tables, *weights, *transposed)
    got = graph_sparse.assemble(*map(cuda, (n, t, e, *tables, *weights, *transposed)))
    assert all(close(a, b) for a, b in zip(got, want))
    grads = [torch.randn(x.shape, generator=generator, dtype=torch.float64) for x in want]
    want = graph_sparse.assemble_backward(*grads, *tables, *transposed)
    got = graph_sparse.assemble_backward(*map(cuda, (*grads, *tables, *transposed)))
    assert all(close(a, b) for a, b in zip(got, want))
    # The fused layer's operators: more rows than the backward's warps (2,048) on the nodes.
    assert sizes[0] < 2048
    many, _ = small_tables(count=48)
    sizes = [3 * size for size in sizes]
    assert sizes[0] > 2048
    nn, nt, ne, tn, en = (many.node_from_node, many.node_from_tile, many.node_from_edge, many.tile_from_node,
                          many.edge_from_node)
    tables = (nn.idx, nt.idx, ne.idx, tn.idx, en.idx)
    weights, transposed = (nn.w, nt.w, ne.w, tn.w, en.w), (nn.t_w, nt.t_w, ne.t_w, tn.t_w, en.t_w)
    rand = lambda *shape: torch.randn(*shape, generator=generator, dtype=torch.float64)
    y, norms = [rand(size, hidden) for size in sizes], [rand(hidden) for _ in range(6)]
    want = graph_sparse.norm_assemble(*y, *norms, *tables, *weights, *transposed, eps=1e-5)
    got = graph_sparse.norm_assemble(*map(cuda, (*y, *norms, *tables, *weights, *transposed)), eps=1e-5)
    assert all(close(a, b) for a, b in zip(got, want))
    grads = [rand(*x.shape) for x in want]
    want = graph_sparse.norm_assemble_backward(*grads, *y, *norms[:3], *tables, *transposed, eps=1e-5)
    got = graph_sparse.norm_assemble_backward(*map(cuda, (*grads, *y, *norms[:3], *tables, *transposed)), eps=1e-5)
    assert all(torch.allclose(a.double().cpu(), b, rtol=1e-4, atol=1e-3) for a, b in zip(got, want))  # sums of rows
    assert all(close(a, b) for a, b in zip(got[:3], want[:3]))
    u, bias = [rand(size, hidden) for size in sizes], [rand(hidden) for _ in range(3)]
    valid = [(torch.rand(size, generator=generator) > 0.2).double() for size in sizes]
    want = graph_sparse.residual(*y, *u, *bias, *valid)
    got = graph_sparse.residual(*map(cuda, (*y, *u, *bias, *valid)))
    assert all(close(a, b) for a, b in zip(got, want))
    grads = [rand(*x.shape) for x in want]
    want = graph_sparse.residual_backward(*grads, *u, *bias, *valid)
    got = graph_sparse.residual_backward(*map(cuda, (*grads, *u, *bias, *valid)))
    assert all(torch.allclose(a.double().cpu(), b, rtol=1e-4, atol=1e-3) for a, b in zip(got, want))
    assert all(close(a, b) for a, b in zip(got[:6], want[:6]))


@pytest.mark.gpu
@needs_kernels
@pytest.mark.parametrize("scenarios,scenario", CASES, ids=IDS)
@pytest.mark.parametrize("mode,name", MODES, ids=MODE_IDS)
def test_outputs_and_gradients_are_the_dense_networks_on_cuda(scenarios, scenario, mode, name, formulation):
    formulation(name)
    model = shared_model(scenarios)
    obs = torch.from_numpy(rows(model, scenario, count=24)).cuda()
    other = twin(model, mode, scenarios).cuda()
    model = model.cuda()
    got = outputs_and_gradients(other, obs)
    logit, value, grad = differences(got, outputs_and_gradients(model, obs))
    # the dense network's own gradients differ by up to 0.6% between CUDA and the CPU in the last
    # layer's tile weights (float32 cancellation), so the bound here is 1%
    assert logit <= 2e-5 and value <= 1e-4 and grad <= 1e-2, (logit, value, grad)
    if mode == "kernel" or name == "transpose":  # no atomics: the same bits again
        again = outputs_and_gradients(other, obs)
        assert torch.equal(again[0], got[0]) and all(torch.equal(again[2][k], g) for k, g in got[2].items())


@pytest.mark.gpu
@needs_kernels
@pytest.mark.parametrize("mode,name", [("gather", None), ("kernel", None), ("kernel", "unfused")],
                         ids=["gather", "kernel", "kernel-unfused"])
@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
def test_graph_m_matches_on_cuda(mode, name, compiled, formulation):
    """graph-m's shape (hidden 192: a kernel build of its own) on base-2p-fr rows, eager and as
    the trainer compiles it (``torch.compile(model.heads, dynamic=True)``)."""
    formulation(name)
    model = wide_model()
    obs = torch.from_numpy(wide_rows(model, count=64)).cuda()
    other = twin(model, mode, wide=True).cuda()
    model = model.cuda()
    want = outputs_and_gradients(model, obs)
    if compiled:
        other.heads = torch.compile(other.heads, dynamic=True)
    for count in (64, 40):  # a second batch size: the compiled forward is dynamic
        got = outputs_and_gradients(other, obs[:count])
        logit, value, grad = differences(got, outputs_and_gradients(model, obs[:count]))
        # as above: 1% on the gradients
        assert logit <= 2e-5 and value <= 1e-4 and grad <= 1e-2, (logit, value, grad)
    del want

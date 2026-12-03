"""Agent specs: one string, three backends (DESIGN 6.5).

Specs use Catanatron's registry syntax: ``KEY(:param)*`` with ``name=value``
params (a positional value is ``ckpt``)::

    POLICY:arch-lineage/graph-s-s42.g1@best
    MCTS:ckpt=arch-lineage/graph-s-s42.g1@e600:sims=256:dets=4
    BELIEF:ckpt=/anywhere/e000600.pt:worlds=16:tracker=exact
    PREDICT:ckpt=puffer-graph2/full@best:predictor=aux-hidden/main@best:round=false
    TRADE:ckpt=aux-hidden-4p/plain@best:critic=aux-hidden-4p/plain@best:margin=1.0
    F    R    AB:2

``tracker`` (MCTS with dets, BELIEF) picks how the hand tracker deals the
worlds: ``pool`` (the default) deals the unknown cards uniformly, ``exact``
draws from the exact posterior over hidden steals (``cpp.TrackerMode``).
``world_choice`` (MCTS with dets) picks the worlds: ``sample`` (the default)
draws ``dets`` of them, ``likely`` takes the ``dets`` most likely deals of the
hidden cards and searches each by its probability among them
(``cpp.WorldChoice``; keyed only when set).
``pick`` (MCTS) is the move a finished search plays: ``search`` (the default) the
engine's own choice, ``value`` the best-valued of the root's final candidates
(keyed only when set).

``PREDICT`` (DESIGN 2.1) plays a ``public`` or ``full`` policy (``ckpt``) on one
row: the game's private row with the other seats' hidden features filled in
by the aux head of ``predictor``, a ``private`` checkpoint trained with
``model.args.aux`` (aux-hidden). ``predictor`` is a second checkpoint ref with
``ckpt``'s grammar (``run@which#sha`` or a ``.pt`` path), pinned the same way;
``round=true`` snaps each prediction to the encoder's grid (a count over the
rules' total; flags to 0/1); ``sample`` and ``temperature`` as POLICY's. It is
fair (it reads the private row and a learned predictor), plays natively and
as a Catanatron player, and is refused on the server harness (so by the bridge's
ViewAgent, which ``catanrl play`` routes every model key through).

``TRADE`` (``catanrl.agents.trade``) plays a policy (``ckpt``) as POLICY does and
adds domestic trades, which stay outside the action space: a critic (``critic``,
a second checkpoint ref pinned with part ``critic``; empty means ``ckpt``'s
network, and the canonical form always names it) scores the mover's play-turn
row after each candidate 1:1, 2:1 or 1:2 bundle (``shapes``), offers the ones
that raise both seats' win probability by more than ``margin`` (points, ego
view, Pareto-filtered, up to ``offers`` per own turn, at the first eligible row
or ``when=every`` eligible row), accepts an offer when its own mean gain over
``dets`` worlds dealt from its tracker exceeds ``accept_margin`` (a candidate
needs a partner able to pay in a ``min_feasible`` fraction of those worlds), and
confirms the acceptee that gains it most. ``propose=false`` is the responder-only
seat; ``oracle=true`` reads the true hands instead of worlds (unfair; the game is
the one world, so ``dets`` is pinned to 1 and a written larger one refused). v1 refuses
a recurrent critic, one with a separate critic block, a critic above ``private``,
and every harness but the native one. ``audit`` and ``device`` are execution-only.

``LLM:model=…:strategy=…`` (``catanrl.agents.llm``) is a language model
playing from the public state text; it exists only on the catanatron harness.

``resolve_agent(spec)`` pins and self-tests the checkpoint once, checks the
games fit, derives ``fair`` and writes the canonical spec (a fixed point of
resolution). The resolved agent plays natively (``.native()``, batched on
cppanatron) or as a Catanatron ``Player`` (``.player(color)``; also
``REGISTRY.build("POLICY:...", color)`` once ``catanrl.agents`` is imported).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Literal

import numpy as np
from catanatron.models.player import Color, Player
from catanatron.params import ParamsError, build_params
from catanatron.registry import REGISTRY, PlayerRegistry, SpecError, parse_spec

from catanrl.checkpoint import Checkpoint, CheckpointRef

MODEL_KEYS = ("POLICY", "MCTS", "BELIEF", "PREDICT", "TRADE")
LLM_KEY = "LLM"
NATIVE_BOTS = ("F", "R")
HARNESSES = ("native", "catanatron", "server")


@dataclass(frozen=True)
class PolicyParams:
    ckpt: str
    sample: bool = False
    temperature: float = 1.0
    allow_drift: bool = False
    device: str = field(default="auto", metadata={"execution": True})


@dataclass(frozen=True)
class MctsParams:
    ckpt: str
    sims: int = 256
    dets: int = 1
    oracle: bool = False
    root: Literal["puct", "gumbel"] = "puct"
    c_puct: float = 0.75
    gumbel_m: int = 16
    temperature: float = 0.0
    noise: bool = False
    allow_drift: bool = False
    tracker: Literal["pool", "exact"] = "pool"
    #: ``key_if_set``: in the canonical spec and the key only when set, so an option added
    #: after records were stored leaves their keys and canonical specs as they were.
    reuse: bool = field(default=False, metadata={"key_if_set": True})
    transpositions: bool = field(default=False, metadata={"key_if_set": True})
    #: ``fused``: the network on custom CUDA kernels (models/graph_kernels.py, and
    #: models/seat_kernels.py for a seat-set network; shared-trunk networks on a CUDA device:
    #: the graph class at a hidden that is a multiple of 32, the seat class at 96). Its outputs
    #: differ from the module's in the last bits, so it is keyed when set. ``fused16``: their
    #: half-precision variant (FusedGraph16 / FusedSeat16), about 1.5x the rows a second of
    #: ``fused``; its outputs are within half's rounding of those (values within 1.5e-3, the same
    #: best action on 99.97% of rows), not their bits, so it is a value of its own in the key:
    #: another agent than ``fused``, to be compared with it like one.
    kernels: Literal["torch", "fused", "fused16"] = field(default="torch", metadata={"key_if_set": True})
    #: Seconds a decision may search (0: no limit): the search stops at the first round past
    #: it and plays its most-visited move so far (at least one round runs). A wall clock, so
    #: play depends on the machine: the server harness only, for a ladder's per-move limit,
    #: where the bridge spreads it over every decision one move of the ladder takes.
    deadline: float = field(default=0.0, metadata={"key_if_set": True})
    #: ``likely``: the ``dets`` most likely deals of the hidden cards in place of ``dets``
    #: sampled ones, each searched by its probability among them (the engine's
    #: ``SearchConfig.world_choice``): the worlds no longer depend on the decision's seed.
    #: The engine refuses a position with too many deals to list (several seats holding
    #: unknown resource cards; a two-player position always lists).
    world_choice: Literal["sample", "likely"] = field(default="sample", metadata={"key_if_set": True})
    #: The move a finished search plays. ``search``: the engine's own choice (PUCT: the most
    #: visited; Gumbel: the Sequential Halving winner, the best noise + log prior + sigma(Q) of
    #: its final candidates, where a prior near 1 outweighs a few points of value: on the site
    #: the 2,048-simulation bot kept eight moves its own search valued 1 to 8 points under the
    #: other finalist). ``value``: the best-valued of the root's final candidates, the actions
    #: with at least three quarters of the most visits (a Gumbel root's last two survivors).
    pick: Literal["search", "value"] = field(default="search", metadata={"key_if_set": True})
    dedup: bool = field(default=True, metadata={"execution": True})
    #: Leaves one search sends to the network per forward (virtual visits while they
    #: wait). More leaves per forward is what makes a GPU pay: at 1 the search is one
    #: row per forward, 1024 forwards per decision. It changes the search, so it is
    #: keyed through the engine SearchConfig (``max_pending`` in ``key_dict()["search"]``),
    #: not the canonical spec, which stays as it was for every record made at 1.
    pending: int = field(default=1, metadata={"execution": True})
    #: Search groups: the games in flight split into that many pools, which take turns on the
    #: device while the engine collects and applies the others' leaves (catanrl.search.pipeline,
    #: as self-play's ``runtime.search_groups``), on one evaluation cache. Every search is its
    #: own seed and tree, so under a strict evaluator the games are those of one group to the
    #: bit: like ``dedup`` it is how the searches run, and in no key.
    groups: int = field(default=1, metadata={"execution": True})
    device: str = field(default="auto", metadata={"execution": True})
    threads: int = field(default=0, metadata={"execution": True})


@dataclass(frozen=True)
class BeliefParams:
    ckpt: str
    worlds: int = 16
    aggregate: Literal["mean_prob", "mean_logit"] = "mean_prob"
    allow_drift: bool = False
    tracker: Literal["pool", "exact"] = "pool"
    device: str = field(default="auto", metadata={"execution": True})


@dataclass(frozen=True)
class PredictParams:
    ckpt: str
    predictor: str = ""  # required: _build_params refuses an empty one
    round: bool = False
    sample: bool = False
    temperature: float = 1.0
    allow_drift: bool = False
    device: str = field(default="auto", metadata={"execution": True})


#: The bundle shapes (cards given, cards received) a TRADE spec may enumerate, by the
#: two-digit names ``shapes`` is written with (``-``-separated, since ``:`` splits params).
TRADE_SHAPES = {"11": (1, 1), "21": (2, 1), "12": (1, 2)}


@dataclass(frozen=True)
class TradeParams:
    ckpt: str
    critic: str = ""  # empty: ckpt's network; resolution writes the pinned ref in
    margin: float = 0.0
    accept_margin: float = 0.0
    dets: int = 8
    min_feasible: float = 0.25
    tracker: Literal["pool", "exact"] = "pool"
    offers: int = 3
    when: Literal["first", "every"] = "first"
    shapes: str = "11-21-12"
    propose: bool = True
    oracle: bool = False
    sample: bool = False
    temperature: float = 1.0
    allow_drift: bool = False
    audit: bool = field(default=False, metadata={"execution": True})
    device: str = field(default="auto", metadata={"execution": True})


def trade_shapes(shapes: str) -> tuple[tuple[int, int], ...]:
    """The (give, get) bundle shapes a TRADE spec's ``shapes`` names, in the order written:
    a non-empty subset of :data:`TRADE_SHAPES`, each once. Raises ``SpecError``."""
    names = shapes.split("-") if shapes else []
    unknown = [n for n in names if n not in TRADE_SHAPES]
    if not names or unknown or len(set(names)) != len(names):
        raise SpecError(f"TRADE: shapes must name a non-empty subset of {'-'.join(TRADE_SHAPES)} once each "
                        f"(give:get sizes, '-'-separated), not {shapes!r}")
    return tuple(TRADE_SHAPES[n] for n in names)


def _execution(params_cls: type) -> set[str]:
    return {f.name for f in dataclasses.fields(params_cls) if f.metadata.get("execution")}


def _key_if_set(params_cls: type) -> set[str]:
    return {f.name for f in dataclasses.fields(params_cls) if f.metadata.get("key_if_set")}


def keyed_fields(params: Any) -> list[str]:
    """The fields that decide an agent's moves, in dataclass order: no execution field, and a
    ``key_if_set`` field only at a non-default value."""
    cls = type(params)
    skip, if_set = _execution(cls), _key_if_set(cls)
    return [f.name for f in dataclasses.fields(cls)
            if f.name not in skip and not (f.name in if_set and getattr(params, f.name) == f.default)]


def key_params(params: Any) -> dict:
    """``key_dict()["params"]`` of model params: the keyed fields but the checkpoint refs."""
    return {name: getattr(params, name) for name in keyed_fields(params)
            if name not in ("ckpt", "predictor", "critic")}


#: ``SearchConfig`` attributes in ``key_dict()["search"]`` only at a non-default value: engine
#: options added after records were stored (an older engine build has no such attribute).
SEARCH_KEY_IF_SET = ("transpositions", "canonical_discards", "root_policy_temperature", "forced_playouts",
                     "world_choice", "collision_retries", "exclude_inflight")
#: ``SearchConfig`` attributes that are never in ``key_dict()["search"]``: how a search is run
#: (on how many threads, which of them frees its trees), which no result depends on.
SEARCH_KEY_NEVER = ("threads", "free_backlog")


def search_details(config: Any) -> dict:
    """``key_dict()["search"]``: every public ``SearchConfig`` attribute but the
    :data:`SEARCH_KEY_NEVER` ones, the :data:`SEARCH_KEY_IF_SET` options only when set."""
    default = type(config)()
    return {name: _plain(getattr(config, name)) for name in dir(config)
            if not name.startswith("_") and name not in SEARCH_KEY_NEVER
            and not (name in SEARCH_KEY_IF_SET and getattr(config, name) == getattr(default, name))}


def _fmt(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return repr(value) if isinstance(value, float) else str(value)


# ---------------------------------------------------------------- resolution


@dataclass(frozen=True)
class ResolvedAgent:
    key: str
    impl: str
    params: Any
    checkpoint: CheckpointRef | None
    fair: bool
    label: str
    canonical: str
    harness: str = "native"
    details: dict = field(default_factory=dict, compare=False, repr=False)
    #: PREDICT's second checkpoint (the aux-head network), pinned like ``checkpoint``.
    predictor: CheckpointRef | None = None
    #: TRADE's critic (``checkpoint`` itself when the spec names no other), pinned the same way.
    critic: CheckpointRef | None = None

    def __str__(self) -> str:
        return self.canonical

    @property
    def checkpoints(self) -> tuple[CheckpointRef, ...]:
        """Every checkpoint the agent runs, each once: the policy's and, for PREDICT, the
        predictor's, for TRADE the critic's."""
        return tuple(dict.fromkeys(ref for ref in (self.checkpoint, self.predictor, self.critic) if ref is not None))

    def key_dict(self) -> dict:
        """What decides this agent's moves: no execution params, the model (both models for
        PREDICT and TRADE) and (for MCTS) the engine SearchConfig; options keyed only when set
        (``key_if_set``, :data:`SEARCH_KEY_IF_SET`) are left out at their defaults."""
        out: dict[str, Any] = {"key": self.key, "harness": self.harness}
        if self.key in MODEL_KEYS:
            out["params"] = key_params(self.params)
            out["checkpoint"] = {"weights_sha256": self.checkpoint.weights_sha256, **self.details["model"]}
            if self.key == "MCTS":
                out["search"] = self.details["search"]
            if self.key == "PREDICT":
                out["predictor"] = {"weights_sha256": self.predictor.weights_sha256, **self.details["predictor"]}
            if self.key == "TRADE":
                out["critic"] = {"weights_sha256": self.critic.weights_sha256, **self.details["critic"]}
        elif self.key == LLM_KEY:
            out["params"] = dataclasses.asdict(self.params)
        else:
            out["params"] = dict(self.details.get("params", {}))
        return out

    def native(self, *, device: str | None = None, infer_rows: int = 256, mode: str = "strict"):
        from catanrl.agents.native import make_native_agent

        if device is None:
            device = getattr(self.params, "device", "auto")
        return make_native_agent(self, device=device, infer_rows=infer_rows, mode=mode)

    def player(self, color: Color) -> Player:
        if self.key in MODEL_KEYS:
            return _PLAYERS[self.key](color, self.params, resolved=self)
        if self.key == LLM_KEY:
            from catanrl.agents.llm.player import LlmPlayer

            return LlmPlayer(color, self.params, resolved=self)
        return REGISTRY.build(self.canonical, color)


def check_spec_syntax(spec: str) -> None:
    """Grammar and param checks that need no checkpoint (``validate_plan``)."""
    if "," in spec:
        raise SpecError(f"{spec!r}: ',' separates lineup entries and cannot appear in a spec")
    key, args, named = parse_spec(spec)
    if key == LLM_KEY:  # a plan's ``${params.…}`` values are filled in when it resolves
        if "${" in spec:
            named = {k: v for k, v in named.items() if "${" not in str(v)}
            named.setdefault("model", "stub/first")
            args = [a for a in args if "${" not in str(a)]
        _llm_params(args, named)
        return
    if key not in MODEL_KEYS:
        return
    params = _build_params(key, args, named)
    for ref in _ckpt_refs(params):
        if "${" not in ref:
            _ckpt_syntax(ref)


def _ckpt_refs(params: Any) -> list[str]:
    """The checkpoint refs of model params: ``ckpt`` and, for PREDICT, ``predictor``, for
    TRADE ``critic`` when the spec names one."""
    refs = [params.ckpt]
    if isinstance(params, PredictParams):
        refs.append(params.predictor)
    if isinstance(params, TradeParams) and params.critic:
        refs.append(params.critic)
    return refs


def spec_ckpt(spec: str) -> str | None:
    """The checkpoint a model spec names, as written (``exp/var@which[#sha]``, a ``.pt`` path,
    or one with ``${...}`` in it), or None for a bot. PREDICT's is its policy's; see
    :func:`spec_ckpts` for every checkpoint a spec names."""
    refs = spec_ckpts(spec)
    return refs[0] if refs else None


def spec_ckpts(spec: str) -> list[str]:
    """Every checkpoint a model spec names, as written: ``[ckpt]``, for PREDICT
    ``[ckpt, predictor]``, for TRADE ``[ckpt, critic]`` when it names a critic; empty for a bot."""
    key, args, named = parse_spec(spec)
    if key not in MODEL_KEYS:
        return []
    return _ckpt_refs(_build_params(key, args, named))


def _build_params(key: str, args: Sequence[Any], named: Mapping[str, Any]) -> Any:
    cls = _PLAYERS[key]
    try:
        params = build_params(cls, list(args), dict(named))
    except (ParamsError, TypeError) as error:
        raise SpecError(f"{key}: {error}") from None
    if not params.ckpt:
        raise SpecError(f"{key} needs a ckpt")
    if key == "MCTS":
        if params.oracle and params.dets > 1:
            raise SpecError("MCTS: oracle=true searches the true game and takes no dets")
        if params.oracle and params.tracker != "pool":
            raise SpecError("MCTS: oracle=true searches the true game and takes no tracker")
        if params.dets < 1:
            raise SpecError("MCTS: dets counts sampled worlds (>= 1); use oracle=true for the true game")
        if params.oracle and params.world_choice != "sample":
            raise SpecError("MCTS: oracle=true searches the true game and takes no world_choice")
        if params.sims < 1:
            raise SpecError("MCTS: sims must be positive")
        if params.pending < 1:
            raise SpecError("MCTS: pending counts leaves per forward (>= 1)")
        if params.deadline < 0:
            raise SpecError("MCTS: deadline is seconds a decision may search (> 0; 0 for none)")
        if params.groups < 1:
            raise SpecError("MCTS: groups counts search groups (>= 1; 1 for one pool)")
        if params.pick == "value" and params.temperature != 0:
            raise SpecError("MCTS: pick=value plays the best-valued final candidate and takes no temperature")
    if key == "BELIEF" and params.worlds < 1:
        raise SpecError("BELIEF: worlds must be positive")
    if key == "PREDICT" and not params.predictor:
        raise SpecError("PREDICT needs a predictor (a private checkpoint with an aux head, e.g. aux-hidden/main@best)")
    if key == "TRADE":
        if params.margin < 0 or params.accept_margin < 0:
            raise SpecError("TRADE: margin and accept_margin are win-probability points a seat must gain (>= 0)")
        if params.offers < 1:
            raise SpecError("TRADE: offers caps the offers per own turn (>= 1)")
        if params.oracle:
            # The true game is the one world: a written dets > 1 contradicts it (MCTS refuses the
            # same), while the default (8; MCTS's is 1) is pinned to 1, so `oracle=true` alone
            # resolves and every oracle lineup has one canonical key.
            if "dets" in named and params.dets > 1:
                raise SpecError(f"TRADE: oracle=true reads the true hands, not dets={params.dets} worlds")
            if params.tracker != "pool":
                raise SpecError("TRADE: oracle=true reads the true hands and takes no tracker")
            params = dataclasses.replace(params, dets=1)
        if params.dets < 1:
            raise SpecError("TRADE: dets counts sampled worlds (>= 1); use oracle=true for the true hands")
        if not 0 < params.min_feasible <= 1:
            raise SpecError("TRADE: min_feasible is the fraction of worlds in which the partner can pay, in (0, 1]")
        trade_shapes(params.shapes)
    return params


def _ckpt_syntax(ckpt: str) -> None:
    from catanrl.runs import RunError, parse_ref

    if any(c in ckpt for c in ",:"):
        raise SpecError(f"ckpt {ckpt!r} contains ',' or ':'")
    if ckpt.partition("#")[0].endswith(".pt"):
        return
    try:
        parse_ref(ckpt)
    except RunError as error:
        raise SpecError(str(error)) from None


@lru_cache(maxsize=256)
def _tested_checkpoint(path: str, sha: str, part: str, allow_drift: bool) -> Checkpoint:
    ckpt = Checkpoint.load(path)
    if ckpt.ref.weights_sha256 != sha:
        raise SpecError(f"{path} changed since it was pinned")
    ckpt.self_test(allow_drift=allow_drift, part=part)
    return ckpt


def resolve_agent(spec: str | Mapping[str, Any] | ResolvedAgent, *, harness: str = "native",
                  games: Sequence[Any] = ()) -> ResolvedAgent:
    """Pin, self-test and check one spec; raises ``catanatron.registry.SpecError``."""
    if harness not in HARNESSES:
        raise SpecError(f"harness must be one of {HARNESSES}")
    if isinstance(spec, ResolvedAgent):
        spec = spec.canonical
    if isinstance(spec, str):
        if "," in spec:
            raise SpecError(f"{spec!r}: ',' separates lineup entries and cannot appear in a spec")
        key, args, named = parse_spec(spec)
    else:
        key, args, named = parse_spec(dict(spec))
    if key in MODEL_KEYS:
        return _resolve_model(key, args, named, harness, games)
    if key == LLM_KEY:
        return _resolve_llm(args, named, harness)
    return _resolve_bot(key, args, named, harness)


def _resolve_model(key, args, named, harness, games) -> ResolvedAgent:
    from catanrl.envs.encoding import dims_for
    from catanrl.games import load_game
    from catanrl.runs import load_checkpoint
    from catanrl.search.pool import search_config

    params = _build_params(key, args, named)
    for text in _ckpt_refs(params):
        _ckpt_syntax(text)

    def pin(text: str, part: str) -> tuple[Checkpoint, CheckpointRef]:
        """One checkpoint ref loaded, self-tested (``part``'s outputs) and pinned: the tested
        checkpoint and its ref as resolved (``run@eN#sha``, or ``/abs/path.pt#sha``)."""
        try:
            found = load_checkpoint(text)
        except (RuntimeError, OSError, ValueError) as error:  # no such run or checkpoint, or it fails to load
            raise SpecError(f"{key}: {text}: {error}") from None
        try:
            tested = _tested_checkpoint(str(found.ref.path), found.ref.weights_sha256, part, params.allow_drift)
        except (RuntimeError, ValueError) as error:  # CheckpointError: drift, corruption, schema
            raise SpecError(f"{key}: {found.ref}: {error}") from None
        return tested, found.ref

    # MCTS runs both heads of its network; so does TRADE when its critic is the policy's checkpoint.
    one_network = key == "MCTS" or (key == "TRADE" and params.critic in ("", params.ckpt))
    ckpt, ref = pin(params.ckpt, "all" if one_network else "actor")
    params = dataclasses.replace(params, ckpt=str(ref))
    levels, dims = ckpt.levels, ckpt.dims
    if ckpt.dice_state and key in ("PREDICT", "TRADE"):
        # POLICY, BELIEF and MCTS read the dice input from the checkpoint; these two build
        # their networks' rows themselves, without it.
        raise SpecError(f"{key}: {ref} reads the dice input (obs.dice_state), which {key} does not encode yet; "
                        "play it as POLICY, BELIEF or MCTS")
    predictor, predictor_ref = None, None
    critic, critic_ref = None, None
    if key == "PREDICT":
        predictor, predictor_ref = pin(params.predictor, "aux")  # the trunk and the aux head: what the agent runs
        if predictor.dice_state:
            raise SpecError(f"PREDICT: predictor {predictor_ref} reads the dice input (obs.dice_state), which PREDICT "
                            "does not encode yet")
        params = dataclasses.replace(params, predictor=str(predictor_ref))
        _check_predict(ref, levels, predictor, predictor_ref)
    if key == "TRADE":
        critic, critic_ref = (ckpt, ref) if one_network else pin(params.critic, "critic")  # its values: what the agent reads
        if critic.dice_state:
            raise SpecError(f"TRADE: critic {critic_ref} reads the dice input (obs.dice_state), which TRADE does not "
                            "encode yet")
        params = dataclasses.replace(params, critic=str(critic_ref))  # the canonical spec always names the critic
        _check_trade(critic, critic_ref, harness)
    if ckpt.recurrent:
        # A recurrent network's memory is its seat's decision history: only the native
        # POLICY agent, and TRADE's policy inside it, keep one (MCTS leaves and BELIEF worlds
        # have none, and the Catanatron and server bridges do not replay a seat's decisions yet).
        if key not in ("POLICY", "TRADE"):
            raise SpecError(f"{key}: {ref} is a recurrent ({ckpt.header['model']['class']}) network; only POLICY "
                            "(and TRADE's policy) keeps a seat's decision history")
        if harness != "native":
            raise SpecError(f"{key}: {ref} is a recurrent ({ckpt.header['model']['class']}) network; only the "
                            "native harness keeps a seat's decision history")
    if key == "MCTS" and params.reuse and harness == "catanatron":
        # A reused search is the seat's own history too: the native harness and the server
        # bridge (ViewAgent) stream a seat's decisions; the Catanatron player decides one
        # position at a time.
        raise SpecError("MCTS: reuse=true keeps a seat's search between its decisions, which the catanatron "
                        "harness does not stream (the native and server harnesses do)")
    if key == "MCTS" and params.deadline and harness != "server":
        # A wall-clock cutoff makes a game depend on the machine and its load: no record
        # could be replayed, so only the ladder bridges (their per-move limit) take it.
        raise SpecError("MCTS: deadline stops a search by the wall clock, which only the server harness takes "
                        "(an eval's games must replay)")
    configs = [g if hasattr(g, "num_players") else load_game(g) for g in games]
    if configs and not ckpt.dims_agnostic and dims_for(configs) != dims:
        raise SpecError(f"{key}: {ref} is a {ckpt.header['model']['class']} network at dims {dims}; "
                        f"these games need {dims_for(configs)}")
    players = {g.num_players for g in configs} or {dims["max_players"]}
    level = levels["level"]
    policy_fair = level == "private" or (level == "public" and players == {2})
    if key == "POLICY":
        fair = policy_fair
    elif key == "MCTS":
        fair = not params.oracle
    elif key == "TRADE":  # the critic reads private rows (_check_trade) of worlds dealt from the seat's tracker
        fair = policy_fair and not params.oracle
    else:  # BELIEF samples worlds from what its seat saw; PREDICT reads the private row and a learned predictor
        fair = True
    if harness == "server" and key == "POLICY" and level != "private":
        raise SpecError(f"POLICY with a {level} actor reads hidden state; on the server use BELIEF")
    if harness == "server" and key == "PREDICT":
        raise SpecError("PREDICT is not played on the server harness yet (the bridge plays POLICY, MCTS and "
                        "BELIEF from views); on the server use BELIEF")
    canonical = f"{key}:" + ":".join(f"{name}={_fmt(getattr(params, name))}" for name in keyed_fields(params))
    details: dict[str, Any] = {"model": {"model": ckpt.header["model"], "levels": levels, "dims": dims,
                                         "allow_drift": params.allow_drift}}
    if key == "MCTS":
        details["search"] = search_details(search_config(params, max_players=dims["max_players"], threads=0))
    label = f"{key}:{ref.run or ref.path.name}@e{ref.epoch}"
    if predictor is not None:
        details["predictor"] = {"model": predictor.header["model"], "levels": predictor.levels,
                                "dims": predictor.dims, "allow_drift": params.allow_drift}
        label += f"+{predictor_ref.run or predictor_ref.path.name}@e{predictor_ref.epoch}"
    if critic is not None:
        details["critic"] = {"model": critic.header["model"], "levels": critic.levels, "dims": critic.dims,
                             "allow_drift": params.allow_drift}
        if critic_ref != ref:
            label += f"+critic {critic_ref.run or critic_ref.path.name}@e{critic_ref.epoch}"
    return ResolvedAgent(key=key, impl=f"catanrl.{key.lower()}", params=params, checkpoint=ref, fair=fair,
                         label=label, canonical=canonical, harness=harness, details=details,
                         predictor=predictor_ref, critic=critic_ref)


def _check_predict(ref: CheckpointRef, levels: Mapping[str, str], predictor: Checkpoint,
                   predictor_ref: CheckpointRef) -> None:
    """PREDICT's pair: a policy above ``private`` (there is something to fill) and a
    ``private`` predictor with an aux head (it reads what the policy's seat sees)."""
    if levels["level"] == "private":
        raise SpecError(f"PREDICT: {ref} is a private actor, so there is nothing to fill in; it plays as POLICY. "
                        "PREDICT runs a public or full policy on the private row plus the predictor's fill")
    header = predictor.header
    if "aux" not in (header.get("parts") or {}) or not (header["model"].get("args") or {}).get("aux"):
        raise SpecError(f"PREDICT: predictor {predictor_ref} has no aux head (model.args.aux); train one as "
                        "aux-hidden does")
    if predictor.levels["level"] != "private":
        raise SpecError(f"PREDICT: predictor {predictor_ref} reads {predictor.levels['level']} rows; the predictor "
                        "must be a private network, since it fills in what the private row hides")
    if predictor.recurrent:
        raise SpecError(f"PREDICT: predictor {predictor_ref} is a recurrent network; PREDICT runs the head on "
                        "single positions, without the seat's decision history its predictions read")


def _check_trade(critic: Checkpoint, critic_ref: CheckpointRef, harness: str) -> None:
    """TRADE's critic, v1: a stateless ``private`` network with no separate critic block, read
    on the native harness only. The agent scores one row per candidate (the mover's play-turn
    row with a stand-in partner hand of the public size, which at ``private`` is the true row),
    so a critic at another level would need world-averaged rows, a critic block a second row,
    and a recurrent critic the seat's decision history the trade rows do not carry."""
    from catanrl.envs.encoding import critic_level_of

    if harness != "native":
        raise SpecError(f"TRADE plays through the native harness, not {harness}: an offer is not an action the "
                        "Catanatron mirror can return, and the server bridge cannot negotiate")
    if critic.recurrent:
        raise SpecError(f"TRADE: critic {critic_ref} is a recurrent ({critic.header['model']['class']}) network; "
                        "its values read a seat's decision history, which the trade rows do not carry")
    levels = critic.levels
    separate = critic_level_of(levels["level"], levels["critic_level"])
    if separate is not None:
        raise SpecError(f"TRADE: critic {critic_ref} reads a separate {separate} critic block; the agent encodes one "
                        "row per candidate, at the actor's level")
    if levels["level"] != "private":
        raise SpecError(f"TRADE: critic {critic_ref} reads {levels['level']} rows; v1 reads the critic on private "
                        "rows (one row per candidate; a public or full critic needs a row per dealt world)")


def _plain(value: Any) -> Any:
    return value.name if hasattr(value, "name") else value


def _resolve_bot(key, args, named, harness) -> ResolvedAgent:
    try:
        built = REGISTRY.build({"key": key, "params": dict(zip(_param_names(key), args)) | dict(named)}, Color.RED)
    except SpecError:
        raise
    except (ParamsError, TypeError, ValueError) as error:
        raise SpecError(f"{key}: {error}") from None
    params = REGISTRY.spec_of(built)["params"]
    if harness == "native":
        if key not in NATIVE_BOTS:
            raise SpecError(f"{key} is a Catanatron bot; the native harness plays {', '.join(MODEL_KEYS + NATIVE_BOTS)}")
        if key == "F" and (params.get("value_fn") != "base" or params.get("epsilon") is not None):
            raise SpecError("native F plays the base value function without epsilon")
    canonical = ":".join([key] + [f"{k}={_fmt(v)}" for k, v in params.items() if v is not None])
    return ResolvedAgent(key=key, impl="native" if harness == "native" else type(built).__name__,
                         params=params, checkpoint=None, fair=False, label=key, canonical=canonical,
                         harness=harness, details={"params": params})


def _llm_params(args: Sequence[Any], named: Mapping[str, Any]) -> Any:
    from catanrl.agents.llm.model import STUB_KINDS, STUB_PREFIX, is_stub
    from catanrl.agents.llm.player import LlmPlayer
    from catanrl.agents.llm.prompts import STRATEGIES

    try:
        params = build_params(LlmPlayer, list(args), dict(named))
    except (ParamsError, TypeError) as error:
        raise SpecError(f"LLM: {error}") from None
    if not params.model or "${" in params.model:
        raise SpecError("LLM needs a model (an OpenRouter id, or stub/first, stub/random, stub/scripted)")
    if is_stub(params.model) and params.model[len(STUB_PREFIX):] not in STUB_KINDS:
        raise SpecError(f"LLM: unknown stub {params.model!r}; one of " + ", ".join(STUB_PREFIX + k for k in STUB_KINDS))
    if params.strategy not in STRATEGIES:
        raise SpecError(f"LLM: strategy must be one of {STRATEGIES}, not {params.strategy!r}")
    if params.max_tokens < 1 or params.retries < 0 or params.temperature < 0:
        raise SpecError("LLM: max_tokens must be positive, retries and temperature non-negative")
    return params


def _llm_canonical(params: Any) -> str:
    fields = [f.name for f in dataclasses.fields(params)]
    return f"{LLM_KEY}:" + ":".join(f"{name}={_fmt(getattr(params, name))}" for name in fields)


def _resolve_llm(args: Sequence[Any], named: Mapping[str, Any], harness: str) -> ResolvedAgent:
    """A language model player: Catanatron harness only; fair, since it reads the public
    state text (``catanrl.agents.llm.render``, pinned by test)."""
    params = _llm_params(args, named)
    if harness != "catanatron":
        raise SpecError(f"LLM plays through the catanatron harness, not {harness} "
                        "(catanrl eval ... --harness catanatron, or harness: catanatron in eval.final)")
    return ResolvedAgent(key=LLM_KEY, impl="catanrl.llm", params=params, checkpoint=None, fair=True,
                         label=f"{LLM_KEY}:{params.model}:{params.strategy}", canonical=_llm_canonical(params),
                         harness=harness, details={"params": dataclasses.asdict(params)})


def stub_llm_spec(spec: str, stub: str = "stub/random") -> str:
    """``spec`` with a real model replaced by ``stub`` (a smoke plan pays for nothing); a stub
    model, or another key, is returned as it is."""
    from catanrl.agents.llm.model import is_stub

    key, args, named = parse_spec(spec)
    if key != LLM_KEY:
        return spec
    params = _llm_params(args, named)
    if is_stub(params.model):
        return spec
    return _llm_canonical(dataclasses.replace(params, model=stub))


def _param_names(key: str) -> list[str]:
    from catanatron.params import schema_of

    return [entry["name"] for entry in schema_of(REGISTRY.lookup(key))]


def player(spec: str, color: Color) -> Player:
    """A Catanatron Player for any spec (catanrl's or a registry bot)."""
    return resolve_agent(spec, harness="catanatron").player(color)


# ---------------------------------------------------------------- Catanatron players


class CatanrlPlayer(Player):
    """Base of POLICY/MCTS/BELIEF/PREDICT as Catanatron players.

    ``decide`` mirrors the Catanatron game on cppanatron (replaying its action
    records with their dice, card and steal outcomes, so every prompt is
    exact), then runs the native agent at batch 1.
    """

    KEY = ""

    def __init__(self, color: Color, params: Any = None, *, resolved: ResolvedAgent | None = None) -> None:
        super().__init__(color, params)
        self._resolved = resolved
        self._native = None
        self._mirror: dict[str, Any] | None = None

    def _agent(self):
        if self._resolved is None:
            self._resolved = resolve_agent({"key": self.KEY, "params": dataclasses.asdict(self.params)},
                                           harness="catanatron")
        if self._native is None:
            native = self._resolved.native(infer_rows=1)
            if getattr(native, "recurrent", False):
                raise RuntimeError(f"{self.KEY}: a recurrent network needs its seat's decision history, which "
                                   "the Catanatron player does not replay")
            self._native = native
        return self._native

    def preflight(self) -> None:
        """Load the checkpoint now (the harness's preflight), so a bad ref fails before any game."""
        self._agent()

    def reset_state(self) -> None:
        self._mirror = None

    def decide(self, game, playable_actions):
        if len(playable_actions) == 1:
            return playable_actions[0]
        agent = self._agent()
        mirror = self._sync(game, agent)
        native_game, seat = mirror["game"], mirror["seat"]
        from cppanatron.catanatron import from_catanatron_action

        from catanrl.seeding import derive_seed

        row = agent.encode(native_game, seat)[None]
        offset, (size,) = agent.encoder.layout()["action_mask"]
        mask = row[:, offset:offset + size]
        seed = derive_seed(int(game.seed), "decide", seat, mirror["ply"])  # ply: the seat's actions so far
        index = agent.act(row, mask, np.array([seed], dtype=np.uint64),
                          games=[native_game] if agent.needs_games else None,
                          trackers=[mirror["tracker"]] if agent.needs_trackers else None)[0]
        chosen = tuple(agent.action_space.decode(native_game, int(index)))
        for action in playable_actions:
            if tuple(from_catanatron_action(action)) == chosen:
                return action
        raise RuntimeError(f"{self.KEY} chose {chosen}, which Catanatron does not offer")

    @staticmethod
    def _fit(agent, native) -> None:
        """Play at the game's dims (a dims-agnostic network rebinds, another refuses) and
        refuse a map the network would misread (the cnn's board check), as the harness and
        the bridge do, once per mirrored game."""
        from catanrl.envs.encoding import covering_dims

        need = covering_dims([native.board.map], native.num_players)
        have = agent.dims
        if any(need[k] > have[k] for k in need):
            agent.bind({k: max(need[k], have[k]) for k in need})
        agent.check_maps([native.board.map])

    def _sync(self, game, agent) -> dict[str, Any]:
        """The cppanatron mirror of ``game``, with any new actions replayed."""
        import cppanatron as cpp
        from cppanatron.parity import CHANCE_ACTIONS, CppanatronParityGame

        records = game.state.action_records
        m = self._mirror
        # Rebuild unless the game only grew since the last sync (an undo rewrites the log).
        if m is None or m["id"] != game.id or records[:len(m["records"])] != m["records"]:
            native = _native_game(game)
            self._fit(agent, native)
            seat = list(game.state.colors).index(self.color)
            tracker = cpp.HandTracker(native, seat, agent.tracker_mode) if agent.needs_trackers else None
            m = self._mirror = {"id": game.id, "game": native, "seat": seat, "tracker": tracker, "records": [],
                                "ply": 0}
        from catanatron.models.enums import Action, ActionType
        from cppanatron.catanatron import from_catanatron_action

        parity = CppanatronParityGame(m["game"])
        for record in records[len(m["records"]):]:
            action = record.action
            if action.action_type in (ActionType.ROLL, ActionType.BUY_DEVELOPMENT_CARD):
                action = Action(action.color, action.action_type, None)  # the record holds the outcome
            outcome = record.result if action.action_type in CHANCE_ACTIONS else None
            before = m["game"].copy() if m["tracker"] is not None else None
            parity.execute(action, outcome)
            if m["tracker"] is not None:
                m["tracker"].observe(before, from_catanatron_action(action), m["game"])
        m["records"] = list(records)
        m["ply"] = sum(1 for r in records if r.action.color == self.color)
        return m


def _native_game(game):
    """A fresh cppanatron game with ``game``'s seating, board and rules.

    The starting bank, deck and pieces follow from conservation: what the
    bank holds plus every hand (and every played card, every built piece).
    """
    import cppanatron as cpp
    from catanatron.models.enums import DEVELOPMENT_CARDS, RESOURCES
    from catanatron.state_functions import (
        get_dev_cards_in_hand,
        get_played_dev_cards,
        get_player_buildings,
        get_player_freqdeck,
    )
    from cppanatron.catanatron import from_catanatron_color, map_spec_from_catanatron

    state = game.state
    colors = list(state.colors)
    bank = [int(state.resource_freqdeck[i]) + sum(get_player_freqdeck(state, c)[i] for c in colors)
            for i in range(len(RESOURCES))]
    deck = [state.development_listdeck.count(card) + sum(get_dev_cards_in_hand(state, c, card)
                                                        + get_played_dev_cards(state, c, card) for c in colors)
            for card in DEVELOPMENT_CARDS]
    first = colors[0]

    def pieces(kind: str, *built: str) -> int:
        return int(state.player_state[f"P0_{kind}_AVAILABLE"]) + sum(
            len(get_player_buildings(state, first, b)) for b in built)

    rules = cpp.GameRules(vps_to_win=int(game.vps_to_win), discard_limit=int(state.discard_limit),
                          friendly_robber=bool(state.friendly_robber), resource_bank=tuple(bank),
                          development_deck=tuple(deck), roads_per_player=pieces("ROADS", "ROAD"),
                          settlements_per_player=pieces("SETTLEMENTS", "SETTLEMENT"),
                          cities_per_player=pieces("CITIES", "CITY"))
    catan_map = cpp.CatanMap.from_spec(map_spec_from_catanatron(state.board.map))
    return cpp.Game([from_catanatron_color(c) for c in colors], map=catan_map, rules=rules, seed=int(game.seed))


class PolicyPlayer(CatanrlPlayer):
    """A catanrl network's policy (argmax, or a seeded sample)."""

    KEY = "POLICY"
    Params = PolicyParams


class MctsPlayer(CatanrlPlayer):
    """Batched PUCT/Gumbel search with a catanrl network (dets: sampled worlds)."""

    KEY = "MCTS"
    Params = MctsParams


class BeliefPlayer(CatanrlPlayer):
    """A catanrl policy averaged over worlds sampled from its hand tracker."""

    KEY = "BELIEF"
    Params = BeliefParams


class PredictPlayer(CatanrlPlayer):
    """A public/full catanrl policy on the private row with the other seats' hidden features
    filled in by a predictor network's aux head (DESIGN 2.1)."""

    KEY = "PREDICT"
    Params = PredictParams


class TradePlayer(CatanrlPlayer):
    """A catanrl policy that also offers, answers and confirms domestic trades by its critic.
    It plays natively only: resolution refuses the other harnesses, so ``decide`` is never
    reached (the mirror returns one action, and an offer starts a negotiation)."""

    KEY = "TRADE"
    Params = TradeParams

    def decide(self, game, playable_actions):
        raise RuntimeError("TRADE plays through the native harness only; resolve it with harness='native'")


_PLAYERS = {"POLICY": PolicyPlayer, "MCTS": MctsPlayer, "BELIEF": BeliefPlayer, "PREDICT": PredictPlayer,
            "TRADE": TradePlayer}


def register(registry: PlayerRegistry = REGISTRY) -> None:
    """Make POLICY, MCTS, BELIEF, PREDICT, TRADE and LLM buildable by key. Idempotent."""
    import catanatron.players  # noqa: F401  (registers the builtins first)

    from catanrl.agents.llm.player import LlmPlayer

    for key, cls in {**_PLAYERS, LLM_KEY: LlmPlayer}.items():
        if registry.get(key) is not cls:
            registry.register(key, cls, replace=True)

"""Native agents: networks playing cppanatron games in batches.

``make_native_agent(resolved, device=..., infer_rows=...)`` turns a resolved
agent spec (``catanrl.agents.spec.ResolvedAgent``) into one of:

* :class:`PolicyAgent` (``POLICY``): the actor's argmax, or a sample at
  ``temperature`` from a per-decision seed (never torch's global RNG);
* :class:`MctsAgent` (``MCTS``): one SearchPool search per decision, all of a
  batch's decisions in lockstep; ``dets = K`` samples K root worlds from the
  deciding seat's hand tracker (``world_choice = likely``: the K most likely
  deals instead, each searched by its probability), ``oracle = true`` searches
  the true game;
* :class:`BeliefAgent` (``BELIEF``): the policy averaged over K worlds
  sampled from the deciding seat's hand tracker;
* :class:`PredictAgent` (``PREDICT``): a public/full policy on one row, the
  private row with the other seats' hidden features filled in by a private
  network's aux head (DESIGN 2.1);
* :class:`catanrl.agents.trade.TradeAgent` (``TRADE``): a policy that also
  proposes, answers and confirms domestic trades by a critic's per-seat
  values, played through ``VecEnv.set_action`` since trades are outside the
  action space;
* :class:`BotAgent` (``F``, ``R``): marks a seat the harness plays with the
  engine's bots.

Agents that sample worlds have a ``tracker_mode`` (``cpp.TrackerMode``, from
the ``tracker`` param): the harness keeps VecEnv's trackers in exact mode when
any agent asks for it, and every agent passes its own mode as the deal, so a
pool agent deals the pool from an exact tracker and an exact agent given a
pool tracker fails loudly rather than silently degrading.

The harness drives every agent the same way: ``bind(dims)`` once (graph
networks are rebuilt at the harness's dims, which leaves their outputs
unchanged), then ``act(rows, masks, decision_seeds, games=..., trackers=...)``
per batch of decisions, returning indices into the
``GraphActionSpace`` of those dims. ``rows`` are encoded at ``agent.level``,
with the dice input when ``agent.dice_state`` (the network's, from its
checkpoint; BELIEF's worlds and MCTS's leaves get it from the same encoder);
agents with ``needs_games`` also get copies of the games, and those with
``needs_trackers`` the deciding seats' hand trackers. A recurrent POLICY
(``needs_memory``) also gets ``streams`` (an id per row that is stable for
one seat of one game, ``env * max_players + seat``, which MCTS with ``reuse``
reads as the env) and ``first`` (whether this is that seat's first decision
of the game): its memory is the
sequence of a seat's own decisions, zero at the first, so rows are the same
whatever env slot a game plays in. MCTS and BELIEF refuse a recurrent
network: a leaf or a sampled world has no decision history of its own.

A trade prompt (a responder's DECIDE_TRADE, a proposer's DECIDE_ACCEPTEES:
an acting row whose mask has no legal index) goes to ``respond_trade(games,
seeds, ...)``, which returns one ``cpp.Action`` per game for the harness to
play through ``VecEnv.set_action``; every agent but TRADE rejects or cancels.
"""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import cppanatron as cpp
import numpy as np
import torch

from catanrl.envs.encoding import (
    HIDDEN_FEATURES,
    action_size,
    check_dims,
    critic_level_of,
    dice_state_of,
    hidden_feature_indices,
    make_encoder,
    row_layout,
    shown_hidden_features,
)
from catanrl.models import CatanModel, build_model
from catanrl.models.rows import feature_names
from catanrl.search.dedup import DedupEvaluator
from catanrl.search.evaluator import BatchEvaluator
from catanrl.search.pipeline import Group, Pipeline, eval_pipeline, run_groups
from catanrl.search.pool import NetworkCache, eval_cache_mb, make_pool, run_pools, search_config
from catanrl.seeding import derive_seed as _derive_seed


def _param(params: Any, key: str, default: Any = None) -> Any:
    if isinstance(params, Mapping):
        return params.get(key, default)
    return getattr(params, key, default)


def tracker_mode_of(params: Any) -> cpp.TrackerMode:
    """The engine tracker mode of an agent's ``tracker`` param (default pool)."""
    modes = {"pool": cpp.TrackerMode.POOL, "exact": cpp.TrackerMode.EXACT}
    mode = str(_param(params, "tracker", "pool") or "pool")
    if mode not in modes:
        raise ValueError(f"tracker must be pool or exact, not {mode!r}")
    return modes[mode]


class NativeAgent:
    """Base: a network at some dims and level, evaluated in strict padded batches."""

    key = "NATIVE"
    needs_games = False
    needs_trackers = False
    tracker_mode = cpp.TrackerMode.POOL
    needs_memory = False

    def __init__(self, model: CatanModel, params: Any, *, device: str, infer_rows: int,
                 mode: str = "strict", heads: str = "both", reads_level: str | None = None) -> None:
        self.params = params
        self.device = device
        self.infer_rows = int(infer_rows)
        self.mode = mode
        self.heads = heads
        #: The level of the rows the agent reads (``act``'s ``rows``, ``encode``): the
        #: network's, unless the agent builds the network's rows itself (PREDICT).
        self.level = reads_level or model.levels["level"]
        #: Whether those rows carry the dice input (the network's ``obs.dice_state``).
        self.dice_state = dice_state_of(model.levels)
        if self.dice_state and reads_level is not None:
            raise ValueError(f"{self.key} builds the network's rows itself and has no dice input yet")
        self._weights = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        self._spec = model.spec
        self._levels = dict(model.levels)
        self.dims_agnostic = model.dims_agnostic
        self.recurrent = bool(getattr(model, "recurrent", False))
        if self.recurrent and not self.needs_memory:
            raise ValueError(f"{self.key} cannot play a recurrent network (class {model.spec['class']}): "
                             "only POLICY keeps a seat's decision history")
        if critic_level_of(self._levels["level"], self._levels["critic_level"]) is not None and (
                heads == "policy" or not model.reads_critic_block):
            # Decisions read only the actor: drop the critic block (it has the players block's
            # width, so the same weights load) and play from actor-level rows. Searches keep it
            # when the critic reads it (their leaves come from an ActorCriticEncoder); a block
            # no head reads (a shared trunk's aux targets) is dropped for searches too.
            self._levels["critic_level"] = self._levels["level"]
            model = self._rebuild(dict(model.dims))
        self._set_model(model)

    def _rebuild(self, dims: dict) -> CatanModel:
        critic = critic_level_of(self._levels["level"], self._levels["critic_level"])
        model = build_model(self._spec, dims=dims, levels=self._levels, num_actions=action_size(dims),
                            layout=row_layout(dims, self._levels["level"], critic, self.dice_state))
        model.load_state_dict(self._weights)
        return model

    def _set_model(self, model: CatanModel) -> None:
        self.model = model
        self.dims = dict(model.dims)
        self.encoder = make_encoder(self.dims, self.level, self.dice_state)
        self.action_space = self.encoder.action_space
        self.evaluator = BatchEvaluator(model, device=self.device, infer_rows=self.infer_rows,
                                        mode=self.mode, heads=self.heads,
                                        kernels=str(_param(self.params, "kernels", "torch") or "torch"))

    def bind(self, dims: Mapping[str, int]) -> None:
        """Play at ``dims``: rebuild a dims-agnostic network there."""
        dims = check_dims(dims)
        if dims == self.dims:
            return
        if not self.dims_agnostic:
            raise ValueError(f"{self.key}: this network was trained at dims {self.dims} and is "
                             f"not dims-agnostic; the games need {dims}")
        self._set_model(self._rebuild(dims))

    def check_maps(self, maps: Iterable[Any]) -> None:
        """Refuse maps the network would misread at these dims (the cnn's board check)."""
        self.model.check_maps(maps)

    def encode(self, game: cpp.Game, seat: int) -> np.ndarray:
        return self.encoder.encode(game, seat)

    def act(self, rows: np.ndarray, masks: np.ndarray, decision_seeds: np.ndarray, *,
            games: Sequence[cpp.Game] | None = None,
            trackers: Sequence[cpp.HandTracker | None] | None = None,
            streams: np.ndarray | None = None, first: np.ndarray | None = None) -> np.ndarray:
        raise NotImplementedError

    def respond_trade(self, games: Sequence[cpp.Game], decision_seeds: np.ndarray, *,
                      trackers: Sequence[cpp.HandTracker | None] | None = None,
                      streams: np.ndarray | None = None, first: np.ndarray | None = None) -> list[cpp.Action]:
        """The seat's answer at each game's trade prompt (one ``cpp.Action`` per game, played
        through ``VecEnv.set_action``): REJECT at DECIDE_TRADE and CANCEL at DECIDE_ACCEPTEES,
        what an agent without a trade judgement does. The row counts as a decision (the
        seeds, streams and first flags are the harness's as for ``act``); only TRADE reads
        them."""
        from catanrl.agents.trade import default_trade_action  # trade.py builds on this module

        return [default_trade_action(game) for game in games]


def _choose(logits: np.ndarray, masks: np.ndarray, seeds: np.ndarray, *, sample: bool,
            temperature: float) -> np.ndarray:
    """Argmax over legal actions, or a sample from a per-decision seed."""
    logits = np.where(masks > 0, logits.astype(np.float64), -np.inf)
    if not sample:
        return logits.argmax(axis=1)
    out = np.empty(len(logits), dtype=np.int64)
    for i, (row, seed) in enumerate(zip(logits, seeds)):
        scaled = row / max(float(temperature), 1e-8)
        probs = np.exp(scaled - scaled.max())
        probs /= probs.sum()
        out[i] = np.random.default_rng(int(seed)).choice(len(probs), p=probs)
    return out


class PolicyAgent(NativeAgent):
    key = "POLICY"

    def __init__(self, model, params, *, device, infer_rows, mode="strict") -> None:
        self.needs_memory = bool(getattr(model, "recurrent", False))
        super().__init__(model, params, device=device, infer_rows=infer_rows, mode=mode, heads="policy")
        self.sample = bool(_param(params, "sample", False))
        self.temperature = float(_param(params, "temperature", 1.0))
        #: stream id -> (h, c) after the seat's last decision; entries of finished games are
        #: overwritten at the next game's first decision in that stream.
        self._memory: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def act(self, rows, masks, decision_seeds, *, games=None, trackers=None, streams=None, first=None):
        if not self.needs_memory:
            logits, _ = self.evaluator(rows)
        else:
            logits = self._recall(rows, streams, first)
        return _choose(logits, masks, decision_seeds, sample=self.sample, temperature=self.temperature)

    def _recall(self, rows: np.ndarray, streams, first) -> np.ndarray:
        """Decide from each row's memory and keep the stepped memory."""
        if streams is None or first is None:
            raise ValueError("POLICY with a recurrent network decides from streams and first (its rows' memory)")
        streams = np.asarray(streams, dtype=np.int64).reshape(-1)
        first = np.asarray(first, dtype=bool).reshape(-1)
        if len(streams) != len(rows) or len(first) != len(rows):
            raise ValueError("streams and first need one entry per row")
        if len(set(streams.tolist())) != len(streams):
            raise ValueError("a stream decides once per batch")
        size = self.evaluator.hidden_size
        h = np.zeros((len(rows), size), dtype=np.float32)
        c = np.zeros((len(rows), size), dtype=np.float32)
        for i, (stream, fresh) in enumerate(zip(streams.tolist(), first.tolist())):
            if not fresh:
                if stream not in self._memory:
                    raise ValueError(f"stream {stream} has no memory: its first decision was not marked first")
                h[i], c[i] = self._memory[stream]
        logits, _, h, c = self.evaluator.step(rows, h, c)
        for i, stream in enumerate(streams.tolist()):
            self._memory[stream] = (h[i].copy(), c[i].copy())
        return logits


class BeliefAgent(NativeAgent):
    key = "BELIEF"
    needs_games = True
    needs_trackers = True

    def __init__(self, model, params, *, device, infer_rows, mode="strict") -> None:
        super().__init__(model, params, device=device, infer_rows=infer_rows, mode=mode, heads="policy")
        self.worlds = int(_param(params, "worlds", 16))
        self.aggregate = str(_param(params, "aggregate", "mean_prob"))
        self.tracker_mode = tracker_mode_of(params)
        if self.worlds < 1 or self.aggregate not in ("mean_prob", "mean_logit"):
            raise ValueError("BELIEF needs worlds >= 1 and aggregate mean_prob or mean_logit")

    def act(self, rows, masks, decision_seeds, *, games=None, trackers=None, streams=None, first=None):
        if games is None or trackers is None:
            raise ValueError("BELIEF decides from games and hand trackers")
        k = self.worlds
        world_rows = np.empty((len(games) * k, self.encoder.size), dtype=np.float32)
        for i, (game, tracker, seed) in enumerate(zip(games, trackers, decision_seeds)):
            seat = game.current_player_index
            for w in range(k):
                world = cpp.sample_world(game, tracker, seed=_derive_seed(int(seed), "world", w),
                                         deal=self.tracker_mode)
                self.encoder.encode_into(world, seat, world_rows[i * k + w])
        logits, _ = self.evaluator(world_rows)
        logits = logits.reshape(len(games), k, -1).astype(np.float64)
        legal = masks[:, None, :] > 0
        logits = np.where(legal, logits, -np.inf)
        if self.aggregate == "mean_logit":
            score = np.where(masks > 0, np.where(legal, logits, 0.0).mean(axis=1), -np.inf)
        else:
            probs = np.exp(logits - logits.max(axis=2, keepdims=True))
            probs /= probs.sum(axis=2, keepdims=True)
            score = np.where(masks > 0, probs.mean(axis=1), -np.inf)
        return score.argmax(axis=1)


class PredictAgent(NativeAgent):
    """``PREDICT``: the policy (a ``public`` or ``full`` network) decides on the private row of
    the deciding seat with, for every other present seat, the hidden features its level
    shows (:func:`~catanrl.envs.encoding.shown_hidden_features`: the hand per resource for
    ``public``, all 15 for ``full``) overwritten by the predictor's aux head, run on that same
    private row. ``private + fill == <level>`` row for row (pinned by test), so the policy
    sees exactly the row it was trained on, with predictions in place of the truth.

    ``round=true`` snaps each prediction onto the encoder's grid: a count over the rules'
    total (the bank per resource, the deck per kind, the points to win, read from each game's
    rules as the encoder does), the playable flags to 0/1. Flags are rounded independently of
    the counts (a predicted playable card with a predicted count of 0 stays as predicted).
    """

    key = "PREDICT"
    needs_games = True

    def __init__(self, model, params, *, device, infer_rows, mode="strict", predictor: CatanModel | None = None
                 ) -> None:
        if predictor is None:
            raise ValueError("PREDICT needs its predictor network (the aux-head checkpoint)")
        if not getattr(predictor, "aux", False):
            raise ValueError("PREDICT: the predictor has no aux head (model.args.aux)")
        if predictor.levels["level"] != "private":
            raise ValueError(f"PREDICT: the predictor reads {predictor.levels['level']} rows; it must be private")
        if getattr(predictor, "recurrent", False) or getattr(model, "recurrent", False):
            raise ValueError("PREDICT cannot play a recurrent network: a filled row has no decision history")
        self.policy_level = model.levels["level"]
        if self.policy_level == "private":
            raise ValueError("PREDICT: a private policy has nothing to fill in; it plays as POLICY")
        self.sample = bool(_param(params, "sample", False))
        self.temperature = float(_param(params, "temperature", 1.0))
        self.round = bool(_param(params, "round", False))
        self._predictor_weights = {k: v.detach().cpu() for k, v in predictor.state_dict().items()}
        self._predictor_spec = predictor.spec
        if not predictor.dims_agnostic:
            raise ValueError("PREDICT: the predictor must be dims-agnostic (a graph network)")
        #: Which of HIDDEN_FEATURES (by position) the fill writes: those the policy's level shows.
        shown = shown_hidden_features(self.policy_level)
        self.fill_features = [k for k, name in enumerate(HIDDEN_FEATURES) if name in shown]
        super().__init__(model, params, device=device, infer_rows=infer_rows, mode=mode, heads="policy",
                         reads_level="private")

    def _set_model(self, model: CatanModel) -> None:
        super()._set_model(model)
        dims = self.dims
        # The predictor at the policy's dims, on private rows (no critic block: the agent reads
        # actor-level rows; the same weights load), evaluated like the policy.
        predictor = build_model(self._predictor_spec, dims=dims, levels={"level": "private"},
                                num_actions=action_size(dims), layout=row_layout(dims, "private"))
        predictor.load_state_dict(self._predictor_weights)
        self.predictor = predictor
        self.predictor_evaluator = BatchEvaluator(predictor, device=self.device, infer_rows=self.infer_rows,
                                                  mode=self.mode, heads="aux")
        self.num_features = int(predictor.aux_head.num_features)
        if self.num_features != len(HIDDEN_FEATURES):
            raise ValueError(f"PREDICT: the predictor predicts {self.num_features} features, not {len(HIDDEN_FEATURES)}")
        # Where the fill goes in a private row: the players block, each slot's hidden features.
        offset, (players, width) = self.encoder.layout()["players"]
        self.players_span = (int(offset), int(players), int(width))
        names = feature_names(dims, "private")["players"]
        self.hidden_index = hidden_feature_indices(names)
        self.present_index = names.index("present")
        if self.model.obs_size != self.encoder.size:
            raise ValueError("PREDICT: the policy's row and the private row differ in size")

    def predict(self, rows: np.ndarray) -> np.ndarray:
        """The predictor's aux output on private rows: [B, P-1, F] (row k = slot k+1), in the
        encoder's scale."""
        flat, _ = self.predictor_evaluator(rows)
        return flat.reshape(len(rows), self.dims["max_players"] - 1, self.num_features)

    def policy_rows(self, rows: np.ndarray, games: Sequence[cpp.Game] | None = None) -> np.ndarray:
        """The rows the policy decides on: ``rows`` (private) with, for each other present
        seat, the hidden features the policy's level shows replaced by the predictions
        (rounded with ``round``). ``games`` give the rules' totals for rounding."""
        rows = np.ascontiguousarray(rows, dtype=np.float32)
        predicted = self.predict(rows)
        if self.round:
            if games is None:
                raise ValueError("PREDICT with round=true reads each game's rules for the totals")
            predicted = self.round_predictions(predicted, games)
        out = rows.copy()
        offset, players, width = self.players_span
        block = out[:, offset : offset + players * width].reshape(len(out), players, width)
        present = block[:, 1:, self.present_index] > 0                        # [B, P-1]
        for k in self.fill_features:
            column = block[:, 1:, self.hidden_index[k]]
            column[...] = np.where(present, predicted[:, :, k], column)
        return out

    @staticmethod
    def round_predictions(predicted: np.ndarray, games: Sequence[cpp.Game]) -> np.ndarray:
        """Each prediction snapped to the nearest value the encoder can write: ``count /
        total`` (as the engine computes it: a double ratio cast to float32) for the actual
        VP over the game's points to win, the hand per resource over the rules' bank and
        the development cards per kind over the rules' deck; the playable flags to 0/1."""
        out = np.empty_like(predicted)
        for i, game in enumerate(games):
            rules = game.rules
            totals = [int(game.vps_to_win), *(int(n) for n in rules.resource_bank),
                      *(int(n) for n in rules.development_deck)]
            for k, total in enumerate(totals):
                if total <= 0:
                    out[i, :, k] = 0.0
                    continue
                counts = np.clip(np.rint(predicted[i, :, k].astype(np.float64) * total), 0, total)
                out[i, :, k] = (counts / float(total)).astype(np.float32)
            out[i, :, len(totals):] = (predicted[i, :, len(totals):] >= 0.5).astype(np.float32)
        return out

    def act(self, rows, masks, decision_seeds, *, games=None, trackers=None, streams=None, first=None):
        if games is None:
            raise ValueError("PREDICT decides from games (their rules give the fill's totals)")
        if len(games) != len(rows):
            raise ValueError("PREDICT needs one game per row")
        logits, _ = self.evaluator(self.policy_rows(rows, games))
        return _choose(logits, masks, decision_seeds, sample=self.sample, temperature=self.temperature)


#: ``kernels=fused16``: the most a half-precision value may be from the float32 kernels' value of
#: the same row at an MCTS agent's check before a model's first searches (the tolerance of
#: ``SelfPlay.check_kernels``; rounding moved a value by at most 1.5e-3 on 53,000 real rows).
HALF_VALUE_TOLERANCE = 1e-2
#: The acting rows that check takes (the first of the agent's first decision).
HALF_CHECK_ROWS = 64


class MctsAgent(NativeAgent):
    """``MCTS``: one SearchPool search per decision.

    With ``reuse`` a seat's search outlives its decision: at the stream's next decision
    it is re-rooted at the action played (``SearchPool.advance``, keeping the subtree and
    starting a fresh budget) when the game handed is exactly the previous game plus that
    action (``search_equivalent``: a chance action, another seat's move or a forced move
    in between diverge) and the engine keeps the worlds; otherwise a fresh search starts.
    Rows then depend on the stream's history, so ``reuse`` is keyed and the agent
    ``needs_memory`` (``streams`` and ``first``, with ``streams = env * max_players +
    seat`` as the harness hands them). A seat's first decision of a game means its
    env's previous game is over, so it drops every live search of that env; a seat of
    the new game that decided already loses nothing, since that first decision is a
    move between its own and its next decision would diverge anyway. Live searches are
    therefore at most one per seat the agent holds in an env's current game, each a
    full search's retained subtree (about 12 MB at 1024 sims in 4p), so budget
    ``num_envs x MCTS seats x 12 MB``. An error in ``act`` and a ``bind`` to new dims
    empty the pool and restart every stream: each stream's next decision must be
    marked ``first`` again. A caller that learns a game is over before a first decision
    reaches its env (the server bridge, at the game's last message) drops the env's
    searches with :meth:`forget`. ``counters``: ``decisions``, ``fresh``, ``reused``,
    ``dropped_first`` (live searches dropped at a first decision), ``dropped_over``
    (dropped by ``forget``), ``refused_diverged`` (the game is not the previous one plus
    the action played; a search dropped by another seat's first decision counts here at
    its next decision, since that move diverged it) and ``refused_engine`` (``advance``
    returned false) and ``cut`` (searches ``deadline`` or ``stop_at`` ended before their
    budget); ``search_stats`` sums ``SearchStats`` over every search run.

    ``reuse_check`` is how the game handed is matched against the previous game plus
    the action played: ``"exact"`` (``search_equivalent``) on the native harness, whose
    games are the real ones; ``"view"`` (:meth:`_same_view`) on the server bridge, whose
    games are replayed from a seat's views with placeholder hidden cards and an RNG of
    their own, so only what the seat sees can be compared.

    ``dedup`` (execution-only, on by default) evaluates byte-identical leaf rows once, bitwise
    neutral under a strict evaluator: in the engine's evaluation cache (``cache``, a
    :class:`~catanrl.search.pool.NetworkCache` of ``CATANRL_EVAL_CACHE_MB`` megabytes, 256
    unless set; ``cache_stats`` counts its leaves), which hashes the leaves' rows on the pool's
    threads, keeps their outputs across rounds and decisions and hands the evaluator only the
    rows it does not know. The table is this agent's and this network's alone: every
    ``_set_model`` (the constructor, a ``bind`` to other dims) starts an empty one, and before
    each decision's searches it is cleared if the evaluator is another object or a weight of
    its network was written since (``NetworkCache.sync``). ``CATANRL_EVAL_CACHE_MB=0`` is the
    path before it: :class:`~catanrl.search.dedup.DedupEvaluator` around the evaluator, which
    hashes in Python, only where a merge can save a forward, and also merges the roots' rows
    (the engine gives every root a row of its own). Neither the variable nor ``dedup`` is in
    a key.

    ``kernels=fused16`` (keyed: an agent of its own) searches on the half-precision kernels,
    whose outputs are within half's rounding of ``fused``'s. A strict evaluator's rows are
    still their own whatever their batch (an overflowing half included:
    ``BatchEvaluator._resolve``), so the cache above and a replay hold as they do for
    ``fused``. Before a model's first searches the agent holds the half values of up to
    :data:`HALF_CHECK_ROWS` of the rows it is asked to act on against the float32 kernels' own
    (``evaluator.exact``) and refuses to search past :data:`HALF_VALUE_TOLERANCE`: weights on
    which half's rounding is no longer small are told at once, not found in a score.

    On a CUDA device the searches' rounds go through self-play's pipeline
    (:func:`~catanrl.search.pipeline.run_groups`): the leaves are collected into page-locked
    rows, a round's forwards are queued without a wait between them, and the outputs are
    waited for once a round. The chunks, their padding and the graphs are the evaluator's
    own, and a strict evaluator's half overflow is resolved row by row there too
    (``Pipeline(resolve=True)``), so the games are those of the serial loop
    (:func:`~catanrl.search.pool.run_pools`). That loop stays for what the pipeline does not
    queue (:meth:`_queue`: an evaluator that is not ``BatchEvaluator`` itself, such as the
    Python dedup's wrapper or the analyst's ONNX session, and a CPU, where nothing is
    asynchronous), and ``CATANRL_EVAL_PIPELINE=0`` sends every search through it (``=1``:
    the pipeline on a CPU too). The variable is in no key.

    ``groups`` (execution-only, 1 unless set) splits the searches of one ``act`` over that
    many pools (``pools``; ``pool`` is the first), all on the one cache, which the pipeline
    runs as its groups: the device evaluates one pool's leaves while the engine collects and
    applies the others', as self-play's searches do. With ``reuse`` a stream's searches are
    its env's pool's (env ``%`` groups, streams being ``env * max_players + seat``), so a
    kept tree stays where it lives; without it the rows of a batch alternate. Every search
    is its own seed and tree, so under a strict evaluator the games are those of one group,
    bit for bit. Where the pipeline does not serve, the pools run in lockstep (``run_pools``).
    """

    key = "MCTS"
    needs_games = True

    def __init__(self, model, params, *, device, infer_rows, mode="strict") -> None:
        self.reuse = bool(_param(params, "reuse", False))
        self.dedup = bool(_param(params, "dedup", True))
        #: Search groups (the spec's ``groups``; 1: every search in one pool).
        self.groups = int(_param(params, "groups", 1))
        if self.groups < 1:
            raise ValueError("MCTS: groups counts search groups (>= 1)")
        #: The pipeline's page-locked rows by group, kept across models and binds.
        self._batches: dict = {}
        super().__init__(model, params, device=device, infer_rows=infer_rows, mode=mode, heads="both")
        # After super().__init__, which refuses a recurrent network while needs_memory is off.
        self.needs_memory = self.reuse
        self.config = search_config(params, max_players=model.num_players)
        self.needs_trackers = self.config.determinizations > 0
        self.tracker_mode = tracker_mode_of(params)
        self.temperature = float(_param(params, "temperature", 0.0))
        #: "search": the engine's choice; "value": the best-valued final candidate (the spec's ``pick``).
        self.pick = str(_param(params, "pick", "search") or "search")
        if self.pick not in ("search", "value"):
            raise ValueError(f"MCTS: pick is search or value, not {self.pick!r}")
        #: Seconds a decision may search (0: none; the spec's ``deadline``).
        self.deadline = float(_param(params, "deadline", 0.0))
        #: A ``time.monotonic()`` instant a caller sets to end the next decisions' search
        #: earlier than ``deadline`` would (the bridges' budget for one move of a ladder).
        self.stop_at: float | None = None
        #: "exact" or "view" (see the class doc); the server bridge sets "view".
        self.reuse_check = "exact"
        self.counters: Counter[str] = Counter()
        self.search_stats: Counter[str] = Counter()
        self._make_pool()

    def _set_model(self, model) -> None:
        super()._set_model(model)
        #: kernels=fused16: whether this model's half values were held against the float32 ones.
        self._halves_checked = False
        #: The engine's evaluation cache of this network's rows (None: ``dedup`` is off, or the
        #: Python dedup stands in). A new one per model: nothing of another network is served.
        self.cache: NetworkCache | None = None
        megabytes = eval_cache_mb() if self.dedup else 0.0
        # The pool's rows are stateless (a recurrent network's are not, and NativeAgent refuses
        # one for MCTS before this); a table of under four entries would be no cache.
        if megabytes > 0 and not self.evaluator.recurrent:
            self.cache = NetworkCache(self.evaluator.num_actions, self.evaluator.num_players, megabytes)
        elif self.dedup:
            self.evaluator = DedupEvaluator(self.evaluator)
        #: ``CATANRL_EVAL_PIPELINE`` as the agent found it (None: unset; see :meth:`_queue`).
        self.piped = eval_pipeline()
        self._pipeline: Pipeline | None = None  # the evaluator's, built at its first searches
        if hasattr(self, "config"):
            self._make_pool()

    def _make_pool(self) -> None:
        self.config.max_players = int(self.dims["max_players"])
        table = self.cache.table if self.cache is not None else None
        #: A pool per search group, all on the one cache; ``pool`` is the first (the only one
        #: without groups).
        self.pools = [make_pool(self.dims, self.level, self.config, critic_level=self._levels["critic_level"],
                                dice_state=self.dice_state, cache=table) for _ in range(self.groups)]
        self.pool = self.pools[0]
        #: stream -> (search id, the game handed, the index played): a new pool drops them all.
        self._live: dict[int, tuple[int, cpp.Game, int]] = {}
        #: Streams that had a first decision: a later decision of any other stream is a harness error.
        self._started: set[int] = set()
        #: Private rows for the view check, built at first use (the native harness never needs them).
        self._private: cpp.GraphEncoder | None = None

    def act(self, rows, masks, decision_seeds, *, games=None, trackers=None, streams=None, first=None):
        if games is None:
            raise ValueError("MCTS searches from games")
        if self.needs_trackers and trackers is None:
            raise ValueError("MCTS with dets searches worlds sampled from hand trackers")
        if self.reuse:
            streams, first = self._streams(len(games), streams, first)
        if not self._halves_checked:
            self._check_halves(rows)
        ids: list[int | None] = [None] * len(games)
        # Each row's pool: its stream's with reuse (a kept tree stays in its pool), else by turns.
        every = self._pools
        pools = [self._pool_of(stream) for stream in streams] if self.reuse else \
            [every[i % len(every)] for i in range(len(games))]
        try:
            if self.reuse:
                # Advance before adding: add() balances lanes by the live searches.
                self._reroot(ids, games, streams, first)
            for i, (game, seed) in enumerate(zip(games, decision_seeds)):
                if ids[i] is None:
                    tracker = trackers[i] if self.needs_trackers else None
                    ids[i] = pools[i].add(game, seed=int(seed), tracker=tracker,
                                          deal=self.tracker_mode if tracker is not None else None)
                    self.counters["fresh"] += 1
            stop = time.monotonic() + self.deadline if self.deadline else None
            if self.stop_at is not None:
                stop = self.stop_at if stop is None else min(stop, self.stop_at)
            if self.cache is not None:
                # Nothing is pending here. Clears unless the table holds this evaluator's outputs
                # for its network's weights as they are now.
                self.cache.sync(self.evaluator)
            self._search(pools, stop)
            if stop is not None:
                self.counters["cut"] += sum(not pool.done(sid) for pool, sid in zip(pools, ids))
            choices = [self._allowed(pool, sid, self._picked(pool, sid, int(pool.select(sid, self.temperature))),
                                     None if masks is None else masks[i])
                       for i, (pool, sid) in enumerate(zip(pools, ids))]
            self.counters["decisions"] += len(ids)
            for pool, sid in zip(pools, ids):
                self._record(pool.stats(sid))
            if self.reuse:
                for i, stream in enumerate(streams):
                    self._live[stream] = (ids[i], games[i], choices[i])
            else:
                for pool, sid in zip(pools, ids):
                    pool.remove(sid)
            return np.array(choices, dtype=np.int64)
        except BaseException:
            # Leave the pools empty whatever failed (the live searches too: their streams are
            # out of step with the pools), so the error is the real one and the agent keeps working.
            for pool in every:
                if pool.pending:
                    pool.cancel()
                for sid in list(pool.ids):
                    pool.remove(sid)
            self._live.clear()
            self._started.clear()
            raise

    def _picked(self, pool: cpp.SearchPool, sid: int, choice: int) -> int:
        """The move the search plays: its own ``choice``, or with ``pick=value`` the best-valued
        of the root's final candidates (the actions with at least three quarters of the most
        visits: a Gumbel root's last two survivors, whose visits are equal to within one, the
        third having about half). The search's choice stands where it is one of the best-valued
        (``counters['repicked']`` counts the decisions it does not)."""
        if self.pick != "value":
            return choice
        visits = np.asarray(pool.visits(sid), dtype=np.int64)
        q = np.asarray(pool.q(sid), dtype=np.float64)
        final = (4 * visits >= 3 * max(1, int(visits.max()))) & np.isfinite(q)
        if not final.any():
            return choice
        best = float(q[final].max())
        if final[choice] and q[choice] >= best:
            return choice
        self.counters["repicked"] += 1
        return int(np.flatnonzero(final & (q >= best))[0])

    def _allowed(self, pool: cpp.SearchPool, sid: int, choice: int, mask: np.ndarray | None) -> int:
        """The search's ``choice`` if the caller's ``mask`` allows it, which is every time the
        mask is the game's own legal actions (the harness). A caller that allows fewer (the
        OpenHex bridge leaves out the one-card Year of Plenty of a short bank, no move there)
        gets the most visited of the root actions it allows (the first of equals), or with none
        of them visited the one with the largest root prior; ``counters['masked']`` counts
        these. The search itself runs on the game as it is. A mask that allows nothing, or is
        not over the pool's actions, leaves the choice alone."""
        if mask is None:
            return choice
        allowed = np.asarray(mask).reshape(-1) > 0
        if len(allowed) != int(pool.action_size) or allowed[choice] or not allowed.any():
            return choice
        self.counters["masked"] += 1
        visits = np.where(allowed, pool.visits(sid).astype(np.float64), -1.0)
        if visits.max() > 0:
            return int(np.argmax(visits))
        priors = np.asarray(pool.root_priors(sid), dtype=np.float64).reshape(-1, len(allowed)).sum(axis=0)
        return int(np.argmax(np.where(allowed, priors, -1.0)))

    @property
    def _pools(self) -> Sequence[cpp.SearchPool]:
        """The groups' pools: ``pool`` alone without groups."""
        return [self.pool] if self.groups == 1 else self.pools

    def _pool_of(self, stream: int) -> cpp.SearchPool:
        """The pool of ``stream``'s searches: its env's group (env ``%`` groups, as self-play's
        games), at every decision of the stream, so its kept tree is found where it was left."""
        return self._pools[stream // int(self.dims["max_players"]) % self.groups]

    def _queue(self) -> Pipeline | None:
        """The pipeline the next searches' forwards are queued on, or None where they run in
        the serial loop: ``CATANRL_EVAL_PIPELINE=0``; a CPU, unless the variable is 1; and an
        evaluator whose forwards the pipeline does not queue (anything but ``BatchEvaluator``
        itself: the Python dedup's wrapper, the analyst's ONNX session, a subclass with a call
        of its own). Asked at every decision, of the evaluator as it is then (callers swap
        it), and built once per evaluator, on the agent's page-locked rows."""
        evaluator = self.evaluator
        if self.piped is False or not isinstance(evaluator, BatchEvaluator) or evaluator.recurrent:
            return None
        if self.piped is None and evaluator.device.type != "cuda":
            return None
        if self._pipeline is None or self._pipeline.evaluator is not evaluator:
            # resolve: a strict half overflow row by row, as the evaluator's own call (fused16).
            self._pipeline = Pipeline(evaluator, self._batches, resolve=True)
        return self._pipeline if self._pipeline.queued else None

    def _search(self, pools: Sequence[cpp.SearchPool], stop: float | None) -> None:
        """Run the searches of one ``act`` (``pools``: each row's pool) to the end or to
        ``stop``. Every pool with a row takes its searches' leaves per round: as the groups of
        the pipeline (one group without ``groups``), or in lockstep where it does not serve
        (``run_pools``: the one pool's serial loop without ``groups``)."""
        every = self._pools
        active = [pool for pool in every if any(p is pool for p in pools)] or every[:1]
        batch_rows = [sum(p is pool for p in pools) * self.config.max_pending for pool in active]
        pipeline = self._queue()
        if pipeline is None:
            run_pools(active, self.evaluator, batch_rows=batch_rows, stop=stop)
        else:
            run_groups([Group([pool], [rows]) for pool, rows in zip(active, batch_rows)], pipeline, stop=stop)

    def _check_halves(self, rows) -> None:
        """``kernels=fused16``, once per model and before anything is searched with it: the half
        values of the first :data:`HALF_CHECK_ROWS` acting rows against the float32 kernels' on
        the weights the halves were converted from (``BatchEvaluator.exact``), within
        :data:`HALF_VALUE_TOLERANCE` or a RuntimeError (raised at every decision until a model
        passes). The rows are the network's own: the fused kernels run networks that read no
        critic block. Evaluations only, with the evaluator's counters put back: the games are
        the ones of an agent that checks nothing. A row whose half overflows passes, as it
        takes the float32 outputs."""
        inner = self.evaluator.evaluator if isinstance(self.evaluator, DedupEvaluator) else self.evaluator
        if getattr(inner, "kernels", "torch") == "fused16" and len(rows):
            sample = np.ascontiguousarray(rows[:HALF_CHECK_ROWS], dtype=np.float32)
            names = ("rows", "forwards", "exact_forwards", "exact_rows")
            counts = [getattr(inner, name) for name in names]
            try:
                gap = float(np.abs(inner(sample)[1] - inner.exact(sample)[1]).max())
            finally:
                for name, count in zip(names, counts):
                    setattr(inner, name, count)
            if not gap <= HALF_VALUE_TOLERANCE:  # (a NaN is refused too)
                raise RuntimeError(
                    f"kernels=fused16: the half-precision values are {gap:.2g} from the float32 kernels' on "
                    f"{len(sample)} acting rows (rounding moves them by about 1e-3; the most allowed is "
                    f"{HALF_VALUE_TOLERANCE:g}): search this network with kernels=fused")
        self._halves_checked = True

    @staticmethod
    def _streams(n: int, streams, first) -> tuple[list[int], list[bool]]:
        if streams is None or first is None:
            raise ValueError("MCTS with reuse=true decides from streams and first (its searches' streams)")
        streams = np.asarray(streams, dtype=np.int64).reshape(-1)
        first = np.asarray(first, dtype=bool).reshape(-1)
        if len(streams) != n or len(first) != n:
            raise ValueError("streams and first need one entry per row")
        if len(set(streams.tolist())) != len(streams):
            raise ValueError("a stream decides once per batch")
        return streams.tolist(), first.tolist()

    def _reroot(self, ids: list, games: Sequence[cpp.Game], streams: list[int], first: list[bool]) -> None:
        """Re-root each stream's live search at the action it played, when the game handed is
        that search's root plus the action and the engine keeps the worlds; drop it otherwise."""
        for i, (game, stream, fresh) in enumerate(zip(games, streams, first)):
            if fresh:
                for stale in self._stale(stream):
                    self._pool_of(stale).remove(self._live.pop(stale)[0])
                    self.counters["dropped_first"] += 1
                self._started.add(stream)
                continue
            if stream not in self._started:
                raise ValueError(f"stream {stream} has no live search: its first decision was not marked first")
            entry = self._live.pop(stream, None)
            if entry is None:
                # Dropped by another seat's first decision in this env: that move diverged it.
                self.counters["refused_diverged"] += 1
                continue
            sid, prev, chosen = entry
            expected = prev.copy()
            expected.execute(self.action_space.decode(prev, chosen))
            # The game evolved by exactly the action played (for a real game: hands, RNG and
            # options included); whether the sampled worlds survive it is the engine's own refusal.
            if self.reuse_check == "exact":
                same = expected.search_equivalent(game)
            elif self.reuse_check == "view":
                same = self._same_view(prev, expected, game)
            else:
                raise ValueError(f"reuse_check must be exact or view, not {self.reuse_check!r}")
            pool = self._pool_of(stream)
            if same and pool.advance(sid, chosen):
                ids[i] = sid
                self.counters["reused"] += 1
            else:
                self.counters["refused_engine" if same else "refused_diverged"] += 1
                pool.remove(sid)

    def _same_view(self, prev: cpp.Game, expected: cpp.Game, game: cpp.Game) -> bool:
        """Whether ``game`` is ``expected`` (``prev`` plus the action played) as far as
        the seat that played it can see: the same mover, turn owner, prompt, turn count
        and phase flags, the same legal actions, and the same private row for that seat
        (its hand and cards, every public count, piece and award, the bank, the deck
        size, the robber, the mask). The games the server bridge hands hold placeholders
        for the other hands and an RNG of their own, so ``search_equivalent`` never holds
        there, and this is everything the seat knows.

        Why the retained tree is fair on a view (DESIGN 6.5): its worlds were dealt from
        the seat's hand tracker at the previous decision, so they hold nothing the seat
        could not know of then; this check establishes that the game moved by exactly
        the seat's own deterministic action, which changes no other hand; and with
        ``dets >= 1`` (``oracle`` is refused on views) ``SearchPool.advance`` refuses
        every child that could depend on hidden cards: a drawn outcome (a roll, a
        purchase, a steal, even the only possible one), another player's decision, a
        monopoly, and worlds that disagree on the new root's public state or options.
        Every world kept is thus a fair world plus the seat's own move, and nothing
        hidden reaches the next decision through the tree.
        """
        seat = prev.current_player_index

        def turn_state(g: cpp.Game) -> tuple:
            return (g.current_player_index, g.current_turn_index, g.current_prompt, g.num_turns,
                    g.is_initial_build_phase, g.is_discarding, g.is_road_building, g.free_roads_available)

        if expected.current_player_index != seat or turn_state(expected) != turn_state(game):
            return False
        if sorted(map(repr, expected.playable_actions)) != sorted(map(repr, game.playable_actions)):
            return False
        if self._private is None:
            self._private = make_encoder(self.dims, "private")
        return bool(np.array_equal(self._private.encode(expected, seat), self._private.encode(game, seat)))

    def forget(self, env: int) -> None:
        """Drop ``env``'s live searches and restart its streams: its game is over. The
        native harness says so only through the next game's first decision there, which
        drops them alike; the server bridge sees the game's last message and calls this,
        so a finished game's searches do not linger until a new game takes its slot."""
        for stream in self._live_in(env):
            self._pool_of(stream).remove(self._live.pop(stream)[0])
            self.counters["dropped_over"] += 1
        players = int(self.dims["max_players"])
        self._started -= {s for s in self._started if s // players == env}

    def _stale(self, stream: int) -> list[int]:
        """The live streams a first decision of ``stream`` outdates: every seat of its env
        (streams are ``env * max_players + seat``), whose previous game is over. A seat of
        the new game that decided already is among them, but this first decision is a move
        between its own, so its next decision would be refused as diverged anyway."""
        return self._live_in(stream // int(self.dims["max_players"]))

    def _live_in(self, env: int) -> list[int]:
        players = int(self.dims["max_players"])
        return [s for s in self._live if s // players == env]

    @property
    def cache_stats(self) -> dict[str, int]:
        """The engine cache's counts since this model was set (empty without one): ``leaves``
        searched, ``forwarded`` (those that took a row in a batch), ``hits`` (outputs from the
        table), ``repeats`` (another leaf's row of their round), and the table's ``stored``,
        ``replaced``, ``entries``, ``capacity`` and ``clears``."""
        if self.cache is None:
            return {}
        table, stats = self.cache.table, self.cache.table.stats
        counts = {name: int(getattr(stats, name)) for name in ("leaves", "hits", "repeats", "stored", "replaced",
                                                               "entries", "clears")}
        return {**counts, "forwarded": counts["leaves"] - counts["hits"] - counts["repeats"],
                "capacity": int(table.capacity)}

    def _record(self, stats: cpp.SearchStats) -> None:
        for name in ("nodes", "evaluations", "simulations", "coalesced_outcomes", "transpositions", "max_depth"):
            self.search_stats[name] += int(getattr(stats, name))


class BotAgent:
    """F or R: the harness plays these seats with the engine's bots."""

    needs_games = False
    needs_trackers = False
    tracker_mode = cpp.TrackerMode.POOL
    needs_memory = False
    recurrent = False

    def __init__(self, key: str, params: Any = None) -> None:
        if key not in ("F", "R"):
            raise ValueError(f"no native bot {key!r}")
        self.key = key
        enemies = str(_param(params, "enemies", "next") or "next")
        self.value_enemies = {"next": cpp.ValueEnemies.NEXT, "all": cpp.ValueEnemies.ALL}[enemies]

    def bind(self, dims) -> None:
        pass

    def check_maps(self, maps) -> None:
        pass


AGENTS = {"POLICY": PolicyAgent, "MCTS": MctsAgent, "BELIEF": BeliefAgent, "PREDICT": PredictAgent}


def _trade_agent():
    """``AGENTS["TRADE"]``: the class lives in catanrl.agents.trade, which builds on this module."""
    from catanrl.agents.trade import TradeAgent

    return TradeAgent


def _load_model(resolved: Any, part: str, ref: Any = None) -> CatanModel:
    from catanrl.checkpoint import Checkpoint

    ref = resolved.checkpoint if ref is None else ref
    ckpt = Checkpoint.load(ref.path, ref=ref)
    return ckpt.model(part, device="cpu", allow_drift=bool(_param(resolved.params, "allow_drift", False)))


def make_native_agent(resolved: Any, *, device: str, infer_rows: int, mode: str = "strict",
                      model: CatanModel | None = None, predictor: CatanModel | None = None,
                      critic: CatanModel | None = None) -> NativeAgent | BotAgent:
    """The native backend of a resolved agent spec.

    ``model`` (and, for PREDICT, ``predictor``, for TRADE, ``critic``) overrides loading the
    network from ``resolved.checkpoint`` (``resolved.predictor``, ``resolved.critic``): tests
    and in-memory agents. A TRADE whose critic is its policy's checkpoint loads that one
    network with both heads, and one module serves both evaluators. ``mode`` is the
    evaluator's determinism.
    """
    key = resolved.key
    if key in ("F", "R"):
        return BotAgent(key, resolved.params)
    if key not in AGENTS and key != "TRADE":
        raise ValueError(f"{key} has no native backend")
    one_network = key == "MCTS" or (key == "TRADE" and (resolved.critic is None
                                                         or resolved.critic == resolved.checkpoint))
    if model is None:
        model = _load_model(resolved, "all" if one_network else "actor")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if key == "PREDICT":
        if predictor is None:
            predictor = _load_model(resolved, "aux", resolved.predictor)
        return PredictAgent(model, resolved.params, device=device, infer_rows=infer_rows, mode=mode,
                            predictor=predictor)
    if key == "TRADE":
        if critic is None and not one_network:
            critic = _load_model(resolved, "critic", resolved.critic)
        return _trade_agent()(model, resolved.params, device=device, infer_rows=infer_rows, mode=mode, critic=critic)
    return AGENTS[key](model, resolved.params, device=device, infer_rows=infer_rows, mode=mode)

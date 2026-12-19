"""Networks over cppanatron graph rows.

``build_model(spec, dims=..., levels=..., num_actions=..., layout=...)``
builds a :class:`CatanModel` from a model spec, the dict checkpoints store
under ``"model"``::

    {"preset": "graph-s", "class": "graph", "args": {"hidden": 96, ...}}

A spec naming only a preset reads ``configs/models/<preset>.yaml``. Missing
args take the class defaults and unknown args raise; ``model.spec`` is the
fully resolved spec, so storing it rebuilds the identical module.

Every model maps rows to ``(logits [B, A], values [B, P])``: logits with
illegal actions at -1e9, values each seat's win probability in [0, 1] (slot 0
= the row's own seat, absent seats 0). Classes:

* ``graph``: :mod:`catanrl.models.graph.model` (dims-agnostic). With ``args.aux``
  (a shared trunk) it carries an auxiliary head predicting the other seats'
  hidden features (``aux_predictions``); its training targets are the
  ``critic_players`` block of a row whose ``critic_level`` is above its
  ``level`` (``aux_targets``), which no head reads. With ``args.outcome`` (optional,
  a shared trunk) it carries the outcome head (``heads_with_outcome``: each seat's final
  victory points and the turns left), which only the AlphaZero trainer's losses run:
  ``forward`` / ``heads`` and so every agent, evaluator and kernel are the network
  without it. With ``args.soft_policy`` (optional, a shared trunk) it carries the soft
  policy head, a second policy head that only the AlphaZero trainer's soft policy loss
  runs (``training_heads``), under the same rule;
* ``seat``: :mod:`catanrl.models.seat.model` (dims-agnostic): the graph network with the seats
  as a set (shared weights for every seat, the seats a fourth entity type of the message
  passing, attention between them), behind the graph network's heads and with its
  options (``shared``, ``aux``, ``outcome``, a separate critic level; no soft policy
  head). Its fused kernels: :mod:`catanrl.models.seat.kernels`;
* ``mlp``: :mod:`catanrl.models.mlp` (padded dims only);
* ``cnn``: :mod:`catanrl.models.cnn` (v1's cross-dimensional CNN; the BASE board only);
* ``lstm``: :mod:`catanrl.models.lstm` (dims-agnostic, recurrent: the graph
  trunk with an LSTM over the seat's own decisions). Its stateless
  ``forward`` / ``heads`` is the zero-state function; ``step`` threads the
  state. With ``args.aux`` it carries the same auxiliary head on the
  memory-injected embeddings (``aux_predictions`` from the zero state,
  ``decode_with_aux`` with a memory), with the graph network's targets
  (``aux_targets``) and the same rule: the critic block is the head's
  target and no head reads it.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
import yaml

from catanrl.envs.encoding import (
    CRITIC_PLAYERS,
    check_dims,
    critic_level_of,
    dice_state_of,
    hidden_feature_indices,
    level_name,
    make_encoder,
    row_layout,
)
from catanrl.models.base import CatanModel
from catanrl.models.cnn import CNN_DEFAULTS, CnnModel
from catanrl.models.graph.model import GRAPH_DEFAULTS, GRAPH_ONLY_OPTIONAL, GRAPH_OPTIONAL, GraphNetwork
from catanrl.models.lstm import LSTM_DEFAULTS, LstmNetwork
from catanrl.models.mlp import MLP_DEFAULTS, FlatNetwork
from catanrl.models.rows import (
    RowReader,
    canonical_feature_names,
    feature_names,
    mask_logits,
    value_prior,
)
from catanrl.models.seat.model import SEAT_DEFAULTS, SEAT_OPTIONAL, SeatNetwork

MODEL_CONFIG_DIR = Path(__file__).resolve().parents[3] / "configs" / "models"
CLASSES: dict[str, dict[str, Any]] = {
    "graph": GRAPH_DEFAULTS, "mlp": MLP_DEFAULTS, "cnn": CNN_DEFAULTS, "lstm": LSTM_DEFAULTS,
    "seat": SEAT_DEFAULTS,
}
#: Per class, the args a spec may leave out, with the value that means "unset": an unset one is
#: not in the resolved spec, so the specs (and config hashes) from before it existed stand.
OPTIONAL_ARGS: dict[str, dict[str, Any]] = {"graph": {**GRAPH_OPTIONAL, **GRAPH_ONLY_OPTIONAL}, "seat": SEAT_OPTIONAL}

__all__ = ["MODEL_CLASSES", "CatanModel", "build_model", "load_preset", "normalize_levels", "resolve_spec"]


def load_preset(name: str) -> dict[str, Any]:
    path = MODEL_CONFIG_DIR / f"{name}.yaml"
    if not path.exists():
        known = sorted(p.stem for p in MODEL_CONFIG_DIR.glob("*.yaml"))
        raise ValueError(f"unknown model preset {name!r}; known: {known}")
    with open(path) as f:
        spec = yaml.safe_load(f)
    if spec.get("preset") != name:
        raise ValueError(f"{path} names preset {spec.get('preset')!r}")
    return spec


def resolve_spec(spec: Mapping[str, Any]) -> dict[str, Any]:
    """The complete spec: class defaults filled in, unknown keys refused, optional args
    (:data:`OPTIONAL_ARGS`) kept only when set."""
    spec = dict(spec)
    unknown = set(spec) - {"preset", "class", "args"}
    if unknown:
        raise ValueError(f"unknown model spec keys {sorted(unknown)}")
    if "class" not in spec:
        if "preset" not in spec:
            raise ValueError("a model spec needs a class or a preset")
        preset = load_preset(spec["preset"])
        args = {**preset.get("args", {}), **(spec.get("args") or {})}
        spec = {"preset": spec["preset"], "class": preset["class"], "args": args}
    cls = spec["class"]
    if cls not in CLASSES:
        raise ValueError(f"unknown model class {cls!r}; expected one of {sorted(CLASSES)}")
    args = dict(spec.get("args") or {})
    optional = OPTIONAL_ARGS.get(cls, {})
    if "message_passing" in args:
        from catanrl.models.graph.sparse import MESSAGE_PASSING

        if cls != "graph":
            raise ValueError(f"model.args.message_passing is the graph class's (the neighbour tables run its "
                             f"layers alone), not the {cls} class's")
        if args["message_passing"] not in MESSAGE_PASSING:
            raise ValueError(f"graph arg message_passing is one of {list(MESSAGE_PASSING)}, not "
                             f"{args['message_passing']!r}")
    unknown = set(args) - set(CLASSES[cls]) - set(optional)
    if unknown:
        raise ValueError(f"unknown {cls} args {sorted(unknown)}; expected {sorted([*CLASSES[cls], *optional])}")
    for key, unset in optional.items():
        if key in args and not isinstance(args[key], type(unset)):
            raise ValueError(f"{cls} arg {key} is {type(unset).__name__}, not {args[key]!r}")
        if key in args and args[key] == unset:
            del args[key]
    resolved = {**copy.deepcopy(CLASSES[cls]), **args}
    return {"preset": spec.get("preset"), "class": cls, "args": resolved}


def normalize_levels(levels: Mapping[str, Any] | str) -> dict[str, Any]:
    """``{"level": ..., "critic_level": ...}`` with names checked, plus ``"dice_state": True``
    when the rows carry the dice input (:data:`~catanrl.envs.encoding.DICE_STATE`; absent when
    off, so a network without it has the levels it always had).

    ``critic_level`` None (or equal to ``level``) means the critic reads the
    actor's row.
    """
    if isinstance(levels, str):
        levels = {"level": levels}
    unknown = set(levels) - {"level", "critic_level", "dice_state"}
    if unknown or "level" not in levels:
        raise ValueError(f"levels need 'level' (and optionally 'critic_level', 'dice_state'), got {sorted(levels)}")
    dice = levels.get("dice_state", False)
    if not isinstance(dice, bool):
        raise ValueError(f"levels' dice_state is true or false, not {dice!r}")
    level = level_name(levels["level"])
    critic = levels.get("critic_level")
    out: dict[str, Any] = {"level": level, "critic_level": level_name(critic) if critic is not None else level}
    if dice:
        out["dice_state"] = True
    return out


def aux_targets_from_block(model: CatanModel, reader: RowReader, obs: torch.Tensor
                           ) -> tuple[torch.Tensor, torch.Tensor]:
    """``aux_targets`` of the classes with an aux head (graph, lstm): (targets [B, P-1, F],
    present [B, P-1]), slots 1..P-1's hidden features read from the critic block (the
    players block at ``critic_level``, which ``reader`` locates in the row) and which of
    those seats the game has. Training only: a row without the block raises."""
    if not model.aux:
        raise ValueError("this network has no aux head (model.args.aux)")
    if not model.has_critic_block:
        raise ValueError("aux targets come from the critic block: set obs.critic_level above obs.level")
    hidden = reader.players_block(obs, CRITIC_PLAYERS)[:, 1:]              # [B, P-1, Fp]
    targets = hidden.index_select(2, model.hidden_index)                   # [B, P-1, F]
    present = reader.players_block(obs)[:, 1:, model.present_index]        # [B, P-1]
    return targets, present


class GraphModel(CatanModel):
    dims_agnostic = True
    #: The network of a trunk and its heads (a subclass with another trunk names its own).
    network: type[torch.nn.Module] = GraphNetwork

    def __init__(self, spec, dims, levels, layout) -> None:
        super().__init__(spec, dims, levels, layout)
        args = spec["args"]
        dice = dice_state_of(levels)
        canonical = canonical_feature_names(dice_state=dice)
        names = feature_names(dims, levels["level"], dice)
        action_layout = make_encoder(dims, levels["level"]).action_space.layout()
        actor_reader = RowReader(layout, names, canonical=canonical)
        self.present_index = actor_reader.feature("players", "present")
        self.aux = bool(args["aux"])
        if self.aux and not args["shared"]:
            raise ValueError("the aux head (model.args.aux) sits on a shared trunk: set model.args.shared")
        self.outcome = bool(args.get("outcome", False))
        if self.outcome and not args["shared"]:
            raise ValueError("the outcome head (model.args.outcome) sits on a shared trunk: set model.args.shared")
        self.soft_policy = bool(args.get("soft_policy", False))
        if self.soft_policy and not args["shared"]:
            raise ValueError("the soft policy head (model.args.soft_policy) sits on a shared trunk: set "
                             "model.args.shared")
        if self.soft_policy and self.network is not GraphNetwork:
            raise ValueError("the soft policy head (model.args.soft_policy) is the graph network's: "
                             f"{self.network.__name__} has none")
        if args["shared"]:
            if self.has_critic_block and not self.aux:
                raise ValueError("a shared trunk cannot read a separate critic level")
            hidden = hidden_feature_indices(canonical["players"]) if self.aux else []
            soft = {"soft_policy": True} if self.soft_policy else {}  # the graph network's alone
            net = self.network(actor_reader, action_layout, args=args, num_players=self.num_players,
                               policy=True, value=True, aux_features=len(hidden), outcome=self.outcome, **soft)
            self.backbone, self.policy_head, self.value_head = net.trunk, net.policy, net.value
            self.parts = {"actor": ["backbone.", "policy_head."], "critic": ["value_head."]}
            if self.aux:
                self.aux_head = net.aux
                self.parts["aux"] = ["aux_head."]
                self.register_buffer("hidden_index", torch.tensor(hidden, dtype=torch.long), persistent=False)
            if self.outcome:  # after every other part: the keys before it are the network's without it
                self.outcome_head = net.outcome
                self.parts["outcome"] = ["outcome_head."]
            if self.soft_policy:  # last of all: a part of its own, which init_from starts at the policy head
                self.soft_policy_head = net.soft_policy
                self.parts["soft_policy"] = ["soft_policy_head."]
            # The trunk reads the actor's row only; a critic block, when the row has one, is the
            # aux head's target and no head reads it (the policy stays fair at the actor's level).
            self.reads_critic_block = False
        else:
            critic_names = feature_names(dims, levels["critic_level"], dice)
            critic_reader = RowReader(layout, critic_names, players=self.critic_players, canonical=canonical)
            self.actor = self.network(actor_reader, action_layout, args=args, num_players=self.num_players,
                                      policy=True, value=False)
            self.critic = self.network(critic_reader, action_layout, args=args, num_players=self.num_players,
                                       policy=False, value=True)
            self.parts = {"actor": ["actor."], "critic": ["critic."]}
        self.shared = bool(args["shared"])

    def _present(self, rows) -> torch.Tensor:
        return rows.players[:, : self.num_players, self.present_index]

    def heads(self, obs):
        if self.shared:
            rows = self.backbone.reader(obs)
            emb = self.backbone(obs, rows)
            present = self._present(rows)
            return self.policy_head(emb, rows.mask), self.value_head(emb, present), present
        return super().heads(obs)

    def policy_logits(self, obs):
        if self.shared:
            return self.heads(obs)[0]
        rows = self.actor.trunk.reader(obs)
        return self.actor.policy(self.actor.trunk(obs, rows), rows.mask)

    def value_logits(self, obs):
        if self.shared:
            _, values, present = self.heads(obs)
            return values, present
        rows = self.critic.trunk.reader(obs)
        present = self._present(self.actor.trunk.reader(obs)) if self.has_critic_block else self._present(rows)
        return self.critic.value(self.critic.trunk(obs, rows), present), present

    # ---------------------------------------------------------- the aux head

    def heads_with_aux(self, obs):
        """(masked logits, value logits, present, aux predictions) in one trunk pass."""
        if not self.aux:
            raise ValueError("this network has no aux head (model.args.aux)")
        rows = self.backbone.reader(obs)
        emb = self.backbone(obs, rows)
        present = self._present(rows)
        return self.policy_head(emb, rows.mask), self.value_head(emb, present), present, self.aux_head(emb)

    def heads_with_outcome(self, obs):
        """(masked logits, value logits, present, final VP fractions [B, P], turns left /
        OUTCOME_TURNS [B]) in one trunk pass: the training forward of a network with the
        outcome head (:class:`~catanrl.models.graph.model.GraphOutcomeHead`)."""
        if not self.outcome:
            raise ValueError("this network has no outcome head (model.args.outcome)")
        rows = self.backbone.reader(obs)
        emb = self.backbone(obs, rows)
        present = self._present(rows)
        return (self.policy_head(emb, rows.mask), self.value_head(emb, present), present,
                *self.outcome_head(emb))

    def training_heads(self, obs):
        """(masked logits, value logits, present, extras) in one trunk pass: the training forward
        of a network with the outcome head, the soft policy head or both. ``extras`` holds what
        the heads it has give: ``final_vp`` [B, P] and ``turns_left`` [B] (the outcome head's
        outputs, as in :meth:`heads_with_outcome`) and ``soft_policy`` [B, A] (the soft policy
        head's logits, illegal actions masked as the policy head's are)."""
        if not (self.outcome or self.soft_policy):
            raise ValueError("this network has no outcome head (model.args.outcome) and no soft policy head "
                             "(model.args.soft_policy)")
        rows = self.backbone.reader(obs)
        emb = self.backbone(obs, rows)
        present = self._present(rows)
        logits, value_logits, extras = self.policy_head(emb, rows.mask), self.value_head(emb, present), {}
        if self.outcome:
            extras["final_vp"], extras["turns_left"] = self.outcome_head(emb)
        if self.soft_policy:
            extras["soft_policy"] = self.soft_policy_head(emb, rows.mask)
        return logits, value_logits, present, extras

    def aux_predictions(self, obs):
        """The aux head's predictions [B, P-1, F]: row k holds slot k+1's hidden features
        (:data:`~catanrl.envs.encoding.HIDDEN_FEATURES`, in the encoder's scale), from the
        actor's row alone (no critic block needed)."""
        return self.heads_with_aux(obs)[3]

    def aux_targets(self, obs):
        """(targets [B, P-1, F], present [B, P-1]) for the aux head: slots 1..P-1's hidden
        features read from the critic block (the players block at ``critic_level``), and
        which of those seats the game has. Training only: a row without the block raises."""
        return aux_targets_from_block(self, self.backbone.reader, obs)


class SeatModel(GraphModel):
    """The graph model on the seat-set trunk (:mod:`catanrl.models.seat.model`): the seats as a set
    with shared weights, behind the graph network's heads, parts and options."""

    network = SeatNetwork


class MlpModel(CatanModel):
    dims_agnostic = False

    def __init__(self, spec, dims, levels, layout) -> None:
        super().__init__(spec, dims, levels, layout)
        args = spec["args"]
        names = feature_names(dims, levels["level"], dice_state_of(levels))
        self.present_index = names["players"].index("present")
        self.players_offset, (_, self.player_width) = layout["players"][0], layout["players"][1]
        if args["shared"]:
            if self.has_critic_block:
                raise ValueError("a shared trunk cannot read a separate critic level")
            self.backbone = FlatNetwork(layout, "players", self.num_actions + self.num_players, args, out_gain=0.01)
            self.parts = {"actor": ["backbone."], "critic": []}
        else:
            self.actor = FlatNetwork(layout, "players", self.num_actions, args, out_gain=0.01)
            self.critic = FlatNetwork(layout, self.critic_players, self.num_players, args, out_gain=0.01)
            self.parts = {"actor": ["actor."], "critic": ["critic."]}
        self.shared = bool(args["shared"])

    def _present(self, obs):
        players = obs[:, self.players_offset : self.players_offset + self.num_players * self.player_width]
        return players.reshape(-1, self.num_players, self.player_width)[..., self.present_index].float()

    def _mask(self, obs):
        return obs[:, self.mask_offset : self.mask_offset + self.num_actions]

    def heads(self, obs):
        if self.shared:
            out = self.backbone(obs)
            present = self._present(obs)
            logits = mask_logits(out[:, : self.num_actions], self._mask(obs))
            values = out[:, self.num_actions :].float() + value_prior(present)
            return logits, values, present
        return super().heads(obs)

    def policy_logits(self, obs):
        if self.shared:
            return self.heads(obs)[0]
        return mask_logits(self.actor(obs), self._mask(obs))

    def value_logits(self, obs):
        if self.shared:
            _, values, present = self.heads(obs)
            return values, present
        present = self._present(obs)
        return self.critic(obs).float() + value_prior(present), present


class LstmModel(CatanModel):
    """One graph trunk, an LSTM cell over its pooled embedding, both heads, and with
    ``args.aux`` the aux head on the memory-injected embeddings (:mod:`catanrl.models.lstm`)."""

    dims_agnostic = True
    recurrent = True

    def __init__(self, spec, dims, levels, layout) -> None:
        super().__init__(spec, dims, levels, layout)
        args = spec["args"]
        self.aux = bool(args["aux"])
        if self.has_critic_block and not self.aux:
            raise ValueError("an lstm network has one trunk for both heads and cannot read a separate critic level")
        dice = dice_state_of(levels)
        canonical = canonical_feature_names(dice_state=dice)
        names = feature_names(dims, levels["level"], dice)
        action_layout = make_encoder(dims, levels["level"]).action_space.layout()
        reader = RowReader(layout, names, canonical=canonical)
        self.present_index = reader.feature("players", "present")
        hidden = hidden_feature_indices(canonical["players"]) if self.aux else []
        self.net = LstmNetwork(reader, action_layout, args=args, num_players=self.num_players,
                               aux_features=len(hidden))
        self.hidden_size = self.net.hidden_size
        self.parts = {"actor": ["net.trunk.", "net.cell.", "net.inject.", "net.policy."], "critic": ["net.value."]}
        if self.aux:
            self.parts["aux"] = ["net.aux."]
            self.register_buffer("hidden_index", torch.tensor(hidden, dtype=torch.long), persistent=False)
        # As GraphModel's shared trunk: the trunk reads the actor's row only, and a critic block,
        # when the row has one, is the aux head's target that no head reads.
        self.reads_critic_block = False
        self.shared = True

    def _present(self, rows) -> torch.Tensor:
        return rows.players[:, : self.num_players, self.present_index]

    # ---------------------------------------------------------- recurrent API

    def initial_state(self, rows: int, device=None) -> tuple[torch.Tensor, torch.Tensor]:
        return self.net.initial_state(rows, device)

    def embed(self, obs: torch.Tensor):
        """The trunk's embeddings and the rows (shared by ``remember`` and ``decode``)."""
        return self.net.embed(obs)

    def remember(self, pooled: torch.Tensor, h: torch.Tensor, c: torch.Tensor):
        return self.net.remember(pooled, h, c)

    def decode(self, emb, rows, h: torch.Tensor):
        """(masked logits, value logits, present) from embeddings and a memory."""
        present = self._present(rows)
        logits, values = self.net.decode(emb, rows, h, present)
        return logits, values, present

    def decode_with_aux(self, emb, rows, h: torch.Tensor):
        """(masked logits, value logits, present, aux predictions [B, P-1, F]) from
        embeddings and a memory: ``decode`` plus the aux head on the same inputs."""
        present = self._present(rows)
        logits, values, predictions = self.net.decode_with_aux(emb, rows, h, present)
        return logits, values, present, predictions

    def step(self, obs: torch.Tensor, h: torch.Tensor, c: torch.Tensor):
        """One decision per row from state ``(h, c)``: (masked logits, value logits,
        present, h', c')."""
        emb, rows = self.embed(obs)
        h, c = self.remember(emb.pooled, h, c)
        logits, values, present = self.decode(emb, rows, h)
        return logits, values, present, h, c

    # ---------------------------------------------------------- stateless (zero state)

    def heads(self, obs):
        h, c = self.initial_state(obs.shape[0], obs.device)
        logits, values, present, _, _ = self.step(obs, h, c)
        return logits, values, present

    def policy_logits(self, obs):
        return self.heads(obs)[0]

    def value_logits(self, obs):
        _, values, present = self.heads(obs)
        return values, present

    # ---------------------------------------------------------- the aux head

    def aux_predictions(self, obs):
        """The aux head's predictions [B, P-1, F] from the zero state (one cell step from
        zero, as ``heads``: what the checkpoint self-test pins): row k holds slot k+1's
        hidden features in the encoder's scale, from the actor's row alone."""
        if not self.aux:
            raise ValueError("this network has no aux head (model.args.aux)")
        h, c = self.initial_state(obs.shape[0], obs.device)
        emb, rows = self.embed(obs)
        h, _ = self.remember(emb.pooled, h, c)
        return self.decode_with_aux(emb, rows, h)[3]

    def aux_targets(self, obs):
        """GraphModel's targets: slots 1..P-1's hidden features from the critic block and
        which of those seats the game has (training only; see ``aux_targets_from_block``)."""
        return aux_targets_from_block(self, self.net.trunk.reader, obs)


#: Model class name -> the :class:`CatanModel` subclass (the ``class`` of a spec).
MODEL_CLASSES: dict[str, type[CatanModel]] = {
    "graph": GraphModel, "mlp": MlpModel, "cnn": CnnModel, "lstm": LstmModel, "seat": SeatModel,
}


def build_model(
    spec: Mapping[str, Any],
    *,
    dims: Mapping[str, int],
    levels: Mapping[str, Any] | str,
    num_actions: int,
    layout: Mapping[str, Any] | None = None,
) -> CatanModel:
    """Build the network a spec describes for rows of ``dims`` at ``levels``.

    ``layout`` is the row layout (:func:`catanrl.envs.encoding.row_layout`);
    it must equal this engine's, as must ``num_actions``.
    """
    spec = resolve_spec(spec)
    dims = check_dims(dims)
    levels = normalize_levels(levels)
    expected = row_layout(dims, levels["level"], critic_level_of(levels["level"], levels["critic_level"]),
                          dice_state_of(levels))
    if layout is not None:
        given = {name: (int(off), tuple(int(s) for s in shape)) for name, (off, shape) in dict(layout).items()}
        if given != expected:
            raise ValueError("the given row layout differs from this engine's encoder layout")
    expected_actions = expected["action_mask"][1][0]
    if int(num_actions) != expected_actions:
        raise ValueError(f"num_actions {num_actions} != the action space's {expected_actions}")
    return MODEL_CLASSES[spec["class"]](spec, dims, levels, expected)

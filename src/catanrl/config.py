"""Experiment plans: YAML files resolved into variants (DESIGN 6.2).

``load_plan(path)`` is pure (no argv, no cwd, no runs dir). An experiment
YAML is layered over ``configs/defaults.yaml``::

    defaults < train/<algo>.yaml, models/<preset>.yaml < body < stage < sweep cell < --set

A ``key!:`` replaces that section instead of merging, and dotted keys
(``eval.select.every: 8``) address nested ones. Unknown keys fail with a
suggestion, values take their default's type (PyYAML reads ``3e-4`` as a
string), and ``${...}`` interpolates:

* ``${seed}``, ``${model.preset}``, ...: any resolved key;
* ``${params.NAME}``: a ``params`` value (every ``params`` key must be used);
* ``${run}``: this variant's ref; ``${stages.NAME}``: an earlier stage's ref
  in the same sweep cell; ``${experiment}``;
* ``${self}``: the checkpoint under select (only inside ``eval.select`` and
  ``eval.monitor``);
* ``${init}``: the checkpoint ``init_from`` loads the actor from, as bound
  when the run is created (only inside ``eval``; an error without one);
* ``${champion}``: ``eval.champion``, bound when the run is created like
  ``init_from``, else ``${init}`` (only inside ``eval``; an error without either).

``eval.monitor`` and ``eval.champion`` are :data:`OPTIONAL`: absent from
``defaults.yaml``, so a config that does not set them hashes as it did before
they existed. ``eval.monitor`` is a list of ``{name, suite, lineup, every,
metric, fill}``: evals run at checkpoints like the select eval, each logged
to ``metrics.jsonl`` as ``select/<name>/...`` (:mod:`catanrl.train.select`),
deciding nothing. ``eval.select: {from: NAME}`` makes monitor NAME the select
eval (resolution copies its suite, lineup, every, metric and fill into
``eval.select``), so ``best`` follows it. A PPO variant's ``train.stop_epoch``
is optional the same way (:data:`TRAIN_OPTIONAL`): absent from
``configs/train/ppo.yaml``, so a config without it keeps its hash. So is an
AlphaZero variant's ``train.reuse`` (absent from ``configs/train/alphazero.yaml``),
its ``train.forced_playouts`` and ``train.root_policy_temperature``,
its ``train.collision_retries`` and ``train.exclude_inflight``,
its ``train.full_root`` (a Gumbel root in self-play's full searches alone),
and its ``train.outcome_vp_coef`` / ``outcome_turns_coef`` with the optional
``model.args.outcome`` (the outcome head: :data:`catanrl.models.OPTIONAL_ARGS`),
its ``train.soft_policy_coef`` / ``soft_policy_temperature`` with the optional
``model.args.soft_policy`` (the soft policy head), and its ``train.value_search_blend``
/ ``value_blend_iterations``, ``train.surprise_weight`` / ``surprise_cap`` and
``train.decided_value`` / ``decided_lookback`` / ``decided_full_search_prob`` /
``decided_fast_sims`` and ``train.record_fast_prob`` (:func:`check_alphazero_kata`),
and its ``train.revive_dead_units`` (a continued run's first launch restarts the network's
dead ReLU units: :mod:`catanrl.train.revive`) and ``train.widen_from_parent`` (a continued
run's first launch widens the parent's network into its own: :mod:`catanrl.train.widen`),
and its ``train.weight_decay_matrices_only`` (weight decay on the weight matrices only).
``runtime.search_groups`` is optional too (``runtime`` is not hashed; unset,
the AlphaZero trainer takes its default), and ``runtime.eval_cache_mb`` (unset:
self-play's searches have no evaluation cache). So is ``obs.dice_state``
(:data:`OPTIONAL`), the opt-in dice input: the balanced dice state in every
row (:data:`catanrl.envs.encoding.DICE_STATE`), with
``init_from.zero_new_inputs`` to start such a network from a checkpoint
without it.

An AlphaZero variant that starts from a network (``init_from`` with the
actor) gets :func:`alphazero_evals` as a layer between the defaults and the
body: head to head against that network.

``config_hash`` covers everything but ``meta``, ``runtime`` and, for
``kind: train``, ``eval.final``. Refs are hashed as written; they are bound
to ``run@eN#sha`` once, when a variant is created (:func:`bind_refs`), so a
ref to another variant of the experiment anywhere but ``meta`` and
``runtime`` (``eval.final`` included) is a dependency the runner waits for.
"""

from __future__ import annotations

import copy
import difflib
import fnmatch
import hashlib
import itertools
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

import yaml

from catanrl.canon import digest
from catanrl.games import CONFIG_DIR

#: Version of the config schema; bump it with a MIGRATIONS entry per new key.
SCHEMA = 8
#: (schema that added it, dotted key, the value configs written before it meant, and its
#: scope: for a ``train.*`` key the algo it belongs to, for a ``model.args.*`` key (a class
#: default, which resolution fills in) the model class, or None for every algo / class).
MIGRATIONS: list[tuple[int, str, Any, str | None]] = [
    (2, "train.critic_targets", "vtrace", "ppo"),
    (2, "train.critic_gamma", None, "ppo"),
    (2, "train.muon_exclude", [], "ppo"),
    (2, "train.muon_exclude_lr", None, "ppo"),
    (3, "train.aux_coef", 0.0, "ppo"),
    (3, "model.args.aux", False, "graph"),
    (4, "model.args.aux", False, "lstm"),
    (5, "train.policy_target", "engine", "alphazero"),
    (5, "train.target_c_visit", 50.0, "alphazero"),
    (5, "train.target_c_scale", 0.1, "alphazero"),
    (5, "train.target_rescale", True, "alphazero"),
    (5, "train.target_prior_temperature", 1.0, "alphazero"),
    (6, "train.freeze", [], "ppo"),
    (8, "train.pending", 1, "alphazero"),
    (8, "train.fast_pending", 1, "alphazero"),
    (8, "train.record_fast", True, "alphazero"),
    (8, "train.kernels", "torch", "alphazero"),
]
#: Keys that no longer exist: dropped from a stored config (schema 7's ``runtime.canopy_dir``, the
#: Canopy build of the CANOPY agent; unhashed, like all of ``runtime``).
REMOVED = ("runtime.canopy_dir",)
NAME_RE = re.compile(r"^[a-z0-9][a-z0-9._+-]*$")
KINDS = ("train", "eval")
ALGOS = ("ppo", "imitation", "alphazero", "distill")
#: Sections whose keys are not checked against the defaults.
OPEN = {"meta", "params", "model.args"}
#: Keys of each entry of these lists or optional mappings.
ENTRY_KEYS = {
    "eval.select": {"suite", "lineup", "every", "metric", "fill", "from"},
    "eval.monitor": {"name", "suite", "lineup", "every", "metric", "fill"},
    "eval.final": {"suite", "lineup", "fill", "harness"},
    "init_from": {"ckpt", "parts", "restore", "split_shared", "zero_new_inputs"},
}
#: Entry sections that are lists (the others are a mapping or null).
ENTRY_LISTS = ("eval.final", "eval.monitor")
#: Keys a config may set that defaults.yaml leaves out, with the value that means "unset": a
#: config without them (or with them at that value, dropped at resolution) hashes as before.
OPTIONAL: dict[str, Any] = {"eval.monitor": [], "eval.champion": None, "obs.dice_state": False}
#: ``runtime.search_groups`` (unhashed like all of ``runtime``; unset: the trainer's default): the
#: groups AlphaZero self-play splits its searches into (catanrl.search.pipeline; 1: the serial loop).
OPTIONAL["runtime.search_groups"] = None
#: ``runtime.eval_cache_mb`` (unhashed too; unset: none): the megabytes of the evaluation cache
#: AlphaZero self-play's search pools share (catanrl.search.pool.NetworkCache).
OPTIONAL["runtime.eval_cache_mb"] = None
#: ``runtime.luck_async`` (unhashed; unset: off): the PPO trainer values the luck rows in the
#: background, on a device stream of their own, while the engine plays on (train.luck_kernels
#: fused / fused16 without train.luck_moves; catanrl.train.luck.LuckBaseline, ``background``).
OPTIONAL["runtime.luck_async"] = None
#: ``runtime.fused_turns`` (unhashed; unset: off): the PPO update runs each graph layer's end and the
#: next one's LayerNorm as one kernel (model.args.message_passing: kernel; the same arithmetic up to
#: float rounding: catanrl.models.graph.sparse.kernel_stack).
OPTIONAL["runtime.fused_turns"] = None
#: Train keys of an algo that its ``configs/train/<algo>.yaml`` leaves out, with the value that
#: means "unset": like :data:`OPTIONAL`, a config without them (or with them unset, dropped at
#: resolution) hashes as it did before they existed. ``stop_epoch``: end the run after that
#: epoch (its checkpoint, then the finals) with the schedule still the whole budget's.
#: ``reuse`` (AlphaZero): self-play keeps a game's search tree from one decision to the next
#: (catanrl.train.alphazero). ``outcome_vp_coef`` / ``outcome_turns_coef`` (AlphaZero): the
#: weights of the outcome head's two losses (``model.args.outcome``; 0: no such loss).
TRAIN_OPTIONAL: dict[str, dict[str, Any]] = {
    # luck_baseline / luck_fraction: catanrl.train.luck (chance luck subtracted from PPO's returns,
    # and the share of the chance events it covers; false / 1.0: off, every event); luck_moves: with
    # it, the other seats' sampled moves subtracted too (false: off); luck_kernels: what values the
    # luck rows (torch: the rollout's own module, as before the key; fused / fused16: the search's
    # CUDA kernels, catanrl.models.graph.kernels, folded from the live weights every rollout)
    # rollout_kernels: what runs the rollout's policy forwards (the same three choices; torch: the
    # module, as before the key)
    # layer_products: the update's stacked matrix products in the graph layers (float32, or bf16:
    # catanrl.models.graph.sparse.set_half_products; the weights and the optimizer stay float32)
    "ppo": {"stop_epoch": None, "luck_baseline": False, "luck_fraction": 1.0, "luck_moves": False,
            "luck_kernels": "torch", "rollout_kernels": "torch", "layer_products": "float32"},
    "alphazero": {"reuse": False, "outcome_vp_coef": 0.0, "outcome_turns_coef": 0.0},
}
#: ``forced_playouts`` / ``root_policy_temperature`` (AlphaZero): KataGo's forced playouts and
#: root policy temperature in self-play's full searches (catanrl.train.alphazero; 0.0 / 1.0: off).
TRAIN_OPTIONAL["alphazero"]["forced_playouts"] = 0.0
TRAIN_OPTIONAL["alphazero"]["root_policy_temperature"] = 1.0
#: ``collision_retries`` / ``exclude_inflight`` (AlphaZero): how self-play's searches treat leaves
#: awaiting evaluation (catanrl.train.alphazero; the engine's settings of the same names; 0 / false: off).
TRAIN_OPTIONAL["alphazero"]["collision_retries"] = 0
TRAIN_OPTIONAL["alphazero"]["exclude_inflight"] = False
#: ``full_root`` (AlphaZero): the root of self-play's full searches when it is not ``root``'s:
#: ``gumbel`` with ``root: puct`` searches the full-budget moves with a Gumbel root and leaves the
#: fast ones as they are (catanrl.train.alphazero; ``puct``: unset, every search has ``root``'s).
TRAIN_OPTIONAL["alphazero"]["full_root"] = "puct"
#: train.luck_kernels of a PPO run: what values the luck rows (catanrl.train.luck); and
#: train.rollout_kernels: what runs the rollout's policy forwards (catanrl.train.puffer_policy).
#: ``fast16`` (catanrl.models.graph.fast) is for these two alone: no search or match runs it.
LUCK_KERNELS = ("torch", "fused", "fused16", "fast16")
#: train.precision of a PPO run: float32; bfloat16 (PuffeRL's own autocast, with train.amp);
#: float16 (needs train.amp: catanrl.train.puffer's autocast and GradScaler).
PRECISIONS = ("float32", "bfloat16", "float16")
PARTS = ("actor", "critic")
#: The parts ``init_from`` may name: the two it loads by default, and the outcome head
#: (``model.args.outcome``), which comes along only when ``parts`` names it.
INIT_PARTS = (*PARTS, "outcome")
#: The parts ``train.freeze`` may name (a network's ``parts``; ``aux`` only on an aux head).
FREEZE_PARTS = ("actor", "critic", "aux")
#: More optional AlphaZero train keys, after KataGo (catanrl.train.alphazero says what each
#: does; :func:`check_alphazero_kata` checks them): the value target's share of the search's own
#: value and the iterations it ramps over, replay sampling by policy surprise and its cap, the
#: soft policy head's loss (``model.args.soft_policy``) and its target's temperature, and the
#: smaller searches of decided games. ``record_fast_prob``: the share of the fast-searched moves
#: that ``record_fast: true`` stores (1.0: all of them).
TRAIN_OPTIONAL["alphazero"].update({
    "value_search_blend": 0.0,
    "value_blend_iterations": 0,
    "surprise_weight": 0.0,
    "surprise_cap": 0.0,
    "soft_policy_coef": 0.0,
    "soft_policy_temperature": 4.0,
    "decided_value": 0.0,
    "decided_lookback": 0,
    "decided_full_search_prob": 0.0,
    "decided_fast_sims": 0,
    "record_fast_prob": 1.0,
})
#: ``revive_dead_units`` (AlphaZero): the first launch of a continued run (catanrl fork) restarts
#: the graph network's dead ReLU units without changing its outputs (catanrl.train.revive).
TRAIN_OPTIONAL["alphazero"]["revive_dead_units"] = False
#: ``widen_from_parent`` (AlphaZero): the first launch of a continued run (catanrl fork) whose
#: graph network is wider than its parent's starts it as the parent's function (catanrl.train.widen).
TRAIN_OPTIONAL["alphazero"]["widen_from_parent"] = False
#: ``weight_decay_matrices_only`` (AlphaZero): ``weight_decay`` on the parameters of two or more
#: dimensions only; biases, LayerNorm weights and other vectors get none (alphazero.build_optimizer).
TRAIN_OPTIONAL["alphazero"]["weight_decay_matrices_only"] = False
RESTORE = ("weights", "weights+optimizer")
#: Execution keys: set by the runner from ``runtime``, never under ``train``.
EXECUTION_KEYS = {"device", "seed", "data_dir", "compile", "compile_mode", "cpu_offload", "torch_deterministic",
                  "use_rnn", "batch_size", "env", "threads", "num_envs", "infer_rows"}
UNHASHED = ("meta", "runtime")
INTERP = re.compile(r"\$\{([^${}]+)\}")


class ConfigError(ValueError):
    """An experiment config that cannot be resolved."""


class ConfigConflict(RuntimeError):
    """A run exists under this name with a different config hash."""


@dataclass(frozen=True)
class Variant:
    experiment: str
    name: str
    stage: str | None
    labels: dict[str, str]
    config: dict
    config_hash: str
    depends_on: tuple[str, ...] = ()

    @property
    def ref(self) -> str:
        return f"{self.experiment}/{self.name}"

    @property
    def kind(self) -> str:
        return self.config["kind"]


@dataclass(frozen=True)
class Plan:
    experiment: str
    source: Path
    source_sha256: str
    variants: list[Variant]
    smoke: bool = False

    def variant(self, name: str) -> Variant:
        for v in self.variants:
            if v.name == name:
                return v
        raise ConfigError(f"{self.experiment} has no variant {name!r}; it has {[v.name for v in self.variants]}")


# ---------------------------------------------------------------- files


def _load_yaml(path: Path) -> Any:
    with open(path) as f:
        return yaml.safe_load(f)


@cache
def defaults() -> dict:
    return _load_yaml(CONFIG_DIR / "defaults.yaml")


@cache
def train_defaults(algo: str) -> dict:
    path = CONFIG_DIR / "train" / f"{algo}.yaml"
    if algo not in ALGOS:
        raise ConfigError(f"unknown train.algo {algo!r}; expected one of {ALGOS}")
    if not path.exists():
        return {"algo": algo}
    data = _load_yaml(path)
    return data.get("train", data)


def schema_keys() -> set[str]:
    """Every dotted leaf key of the schema; train keys per algo, as ``train.<algo>.<key>``."""
    keys = {k for k in _flatten(defaults()) if not k.startswith("train.")}
    for algo in ALGOS:
        keys |= {f"train.{algo}.{k}" for k in train_defaults(algo)}
    return keys


# ---------------------------------------------------------------- dict helpers


def _flatten(d: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    out = {}
    for key, value in d.items():
        path = f"{prefix}{key}"
        if isinstance(value, Mapping) and value and path not in OPEN:
            out.update(_flatten(value, path + "."))
        else:
            out[path] = value
    return out


def _expand(d: Mapping[str, Any]) -> dict:
    """Nest dotted keys: {"a.b": 1} -> {"a": {"b": 1}} (recursively)."""
    out: dict[str, Any] = {}
    for key, value in d.items():
        if isinstance(value, Mapping):
            value = _expand(value)
        head, _, rest = str(key).partition(".")
        if rest:
            bang = head.endswith("!")
            node = out.setdefault(head, {})
            if not isinstance(node, dict):
                raise ConfigError(f"{key!r} sets inside a non-mapping")
            _merge_into(node, _expand({rest: value}))
            if bang:
                out[head] = node
        else:
            if key in out and isinstance(out[key], dict) and isinstance(value, Mapping):
                _merge_into(out[key], value)
            else:
                out[key] = value
    return out


def _merge_into(base: dict, over: Mapping[str, Any]) -> dict:
    for key, value in over.items():
        if key.endswith("!"):
            base[key[:-1]] = copy.deepcopy(value)
        elif isinstance(value, Mapping) and isinstance(base.get(key), dict):
            _merge_into(base[key], value)
        else:
            base[key] = copy.deepcopy(value)
    return base


def merge(*layers: Mapping[str, Any]) -> dict:
    out: dict = {}
    for layer in layers:
        _merge_into(out, _expand(layer))
    return out


def _set_paths(layer: Mapping[str, Any]) -> set[str]:
    """Dotted paths a layer sets (a replaced section counts as its root)."""
    paths = set()

    def walk(d, prefix):
        for key, value in d.items():
            path = prefix + key.rstrip("!")
            if isinstance(value, Mapping) and value and not key.endswith("!"):
                walk(value, path + ".")
            else:
                paths.add(path)

    walk(_expand(layer), "")
    return paths


def _overlaps(a: str, b: str) -> bool:
    return a == b or a.startswith(b + ".") or b.startswith(a + ".")


def get_path(d: Mapping[str, Any], path: str) -> Any:
    node: Any = d
    for part in path.split("."):
        if not isinstance(node, Mapping) or part not in node:
            raise KeyError(path)
        node = node[part]
    return node


def _set_path(d: dict, path: str, value: Any) -> None:
    *heads, last = path.split(".")
    for part in heads:
        d = d.setdefault(part, {})
    d[last] = value


def parse_overrides(overrides: Sequence[str]) -> dict:
    """``["train.gamma=1.0", "seed=43"]`` as a layer (values read as YAML)."""
    layer: dict[str, Any] = {}
    for item in overrides:
        key, sep, value = item.partition("=")
        if not sep or not key.strip():
            raise ConfigError(f"--set needs KEY=VALUE, got {item!r}")
        layer[key.strip()] = yaml.safe_load(value)
    return layer


# ---------------------------------------------------------------- validation and coercion


def _suggest(key: str, known: Sequence[str]) -> str:
    close = difflib.get_close_matches(key, list(known), n=1)
    return f"; did you mean {close[0]!r}?" if close else f"; known: {sorted(known)}"


def _coerce(value: Any, default: Any, path: str) -> Any:
    """``value`` as its default's type (bool, int or float): YAML reads ``3e-4`` as a string."""
    if default is None or value is None or not isinstance(default, (bool, int, float)):
        return value
    kind = type(default)
    if isinstance(value, bool) != (kind is bool):
        raise ConfigError(f"{path}: expected a {kind.__name__}, got {value!r}")
    if kind is bool:
        return value
    try:
        number = float(value.replace("_", "")) if isinstance(value, str) else float(value)
    except (TypeError, ValueError):
        raise ConfigError(f"{path}: expected a {kind.__name__}, got {value!r}") from None
    if kind is int and not number.is_integer():
        raise ConfigError(f"{path}: expected an int, got {value!r}")
    return int(number) if kind is int else number


def _check(cfg: dict, schema: Mapping[str, Any], prefix: str = "") -> dict:
    out = {}
    for key, value in cfg.items():
        path = prefix + key
        if key not in schema and path in OPTIONAL:
            if value is None or value == OPTIONAL[path]:
                out[key] = copy.deepcopy(OPTIONAL[path])  # unset: _drop_unset removes it
            else:
                out[key] = _check_entries(value, path) if path in ENTRY_KEYS else value
            continue
        if key not in schema:
            known = [*schema, *(k[len(prefix):] for k in OPTIONAL if k.rpartition(".")[0] + "." == prefix)]
            raise ConfigError(f"unknown key {path!r}{_suggest(key, known)}")
        default = schema[key]
        if path in OPEN or path in ("train", "model"):  # train and model: _check_train, _check_model
            out[key] = value
        elif path in ENTRY_KEYS:
            out[key] = _check_entries(value, path)
        elif isinstance(default, Mapping) and default:
            if not isinstance(value, Mapping):
                raise ConfigError(f"{path}: expected a mapping, got {value!r}")
            out[key] = _check(dict(value), default, path + ".")
        else:
            out[key] = _coerce(value, default, path)
    return out


def _check_entries(value: Any, path: str) -> Any:
    entries = value if isinstance(value, list) else [value]
    if path not in ENTRY_LISTS and isinstance(value, list):
        raise ConfigError(f"{path}: expected a mapping or null")
    if path in ENTRY_LISTS and not isinstance(value, list):
        raise ConfigError(f"{path}: expected a list of mappings")
    for entry in entries:
        if entry is None:
            continue
        if not isinstance(entry, Mapping):
            raise ConfigError(f"{path}: expected a mapping, got {entry!r}")
        unknown = set(entry) - ENTRY_KEYS[path]
        if unknown:
            key = min(unknown)
            raise ConfigError(f"unknown key {path}.{key}{_suggest(key, sorted(ENTRY_KEYS[path]))}")
    return value


def _check_train(train: Any) -> dict:
    if not isinstance(train, Mapping):
        raise ConfigError("train: expected a mapping")
    algo = train.get("algo", "ppo")
    base = train_defaults(algo)
    execution = sorted(EXECUTION_KEYS & set(train))
    if execution:
        raise ConfigError(f"train.{execution[0]} is an execution key: set it under runtime (or let the runner)")
    optional = TRAIN_OPTIONAL.get(algo, {})
    out = dict(base)
    for key, value in train.items():
        if key in optional and key not in base:
            if value is not None and value != optional[key]:
                out[key] = value  # unset: left out, so the config hashes as before the key existed
            continue
        if key not in base:
            raise ConfigError(f"unknown key 'train.{key}' for algo {algo}{_suggest(key, [*base, *optional])}")
        out[key] = _coerce(value, base[key], f"train.{key}")
    if algo == "ppo" and out.get("critic_gamma") is not None and out.get("critic_targets") != "lambda":
        # the trainer's _critic_options refuses this too, but only after the run dir exists; ppo.yaml
        # defaults critic_gamma to 1.0, so a YAML pinning critic_targets: vtrace alone lands here
        raise ConfigError(f"train.critic_gamma is the discount of critic_targets: lambda; critic_targets: "
                          f"{out['critic_targets']} takes critic_gamma: null (set both)")
    if algo == "ppo":
        _check_freeze(out.get("freeze", []))
        _check_precision(out)
        _check_stop_epoch(out.get("stop_epoch"))
        _check_luck(out)
    if algo == "alphazero":
        _check_alphazero_full_root(out)
        _check_alphazero_targets(out, base)
        _check_alphazero_reuse(out)
        _check_alphazero_revive(out)
        _check_alphazero_widen(out)
        _check_alphazero_decay(out)
        _check_alphazero_root(out)
        _check_alphazero_collisions(out)
        _check_alphazero_outcome(out)
    if algo == "distill":
        check_distill(out, base)
    if algo == "alphazero":
        check_alphazero_kata(out)
    return out


def _check_freeze(freeze: Any) -> None:
    """train.freeze: a list of distinct network parts (the trainer checks them against the network)."""
    if not isinstance(freeze, list) or not all(isinstance(part, str) for part in freeze):
        raise ConfigError(f"train.freeze is a list of network parts {list(FREEZE_PARTS)}, not {freeze!r}")
    unknown = [part for part in freeze if part not in FREEZE_PARTS]
    if unknown or len(set(freeze)) != len(freeze):
        raise ConfigError(f"train.freeze takes distinct parts of {list(FREEZE_PARTS)}, not {freeze!r}")


def _check_precision(train: Mapping[str, Any]) -> None:
    """train.precision and train.amp of a PPO run (the trainer checks the device: float16 needs
    fp16 tensor cores, CUDA compute capability 7.0+, or runs on the CPU)."""
    precision = train.get("precision", "float32")
    if precision not in PRECISIONS:
        raise ConfigError(f"train.precision must be one of {PRECISIONS}, not {precision!r}")
    if precision == "float16" and train.get("amp") is not True:
        raise ConfigError("train.precision float16 is mixed precision: set train.amp: true (the network's "
                          "forwards autocast to float16 and a GradScaler scales the loss; the weights, the "
                          "optimizer and the losses stay float32)")


def _check_stop_epoch(stop: Any) -> None:
    """train.stop_epoch: null, or the positive epoch after which the run ends (finished)."""
    if stop is None:
        return
    if isinstance(stop, bool) or not isinstance(stop, int) or stop < 1:
        raise ConfigError(f"train.stop_epoch is a positive epoch (the run ends after it, finished) or null, "
                          f"not {stop!r}")


def _check_luck(train: Mapping[str, Any]) -> None:
    """train.luck_baseline (optional: true), train.luck_fraction (optional: the share of
    chance events it covers, in (0, 1), with luck_baseline), train.luck_moves (optional:
    true, with luck_baseline) and train.luck_kernels (optional: fused or fused16, with
    luck_baseline); and train.rollout_kernels (optional: fused or fused16, with or without)."""
    luck = train.get("luck_baseline", False)
    if not isinstance(luck, bool):
        raise ConfigError(f"train.luck_baseline is true or false, not {luck!r}")
    fraction = train.get("luck_fraction", 1.0)
    if isinstance(fraction, bool) or not isinstance(fraction, (int, float)) or not 0.0 < fraction <= 1.0:
        raise ConfigError(f"train.luck_fraction is the share of chance events the luck baseline covers, in "
                          f"(0, 1], not {fraction!r}")
    if "luck_fraction" in train and not luck:
        raise ConfigError("train.luck_fraction needs train.luck_baseline: true")
    moves = train.get("luck_moves", False)
    if not isinstance(moves, bool):
        raise ConfigError(f"train.luck_moves is true or false, not {moves!r}")
    if moves and not luck:
        raise ConfigError("train.luck_moves needs train.luck_baseline: true")
    kernels = train.get("luck_kernels", "torch")
    if not isinstance(kernels, str) or kernels not in LUCK_KERNELS:
        raise ConfigError(f"train.luck_kernels is one of {', '.join(LUCK_KERNELS)}, not {kernels!r}")
    if kernels != "torch" and not luck:
        raise ConfigError("train.luck_kernels needs train.luck_baseline: true")
    rollout = train.get("rollout_kernels", "torch")
    if not isinstance(rollout, str) or rollout not in LUCK_KERNELS:
        raise ConfigError(f"train.rollout_kernels is one of {', '.join(LUCK_KERNELS)}, not {rollout!r}")
    products = train.get("layer_products", "float32")
    if products not in ("float32", "bf16"):
        raise ConfigError(f"train.layer_products is float32 or bf16, not {products!r}")
    if products == "bf16" and train.get("precision", "float32") != "float32":
        raise ConfigError("train.layer_products: bf16 needs train.precision: float32 (no autocast around it)")


def _check_alphazero_full_root(train: Mapping[str, Any]) -> None:
    """train.full_root (optional, hashed when gumbel): alphazero.check_full_root, at resolution."""
    full = train.get("full_root", "puct")
    if full not in ("puct", "gumbel"):
        raise ConfigError(f"train.full_root must be puct or gumbel, not {full!r}")
    if full == "gumbel" and train.get("root") == "gumbel":
        raise ConfigError("train.full_root: gumbel gives the full searches of a PUCT run a Gumbel root; with root: "
                          "gumbel every search has one already (drop full_root, or root: puct)")


def _full_root(train: Mapping[str, Any]) -> Any:
    """The root of self-play's full searches (alphazero.full_root): train.full_root when it is
    gumbel, else train.root."""
    return "gumbel" if train.get("full_root", "puct") == "gumbel" else train["root"]


def _check_alphazero_reuse(train: Mapping[str, Any]) -> None:
    """train.reuse (optional, hashed when true): alphazero.check_train's refusals, at resolution."""
    reuse = train.get("reuse", False)
    if not isinstance(reuse, bool):
        raise ConfigError(f"train.reuse: expected bool, got {type(reuse).__name__}")
    if reuse and train["root"] != "puct":
        raise ConfigError("train.reuse counts the visits a re-rooted tree carries towards a PUCT search's "
                          "budget; a Gumbel root plans its visits from an empty root (root: puct)")
    if reuse and train["dets"] > 0:
        raise ConfigError("train.reuse keeps one tree per game on the true game (dets: 0); sampled worlds "
                          "hold one seat's knowledge and do not carry over to the next seat's decision")


def _check_alphazero_revive(train: Mapping[str, Any]) -> None:
    """train.revive_dead_units (optional, hashed when true): a bool. :func:`_check_revive` has
    what it needs of the rest of the config."""
    revive = train.get("revive_dead_units", False)
    if not isinstance(revive, bool):
        raise ConfigError(f"train.revive_dead_units: expected bool, got {type(revive).__name__}")


def _check_alphazero_widen(train: Mapping[str, Any]) -> None:
    """train.widen_from_parent (optional, hashed when true): a bool. :func:`_check_widen` has
    what it needs of the rest of the config."""
    widen = train.get("widen_from_parent", False)
    if not isinstance(widen, bool):
        raise ConfigError(f"train.widen_from_parent: expected bool, got {type(widen).__name__}")


def _check_alphazero_decay(train: Mapping[str, Any]) -> None:
    """train.weight_decay_matrices_only (optional, hashed when true): a bool."""
    matrices = train.get("weight_decay_matrices_only", False)
    if not isinstance(matrices, bool):
        raise ConfigError(f"train.weight_decay_matrices_only: expected bool, got {type(matrices).__name__}")


def _check_alphazero_collisions(train: Mapping[str, Any]) -> None:
    """train.collision_retries / exclude_inflight (optional, hashed when set): alphazero's
    check_collisions, at resolution."""
    retries = train.get("collision_retries", 0)
    if isinstance(retries, bool) or not isinstance(retries, int) or retries < 0:
        raise ConfigError(f"train.collision_retries is a non-negative integer, not {retries!r}")
    exclude = train.get("exclude_inflight", False)
    if not isinstance(exclude, bool):
        raise ConfigError(f"train.exclude_inflight: expected bool, got {type(exclude).__name__}")


def _check_alphazero_root(train: dict) -> None:
    """train.forced_playouts / root_policy_temperature (optional, hashed when set): alphazero's
    check_root_exploration, at resolution; kept as floats."""
    for key, positive in (("forced_playouts", False), ("root_policy_temperature", True)):
        if key not in train:
            continue
        value = train[key]
        if (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
                or value < 0.0 or (positive and value == 0.0)):
            raise ConfigError(f"train.{key} is a finite {'positive' if positive else 'non-negative'} number, "
                              f"not {value!r}")
        if train["root"] != "puct":
            raise ConfigError(f"train.{key} shapes a PUCT root's selection; Sequential Halving plans a Gumbel "
                              "root's visits itself (root: puct)")
        if _full_root(train) != "puct":
            raise ConfigError(f"train.{key} shapes the full searches' PUCT root (a fast search has none of it); "
                              f"with full_root: gumbel no search would use it (drop it: train.{key}="
                              f"{TRAIN_OPTIONAL['alphazero'][key]})")
        train[key] = float(value)


def _check_alphazero_outcome(train: dict) -> None:
    """train.outcome_vp_coef / outcome_turns_coef (optional, hashed when positive): non-negative
    numbers, kept as floats."""
    for key in ("outcome_vp_coef", "outcome_turns_coef"):
        if key not in train:
            continue
        value = train[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not value > 0.0:
            raise ConfigError(f"train.{key} is a non-negative number (the weight of the outcome head's loss; "
                              f"0: none), not {value!r}")
        train[key] = float(value)


def _check_outcome(cfg: Mapping[str, Any]) -> None:
    """``model.args.outcome`` (the outcome head) and its losses' weights come together: the
    AlphaZero trainer trains the head by train.outcome_vp_coef / outcome_turns_coef, and no
    other trainer does. ``init_from`` loads the head (its ``outcome`` part) into a network that
    has one."""
    if cfg.get("kind") != "train":
        return
    head = bool(((cfg.get("model") or {}).get("args") or {}).get("outcome", False))
    if "outcome" in init_parts(cfg.get("init_from")) and not head:
        raise ConfigError("init_from's outcome part loads the outcome head, which the network does not have: set "
                          "model.args.outcome: true")
    train = cfg.get("train") or {}
    algo = train.get("algo")
    coefs = [key for key in ("outcome_vp_coef", "outcome_turns_coef") if train.get(key, 0.0) > 0.0]
    if head and algo != "alphazero":
        raise ConfigError(f"model.args.outcome (the outcome head) trains with train.algo alphazero, not {algo}")
    if coefs and not head:
        raise ConfigError(f"train.{coefs[0]} weighs the outcome head's loss: set model.args.outcome: true (on a "
                          "shared graph trunk)")
    if head and not coefs:
        raise ConfigError("model.args.outcome adds the outcome head, which only its losses train: set "
                          "train.outcome_vp_coef and/or train.outcome_turns_coef above 0")


def _check_alphazero_targets(train: Mapping[str, Any], base: Mapping[str, Any]) -> None:
    """The AlphaZero trainer's root and policy-target refusals (alphazero.check_train), at resolution:
    the trainer's come only after the run dir exists, and its failed folder then holds the variant."""
    if train["root"] not in ("puct", "gumbel"):
        raise ConfigError(f"train.root must be puct or gumbel, not {train['root']!r}")
    pruned = ("pruned", "pruned_keep_better")  # alphazero.PRUNED_TARGETS
    if train["policy_target"] not in ("engine", "gumbel", *pruned):
        raise ConfigError("train.policy_target must be engine, gumbel, pruned or pruned_keep_better, not "
                          f"{train['policy_target']!r}")
    if train["policy_target"] == "gumbel" and _full_root(train) != "gumbel":
        raise ConfigError("train.policy_target: gumbel rebuilds a Gumbel root's improved policy; a PUCT root's "
                          "target is its visits (policy_target: engine or pruned; or full_root: gumbel)")
    if train["policy_target"] in pruned and _full_root(train) != "puct":
        raise ConfigError("train.policy_target: pruned prunes a PUCT root's visits by its PUCT scores; a Gumbel "
                          "root's target is its improved policy (policy_target: engine or gumbel)")
    if train["policy_target"] in pruned and train["dets"] > 1:
        raise ConfigError("train.policy_target: pruned reads one root world's prior, visits and Q; with dets > 1 "
                          "every world's tree runs PUCT on its own and the pool reports their sums (dets 0 or 1)")
    if not (train["target_c_visit"] >= 0.0 and train["target_c_scale"] >= 0.0):
        raise ConfigError("train.target_c_visit and train.target_c_scale must be non-negative")
    if not train["target_prior_temperature"] > 0.0:
        raise ConfigError("train.target_prior_temperature must be positive")
    constants = ("target_c_visit", "target_c_scale", "target_rescale", "target_prior_temperature")
    if train["policy_target"] != "gumbel" and any(train[k] != base[k] for k in constants):
        raise ConfigError(f"train.{', '.join(constants)} shape policy_target: gumbel; the engine's target "
                          "has the search's own sigma and a pruned one has none (set policy_target: gumbel)")
    if train["pending"] < 1 or train["fast_pending"] < 1:
        raise ConfigError("train.pending and train.fast_pending count a search's leaves per network round (>= 1)")
    if train["kernels"] not in ("torch", "fused", "fused16"):
        raise ConfigError(f"train.kernels must be torch, fused or fused16, not {train['kernels']!r}")


def check_alphazero_kata(train: dict) -> None:
    """The AlphaZero trainer's optional keys after KataGo (:data:`TRAIN_OPTIONAL`; each absent
    or at its unset value when off), at resolution and again in the trainer
    (alphazero.check_train): the value target's blend with the search value, replay sampling by
    policy surprise, the soft policy loss, the smaller searches of decided games and the share of
    the fast-searched moves stored. Numbers are kept as floats, in place."""
    unset = TRAIN_OPTIONAL["alphazero"]

    def number(key: str, rule: str, ok: Any) -> float:
        value = train.get(key, unset[key])
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not ok(value):
            raise ConfigError(f"train.{key} is {rule}, not {value!r}")
        if key in train:
            train[key] = float(value)
        return float(value)

    def count(key: str, rule: str) -> int:
        value = train.get(key, unset[key])
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ConfigError(f"train.{key} is {rule}, not {value!r}")
        return value

    blend = number("value_search_blend", "the search value's share of the value target, in [0, 1] (0: the game "
                   "result alone)", lambda v: 0.0 <= v <= 1.0)
    if count("value_blend_iterations", "the iterations value_search_blend ramps up over (0: at once)") and not blend:
        raise ConfigError("train.value_blend_iterations ramps train.value_search_blend: set that above 0")
    surprise = number("surprise_weight", "the share of a minibatch sampled by policy surprise, in [0, 1) (0: "
                      "uniform sampling)", lambda v: 0.0 <= v < 1.0)
    cap = number("surprise_cap", "a cap on a position's surprise in multiples of the buffer's mean, above 1 (0: "
                 "no cap)", lambda v: v == 0.0 or v > 1.0)
    if cap and not surprise:
        raise ConfigError("train.surprise_cap caps the surprise that train.surprise_weight samples by: set that "
                          "above 0")
    soft = number("soft_policy_coef", "a non-negative number (the weight of the soft policy head's loss; 0: none)",
                  lambda v: v >= 0.0)
    temperature = number("soft_policy_temperature", "the soft policy target's temperature, a positive number",
                         lambda v: v > 0.0)
    if temperature != unset["soft_policy_temperature"] and not soft:
        raise ConfigError("train.soft_policy_temperature shapes the soft policy head's target: set "
                          "train.soft_policy_coef above 0")
    decided = number("decided_value", "the leader's value from which a game counts as decided, in (0.5, 1) (0: "
                     "off)", lambda v: v == 0.0 or 0.5 < v < 1.0)
    lookback = count("decided_lookback", "the searches in a row that must agree on a decided game's leader")
    number("decided_full_search_prob", "a decided game's full-search probability, in [0, 1]",
           lambda v: 0.0 <= v <= 1.0)
    fast = count("decided_fast_sims", "a decided game's fast-search simulations (0: fast_sims)")
    keep = number("record_fast_prob", "the share of the fast-searched moves that enter the replay, in (0, 1] (1: "
                  "all of them)", lambda v: 0.0 < v <= 1.0)
    if keep != unset["record_fast_prob"] and not train["record_fast"]:
        raise ConfigError("train.record_fast_prob thins the fast-searched moves that record_fast: true stores; "
                          "record_fast: false stores none (leave record_fast_prob out)")
    if not decided:
        extra = [key for key in ("decided_lookback", "decided_full_search_prob", "decided_fast_sims")
                 if train.get(key, unset[key]) != unset[key]]
        if extra:
            raise ConfigError(f"train.{extra[0]} is for decided games: set train.decided_value in (0.5, 1)")
        return
    if lookback < 1:
        raise ConfigError("train.decided_value needs train.decided_lookback, the searches in a row (1 or more) "
                          "that must give one leader that value")
    if fast and fast != int(train["fast_sims"]) and not train.get("reuse", False):
        raise ConfigError("train.decided_fast_sims gives a decided game's fast searches a budget of their own, "
                          "which searches sharing one pool have (reuse: true); without it the fast pool runs "
                          "fast_sims (leave decided_fast_sims out)")


def _check_revive(cfg: Mapping[str, Any]) -> None:
    """``train.revive_dead_units`` restarts dead units at the first launch of a continued run
    (catanrl fork: ``init_from.restore: weights+optimizer``), where the parent's replay shows
    which units are dead and its optimizer state is there to settle; a run that starts fresh
    has neither, and its units are not dead yet. The units are the graph network's
    (:mod:`catanrl.train.revive`)."""
    if cfg.get("kind") != "train" or not (cfg.get("train") or {}).get("revive_dead_units", False):
        return
    if (cfg.get("init_from") or {}).get("restore") != "weights+optimizer":
        raise ConfigError("train.revive_dead_units restarts the dead units of a continued run at its first "
                          "launch (catanrl fork RUN --as NAME --set train.revive_dead_units=true); this config "
                          "starts a run of its own (leave it out)")
    if (cfg.get("model") or {}).get("class") != "graph":
        raise ConfigError("train.revive_dead_units restarts the dead units of the graph network (model.class: "
                          f"graph), not of a {(cfg.get('model') or {}).get('class')} network")


def _check_widen(cfg: Mapping[str, Any]) -> None:
    """``train.widen_from_parent`` widens the parent's network at the first launch of a continued
    run (catanrl fork: ``init_from.restore: weights+optimizer``), whose copied state has the
    parent's weights and the replay the two networks are compared on; a run that starts fresh
    has no parent. The network is the graph network on a shared trunk, without an aux head
    (:mod:`catanrl.train.widen`); ``catanrl fork`` compares its widths with the parent's."""
    if cfg.get("kind") != "train" or not (cfg.get("train") or {}).get("widen_from_parent", False):
        return
    if (cfg.get("init_from") or {}).get("restore") != "weights+optimizer":
        raise ConfigError("train.widen_from_parent widens the parent's network at the first launch of a "
                          "continued run (catanrl fork RUN --as NAME --set model.args.hidden=... --set "
                          "train.widen_from_parent=true); this config starts a run of its own (leave it out)")
    model = cfg.get("model") or {}
    if model.get("class") != "graph":
        raise ConfigError("train.widen_from_parent widens the graph network (model.class: graph), not a "
                          f"{model.get('class')} network")
    args = model.get("args") or {}
    if not args.get("shared", False) or args.get("aux", False):
        raise ConfigError("train.widen_from_parent widens a graph network on a shared trunk without an aux head "
                          "(model.args.shared: true, aux: false)")


def _check_kata(cfg: Mapping[str, Any]) -> None:
    """``model.args.soft_policy`` (the soft policy head) and ``train.soft_policy_coef`` come
    together, with the AlphaZero trainer only (as the outcome head and its weights do); and the
    keys that read the search's value for the seat to move (``train.value_search_blend``,
    ``train.decided_value``) are for 2-player games: the engine keeps a root action's value for
    that seat alone, from which only a 2-player game gives the other seat's."""
    if cfg.get("kind") != "train":
        return
    head = bool(((cfg.get("model") or {}).get("args") or {}).get("soft_policy", False))
    train = cfg.get("train") or {}
    algo = train.get("algo")
    coef = train.get("soft_policy_coef", 0.0) > 0.0
    if head and algo != "alphazero":
        raise ConfigError(f"model.args.soft_policy (the soft policy head) trains with train.algo alphazero, "
                          f"not {algo}")
    if coef and not head:
        raise ConfigError("train.soft_policy_coef weighs the soft policy head's loss: set model.args.soft_policy: "
                          "true (on a shared graph trunk)")
    if head and not coef:
        raise ConfigError("model.args.soft_policy adds the soft policy head, which only its loss trains: set "
                          "train.soft_policy_coef above 0")
    if algo != "alphazero":
        return
    seats = max((int(entry["game"]["num_players"]) for entry in cfg["env"]["scenarios"]), default=2)
    for key in ("value_search_blend", "decided_value"):
        if train.get(key, 0.0) > 0.0 and seats > 2:
            raise ConfigError(f"train.{key} reads the search's value for both seats of a 2-player game; "
                              f"env.scenarios has a {seats}-player game")


def check_distill(train: Mapping[str, Any], base: Mapping[str, Any] | None = None) -> None:
    """The offline distillation gate's refusals (catanrl.train.distill), at resolution and again
    in the trainer: a phase and its dataset, the search it can store, the target it can build."""
    base = train_defaults("distill") if base is None else base
    if train["phase"] not in ("collect", "fit"):
        raise ConfigError(f"train.phase must be collect or fit, not {train['phase']!r}")
    dataset = train["dataset"]
    if train["phase"] == "fit" and (not isinstance(dataset, str) or not dataset):
        raise ConfigError("train.phase: fit reads the collect variant's dataset: set train.dataset to its run "
                          "(${experiment}/<variant>)")
    if train["phase"] == "collect" and dataset is not None:
        raise ConfigError("train.phase: collect makes the dataset; train.dataset is for phase: fit")
    if train["root"] not in ("puct", "gumbel"):
        raise ConfigError(f"train.root must be puct or gumbel, not {train['root']!r}")
    if train["dets"] != 0:
        raise ConfigError("train.dets: the dataset keeps one root's prior, so the searches read the true game "
                          "(dets 0)")
    if train["kernels"] not in ("torch", "fused"):
        raise ConfigError(f"train.kernels must be torch or fused, not {train['kernels']!r}")
    for key in ("games", "positions_per_game", "sims", "gumbel_m", "search_rows", "updates", "minibatch_size",
                "log_interval", "checkpoint_interval"):
        if train[key] < 1:
            raise ConfigError(f"train.{key} must be positive")
    if not 0.0 <= train["holdout_fraction"] < 1.0:
        raise ConfigError("train.holdout_fraction is a fraction of the games in [0, 1)")
    if train["policy_target"] not in ("engine", "gumbel"):
        raise ConfigError(f"train.policy_target must be engine or gumbel, not {train['policy_target']!r}")
    if train["policy_target"] == "gumbel" and train["root"] != "gumbel":
        raise ConfigError("train.policy_target: gumbel rebuilds a Gumbel root's improved policy; a PUCT root's "
                          "target is its visits (policy_target: engine)")
    if not (train["target_c_visit"] >= 0.0 and train["target_c_scale"] >= 0.0):
        raise ConfigError("train.target_c_visit and train.target_c_scale must be non-negative")
    if not train["target_prior_temperature"] > 0.0:
        raise ConfigError("train.target_prior_temperature must be positive")
    constants = ("target_c_visit", "target_c_scale", "target_rescale", "target_prior_temperature")
    if train["policy_target"] == "engine" and any(train[k] != base[k] for k in constants):
        raise ConfigError(f"train.{', '.join(constants)} shape policy_target: gumbel; the engine's target "
                          "has the search's own sigma (set policy_target: gumbel)")
    if not 0.0 <= train["target_anchor"] <= 1.0:
        raise ConfigError("train.target_anchor is the start policy's weight in the target, in [0, 1]")
    if train["learning_rate"] < 0.0 or train["weight_decay"] < 0.0 or train["value_coef"] < 0.0 \
            or train["max_grad_norm"] <= 0.0:
        raise ConfigError("train.learning_rate, weight_decay and value_coef must be non-negative and "
                          "max_grad_norm positive")


def _check_model(model: Any) -> dict:
    from catanrl.models import resolve_spec

    try:
        return resolve_spec(model)
    except (ValueError, TypeError) as error:
        raise ConfigError(f"model: {error}") from None


def _check_semantics(cfg: dict) -> None:
    if cfg["kind"] not in KINDS:
        raise ConfigError(f"kind must be one of {KINDS}")
    if cfg["kind"] == "train" and not cfg["env"]["scenarios"]:
        raise ConfigError("env.scenarios is empty")
    init = cfg.get("init_from")
    if init is not None:
        if "ckpt" not in init:
            raise ConfigError("init_from needs ckpt")
        parts = init.get("parts", list(PARTS))
        if not set(parts) <= set(INIT_PARTS) or not parts:
            raise ConfigError(f"init_from.parts must be a non-empty subset of {INIT_PARTS}")
        if isinstance(init["ckpt"], Mapping) and not set(init["ckpt"]) <= set(INIT_PARTS):
            raise ConfigError(f"init_from.ckpt per part takes keys {INIT_PARTS}")
        if init.get("restore", "weights") not in RESTORE:
            raise ConfigError(f"init_from.restore must be one of {RESTORE}")
        if not isinstance(init.get("split_shared", False), bool):
            raise ConfigError("init_from.split_shared is true or false")
        if init.get("split_shared") and init.get("restore", "weights") != "weights":
            raise ConfigError("init_from.split_shared copies a shared trunk's weights into separate actor and critic "
                              "networks; it restores weights only")
        if not isinstance(init.get("zero_new_inputs", False), bool):
            raise ConfigError("init_from.zero_new_inputs is true or false")
        if init.get("zero_new_inputs"):
            if init.get("restore", "weights") != "weights":
                raise ConfigError("init_from.zero_new_inputs copies the source's weights and zeroes the dice input's; "
                                  "it restores weights only (the source's optimizer state has no dice weights)")
            if not (cfg.get("obs") or {}).get("dice_state"):
                raise ConfigError("init_from.zero_new_inputs zero-initializes the dice input's weights: set "
                                  "obs.dice_state: true")
    _check_obs(cfg)
    _check_outcome(cfg)
    _check_kata(cfg)
    _check_revive(cfg)
    _check_widen(cfg)
    select = cfg["eval"]["select"]
    if select is not None and ("suite" not in select or "lineup" not in select):
        raise ConfigError("eval.select needs suite and lineup")
    _check_monitors(cfg)
    for entry in cfg["eval"]["final"]:
        if "suite" not in entry or "lineup" not in entry:
            raise ConfigError("every eval.final entry needs suite and lineup")
        if entry.get("harness", "native") not in ("native", "catanatron"):
            raise ConfigError(f"eval.final harness must be native or catanatron, not {entry['harness']!r}")


def _check_obs(cfg: Mapping[str, Any]) -> None:
    """``obs.dice_state`` (optional, :data:`OPTIONAL`): a bool, read by the PPO and AlphaZero
    trainers (their VecEnv and search pools, network, replay and checkpoints); every agent and
    harness reads it from the checkpoint."""
    dice = (cfg.get("obs") or {}).get("dice_state", False)
    if not isinstance(dice, bool):
        raise ConfigError(f"obs.dice_state is true or false, not {dice!r}")
    algo = (cfg.get("train") or {}).get("algo")
    if dice and cfg.get("kind") == "train" and algo not in ("ppo", "alphazero"):
        raise ConfigError(f"obs.dice_state (the dice input) trains with train.algo ppo or alphazero, not {algo}: "
                          f"the {algo} trainer builds its rows without it")


def _check_monitors(cfg: Mapping[str, Any]) -> None:
    monitors = cfg["eval"].get("monitor") or []
    if monitors and cfg["kind"] != "train":
        raise ConfigError("eval.monitor runs at a training run's checkpoints; this is kind: eval")
    names: set[str] = set()
    for entry in monitors:
        if not {"name", "suite", "lineup"} <= set(entry):
            raise ConfigError("every eval.monitor entry needs name, suite and lineup")
        name = entry["name"]
        if not isinstance(name, str) or not NAME_RE.match(name):
            raise ConfigError(f"eval.monitor name {name!r} must match {NAME_RE.pattern} (it names select/<name>/...)")
        if name in names:
            raise ConfigError(f"two eval.monitor entries are named {name!r}")
        names.add(name)
        lineup = entry["lineup"]
        if not isinstance(lineup, list) or not lineup or "${self}" not in str(lineup[0]):
            raise ConfigError(f"eval.monitor {name}: slot 0 is the checkpoint under training (${{self}}), "
                              "whose score the monitor logs")
        every = entry.get("every", 1)
        if isinstance(every, bool) or not isinstance(every, int) or every < 1:
            raise ConfigError(f"eval.monitor {name}: every is a positive number of epochs, not {every!r}")
    champion = cfg["eval"].get("champion")
    if champion is not None and not isinstance(champion, str):
        raise ConfigError(f"eval.champion is a checkpoint ref, not {champion!r}")


def _select_from(ev: dict) -> None:
    """``eval.select: {from: NAME}`` as monitor NAME's suite, lineup, every, metric and fill
    (plus ``from``), so ``best`` follows that monitor and every reader of eval.select sees
    a whole entry."""
    select = ev.get("select")
    if not select or "from" not in select:
        return
    monitors = {m.get("name"): m for m in ev.get("monitor") or [] if isinstance(m, Mapping)}
    if select["from"] not in monitors:
        raise ConfigError(f"eval.select.from: no eval.monitor is named {select['from']!r} "
                          f"(monitors: {sorted(map(str, monitors)) or 'none'})")
    copied = {k: copy.deepcopy(v) for k, v in monitors[select["from"]].items() if k != "name"}
    given = {k: v for k, v in select.items() if k != "from"}
    if given and given != copied:  # a resolved select (a fork's parent config) is its monitor's copy
        extra = sorted(k for k in given if given[k] != copied.get(k))[0]
        raise ConfigError(f"eval.select.from takes monitor {select['from']!r}'s suite, lineup, every, metric and "
                          f"fill; eval.select.{extra} belongs there (eval.select!: {{from: NAME}} replaces an "
                          "inherited select)")
    ev["select"] = {**copied, "from": select["from"]}


def _drop_unset(cfg: dict) -> None:
    """:data:`OPTIONAL` keys written at their unset value, removed: they hash as absent."""
    for path, unset in OPTIONAL.items():
        section, _, key = path.rpartition(".")
        try:
            node = get_path(cfg, section)
        except KeyError:
            continue
        if isinstance(node, dict) and key in node and node[key] == unset:
            del node[key]


def _resolve_scenario(entry: Any) -> dict:
    """A scenario with its game's full definition, so the config hash covers the rules and map."""
    from catanrl.games import load_game

    entry = {"game": entry} if not isinstance(entry, Mapping) else dict(entry)
    if "game" not in entry:
        raise ConfigError(f"env.scenarios entry {entry} names no game")
    try:
        entry["game"] = load_game(entry["game"]).to_dict()
    except (OSError, ValueError, TypeError) as error:
        raise ConfigError(f"env.scenarios: {error}") from None
    return entry


def init_parts(init: Mapping[str, Any] | None) -> list[str]:
    """The parts ``init_from`` loads (none without it)."""
    if not init:
        return []
    ckpt = init.get("ckpt")
    return list(init.get("parts") or (ckpt.keys() if isinstance(ckpt, Mapping) else PARTS))


def alphazero_evals(level: str, players: int, suites: str) -> dict:
    """AlphaZero's default ``eval`` for a variant that starts from a network: head to
    head against that network, ``${init}``. Self-play drifts (v1's runs beat their
    previous iteration while flat or worse against F), and against F a strong policy
    is near its ceiling.

    Every network plays as its fair raw policy: POLICY at a ``private`` actor, or a
    ``public`` one in two-player games (where every resource movement is seen by both
    seats), else BELIEF. The run's network takes slot 0 and the start fills the other
    ``players - 1`` seats. Select scores each checkpoint by slot 0's score rate against
    the start on ``select-<suites>``. e0 is the start's weights, so it scores exactly
    1/players as POLICY (mirrored games; as BELIEF, up to world sampling) and is
    ``best`` first; ``best`` then moves only to a checkpoint above every earlier one.
    The finals, on ``heldout-<suites>``: the run's raw policy against the start's; its
    search (the training search's budget and root, fair with ``dets=1``) against the
    start's raw policy; the run's own e0 searching the same way there (paired with the
    previous: what training added to search, with exactly the critic the run started
    from); and the raw policy against F, kept as a secondary number.
    """
    def raw(ckpt: str) -> str:
        fair = level == "private" or (level == "public" and players == 2)
        return f"POLICY:ckpt={ckpt}" if fair else f"BELIEF:ckpt={ckpt}:worlds=16"

    search = "sims=${train.sims}:dets=1:root=${train.root}:c_puct=${train.c_puct}:gumbel_m=${train.gumbel_m}"
    start = [raw("${init}")] * (players - 1)
    heldout = f"heldout-{suites}"
    searched = {"name": heldout, "boards": 500}
    return {
        "select": {"suite": f"select-{suites}", "lineup": [raw("${self}"), *start], "every": 1,
                   "metric": "score_rate"},
        "final": [
            {"suite": heldout, "lineup": [raw("${run}@best"), *start]},
            {"suite": searched, "lineup": [f"MCTS:ckpt=${{run}}@best:{search}", *start]},
            {"suite": searched, "lineup": [f"MCTS:ckpt=${{run}}@init:{search}", *start]},
            {"suite": heldout, "lineup": [raw("${run}@best"), *["F"] * (players - 1)]},
        ],
    }


def _default_suites(scenarios: Sequence[Any]) -> tuple[int, str] | None:
    """(players, suite suffix) when every scenario plays one game that has select and
    heldout suites (``base-4p`` -> ``select-4p``, ``random-4p`` -> ``select-random-4p``)."""
    from catanrl.games import load_game

    games = [e.get("game") if isinstance(e, Mapping) else e for e in scenarios]
    # a stored config (catanrl fork) holds each game's full definition: its name stands for it
    names = {g.get("name") if isinstance(g, Mapping) else g for g in games}
    if len(names) != 1 or not isinstance(next(iter(names)), str):
        return None
    name = next(iter(names))
    suffix = name.removeprefix("base-")
    if not all((CONFIG_DIR / "suites" / f"{kind}-{suffix}.yaml").exists() for kind in ("select", "heldout")):
        return None
    return load_game(name).num_players, suffix


def _algo_layer(merged: Mapping[str, Any]) -> dict:
    """What the variant's algo adds between the defaults and the body (DESIGN 6.2):
    :func:`alphazero_evals` for AlphaZero from a network; nothing otherwise."""
    train = merged.get("train") or {}
    if merged.get("kind", "train") != "train" or train.get("algo") != "alphazero":
        return {}
    if "actor" not in init_parts(merged.get("init_from")):
        return {}  # from scratch: there is no start to play
    found = _default_suites((merged.get("env") or {}).get("scenarios") or [])
    if found is None:
        if (merged.get("eval") or {}).get("select") is not None:
            return {}  # the experiment chose its own evals
        games = sorted({str(e.get("game") if isinstance(e, Mapping) else e)
                        for e in (merged.get("env") or {}).get("scenarios") or []})
        raise ConfigError(f"AlphaZero from a network on {games} has no default head-to-head suites; "
                          "set eval.select and eval.final against ${init}")
    players, suites = found
    return {"eval": alphazero_evals((merged.get("obs") or {}).get("level") or "private", players, suites)}


def migrate(cfg: dict, *, from_schema: int) -> dict:
    """A stored config of ``from_schema`` with every later key at its legacy value, and without
    the keys that are gone (:data:`REMOVED`)."""
    cfg = copy.deepcopy(cfg)
    for path in REMOVED:
        *parents, leaf = path.split(".")
        section = cfg
        for part in parents:
            section = section.get(part) if isinstance(section, Mapping) else None
        if isinstance(section, dict):
            section.pop(leaf, None)
    algo = (cfg.get("train") or {}).get("algo")
    model_class = (cfg.get("model") or {}).get("class")
    for schema, path, legacy, scope in MIGRATIONS:
        if schema <= from_schema or (path.startswith("train.") and scope not in (None, algo)):
            continue
        if path.startswith("model.args.") and (cfg.get("model") is None or scope not in (None, model_class)):
            continue
        try:
            get_path(cfg, path)
        except KeyError:
            _set_path(cfg, path, copy.deepcopy(legacy))
    return cfg


# ---------------------------------------------------------------- interpolation


def _lookup(name: str, scope: Mapping[str, Any]) -> Any:
    if name in scope:
        return scope[name]
    try:
        return get_path(scope["__config__"], name)
    except KeyError:
        raise ConfigError(f"${{{name}}} names no key") from None


def _interpolate(value: Any, scope: Mapping[str, Any], path: str, used: set[str]) -> Any:
    if isinstance(value, Mapping):
        return {k: _interpolate(v, scope, f"{path}.{k}" if path else k, used) for k, v in value.items()}
    if isinstance(value, list):
        return [_interpolate(v, scope, f"{path}[{i}]", used) for i, v in enumerate(value)]
    if not isinstance(value, str) or "${" not in value:
        return value

    def one(name: str) -> Any:
        name = name.strip()
        if name == "self":
            if not path.startswith(("eval.select", "eval.monitor")):
                raise ConfigError(f"{path}: ${{self}} is only allowed in eval.select and eval.monitor")
            return "${self}"
        if name == "init":  # bound when the run is created, like init_from (runs.bind_refs)
            if not path.startswith(("eval.select", "eval.monitor", "eval.final")):
                raise ConfigError(f"{path}: ${{init}} is only allowed in eval.select, eval.monitor and eval.final")
            if "actor" not in init_parts(scope["__config__"].get("init_from")):
                raise ConfigError(f"{path}: ${{init}} is the checkpoint init_from loads the actor from, "
                                  "and this variant has none")
            return "${init}"
        if name == "champion":  # eval.champion, bound when the run is created (runs.bind_refs); else ${init}
            if not path.startswith(("eval.select", "eval.monitor", "eval.final")):
                raise ConfigError(f"{path}: ${{champion}} is only allowed in eval.select, eval.monitor and "
                                  "eval.final")
            if (scope["__config__"].get("eval") or {}).get("champion") is not None:
                return "${champion}"
            if "actor" not in init_parts(scope["__config__"].get("init_from")):
                raise ConfigError(f"{path}: ${{champion}} is eval.champion, else the checkpoint init_from loads "
                                  "the actor from, and this variant has neither")
            return "${init}"
        if name.startswith("params."):
            used.add(name[len("params."):])
        if name.startswith("stages."):
            stage = name[len("stages."):]
            if stage not in scope["__stages__"]:
                raise ConfigError(f"{path}: ${{{name}}}: no earlier stage {stage!r}")
            return scope["__stages__"][stage]
        return _lookup(name, scope)

    whole = INTERP.fullmatch(value)
    if whole:
        return one(whole.group(1))
    return INTERP.sub(lambda m: str(one(m.group(1))), value)


# ---------------------------------------------------------------- sweeps and stages


def _cells(sweep: Mapping[str, Any]) -> list[tuple[dict[str, str], dict[str, Any], set[str]]]:
    """(labels, overrides, paths set) per sweep cell, in axis order."""
    axes = sweep.get("axes") or {}
    unknown = set(sweep) - {"axes", "name", "exclude"}
    if unknown:
        raise ConfigError(f"unknown sweep keys {sorted(unknown)}; expected axes, name, exclude")
    choices = []
    for axis, values in axes.items():
        if isinstance(values, Mapping):  # tied axis: label -> {dotted key: value}
            options = []
            for label, layer in values.items():
                if not isinstance(layer, Mapping):
                    raise ConfigError(f"sweep axis {axis}: {label} needs a mapping of keys")
                options.append((str(label), dict(layer), str(label)))
        elif isinstance(values, list):
            options = [(_label(v), {axis: v}, v) for v in values]
        else:
            raise ConfigError(f"sweep axis {axis}: expected a list or a mapping")
        if not options:
            raise ConfigError(f"sweep axis {axis} is empty")
        choices.append([(axis, label, layer, value) for label, layer, value in options])
    excludes = [dict(ex) for ex in sweep.get("exclude") or []]
    for ex in excludes:
        unknown = set(ex) - set(axes)
        if unknown:
            raise ConfigError(f"sweep.exclude names no axis {sorted(unknown)}; axes: {sorted(axes)}")
    used = [False] * len(excludes)
    cells = []
    for combo in itertools.product(*choices):
        values = {axis: value for axis, _, _, value in combo}
        hits = [all(_same(values[k], v) for k, v in ex.items()) for ex in excludes]
        used = [u or h for u, h in zip(used, hits)]
        if any(hits):
            continue
        paths: set[str] = set()
        for _, _, over, _ in combo:
            new = _set_paths(over)
            clash = [p for p in new for q in paths if _overlaps(p, q)]
            if clash:
                raise ConfigError(f"sweep axes set the same key {clash[0]!r}")
            paths |= new
        layer = _union(*(over for _, _, over, _ in combo))
        cells.append(({axis: label for axis, label, _, _ in combo}, layer, paths))
    unmatched = [ex for ex, u in zip(excludes, used) if not u]
    if unmatched:
        raise ConfigError(f"sweep.exclude {unmatched[0]} matches no cell")
    return cells


def _union(*layers: Mapping[str, Any]) -> dict:
    """The cell's layer: nested sections combined, keys kept verbatim.

    Unlike :func:`merge`, a ``key!`` (replace the section) survives for the
    merge onto the base config. The axes set disjoint paths, so nothing here
    overwrites anything."""
    out: dict[str, Any] = {}
    for layer in layers:
        for key, value in layer.items():
            if isinstance(value, Mapping) and isinstance(out.get(key), dict) and not key.endswith("!"):
                out[key] = _union(out[key], value)
            else:
                out[key] = copy.deepcopy(value)
    return out


def _same(a: Any, b: Any) -> bool:
    """Axis value equality, numbers compared as numbers (YAML reads 1e-3 as a string)."""
    if a == b or _label(a) == _label(b):
        return True
    try:
        return float(a) == float(b)
    except (TypeError, ValueError):
        return False


def _label(value: Any) -> str:
    if isinstance(value, float):
        return repr(value).replace("e-0", "e-").replace("e+0", "e")
    return str(value).lower() if isinstance(value, bool) else str(value)


def _cell_name(template: str | None, labels: Mapping[str, str], cfg: Mapping[str, Any]) -> str:
    if template is None:
        return "-".join(labels.values()) if labels else "main"

    def field(m: re.Match) -> str:
        key = m.group(1)
        if key in labels:
            return labels[key]
        try:
            return _label(get_path(cfg, key))
        except KeyError:
            raise ConfigError(f"sweep.name {template!r}: {{{key}}} is neither an axis nor a key") from None

    return re.sub(r"\{([^{}]+)\}", field, template)


def _refs_in(value: Any) -> list[str]:
    if isinstance(value, Mapping):
        return [r for v in value.values() for r in _refs_in(v)]
    if isinstance(value, list):
        return [r for v in value for r in _refs_in(v)]
    return [value] if isinstance(value, str) else []


def _smoke_refs(value: Any) -> Any:
    """Epoch refs (``@3000``, ``@e3000``) become ``@latest`` in smoke runs."""
    if isinstance(value, Mapping):
        return {k: _smoke_refs(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_smoke_refs(v) for v in value]
    if isinstance(value, str):
        return re.sub(r"@e?\d+(?=$|[:#,])", "@latest", value)
    return value


def _smoke_spec(spec: Any) -> Any:
    """A smoke run spends nothing on a language model: an ``LLM:`` spec plays ``stub/random``."""
    if isinstance(spec, str) and spec.upper().startswith("LLM:"):
        from catanatron.registry import SpecError

        from catanrl.agents.spec import stub_llm_spec

        try:
            return stub_llm_spec(spec)
        except SpecError:  # validate_plan reports it
            return spec
    return spec


def _merge_existing(base: dict, over: Mapping[str, Any]) -> None:
    """Merge only keys ``base`` already has (smoke overrides fit every algo)."""
    for key, value in over.items():
        if key not in base or base[key] is None:
            continue
        if isinstance(value, Mapping) and isinstance(base[key], dict):
            _merge_existing(base[key], value)
        else:
            base[key] = copy.deepcopy(value)


# ---------------------------------------------------------------- plans


def config_hash(cfg: Mapping[str, Any]) -> str:
    return digest(hashed_part(cfg))


def hashed_part(cfg: Mapping[str, Any]) -> dict:
    out = {k: copy.deepcopy(v) for k, v in cfg.items() if k not in UNHASHED}
    if out.get("kind", "train") == "train" and "eval" in out:
        out["eval"] = {k: v for k, v in out["eval"].items() if k != "final"}
    return out


def config_diff(a: Mapping[str, Any], b: Mapping[str, Any]) -> list[str]:
    """``["train.learning_rate: 0.0003 -> 0.0001", ...]`` over every leaf."""
    fa, fb = _flatten(a), _flatten(b)
    out = []
    for key in sorted(set(fa) | set(fb)):
        va, vb = fa.get(key, "<unset>"), fb.get(key, "<unset>")
        if va != vb:
            out.append(f"{key}: {va!r} -> {vb!r}")
    return out


def resolve(raw: Mapping[str, Any], *, experiment: str, variant: str,
            stages: Mapping[str, str] | None = None) -> dict:
    """One variant's config from its merged layers: checked, coerced, completed, interpolated."""
    merged = merge(defaults(), _algo_layer(merge(defaults(), raw)), raw)
    merged.pop("name", None)
    cfg = _check(merged, defaults())
    _drop_unset(cfg)
    cfg["train"] = _check_train(cfg["train"])
    cfg["env"]["scenarios"] = [_resolve_scenario(e) for e in cfg["env"]["scenarios"]]
    if cfg["model"] is not None or cfg["kind"] == "train":
        cfg["model"] = _check_model(cfg["model"])
    scope = {"__config__": cfg, "__stages__": dict(stages or {}), "run": f"{experiment}/{variant}",
             "experiment": experiment}
    used: set[str] = set()
    hashed = {k: v for k, v in cfg.items() if k not in ("meta",)}
    out = _interpolate(hashed, scope, "", used)
    out["meta"] = cfg["meta"]
    unused = sorted(set(cfg["params"]) - used)
    if unused:
        raise ConfigError(f"params {unused} are referenced nowhere (expected ${{params.{unused[0]}}})")
    _select_from(out["eval"])
    _check_semantics(out)
    return out


def load_plan(path: str | Path, *, overrides: Sequence[str] = (), only: str | None = None,
              variant: str | None = None, smoke: bool = False) -> Plan:
    """Every variant of an experiment YAML, in dependency order."""
    path = Path(path)
    if not path.suffix and not path.exists():
        path = CONFIG_DIR / "experiments" / f"{path}.yaml"
    source = path.read_bytes()
    raw = yaml.safe_load(source) or {}
    if not isinstance(raw, Mapping):
        raise ConfigError(f"{path}: expected a mapping")
    raw = dict(raw)
    experiment = raw.get("name", path.stem)
    if experiment != path.stem:
        raise ConfigError(f"{path}: name {experiment!r} differs from the file stem {path.stem!r}")
    if not NAME_RE.match(experiment):
        raise ConfigError(f"experiment name {experiment!r} must match {NAME_RE.pattern}")
    stages = raw.pop("stages", None) or {}
    sweep = raw.pop("sweep", None) or {}
    if not isinstance(stages, Mapping):
        raise ConfigError("stages: expected a mapping of stage name -> overrides")
    cli = parse_overrides(overrides)
    smoke_cfg = _load_yaml(CONFIG_DIR / "smoke.yaml") if smoke else None
    if smoke:
        experiment = f"{experiment}+smoke"

    variants: list[Variant] = []
    seen: dict[str, tuple] = {}
    cli_clashes: dict[str, str] = {}
    for labels, cell_layer, cell_paths in _cells(sweep):
        base_cfg = merge(defaults(), raw, cell_layer)
        cell = _cell_name(sweep.get("name"), labels, base_cfg)
        stage_refs: dict[str, str] = {}
        for stage, stage_layer in (stages.items() if stages else [(None, {})]):
            stage_layer = dict(stage_layer or {})
            clash = [p for p in _set_paths(stage_layer) for q in cell_paths if _overlaps(p, q)]
            if clash:
                raise ConfigError(f"stage {stage} and a sweep axis both set {clash[0]!r}")
            name = cell if stage is None else f"{cell}.{stage}"
            clash = [p for p in _set_paths(cli) for q in cell_paths if _overlaps(p, q)]
            if clash:  # refused below, if this variant is kept
                cli_clashes[name] = clash[0]
            if not NAME_RE.match(name):
                raise ConfigError(f"variant name {name!r} must match {NAME_RE.pattern}")
            if name in seen:
                raise ConfigError(f"two sweep cells are both named {name!r} ({seen[name]} and {labels})")
            seen[name] = tuple(labels.items())
            layers = merge(raw, stage_layer, cell_layer, cli)
            cfg = resolve(layers, experiment=experiment, variant=name, stages=stage_refs)
            if smoke_cfg is not None:
                _merge_existing(cfg, smoke_cfg.get("set") or {})
                cfg = _smoke_refs(cfg)
                cfg["meta"] = {**cfg["meta"], "smoke": True}
                n = int(smoke_cfg.get("eval_boards", 2))
                monitors = cfg["eval"].get("monitor") or []
                entries = [e for e in [cfg["eval"]["select"], *cfg["eval"]["final"], *monitors] if e]
                for entry in entries:  # a suite name or {name, boards}: the first n boards; LLMs as stubs
                    suite = entry["suite"] if isinstance(entry["suite"], Mapping) else {"name": entry["suite"]}
                    entry["suite"] = {**suite, "boards": min(int(suite.get("boards", n)), n)}
                    if entry.get("lineup"):
                        entry["lineup"] = [_smoke_spec(s) for s in entry["lineup"]]
                    if entry.get("fill"):
                        entry["fill"] = _smoke_spec(entry["fill"])
                for entry in [cfg["eval"]["select"], *monitors]:
                    if entry:
                        entry["every"] = 1
            own = re.compile(re.escape(f"{experiment}/") + r"([a-z0-9][a-z0-9._+-]*)")
            scanned = {k: v for k, v in cfg.items() if k not in UNHASHED}  # eval.final too: bound at creation
            deps = tuple(sorted({m for r in _refs_in(scanned) for m in own.findall(r)} - {name}))
            variants.append(Variant(experiment=experiment, name=name, stage=stage, labels=dict(labels),
                                    config=cfg, config_hash=config_hash(cfg), depends_on=deps))
            if stage is not None:
                stage_refs[stage] = f"{experiment}/{name}"
    names = {v.name for v in variants}
    for v in variants:
        missing = [d for d in v.depends_on if d not in names]
        if missing:
            raise ConfigError(f"{v.name} depends on {missing}, which are not in the plan")
    if variant is not None:
        keep = [v for v in variants if v.name == variant]
        if not keep:
            raise ConfigError(f"{experiment} has no variant {variant!r}; it has {sorted(names)}")
        variants = keep
    elif only is not None:
        variants = [v for v in variants if fnmatch.fnmatchcase(v.name, only)]
        if not variants:
            raise ConfigError(f"--only {only!r} matches no variant of {experiment}")
    for v in variants:
        if v.name in cli_clashes:
            raise ConfigError(f"--set and a sweep axis both set {cli_clashes[v.name]!r} (in {v.name})")
    return Plan(experiment=experiment, source=path.resolve(), source_sha256=hashlib.sha256(source).hexdigest(),
                variants=variants, smoke=smoke)


def validate_plan(path: str | Path) -> list[str]:
    """Problems with an experiment beyond resolution: suites exist and fit
    their use, refs are well formed, heldout maps stay out of training."""
    from catanrl.eval.suites import load_suite

    problems: list[str] = []
    try:
        plan = load_plan(path)
    except (ConfigError, OSError, ValueError) as error:
        return [str(error)]
    checked: set[tuple] = set()
    for v in plan.variants:
        cfg = v.config
        entries = ([("select", cfg["eval"]["select"])] if cfg["eval"]["select"] else []) + \
                  [("final", e) for e in cfg["eval"]["final"]] + \
                  [("monitor", e) for e in cfg["eval"].get("monitor") or []]
        for where, entry in entries:
            try:
                suite = load_suite(entry["suite"])
            except (OSError, ValueError) as error:
                problems.append(f"{v.name}: eval.{where}: {error}")
                continue
            if where in ("select", "monitor") and suite.purpose != "select":
                problems.append(f"{v.name}: eval.{where} uses {suite.name}, a {suite.purpose} suite")
            if where == "final" and suite.purpose == "select":
                problems.append(f"{v.name}: eval.final uses the select suite {suite.name}")
            if entry.get("harness", "native") == "catanatron":
                unfair = sorted({f"{g.name} ({g.dice_mode} dice)" for g in suite.games() if g.dice_mode != "random"})
                if unfair:
                    problems.append(f"{v.name}: eval.{where} plays {suite.name} in the catanatron harness, which "
                                    f"rolls fair dice: {unfair}")
            for spec in entry["lineup"]:
                problem = _ref_problem(str(spec))
                if problem:
                    problems.append(f"{v.name}: {spec}: {problem}")
            if cfg["kind"] == "train" and suite.purpose == "heldout":
                key = (digest([suite.seed, suite.purpose, [suite._scenario(i) for i in range(len(suite.scenarios))]]),
                       digest(cfg["env"]), cfg["seed"])
                if key not in checked:
                    checked.add(key)
                    problems += [f"{v.name}: {p}" for p in _heldout_overlap(cfg, suite)]
        init = cfg.get("init_from")
        if init:
            refs = init["ckpt"].values() if isinstance(init["ckpt"], Mapping) else [init["ckpt"]]
            for ref in refs:
                problem = _ref_problem(f"POLICY:ckpt={ref}")
                if problem:
                    problems.append(f"{v.name}: init_from {ref}: {problem}")
        champion = cfg["eval"].get("champion")
        if champion is not None:
            problem = _ref_problem(f"POLICY:ckpt={champion}")
            if problem:
                problems.append(f"{v.name}: eval.champion {champion}: {problem}")
    return problems


def _ref_problem(spec: str) -> str | None:
    from catanrl.agents.spec import check_spec_syntax

    try:
        check_spec_syntax(spec)
    except ValueError as error:
        return str(error)
    return None


def _heldout_overlap(cfg: Mapping[str, Any], suite: Any, boards: int = 64) -> list[str]:
    """Training pool maps (generated) that the first ``boards`` boards of a heldout suite also play."""
    from catanrl.eval.suites import map_hash
    from catanrl.games import load_game
    from catanrl.seeding import derive_seed

    pool_seed = cfg["env"]["map_pool"]["seed"]
    pool_seed = derive_seed(cfg["seed"], "map_pool") if pool_seed is None else int(pool_seed)
    first = type(suite)(**{**suite.__dict__, "boards": min(suite.boards, boards)})
    held = {g.map_hash for g in first.schedule(1, fill=True)}
    problems = []
    for i, entry in enumerate(cfg["env"]["scenarios"]):
        game = load_game(entry["game"])
        if map_hash(game.map_spec(0)) == map_hash(game.map_spec(1)):
            continue  # a fixed board: every game is on it
        pool = {map_hash(game.map_spec(derive_seed(pool_seed, i, j))) for j in range(int(entry.get("maps", 1024)))}
        if pool & held:
            problems.append(f"{len(pool & held)} heldout maps of {suite.name} are in the training pool of "
                            f"scenario {i}")
    return problems

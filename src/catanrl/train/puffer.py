"""PPO through PufferLib: ``CatanPuffeRL`` and ``train_ppo``.

``train_ppo(variant, writer)`` trains one experiment variant: it builds the
map pools and the VecEnv (one ``Serial`` :class:`~catanrl.envs.puffer.CatanPufferEnv`),
the network, and a :class:`CatanPuffeRL`, then loops ``evaluate`` / ``train``
until the budget, a stop request or the time limit. The PufferLib pitfalls of
docs/experiments-implementation.md are handled here:

* ``pufferl`` is imported only through ``catanrl._puffer.import_pufferl``;
* logging is not throttled (``last_log_time`` is reset before every
  ``train``) and SPS is measured here;
* PufferLib's flags are overridden after ``PuffeRL.__init__``; the select
  eval runs with autocast off, a forked RNG and strict determinism;
* seeds: ``init`` before the model is built, ``sample`` after
  ``PuffeRL.__init__``, ``rollout`` for the VecEnv;
* checkpoints go through the run writer (PufferLib's ``save_checkpoint`` and
  its data_dir copy are replaced);
* rewards are win/loss in [0, 1], inside PufferLib's clamp; VP shaping, which
  can leave it, is refused;
* ``train.aux_coef`` > 0 trains a graph or lstm network's aux head (``model.args.aux``)
  on the row's critic block (``obs.critic_level`` above ``obs.level``) through
  the fork's ``aux_loss`` hook; ``losses/aux`` and ``aux/mse_<feature>`` /
  ``aux/var_<feature>`` are logged. At 0 (the default) the head, if any, is
  not run and training is the plain PPO.
* ``train.freeze`` (default ``[]``) names network parts (``model.parts``:
  actor, critic, aux) that do not train: their parameters get no gradient
  and are left out of the optimizer (:func:`freeze_parts`). ``[actor]``
  refits the critic under a fixed policy: rollouts still sample the policy,
  whose logits then read no trained parameter (checked on real rows before
  training), so the policy loss and the entropy bonus reach nothing and the
  update is the value loss's (and the aux loss's, if any) alone. On a shared
  trunk that trains the value head only; a split network
  (``init_from.split_shared``) refits a whole critic network. Every launch
  then checks that the frozen parts are exactly ``init_from``'s
  (:func:`check_frozen_init`).
* ``init_from`` loads whenever a launch starts fresh (:func:`starts_fresh`): a
  new run, or a resume whose earlier launches all died before their e0 commit.
* ``train.precision: float16`` (with ``train.amp: true``) is mixed precision
  owned by catanrl, not PuffeRL (whose ``amp_context`` it enters every
  minibatch and never exits, and which has no loss scaling): PuffeRL gets
  float32 with amp off, :class:`PufferPolicy` runs only the network's calls
  under ``torch.autocast(float16)``, each in its own ``with`` block, and
  returns float32 logits and values, and :class:`CatanPuffeRL` scales every
  micro-batch's loss with a ``torch.amp.GradScaler`` and steps through
  :func:`scaled_step` (unscale, clip, step or skip, update) with autocast off.
  Weights, gradients, the optimizer (Muon's Newton-Schulz included) and the
  losses stay float32. Each epoch logs ``amp/scale``, ``amp/optimizer_steps``,
  ``amp/skipped_steps`` (non-finite gradients) and ``amp/skipped_total``, and
  the probe of the rollout's log-probs against the training forward on the
  same rows before any update (``amp/probe_kl``, ``amp/probe_logprob_gap``,
  ``amp/probe_logprob_gap_max``). The scaler's state rides in the trainer
  state. float16 needs fp16 tensor cores on CUDA (compute capability 7.0+)
  or the CPU (smoke runs and tests); float32 and bfloat16 are untouched.
* ``obs.dice_state`` (optional, :data:`catanrl.config.OPTIONAL`) gives the VecEnv's
  rows and the network the dice input (the balanced dice state, globally and on each
  tile: :data:`catanrl.envs.encoding.DICE_STATE`); every epoch then
  logs ``dice/weight_norm`` and the sensitivity probe ``dice/probe_*``
  (:mod:`catanrl.train.dice_probe`), whose fixed batch rides in the trainer state.
* ``train.stop_epoch`` (optional, :data:`catanrl.config.TRAIN_OPTIONAL`) ends
  the run after that epoch: its checkpoint, status finished (so the runner
  plays the finals and a relaunch does not resume it). The learning-rate
  schedule is still the whole ``total_timesteps``' (PuffeRL's cosine), so the
  run follows the first ``stop_epoch`` epochs of the full run's.
* ``train.luck_baseline`` (optional, :data:`catanrl.config.TRAIN_OPTIONAL`; off: the plain
  PPO, bitwise) subtracts chance luck from the returns (:mod:`catanrl.train.luck`): the
  VecEnv records every step's chance events, the rollout values their outcomes with its own
  network, and :meth:`CatanPuffeRL.apply_luck` subtracts each row's luck from the stored
  rewards before the update, so the advantages and the critic's lambda targets are built
  from luck-corrected residuals. The critic's targets are then not clamped to [0, 1].
  ``train.luck_fraction`` (optional, in (0, 1)) covers that share of the events. Every
  epoch logs ``luck/*``: the luck's size, the variance of the advantages and targets with
  and without it on the same rollout, the events and outcome rows per decision and the
  time of the extra forwards.
* ``train.luck_moves`` (optional, with ``luck_baseline``; off: ``luck_baseline`` alone,
  bitwise) also subtracts, from every seat that did not move, the luck of the mover's sampled
  action: the value after the action played minus the policy-weighted mean over all its legal
  actions (:mod:`catanrl.train.luck`). The VecEnv records where every legal action of a
  decision leads and the rollout values those positions too. More ``luck/*``: the moves,
  legal actions and rows per decision, the move luck's size and the variances with the chance
  luck alone.
* ``train.luck_kernels`` (optional, with ``luck_baseline``; ``torch`` or unset: the luck rows on
  the rollout's own module, bitwise as before the key) ``fused`` / ``fused16`` values the luck
  rows with the search's CUDA kernels (:class:`catanrl.train.luck.LuckKernels`), folded from
  the live weights before every rollout, value head only; every term of a luck then comes from
  the kernels (byte-identical rows are counted, not skipped: they are about 1%). More
  ``luck/*``: ``duplicate_share``, ``valued_rows_per_decision``, ``exact_steps``,
  ``refresh_s``. CUDA only.
* ``train.rollout_kernels`` (optional; ``torch`` or unset: the module) ``fused`` / ``fused16`` runs
  the rollout's policy forwards on the same kernels
  (:class:`catanrl.train.puffer_policy.RolloutKernels`); the update stays the module's. Logs
  ``rollout/exact_steps`` (steps run again in float32). CUDA only, same networks.
"""

from __future__ import annotations

import copy
import math
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

from catanrl._puffer import import_pufferl
from catanrl.envs.encoding import action_size, critic_level_of, dice_state_of, dims_for, row_layout
from catanrl.envs.puffer import make_vecenv, plan_env
from catanrl.models import CatanModel, build_model, normalize_levels
from catanrl.seeding import derive_seed as _derive_seed
from catanrl.seeding import determinism, rng_state, set_rng_state
from catanrl.seeding import seed_everything as _seed_everything
from catanrl.train.dice_probe import STATE_KEY as DICE_PROBE_KEY
from catanrl.train.dice_probe import DiceProbe
from catanrl.train.puffer_policy import PufferPolicy
from catanrl.train.select import Selector

pufferl = import_pufferl()

#: Every key PuffeRL reads from its config (tests/test_ppo_keys.py checks it by AST).
PUFFERL_KEYS = frozenset({
    "adam_beta1", "adam_beta2", "adam_eps", "amp", "anneal_lr", "batch_size", "bptt_horizon",
    "checkpoint_interval", "clip_coef", "compile", "compile_mode", "cpu_offload", "critic_gamma",
    "critic_targets", "data_dir", "device",
    "ent_coef", "env", "gae_lambda", "gamma", "learning_rate", "max_grad_norm", "max_minibatch_size",
    "min_lr_ratio", "minibatch_size", "optimizer", "precision", "prio_alpha", "prio_beta0", "seed",
    "torch_deterministic", "total_timesteps", "update_epochs", "use_rnn", "vf_clip_coef", "vf_coef",
    "vtrace_c_clip", "vtrace_rho_clip",
})
#: Keys train_ppo sets itself (from runtime, the env and the run), not from ``train``.
RUNNER_KEYS = frozenset({
    "batch_size", "compile", "compile_mode", "cpu_offload", "data_dir", "device", "env", "seed",
    "torch_deterministic", "use_rnn",
})
#: Keys of the ``train`` section that catanrl reads and PuffeRL does not.
CATANRL_TRAIN_KEYS = frozenset({"algo", "lr_schedule", "kl_target", "lr_min", "lr_max", "log_interval",
                                "muon_exclude", "muon_exclude_lr", "aux_coef", "freeze", "stop_epoch",
                                "luck_baseline", "luck_fraction", "luck_moves", "luck_kernels",
                                "rollout_kernels", "layer_products"})


def resolve_device(device: str) -> str:
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def amp_dtype(train: Mapping[str, Any], device: str) -> torch.dtype | None:
    """The dtype :class:`PufferPolicy` autocasts the network's calls to: ``torch.float16`` for
    ``train.precision: float16`` (with ``train.amp``), else None (float32; bfloat16 stays PuffeRL's
    own autocast). float16 needs fp16 tensor cores on CUDA, compute capability 7.0+ (Volta, Turing
    and later: a Pascal card runs float16 arithmetic at a small fraction of its float32 rate), or
    runs on the CPU (slowly: smoke runs and tests)."""
    if train.get("precision", "float32") != "float16":
        return None
    if train.get("amp") is not True:
        raise ValueError("train.precision float16 is mixed precision and needs train.amp: true")
    if device.startswith("cuda"):
        capability = tuple(torch.cuda.get_device_capability(device))
        if capability < (7, 0):
            raise ValueError(f"train.precision float16 needs fp16 tensor cores (CUDA compute capability 7.0+); "
                             f"{torch.cuda.get_device_name(device)} is sm_{capability[0]}{capability[1]}: "
                             "train in float32")
    elif device != "cpu":
        raise ValueError(f"train.precision float16 runs on CUDA or the CPU, not {device!r}")
    return torch.float16


def scaled_step(scaler: torch.amp.GradScaler, optimizer: torch.optim.Optimizer, parameters: Any,
                max_grad_norm: float, device_type: str) -> bool:
    """float16's optimizer step at the end of an accumulation, on the summed scaled gradients:
    unscale them (to their float32 values) before the norm clip, step unless one is not finite
    (``GradScaler.step`` skips the step, and ``update`` then halves the scale), update the scale,
    zero the gradients. Returns whether the optimizer stepped (the scale did not back off).

    Runs with autocast off on ``device_type``, so the optimizer's own matrix products (Muon's
    Newton-Schulz, float32 on float32 gradients) are never cast down, whatever is around it."""
    with torch.autocast(device_type, enabled=False):
        before = scaler.get_scale()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(parameters, max_grad_norm)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad()
    return scaler.get_scale() >= before


def rollout_bytes(rows: int, horizon: int, obs_size: int) -> int:
    """GPU bytes of PuffeRL's experience buffers: every row's observations for
    ``bptt_horizon`` steps (float32) plus eight float32 scalars per row-step."""
    return int(rows) * int(horizon) * (int(obs_size) + 8) * 4


def puffer_config(train: Mapping[str, Any], runtime: Mapping[str, Any], *, rows: int, seed: int,
                  data_dir: str, strict: bool = False, recurrent: bool = False) -> dict[str, Any]:
    """PuffeRL's config: the ``train`` section minus catanrl's keys, plus the runner's.

    ``recurrent`` (the model's) sets ``use_rnn``: the training forward then
    sees segments x horizon, and PuffeRL sizes its (unused) state dict by
    the policy's ``hidden_size``.
    """
    config = {key: value for key, value in train.items() if key not in CATANRL_TRAIN_KEYS}
    clash = RUNNER_KEYS & set(config)
    if clash:
        raise ValueError(f"train sets runner-owned keys {sorted(clash)} (they belong in runtime)")
    config.update(
        device=resolve_device(runtime.get("device", "auto")),
        seed=int(seed),
        env="catan",
        data_dir=str(data_dir),
        use_rnn=bool(recurrent),
        torch_deterministic=bool(strict),
        cpu_offload=False,
        # runtime.compile compiles the network inside PufferPolicy; PuffeRL's own compile
        # would trace the acting-row selection too.
        compile=False,
        compile_mode="default",
        batch_size=int(rows) * int(config["bptt_horizon"]),
    )
    if config.get("precision") == "float16":
        # catanrl's mixed precision (amp_dtype, scaled_step): PuffeRL's own autocast stays off,
        # since it enters it every minibatch and never exits (it would reach the optimizer step).
        config.update(precision="float32", amp=False)
    missing = PUFFERL_KEYS - set(config)
    unknown = set(config) - PUFFERL_KEYS
    if missing or unknown:
        raise ValueError(f"PuffeRL config: missing {sorted(missing)}, unknown {sorted(unknown)}")
    if config["update_epochs"] * config["batch_size"] < config["minibatch_size"]:
        raise ValueError("minibatch_size exceeds the batch")
    return config


class _CaptureLogger:
    """PuffeRL's logger: keeps the last logs for train_ppo to complete and write."""

    run_id = "catanrl"

    def __init__(self) -> None:
        self.logs: dict[str, Any] | None = None

    def log(self, logs, step):
        self.logs = dict(logs)

    def close(self, model_path=None, early_stop=None):
        pass


class CatanPuffeRL(pufferl.PuffeRL):
    """PuffeRL with catanrl's checkpoints, state, select evals and quiet output."""

    def __init__(self, config: dict, vecenv: Any, policy: PufferPolicy, *, writer: Any,
                 select: Mapping[str, Any] | None = None, eval_runtime: Mapping[str, Any] | None = None,
                 monitors: Sequence[Mapping[str, Any]] | None = None, lr_schedule: Mapping[str, Any] | None = None,
                 muon_exclude: Sequence[str] = (), muon_exclude_lr: float | None = None,
                 frozen: Sequence[str] = (), amp_dtype: torch.dtype | None = None) -> None:
        self.writer = writer
        self.selector = Selector(select, writer, eval_runtime or {}, monitors=monitors)
        self.lr_schedule = dict(lr_schedule or {"kind": "constant"})
        self.decisions = 0
        self.saved_epoch: int | None = None
        self._in_train = False
        self._checkpoint_due = False
        #: Recorded in every trainer state and compared on resume.
        self.extra_state: dict[str, Any] = {}
        self.capture = _CaptureLogger()
        self.msg = ""
        #: float16: the loss scaler (None: float32 or bfloat16, PuffeRL's own backward and step).
        self.scaler: torch.amp.GradScaler | None = None
        self.amp_device = torch.device(config["device"]).type
        self.amp_steps = self.amp_skipped = self.amp_skipped_total = 0
        if amp_dtype is not None:
            if config.get("amp") or config["precision"] != "float32":
                raise ValueError("float16 is catanrl's autocast: PuffeRL's config must be float32 with amp off "
                                 "(puffer_config)")
            self.scaler = torch.amp.GradScaler(self.amp_device)
        #: obs.dice_state: the dice input's usage checks (dice/*), None without the input.
        self.dice_probe: DiceProbe | None = None
        super().__init__(config, vecenv, policy, logger=self.capture)
        try:  # a refusal here must stop PuffeRL's non-daemon utilization thread, or the process never exits
            if dice_state_of(self.model.levels):
                self.dice_probe = DiceProbe(self.model)
            if frozen:
                drop_frozen(self.optimizer)
            if muon_exclude:
                from catanrl.train.muon_exclude import exclude_from_muon

                exclude_from_muon(self.optimizer, self.model, muon_exclude, lr=float(muon_exclude_lr),
                                  base_lr=float(config["learning_rate"]))
        except BaseException:
            self.utilization.stop()
            raise
        # PuffeRL.__init__ set matmul precision, cudnn.benchmark and cudnn.deterministic.
        strict = bool(config["torch_deterministic"])
        torch.backends.cudnn.benchmark = not strict
        torch.backends.cudnn.deterministic = strict
        if strict:
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.set_float32_matmul_precision("highest")
        from catanrl.provenance import torch_runtime

        runtime = {"torch": torch_runtime(), "advantage_cuda": bool(pufferl.ADVANTAGE_CUDA),
                   "amp": config.get("amp"), "precision": config["precision"]}
        if self.scaler is not None:
            runtime.update(amp=True, precision="float16", autocast="policy (catanrl)", grad_scaler={
                "init_scale": self.scaler.get_scale(), "growth_factor": self.scaler.get_growth_factor(),
                "backoff_factor": self.scaler.get_backoff_factor(),
                "growth_interval": self.scaler.get_growth_interval()})
        if frozen:
            runtime["frozen"] = {"parts": list(frozen), "trained_parameters": sum(
                p.numel() for group in self.optimizer.param_groups for p in group["params"])}
        writer.record_runtime(runtime)

    @property
    def model(self) -> CatanModel:
        return self.uncompiled_policy.model

    def print_dashboard(self, clear=False, idx=None, **kwargs):
        pass

    # ------------------------------------------------------------ state

    def state(self) -> dict[str, Any]:
        rng = rng_state()
        return {
            "epoch": self.epoch,
            "global_step": self.global_step,
            "decisions": self.decisions,
            # Copies: on CPU, .cpu() and state_dict() alias the live tensors.
            "model": {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()},
            "optimizer": copy.deepcopy(self.optimizer.state_dict()),
            "scheduler": copy.deepcopy(self.scheduler.state_dict()),
            "learning_rate": float(self.optimizer.param_groups[0]["lr"]),
            "rng": rng,
            **self.extra_state,
            **({"grad_scaler": self.scaler.state_dict(), "amp_skipped_total": self.amp_skipped_total}
               if self.scaler is not None else {}),
            **({DICE_PROBE_KEY: self.dice_probe.rows}
               if self.dice_probe is not None and self.dice_probe.rows is not None else {}),
        }

    def restore(self, state: Mapping[str, Any]) -> None:
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        for group in self.optimizer.param_groups:
            group["lr"] = state["learning_rate"]
        self.epoch = int(state["epoch"])
        self.global_step = int(state["global_step"])
        self.decisions = int(state["decisions"])
        rng = state.get("rng")
        if rng is not None:
            set_rng_state(rng)
        if self.scaler is not None and state.get("grad_scaler") is not None:  # none: a fork of a float32 run
            self.scaler.load_state_dict(state["grad_scaler"])
            self.amp_skipped_total = int(state.get("amp_skipped_total", 0))
        if self.dice_probe is not None:  # the probe's fixed batch, once the first epoch took it
            self.dice_probe.restore(state)

    # ------------------------------------------------------------ checkpoints

    def save_checkpoint(self) -> str:
        """Weights (the .pt), then trainer state (the commit), then the monitor and select evals.

        PuffeRL calls this from inside train(); step_epoch defers that call until
        the epoch's learning-rate adaptation is applied, so the committed state
        holds the learning rate the next epoch uses.
        """
        if self._in_train:
            self._checkpoint_due = True
            return ""
        ref = self.writer.save_checkpoint(self.model, epoch=self.epoch, agent_steps=self.global_step)
        self.writer.save_trainer_state(self.state())
        self.saved_epoch = self.epoch
        if self.selector.due(self.epoch):
            self.selector.run(ref, self.model)
        return str(getattr(ref, "path", ref))

    def close(self) -> None:
        self.vecenv.close()
        self.utilization.stop()

    # ------------------------------------------------------------ float16

    def backward(self, loss: torch.Tensor) -> None:
        """PuffeRL's backward of one micro-batch: float16 scales the loss first."""
        if self.scaler is None:
            super().backward(loss)
            return
        self.scaler.scale(loss).backward()

    def optimizer_step(self) -> None:
        """PuffeRL's step at the end of an accumulation: float16's goes through :func:`scaled_step`."""
        if self.scaler is None:
            super().optimizer_step()
            return
        stepped = scaled_step(self.scaler, self.optimizer, self.policy.parameters(),
                              float(self.config["max_grad_norm"]), self.amp_device)
        self.amp_steps += 1
        if not stepped:
            self.amp_skipped += 1
            self.amp_skipped_total += 1

    def probe_rollout(self) -> dict[str, float]:
        """The training forward on a fixed sample of this epoch's stored steps, before any
        update, against the log-probs the rollout stored for the same actions: the mean and
        largest absolute log-ratio over acting steps and the approximate KL PuffeRL logs,
        ``(r - 1) - log r``. Both forwards use the same weights; they run different batch
        shapes, so float16 rounds them differently (float32 agrees to ~1e-6). One
        minibatch's worth of segments, every k-th (alternating seats), no RNG."""
        n = min(self.minibatch_segments, self.segments)
        stride = self.segments // n
        k = torch.arange(n, device=self.logprobs.device)
        idx = k * stride + k % stride
        obs, actions, stored = self.observations[idx], self.actions[idx], self.logprobs[idx]
        rows = obs if self.config["use_rnn"] else obs.reshape(-1, *self.vecenv.single_observation_space.shape)
        state = {"action": actions, "lstm_h": None, "lstm_c": None, "idx": idx, "terminals": self.terminals[idx]}
        with torch.no_grad():
            logits, _ = self.policy(rows, state)
            _, logprob, _ = pufferl.pufferlib.pytorch.sample_logits(logits, action=actions)
            logratio = logprob.reshape(stored.shape) - stored
            acting = self.uncompiled_policy.acted(obs)  # every acting step: the probe reads no advantage
            gap = logratio[acting].abs()
            kl = ((logratio.exp() - 1.0) - logratio)[acting]
        if not gap.numel():
            return {}
        return {"amp/probe_kl": float(kl.mean()), "amp/probe_logprob_gap": float(gap.mean()),
                "amp/probe_logprob_gap_max": float(gap.max()), "amp/probe_steps": int(gap.numel())}

    # ------------------------------------------------------------ one epoch

    def step_epoch(self) -> dict[str, Any] | None:
        """Collect and train one epoch; returns the epoch's complete logs."""
        start = time.time()
        steps, env = self.global_step, self.vecenv.envs[0]
        decisions = env.decisions
        self.uncompiled_policy.begin_rollout()
        self.evaluate()
        if self.uncompiled_policy.luck is not None:
            self.uncompiled_policy.luck.finish(self.uncompiled_policy)  # runtime.luck_async: the rows still out
        collected = time.time()
        luck = self.apply_luck(env.decisions - decisions, collected - start)
        self.decisions += env.decisions - decisions
        self.last_log_time = 0.0  # PuffeRL logs at most every 0.25 s otherwise
        self.capture.logs = None
        self._in_train, self._checkpoint_due = True, False
        self.uncompiled_policy.snapshot_values(self.values)
        probe = self.probe_rollout() if self.scaler is not None else {}
        self.amp_steps = self.amp_skipped = 0
        try:
            self.train()
        finally:
            self._in_train = False
        logs = self.capture.logs
        if logs is None:
            if self._checkpoint_due:
                self.save_checkpoint()
            return None
        elapsed = time.time() - start
        rows = self.global_step - steps
        logs = {key: value for key, value in logs.items() if key not in ("SPS", "uptime")}
        # PuffeRL logs before it stores this epoch's losses, so its logs carry the previous
        # epoch's; self.losses now holds this one's.
        logs.update({f"losses/{key}": value for key, value in self.losses.items()})
        logs.update({
            "decisions": self.decisions,
            "throughput/agent_steps_per_s": rows / elapsed,
            "throughput/decisions_per_s": (env.decisions - decisions) / elapsed,
            "throughput/collect_s": collected - start,
            "throughput/train_s": time.time() - collected,
        })
        logs.update({f"environment/{k}": v for k, v in env.take_stats().items()})
        logs.update({f"critic/{k}": v for k, v in self.uncompiled_policy.pop_calibration().items()})
        logs.update({f"aux/{k}": v for k, v in self.uncompiled_policy.pop_aux().items()})
        if self.dice_probe is not None:
            logs.update(self.dice_probe.metrics(self.model, self.observations, self.epoch))
        if luck is not None:
            luck.update(self.uncompiled_policy.pop_luck())
            logs.update({f"luck/{k}": v for k, v in luck.items()})
        logs.update({f"rollout/{k}": v for k, v in self.uncompiled_policy.pop_rollout_kernels().items()})
        if self.scaler is not None:
            logs.update(probe)
            logs.update({"amp/scale": self.scaler.get_scale(), "amp/optimizer_steps": self.amp_steps,
                         "amp/skipped_steps": self.amp_skipped, "amp/skipped_total": self.amp_skipped_total})
        self._adapt_lr(logs)
        if self._checkpoint_due:
            self.save_checkpoint()
        return logs

    def apply_luck(self, decisions: int, collect_s: float) -> dict[str, float] | None:
        """train.luck_baseline: subtract the rollout's luck from the stored rewards, so every
        residual PuffeRL's advantage kernel forms is ``reward + gamma V' - V - luck``, for the
        policy's advantages and the critic's targets alike. Returns the epoch's ``luck/*``
        metrics (None without the option, and the rewards are untouched).

        On the same rollout, with and without the luck, over the steps that have a residual
        (all but a segment's last) of the rows that acted: ``advantage_var[_raw]``, the
        variance of the critic's advantages (lambda-returns minus values, every ratio 1, at
        the critic's discount: the error its targets carry), ``mc_advantage_var[_raw]``, the
        same at lambda 1 (returns to the game's end or the segment's last value), and
        ``target_var[_raw]``, the variance of the lambda targets themselves; ``*_ratio`` is
        corrected over raw. ``abs_mean``, ``mean`` and ``std`` are the luck's per step.

        With ``train.luck_moves`` the luck is the chance luck plus the move luck of the other
        seats' sampled actions, and "corrected" means both: ``move_abs_mean`` and
        ``move_std`` are the move luck's per step, and ``advantage_var_chance[_ratio]`` /
        ``mc_advantage_var_chance[_ratio]`` the variances with the chance luck alone, on the
        same rollout."""
        baseline = self.uncompiled_policy.luck
        if baseline is None:
            return None
        config = self.config
        luck = torch.from_numpy(baseline.luck).to(self.rewards.device)
        gamma = config.get("critic_gamma")
        gamma = float(config["gamma"] if gamma is None else gamma)
        ones = torch.ones_like(self.ratio)

        def advantages(lam: float, rewards: torch.Tensor | None = None) -> torch.Tensor:
            return pufferl.compute_puff_advantage(self.values, self.rewards if rewards is None else rewards,
                                                  self.terminals, ones, torch.zeros_like(self.values), gamma,
                                                  lam, 1.0, 1.0)

        lam = float(config["gae_lambda"])
        steps = self.uncompiled_policy.acted(self.observations).any(dim=1, keepdim=True).expand_as(luck).clone()
        steps[:, -1] = False
        count = int(steps.sum())
        raw = (advantages(lam), advantages(1.0))
        moves = None if baseline.move_luck is None else torch.from_numpy(baseline.move_luck).to(self.rewards.device)
        chance_only = None
        if moves is not None:
            without_moves = self.rewards - (luck - moves)
            chance_only = (advantages(lam, without_moves), advantages(1.0, without_moves))
        self.rewards.sub_(luck)
        corrected = (advantages(lam), advantages(1.0))
        out = baseline.pop_stats(decisions, collect_s)
        if count > 1:
            def var(x: torch.Tensor) -> float:
                return float(x[steps].var())

            step_luck = luck[:, 1:][steps[:, :-1]]  # the luck of the transition out of each counted step
            out.update(abs_mean=float(step_luck.abs().mean()), mean=float(step_luck.mean()),
                       std=float(step_luck.std()))
            for name, before, after in (("advantage_var", raw[0], corrected[0]),
                                        ("mc_advantage_var", raw[1], corrected[1]),
                                        ("target_var", raw[0] + self.values, corrected[0] + self.values)):
                a, b = var(before), var(after)
                out[f"{name}_raw"], out[name] = a, b
                if a > 0:
                    out[f"{name}_ratio"] = b / a
            if moves is not None:
                step_moves = moves[:, 1:][steps[:, :-1]]
                out.update(move_abs_mean=float(step_moves.abs().mean()), move_std=float(step_moves.std()))
                for name, before, after in (("advantage_var", raw[0], chance_only[0]),
                                            ("mc_advantage_var", raw[1], chance_only[1])):
                    a, b = var(before), var(after)
                    out[f"{name}_chance"] = b
                    if a > 0:
                        out[f"{name}_chance_ratio"] = b / a
        return out

    def _adapt_lr(self, logs: dict[str, Any]) -> None:
        """rl_games' KL-adaptive step size (v1's ``kl-adaptive``), when configured."""
        if self.lr_schedule.get("kind", "constant") != "kl_adaptive":
            return
        kl = logs.get("losses/approx_kl")
        if kl is None or not math.isfinite(kl):
            return
        target = float(self.lr_schedule["kl_target"])
        lr = float(self.optimizer.param_groups[0]["lr"])
        if kl > 2.0 * target:
            lr /= 1.5
        elif kl < 0.5 * target:
            lr *= 1.5
        lr = min(max(lr, float(self.lr_schedule["lr_min"])), float(self.lr_schedule["lr_max"]))
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        logs["learning_rate"] = lr


def check_bindable(model: CatanModel, plan: Any) -> None:
    """Refuse a network evals could not bind, or a pool it would misread.

    Evals play at the generators' bounds (``dims_for``); a network that is not
    dims-agnostic (mlp, cnn) trained at other dims (``env.dims: pool`` or
    explicit) would train fine and then fail every select and heldout eval.
    The pool's maps then go through the network's own check: the cnn's plane
    is one board's, and a pool with the same dims in another tile order (the
    hexagon generator against BASE) would train on scrambled boards with
    nothing but weaker play to show for it.
    """
    bounds = dims_for([spec.game for spec in plan.specs])
    if not model.dims_agnostic and dict(model.dims) != bounds:
        raise ValueError(
            f"a {model.spec['class']} network is not dims-agnostic: it must train at the generators' "
            f"bounds {bounds} (env.dims: auto), not {dict(model.dims)}")
    model.check_maps(catan_map for scenario in plan.scenarios for catan_map in scenario.maps)


def build_policy_model(cfg: Mapping[str, Any], dims: Mapping[str, int]) -> CatanModel:
    obs = cfg.get("obs") or {}
    levels = normalize_levels({"level": obs.get("level", "private"), "critic_level": obs.get("critic_level"),
                               "dice_state": bool(obs.get("dice_state", False))})
    critic = critic_level_of(levels["level"], levels["critic_level"])
    return build_model(cfg["model"], dims=dims, levels=levels, num_actions=action_size(dims),
                       layout=row_layout(dims, levels["level"], critic, dice_state_of(levels)))


def _lr_schedule(train: Mapping[str, Any]) -> dict[str, Any]:
    kind = train.get("lr_schedule", "constant")
    if kind == "constant":
        return {"kind": "constant"}
    if kind != "kl_adaptive":
        raise ValueError(f"train.lr_schedule must be constant or kl_adaptive, not {kind!r}")
    if train.get("anneal_lr"):
        raise ValueError("kl_adaptive needs anneal_lr: false")
    missing = [key for key in ("kl_target", "lr_min", "lr_max") if key not in train]
    if missing:
        raise ValueError(f"train.lr_schedule kl_adaptive needs {missing}")
    return {"kind": kind, "kl_target": float(train["kl_target"]), "lr_min": float(train["lr_min"]),
            "lr_max": float(train["lr_max"])}


def _aux_coef(train: Mapping[str, Any], model: CatanModel) -> float:
    """train.aux_coef, checked against the network: a positive weight needs the aux head
    and the critic block it is trained on; 0 leaves a head, if any, untrained."""
    coef = float(train.get("aux_coef", 0.0) or 0.0)
    if coef < 0.0:
        raise ValueError(f"train.aux_coef must be >= 0, not {coef}")
    if coef and not getattr(model, "aux", False):
        raise ValueError("train.aux_coef > 0 needs a network with an aux head: model.args.aux on a shared graph "
                         "trunk (model.args.shared) or on an lstm network")
    if coef and not model.has_critic_block:
        raise ValueError("train.aux_coef > 0 trains the aux head on the critic block: set obs.critic_level above "
                         "obs.level (its players block is the target, which no head reads)")
    return coef


def freeze_parts(model: CatanModel, parts: Sequence[str]) -> list[str]:
    """Stop ``parts`` of ``model`` (names of ``model.parts``) from training: their parameters
    stop requiring gradients. Returns the frozen parameter names.

    Refused: a part the network does not have, freezing every parameter, and a frozen
    module with running statistics (batch norm), which would still move in training."""
    parts = list(parts)
    unknown = [part for part in parts if part not in model.parts]
    if unknown:
        raise ValueError(f"train.freeze: this network's parts are {sorted(model.parts)}, not {unknown}")
    prefixes = tuple(prefix for part in parts for prefix in model.parts[part])
    frozen = [name for name, _ in model.named_parameters() if name.startswith(prefixes)]
    if len(frozen) == len(list(model.parameters())):
        raise ValueError(f"train.freeze: {parts} is every parameter of the network; nothing would train")
    for name, module in model.named_modules():
        if name and (name + ".").startswith(prefixes) and isinstance(module, torch.nn.modules.batchnorm._NormBase) \
                and module.track_running_stats:
            raise ValueError(f"train.freeze: {name} keeps running statistics, which training would still move")
    for name, param in model.named_parameters():
        if name.startswith(prefixes):
            param.requires_grad_(False)
    return frozen


def check_policy_frozen(model: CatanModel, games: Sequence[Any] = ()) -> None:
    """Refuse a network whose policy logits read a parameter that trains, on real rows (the
    checkpoint self-test's positions): with ``actor`` frozen the policy must stay fixed."""
    from catanrl.checkpoint import encode_positions, select_positions

    levels = model.levels
    obs = encode_positions(select_positions(model.dims, 2, games), model.dims, levels["level"],
                           levels.get("critic_level"), dice_state_of(levels))
    device = next(model.parameters()).device
    with torch.enable_grad():
        logits = model.policy_logits(torch.from_numpy(obs).to(device))
    if logits.requires_grad:
        trained = [name for name, p in model.named_parameters() if p.requires_grad]
        raise ValueError(f"train.freeze: the policy's logits read parameters that still train ({trained[:3]} ...)")


def check_frozen_init(model: CatanModel, init_from: Mapping[str, Any] | None, frozen: Sequence[str]) -> None:
    """Refuse frozen actor or critic parameters that are not exactly ``init_from``'s, at every
    launch once the weights are in place (loaded fresh or restored from the committed state).

    A frozen part never moves, so it must come from ``init_from`` (never the seed's random
    initialization), and a launch must hold it as ``init_from`` has it: a resume that skipped
    ``init_from`` would otherwise freeze a random policy and pass every other check."""
    parts = [part for part in frozen if part in ("actor", "critic")]
    if not parts:
        return
    from catanrl.checkpoint import init_parts, init_tensors

    missing = [part for part in parts if not init_from or part not in init_parts(init_from)]
    if missing:
        raise ValueError(f"train.freeze: {missing} would stay at the seed's random initialization; "
                         "init_from must load every frozen part")
    expected, _ = init_tensors(model, {**init_from, "parts": parts})
    state = model.state_dict()
    differ = [key for key, value in expected.items() if not torch.equal(state[key].detach().cpu(), value.cpu())]
    if differ:
        raise ValueError(f"train.freeze: {len(differ)} frozen tensors of {parts} differ from init_from's "
                         f"({sorted(differ)[:3]} ...): this launch's weights did not start from init_from")


def starts_fresh(writer: Any) -> bool:
    """Whether this launch builds its network from the seed and ``init_from`` rather than a
    committed trainer state: a new run, or a resume of one whose launches all died before their
    first commit (no ``trainer_state.pt``; the resume saves e000000 again). A fork's
    ``restore: weights+optimizer`` starts from the copied state, so it is not fresh."""
    mode = getattr(writer, "mode", "new")
    if mode == "new":
        return True
    path = getattr(writer, "path", None)
    return mode == "resume" and path is not None and not (Path(path) / "trainer_state.pt").exists()


def drop_frozen(optimizer: torch.optim.Optimizer) -> None:
    """Leave parameters that require no gradient out of ``optimizer`` (before its first step)."""
    if optimizer.state:
        raise RuntimeError("drop_frozen runs before the optimizer's first step")
    for group in optimizer.param_groups:
        group["params"] = [p for p in group["params"] if p.requires_grad]
    if not any(group["params"] for group in optimizer.param_groups):
        raise ValueError("train.freeze leaves the optimizer no parameter")


def _critic_options(train: Mapping[str, Any]) -> dict[str, Any]:
    """train.critic_targets, critic_gamma, muon_exclude and muon_exclude_lr, checked."""
    # the fallbacks (vtrace, None) are the pre-2026-10-19 defaults, for callers that bypass config
    # resolution; a resolved config carries both keys from configs/train/ppo.yaml (lambda, 1.0 since then)
    targets = train.get("critic_targets", "vtrace")
    if targets not in ("vtrace", "lambda"):
        raise ValueError(f"train.critic_targets must be vtrace or lambda, not {targets!r}")
    gamma = train.get("critic_gamma")
    if gamma is not None:
        if targets != "lambda":
            raise ValueError("train.critic_gamma is the discount of critic_targets: lambda")
        gamma = float(gamma)
        if not 0.0 < gamma <= 1.0:
            raise ValueError(f"train.critic_gamma must be in (0, 1], not {gamma}")
    patterns = train.get("muon_exclude") or []
    if isinstance(patterns, str) or not all(isinstance(p, str) for p in patterns):
        raise ValueError("train.muon_exclude is a list of parameter-name patterns")
    lr = train.get("muon_exclude_lr")
    if bool(patterns) != (lr is not None):
        raise ValueError("train.muon_exclude and muon_exclude_lr (AdamW's learning rate) go together")
    return {"critic_targets": targets, "critic_gamma": gamma, "muon_exclude": list(patterns),
            "muon_exclude_lr": None if lr is None else float(lr)}


def train_ppo(variant: Any, writer: Any) -> None:
    """Train ``variant`` (a :class:`catanrl.config.Variant`) into ``writer``'s run."""
    cfg = variant.config
    seed = int(cfg["seed"])
    launch = int(getattr(writer, "launch", 0))
    env_cfg, train, runtime = cfg["env"], dict(cfg["train"]), dict(cfg.get("runtime") or {})
    reward = env_cfg.get("reward") or {}
    vp_reward = float(reward.get("vp", 0.0))
    if vp_reward:
        raise ValueError("env.reward.vp shaping can push a step outside PufferLib's reward clamp [-1, 1]")
    strict = runtime.get("determinism", "fast") == "strict"
    with determinism("strict" if strict else "fast"):
        _train_ppo(variant, writer, cfg, seed, launch, env_cfg, train, runtime, strict)


def _train_ppo(variant, writer, cfg, seed, launch, env_cfg, train, runtime, strict) -> None:
    train = {**train, **_critic_options(train)}
    pool_cfg = env_cfg.get("map_pool") or {}
    pool_seed = pool_cfg.get("seed")
    pool_seed = _derive_seed(seed, "map_pool") if pool_seed is None else int(pool_seed)
    plan = plan_env(env_cfg, pool_seed=pool_seed)

    _seed_everything(_derive_seed(seed, "init"))
    model = build_policy_model(cfg, plan.dims)
    check_bindable(model, plan)
    if cfg.get("init_from") and starts_fresh(writer):
        from catanrl.checkpoint import load_parts

        load_parts(model, cfg["init_from"])
    frozen = list(train.get("freeze") or [])
    if frozen:
        freeze_parts(model, frozen)
        if "actor" in frozen:
            check_policy_frozen(model, [spec.game for spec in plan.specs])
    device = resolve_device(runtime.get("device", "auto"))
    half = amp_dtype(train, device)  # float16's device check, before the VecEnv's threads start
    luck_kernels = train.get("luck_kernels") or "torch"
    if luck_kernels != "torch":  # refused before the VecEnv's threads start, and before the device is touched
        from catanrl.train.luck import check_luck_kernels

        if not train.get("luck_baseline", False):
            raise ValueError("train.luck_kernels needs train.luck_baseline: true")
        check_luck_kernels(model, luck_kernels, device)
    if runtime.get("luck_async") and (luck_kernels == "torch" or train.get("luck_moves", False)):
        raise ValueError("runtime.luck_async needs train.luck_kernels fused / fused16, without train.luck_moves")
    if (train.get("layer_products") or "float32") == "bf16":
        from catanrl.models.graph.sparse import set_half_products

        set_half_products(model)  # before anything compiles it
    if runtime.get("fused_turns"):
        from catanrl.models.graph.sparse import set_fused_turns

        set_fused_turns(model)
    rollout_kernels = train.get("rollout_kernels") or "torch"
    if rollout_kernels != "torch":
        from catanrl.train.luck import check_luck_kernels

        check_luck_kernels(model, rollout_kernels, device, "train.rollout_kernels")
    model.to(device)

    obs = cfg.get("obs") or {}
    level = obs.get("level", "private")
    rollout_seed = _derive_seed(seed, "rollout", launch)
    luck_on = bool(train.get("luck_baseline", False))
    luck_moves = luck_on and bool(train.get("luck_moves", False))
    if luck_on and getattr(model, "recurrent", False):
        raise ValueError("train.luck_baseline needs a feed-forward network (a recurrent one would need each "
                         "chance outcome's memory)")
    vecenv = make_vecenv(
        plan, num_envs=int(env_cfg["num_envs"]), level=level, critic_level=obs.get("critic_level"),
        threads=int(runtime.get("threads", 1)), seed=rollout_seed,
        log_interval=int(train.get("log_interval", 32)), dice_state=dice_state_of(model.levels),
        **({"luck": True, "luck_fraction": float(train.get("luck_fraction", 1.0))} if luck_on else {}),
        **({"luck_moves": True} if luck_moves else {}),
    )
    critic_gamma = train["critic_gamma"] if train["critic_gamma"] is not None else float(train["gamma"])
    luck = None
    if luck_on:
        from catanrl.train.luck import LuckBaseline

        luck = LuckBaseline(vecenv.envs[0], horizon=int(train["bptt_horizon"]),
                            chunk=int(train["max_minibatch_size"]), **({"moves": True} if luck_moves else {}),
                            **({"own_values": True, "count_duplicates": True} if luck_kernels != "torch" else {}),
                            **({"background": True} if runtime.get("luck_async") else {}))
    kernels = None
    if luck_kernels != "torch":
        from catanrl.train.luck import LuckKernels

        try:
            kernels = LuckKernels(model, luck_kernels, device)
        except BaseException:
            vecenv.close()
            raise
    policy_kernels = None
    if rollout_kernels != "torch":
        from catanrl.train.puffer_policy import RolloutKernels

        try:
            policy_kernels = RolloutKernels(model, rollout_kernels, device, share=kernels)
        except BaseException:
            vecenv.close()
            raise
    policy = PufferPolicy(model, num_rows=vecenv.num_agents, compile=bool(runtime.get("compile", False)),
                          critic_gamma=critic_gamma, aux_coef=_aux_coef(train, model), amp_dtype=half,
                          **({"luck": luck} if luck is not None else {}),
                          **({"luck_kernels": kernels} if kernels is not None else {}),
                          **({"rollout_kernels": policy_kernels} if policy_kernels is not None else {}))
    config = puffer_config(train, runtime, rows=vecenv.num_agents, seed=rollout_seed,
                           data_dir=str(getattr(writer, "path", ".")), strict=strict, recurrent=policy.recurrent)
    stop_epoch = train.get("stop_epoch")
    if stop_epoch is not None and int(stop_epoch) > config["total_timesteps"] // config["batch_size"]:
        raise ValueError(f"train.stop_epoch {stop_epoch} is past the budget's "
                         f"{config['total_timesteps'] // config['batch_size']} epochs")
    buffer = rollout_bytes(vecenv.num_agents, config["bptt_horizon"], vecenv.single_observation_space.shape[0])
    if device.startswith("cuda") and buffer > torch.cuda.get_device_properties(device).total_memory:
        raise ValueError(f"the rollout buffer needs {buffer / 2**30:.1f} GiB: lower env.num_envs or "
                         "train.bptt_horizon")
    select = (cfg.get("eval") or {}).get("select")
    monitors = (cfg.get("eval") or {}).get("monitor")
    eval_runtime = {key: runtime[key] for key in ("device", "num_envs", "threads", "infer_rows") if key in runtime}
    trainer = CatanPuffeRL(config, vecenv, policy, writer=writer, select=select, monitors=monitors,
                           eval_runtime=eval_runtime,
                           lr_schedule=_lr_schedule(train), muon_exclude=train["muon_exclude"],
                           muon_exclude_lr=train["muon_exclude_lr"], frozen=frozen, amp_dtype=half)
    status = "finished"
    try:  # from here on, close() stops PuffeRL's non-daemon utilization thread
        trainer.extra_state["map_pool"] = plan.pool["hash"]
        torch.manual_seed(_derive_seed(seed, "sample", launch))

        state = writer.load_trainer_state() if getattr(writer, "mode", "new") == "resume" else None
        if state is not None:
            if state.get("map_pool") not in (None, plan.pool["hash"]):
                raise RuntimeError("the map pool changed since the run started; refusing to resume")
            trainer.restore(state)
            trainer.selector.restore()
        if frozen:
            check_frozen_init(model, cfg.get("init_from"), frozen)
        if state is None:
            trainer.save_checkpoint()  # e000000
        trainer.selector.catch_up(model)

        while trainer.global_step < config["total_timesteps"]:
            if stop_epoch is not None and trainer.epoch >= int(stop_epoch):
                break  # finished, after stop_epoch epochs of the whole budget's schedule
            if writer.should_stop():
                status = getattr(writer, "stop_reason", None) or "interrupted"
                break
            logs = trainer.step_epoch()
            if logs is not None:
                logs["map_pool"] = plan.pool["hash"]
                logs["memory/rollout_GiB"] = buffer / 2**30
                if device.startswith("cuda"):
                    logs["memory/peak_GiB"] = torch.cuda.max_memory_allocated() / 2**30
                writer.log(logs, trainer.global_step)
        if trainer.saved_epoch != trainer.epoch:
            trainer.save_checkpoint()  # the off-interval checkpoint
    finally:
        trainer.close()
    writer.finish(status)

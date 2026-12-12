"""Offline training of the world model on recorded games (no self-play).

A run is a YAML (``configs/world/*.yaml``) with four sections, each checked against its
defaults (an unknown key is an error)::

    data:  {logs: 2p-m3, heldout: 0.05}     # a log directory under <runs>/_world/logs, or a path
                                            # (init: a run or a checkpoint to start from)
    obs:   {level: private}                 # what the observer's rows show (no dice input)
    model: {args: {...}}                    # catanrl.world.model.WORLD_DEFAULTS
    loss:  {...}                            # catanrl.world.losses.LOSS_DEFAULTS
    train: {...}                            # TRAIN_DEFAULTS

``train(config, name)`` writes ``<runs>/_world/runs/<name>/``: ``config.json``,
``metrics.jsonl`` (a row every ``log_interval`` steps; ``eval/*`` keys on the held-out games
every ``eval_interval``), ``state.pt`` (the latest weights with the optimizer: a relaunch
resumes from it) and ``checkpoints/step<n>.pt`` (weights only, :func:`load_model`).

One step: the next ``length`` states of ``streams`` streams of episodes, each stream's memory
carried over from its last batch without gradient (truncated backpropagation through time),
the losses of :mod:`catanrl.world.losses`, AdamW with a warm-up and a cosine decay, and the
target encoder moved towards the encoder (``target_momentum``).
"""

from __future__ import annotations

import copy
import json
import math
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import torch
import yaml

from catanrl.runs import runs_root
from catanrl.world.data import StreamBatcher, episode_loader, split_games
from catanrl.world.gamelog import LogSet
from catanrl.world.losses import LOSS_DEFAULTS, Stats, Tables, compute, to_device
from catanrl.world.model import WORLD_DEFAULTS, WorldModel

CKPT_FORMAT = "catanrl.world.ckpt"
CKPT_VERSION = 1
TRAIN_DEFAULTS: dict[str, Any] = {
    "steps": 20_000,
    # A batch: this many streams of episodes, this many consecutive states of each.
    "streams": 16,
    "length": 32,
    "learning_rate": 3.0e-4,
    "final_learning_rate": 3.0e-5,
    "warmup": 500,
    "weight_decay": 1.0e-4,
    "max_grad_norm": 1.0,
    # The target encoder is this share of itself and the rest the encoder, after every step.
    "target_momentum": 0.99,
    # Half precision on CUDA, and a cap on this process's card memory in GiB (0: none): on a card
    # shared with another run, this one fails first.
    "amp": True,
    "gpu_memory_gb": 0.0,
    "seed": 0,
    # Processes that replay games into episodes, and torch's CPU threads (0: torch's own choice).
    "workers": 4,
    "threads": 0,
    "log_interval": 100,
    "eval_interval": 2000,
    "eval_batches": 40,
    "checkpoint_interval": 2000,
}
#: ``logs``: the games; ``heldout``: the share of them (the last) kept for evaluation; ``init``: a
#: run's name (its latest state) or a checkpoint's path whose weights the run starts from (a
#: budget never grows in place: more steps are a new run from the old one's weights).
DATA_DEFAULTS: dict[str, Any] = {"logs": None, "heldout": 0.05, "init": None}
OBS_DEFAULTS: dict[str, Any] = {"level": "private", "dice_state": False}
SECTIONS: dict[str, dict[str, Any]] = {"data": DATA_DEFAULTS, "obs": OBS_DEFAULTS, "loss": LOSS_DEFAULTS,
                                       "train": TRAIN_DEFAULTS}


def world_root() -> Path:
    """Where the world model's logs and runs live: ``<runs>/_world``."""
    return runs_root() / "_world"


def logs_path(name: str | Path) -> Path:
    """A log directory by path, or by name under ``<runs>/_world/logs``."""
    path = Path(name)
    return path if path.exists() or path.is_absolute() else world_root() / "logs" / str(name)


def resolve_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """``config`` with every default filled in; unknown sections and keys are refused."""
    unknown = set(config) - set(SECTIONS) - {"model"}
    if unknown:
        raise ValueError(f"unknown config sections {sorted(unknown)}; expected {sorted([*SECTIONS, 'model'])}")
    out: dict[str, Any] = {}
    for section, defaults in SECTIONS.items():
        given = dict(config.get(section) or {})
        extra = set(given) - set(defaults)
        if extra:
            raise ValueError(f"unknown {section} keys {sorted(extra)}; expected {sorted(defaults)}")
        out[section] = {**defaults, **given}
        for key, default in defaults.items():   # PyYAML reads 3e-4 as a string
            if isinstance(default, float) and not isinstance(out[section][key], bool):
                out[section][key] = float(out[section][key])
    model = dict(config.get("model") or {})
    extra = set(model) - {"args"}
    if extra or set(model.get("args") or {}) - set(WORLD_DEFAULTS):
        raise ValueError(f"model takes args of {sorted(WORLD_DEFAULTS)}")
    out["model"] = {"args": {**WORLD_DEFAULTS, **(model.get("args") or {})}}
    if not out["data"]["logs"]:
        raise ValueError("data.logs names the game logs to train on")
    return out


def load_config(path: str | Path, overrides: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """A run's YAML, with ``section.key`` overrides, resolved."""
    with open(path) as f:
        config = yaml.safe_load(f) or {}
    for dotted, value in (overrides or {}).items():
        section, _, key = dotted.partition(".")
        if section == "model" and key.startswith("args."):
            config.setdefault("model", {}).setdefault("args", {})[key[5:]] = value
        else:
            config.setdefault(section, {})[key] = value
    return resolve_config(config)


# ---------------------------------------------------------------- checkpoints


def save_model(path: Path, model: WorldModel, target_encoder, *, step: int, config: Mapping[str, Any],
               game: Mapping[str, Any], extra: Mapping[str, Any] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": CKPT_FORMAT, "version": CKPT_VERSION, "step": int(step), "config": dict(config),
        "spec": model.spec, "dims": model.dims, "levels": model.levels, "game": dict(game),
        "parameters": model.parameter_counts(),
        "state_dict": model.state_dict(), "target": target_encoder.state_dict(),
        **(extra or {}),
    }
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def load_model(path: str | Path, device: str | torch.device = "cpu"):
    """``(model, target encoder, header)`` of a checkpoint or a run's ``state.pt``."""
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    if payload.get("format") != CKPT_FORMAT or payload.get("version") != CKPT_VERSION:
        raise ValueError(f"{path} is not a {CKPT_FORMAT} v{CKPT_VERSION} checkpoint")
    model = WorldModel(payload["spec"], payload["dims"], payload["levels"])
    model.load_state_dict(payload["state_dict"])
    target = copy.deepcopy(model.encoder)
    target.load_state_dict(payload["target"])
    target.requires_grad_(False)
    header = {key: value for key, value in payload.items() if key not in ("state_dict", "target", "optimizer",
                                                                           "scaler")}
    return model.to(device), target.to(device), header


# ---------------------------------------------------------------- evaluation


def summarize(stats: Stats) -> dict[str, float]:
    """A batch statistics' means, plus the R^2 of the belief's expected resource counts
    (``*/resource_r2``) where the detail statistics hold its pieces."""
    means = stats.means()
    for name in [n for n in means if n.endswith("/resource_se")]:
        base = name[: -len("/resource_se")]
        variance = means[f"{base}/resource_sq"] - means[f"{base}/resource_sum"] ** 2
        if variance > 0:
            means[f"{base}/resource_r2"] = 1.0 - means[name] / variance
    return {name: value for name, value in means.items() if not name.endswith(("/resource_sq", "/resource_sum"))}


@torch.no_grad()
def evaluate(model: WorldModel, target_encoder, tables: Tables, path: str | Path, games, *, loss: Mapping[str, Any],
             streams: int, length: int, batches: int | None, workers: int, device, amp: bool, obs: Mapping[str, Any],
             detail: bool = True) -> Stats:
    """The statistics of :func:`catanrl.world.losses.compute` (with ``detail``) over the
    episodes of ``games``, at most ``batches`` batches; rollouts start from every state."""
    was_training = model.training
    model.eval()
    episodes = episode_loader(path, games, model.dims, workers=workers, level=obs["level"],
                              dice_state=obs["dice_state"], shuffle=False, epochs=1)
    stream = StreamBatcher(episodes, streams, length)
    memory = model.initial_memory(streams, device)
    target_memory = model.initial_memory(streams, device)
    total = Stats()
    options = {**loss, "anchors": 1.0}
    for index, batch in enumerate(stream):
        if batches is not None and index >= batches:
            break
        batch = to_device(batch, device)
        with torch.autocast(device_type=torch.device(device).type, dtype=torch.float16, enabled=amp):
            _, stats, memory, target_memory = compute(model, target_encoder, batch, memory, target_memory, tables,
                                                      options, detail=detail)
        total.merge(stats)
    model.train(was_training)
    return total


# ---------------------------------------------------------------- training


def learning_rate(step: int, options: Mapping[str, Any]) -> float:
    peak, final, warmup, steps = (options["learning_rate"], options["final_learning_rate"], options["warmup"],
                                  options["steps"])
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, steps - warmup))
    return final + 0.5 * (peak - final) * (1.0 + math.cos(math.pi * progress))


def train(config: Mapping[str, Any], name: str, *, device: str = "cuda", log: Callable[[str], None] = print,
          root: Path | None = None) -> Path:
    """Train (or resume) run ``name`` and return its directory."""
    config = resolve_config(config)
    options, obs = config["train"], config["obs"]
    run_dir = (root or world_root() / "runs") / name
    run_dir.mkdir(parents=True, exist_ok=True)
    config_path = run_dir / "config.json"
    if config_path.exists():
        stored = resolve_config(json.loads(config_path.read_text()))   # a key added since takes its default
        if stored != json.loads(json.dumps(config)):
            raise ValueError(f"{run_dir} holds a run of another config; pick another name")
    else:
        config_path.write_text(json.dumps(config, indent=2, sort_keys=True))
    path = logs_path(config["data"]["logs"])
    logs = LogSet.load(path)
    dims = dict(logs.meta["dims"])
    train_games, heldout_games = split_games(len(logs), config["data"]["heldout"])
    levels = {"level": obs["level"], **({"dice_state": True} if obs["dice_state"] else {})}
    if options["threads"]:
        torch.set_num_threads(int(options["threads"]))
    if options["gpu_memory_gb"] and torch.device(device).type == "cuda":
        index = torch.device(device).index
        index = torch.cuda.current_device() if index is None else index
        total = torch.cuda.get_device_properties(index).total_memory / 2**30
        torch.cuda.set_per_process_memory_fraction(min(1.0, options["gpu_memory_gb"] / total), index)
    torch.manual_seed(options["seed"])
    model = WorldModel(config["model"], dims, levels).to(device)
    target = copy.deepcopy(model.encoder).requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=options["learning_rate"],
                                  weight_decay=options["weight_decay"])
    amp = bool(options["amp"]) and torch.device(device).type == "cuda"
    # The loss is tens at the start: the default scale (65,536) would overflow half precision's
    # gradients and skip the first steps until it had halved its way down.
    scaler = torch.amp.GradScaler(enabled=amp, init_scale=256.0)
    step = 0
    state_path = run_dir / "state.pt"
    if config["data"]["init"] and not state_path.exists():
        source = Path(str(config["data"]["init"]))
        source = source if source.suffix == ".pt" else world_root() / "runs" / source / "state.pt"
        payload = torch.load(source, map_location="cpu", weights_only=False)
        model.load_state_dict(payload["state_dict"])
        target.load_state_dict(payload["target"])
        log(f"{name} starts from {source} (step {payload['step']})")
    if state_path.exists():
        payload = torch.load(state_path, map_location="cpu", weights_only=False)
        model.load_state_dict(payload["state_dict"])
        target.load_state_dict(payload["target"])
        optimizer.load_state_dict(payload["optimizer"])
        scaler.load_state_dict(payload["scaler"])
        step = int(payload["step"])
        log(f"resumed {name} at step {step}")
    tables = Tables(model, logs.config, torch.device(device))
    counts = model.parameter_counts()
    log(f"{name}: {len(train_games)} games to train on, {len(heldout_games)} held out ({logs.total_steps} steps "
        f"in all); parameters {counts}")
    generator = torch.Generator(device=device)
    generator.manual_seed(options["seed"] + step)
    episodes = episode_loader(path, train_games, dims, workers=options["workers"], level=obs["level"],
                              dice_state=obs["dice_state"], seed=options["seed"] + step, epochs=None)
    stream = StreamBatcher(episodes, options["streams"], options["length"])
    memory = model.initial_memory(options["streams"], device)
    target_memory = model.initial_memory(options["streams"], device)
    momentum = float(options["target_momentum"])
    window = Stats()
    rows_per_step = options["streams"] * options["length"]
    started = last = time.time()
    first_step = step

    def checkpoint(at: int) -> None:
        extra = {"optimizer": optimizer.state_dict(), "scaler": scaler.state_dict()}
        save_model(state_path, model, target, step=at, config=config, game=logs.meta["game"], extra=extra)
        save_model(run_dir / "checkpoints" / f"step{at:07d}.pt", model, target, step=at, config=config,
                   game=logs.meta["game"])

    def held_out() -> dict[str, float]:
        stats = evaluate(model, target, tables, path, heldout_games, loss=config["loss"], streams=options["streams"],
                         length=options["length"], batches=options["eval_batches"], workers=min(2, options["workers"]),
                         device=device, amp=amp, obs=obs)
        return {f"eval/{key}": value for key, value in summarize(stats).items()}

    model.train()
    with open(run_dir / "metrics.jsonl", "a") as metrics:
        while step < options["steps"]:
            batch = to_device(next(stream), device)
            rate = learning_rate(step, options)
            for group in optimizer.param_groups:
                group["lr"] = rate
            with torch.autocast(device_type=torch.device(device).type, dtype=torch.float16, enabled=amp):
                loss, stats, memory, target_memory = compute(model, target, batch, memory, target_memory, tables,
                                                             config["loss"], generator=generator)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), options["max_grad_norm"])
            scaler.step(optimizer)
            scaler.update()
            with torch.no_grad():
                for slow, fast in zip(target.parameters(), model.encoder.parameters()):
                    slow.lerp_(fast, 1.0 - momentum)
            window.merge(stats)
            finite = torch.isfinite(norm).float()   # an overflowing step is skipped by the scaler
            window.add("grad_norm", norm.nan_to_num(0.0, 0.0, 0.0) * finite, finite)
            window.add("skipped_steps", 1.0 - finite, 1)
            step += 1
            row: dict[str, Any] | None = None
            if step % options["log_interval"] == 0 or step == options["steps"]:
                now = time.time()
                row = {"step": step, "lr": rate, "time": now - started,
                       "rows_per_second": rows_per_step * options["log_interval"] / max(now - last, 1e-9),
                       "episodes": stream.episodes_started, **window.means()}
                last = now
                window = Stats()
                shown = ("loss", "policy", "value", "belief", "roll", "row@1", "latent@1")
                log(f"step {step}: " + " ".join(f"{key} {row[key]:.4f}" for key in shown if key in row)
                    + f" ({row['rows_per_second']:.0f} rows/s)")
            if step % options["eval_interval"] == 0 or step == options["steps"]:
                row = row or {"step": step}
                row.update(held_out())
                shown = ("policy/top1", "value/brier", "belief/hand_exact", "roll/kl_engine", "exact/all@1",
                         "exact/state@1", "im_belief@1/hand_exact")
                log(f"step {step}: held out: " + ", ".join(f"{key} {row['eval/' + key]:.4f}" for key in shown
                                                           if "eval/" + key in row))
            if row is not None:
                metrics.write(json.dumps(row) + "\n")
                metrics.flush()
            if step % options["checkpoint_interval"] == 0 or step == options["steps"]:
                checkpoint(step)
    log(f"{name}: {step - first_step} steps in {time.time() - started:.0f}s")
    return run_dir

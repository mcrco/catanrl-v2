"""The luck baseline of PPO's returns (``train.luck_baseline``).

A game's result is the players' doing plus the dice's. At every chance event
(a dice roll, a development card drawn, a robber steal) the engine knows every
outcome and its exact odds, so the critic can value all of them and the event's
**luck** for a seat is

    luck = V(the outcome that happened) - sum over outcomes of odds x V(outcome)

Given the position before the event its mean is zero whatever ``V`` is (it is
a control variate, as in backgammon roll-out variance reduction and AIVAT in
poker), so subtracting every event's luck from a seat's return leaves the
return's mean unchanged and removes the share of its variance the critic can
attribute to chance. The trainer subtracts it from the temporal-difference
residuals, so the policy's advantages and the critic's lambda targets are both
built from luck-corrected returns:

    residual_t = reward_{t+1} + gamma V_{t+1} - V_t - luck_{t+1}

where ``luck_{t+1}`` sums the seat's luck over the chance events between the
learner decisions ``t`` and ``t + 1`` of its game (every event counts for every
seat, whoever rolled: in a two-player game the opponent's good roll is this
seat's bad luck, and it shows as a negative luck through this seat's own value
slot). Since the luck enters like a reward, the trainer subtracts it from the
stored rewards after the rollout and PuffeRL's advantage kernel does the rest.

What the engine records, and how outcomes are valued (``cppanatron.VecEnv``
with ``chance_outcomes``; :meth:`LuckBaseline.observe`):

* an outcome is valued at the position right after it, encoded like a training
  row for the seat to move there, with one forward of the rollout's network
  (no gradient, the same weights and autocast as the rollout's values): its
  value head gives every seat's win probability, as it does for training rows.
  The critic was only trained on rows whose seat has more than one legal
  action; after a roll the roller often has only "end turn", so a share of
  these rows (``luck/single_action_share``) is a kind of position it never
  trained on. That costs variance reduction, never bias;
* an outcome that ends the game (a victory point card drawn) is valued at the
  true result: 1 for the winner, 0 for the others;
* events of a game that ends in the step are counted up to its end; those of
  the game that starts in the same step are not (no return spans them).

The luck-corrected targets of the critic can leave [0, 1] (a win after bad
luck is worth more than 1), and clamping them would bias them towards the
inside, so with the option on :meth:`PufferPolicy.value_loss` does not clamp:
the binary cross-entropy's gradient, ``sigmoid(logit) - target``, is linear in
the target, so its mean still points at the mean target.
"""

from __future__ import annotations

import time
import warnings
from typing import Any

import numpy as np
import torch

#: ``event_kind`` of ``VecEnv.chance_rows()``.
KINDS = ("roll", "card", "steal")


def seat_values(probs: np.ndarray, present: np.ndarray, observer: np.ndarray) -> np.ndarray:
    """Per-seat values [N, P] from value slots [N, P] of rows encoded for ``observer`` [N]:
    slot ``k`` is seat ``(observer + k) mod n``; seats past the row's ``n`` players get 0."""
    rows, players = probs.shape
    n = np.maximum(present.sum(axis=1).round().astype(np.int64), 1)
    seat = np.arange(players)[None, :]
    slot = np.remainder(seat - observer[:, None], n[:, None])
    values = np.take_along_axis(probs.astype(np.float64), slot, axis=1)
    return np.where(seat < n[:, None], values, 0.0)


def event_luck(values: np.ndarray, probability: np.ndarray, event: np.ndarray, actual: np.ndarray,
               events: int) -> np.ndarray:
    """Luck [events, P] of each event for each seat from its outcome rows' per-seat values
    [N, P]: the value of the outcome that happened minus the odds-weighted mean."""
    luck = np.zeros((events, values.shape[1]), dtype=np.float64)
    np.add.at(luck, event, values * (actual.astype(np.float64) - probability)[:, None])
    return luck


def row_luck(luck: np.ndarray, event_env: np.ndarray, num_envs: int) -> np.ndarray:
    """Each row's luck [num_envs * P] (row = env * P + seat): its env's events summed."""
    out = np.zeros((num_envs, luck.shape[1]), dtype=np.float64)
    np.add.at(out, event_env, luck)
    return out.reshape(-1)


class LuckBaseline:
    """Every rollout step's luck per row, from the VecEnv's chance events and the critic.

    ``env`` is the :class:`~catanrl.envs.puffer.CatanPufferEnv` (built with ``luck=True``).
    :meth:`observe` runs once per rollout step, right after the env step that produced the
    step's observations: it values that env step's outcome rows and stores each row's
    luck beside the step's reward (PuffeRL's index: the reward and the luck of the
    transition into step ``t`` are stored at ``t``). :meth:`begin` starts an epoch.
    """

    def __init__(self, env: Any, *, horizon: int, chunk: int = 2048) -> None:
        if not getattr(env.vec, "chance_outcomes", False):
            raise ValueError("the luck baseline needs a VecEnv that records chance events (luck=True)")
        self.env = env
        self.max_players = int(env.max_players)
        self.num_envs = int(env.num_games)
        self.horizon = int(horizon)
        self.chunk = int(chunk)
        #: float32 [rows, horizon]: the luck of the transition into each stored step.
        self.luck = np.zeros((self.num_envs * self.max_players, self.horizon), dtype=np.float32)
        self.step = 0
        self._engine_start = float(env.vec.chance_seconds)
        self._reset_stats()

    def _reset_stats(self) -> None:
        self.forward_s = 0.0
        self.gather_s = 0.0
        self.rows = 0
        self.events = np.zeros(len(KINDS), dtype=np.int64)
        self.single_action = 0
        self.live_rows = 0
        self.ended = 0

    def begin(self) -> None:
        """Start an epoch's rollout: the next :meth:`observe` is step 0."""
        self.step = 0
        self.luck.fill(0.0)

    def observe(self, policy: Any, device: torch.device) -> None:
        """Value the last env step's chance outcomes with ``policy`` and store the rows' luck
        at this rollout step.

        Step 0's transition comes from the previous epoch's last step: no advantage of this
        epoch reads it (and the weights have changed since), so it is not valued."""
        if self.step >= self.horizon:
            raise RuntimeError("more rollout steps than the horizon: LuckBaseline.begin was not called")
        step, self.step = self.step, self.step + 1
        if step == 0:
            return
        start = time.perf_counter()
        chance = self.env.vec.chance_rows()
        events = int(chance["event_env"].shape[0])
        if not events:
            self.gather_s += time.perf_counter() - start
            return
        observer = chance["observer"]
        live = np.flatnonzero(observer >= 0)
        rows = int(observer.shape[0])
        values = np.zeros((rows, self.max_players), dtype=np.float64)
        ended = np.flatnonzero(observer < 0)
        values[ended, chance["winner"][ended]] = 1.0  # an outcome that ends the game: the result
        self.gather_s += time.perf_counter() - start

        start = time.perf_counter()
        single = 0
        if live.size:
            model = policy.model
            lo, hi = model.mask_offset, model.mask_offset + model.num_actions
            with warnings.catch_warnings():  # a read-only view (valid until the next env step), only read
                warnings.simplefilter("ignore", UserWarning)
                observations = torch.from_numpy(chance["observations"])
            probs, present = [], []
            for at in range(0, live.size, self.chunk):
                index = live[at: at + self.chunk]
                obs = (observations[at: at + self.chunk] if live.size == rows
                       else observations[torch.from_numpy(index)]).to(device)
                p, here = policy.outcome_values(obs)
                single += int((obs[:, lo:hi].sum(dim=1) == 1).sum())
                probs.append(p.cpu().numpy())
                present.append(here.cpu().numpy())
            values[live] = seat_values(np.concatenate(probs), np.concatenate(present), observer[live])
        self.forward_s += time.perf_counter() - start

        start = time.perf_counter()
        luck = event_luck(values, chance["probability"], chance["event"], chance["actual"], events)
        self.luck[:, step] = row_luck(luck, chance["event_env"], self.num_envs)
        self.rows += rows
        self.events += np.bincount(chance["event_kind"], minlength=len(KINDS))
        self.single_action += single
        self.live_rows += int(live.size)
        self.ended += int(ended.size)
        self.gather_s += time.perf_counter() - start

    def pop_stats(self, decisions: int, collect_s: float) -> dict[str, float]:
        """The epoch's cost and coverage (``luck/<key>``), given its learner decisions and
        the rollout's wall time."""
        engine = float(self.env.vec.chance_seconds)
        engine_s, self._engine_start = engine - self._engine_start, engine
        decisions = max(int(decisions), 1)
        out = {
            "events_per_decision": float(self.events.sum()) / decisions,
            "rows_per_decision": self.rows / decisions,
            "forward_s": self.forward_s,
            "gather_s": self.gather_s,
            "engine_thread_s": engine_s,
            "forward_share": self.forward_s / collect_s if collect_s > 0 else 0.0,
            "single_action_share": self.single_action / self.live_rows if self.live_rows else 0.0,
            "ended_rows": float(self.ended),
        }
        for kind, count in zip(KINDS, self.events):
            out[f"{kind}s_per_decision"] = float(count) / decisions
        self._reset_stats()
        return out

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

The other seats' sampled moves (``train.luck_moves``)
-----------------------------------------------------

To a seat B, the action another seat A samples from its policy is one more
random draw: A's policy ``pi`` over its legal actions is known exactly, as the
dice's odds are. So with ``train.luck_moves`` (it needs ``luck_baseline``)
every learner decision is treated like a chance event for every *other* seat:

    move_luck_B = W_B(s, a) - sum over legal a' of pi(a' | s) x W_B(s, a')

subtracted from B's reward of that transition, as chance luck is. ``pi`` is
the distribution the rollout sampled ``a`` from (the softmax of the masked
logits PuffeRL samples from and stores log-probabilities of). Given the
history up to ``s`` its mean is zero whatever ``W`` is, as long as ``W(s, a')``
does not depend on which action was sampled. It is **not** subtracted from A's
own return: A's own sampling is what A's advantage has to measure.

``W_B(s, a')``, the value of the **afterstate** of ``a'`` (the engine's
``VecEnv(move_outcomes=True)``, ``move_rows()``), is found without playing
anything random:

* ``a'`` is a chance action (buying a development card, a robber move that
  steals; a roll, when the seat could also play a card first): the
  odds-weighted mean over its outcomes of the critic's value of the position
  right after each (exact odds, the rows a chance event has);
* else ``a'`` is played, then every forced move (a seat with a single legal
  action), until
  - a seat has more than one legal action: the critic's value of that position
    (encoded for that seat, as a training row is);
  - the game ends: the result (1 for the winner, 0 for the others; 0 for every
    seat when it ends without a winner, at the turn limit);
  - the forced move is a chance action (after "end turn" the next seat's
    roll): the odds-weighted mean over its outcomes, as above.

For the action that was played the step itself meets that afterstate, and no
row is spent on it: when it is a chance node, the chance event the step
records there is the node and its odds-weighted mean (from the chance rows
already valued) is ``W(s, a)``; when it is the next learner decision,
``W(s, a)`` is that decision's stored value. Only when the event is not
recorded (``luck_fraction`` left it out, or all its outcomes are one position)
or a bot is to move does the played action get rows of its own.

No double counting, and the identity the two corrections satisfy. For one
transition of a game (decision ``s`` by A with action ``a``, then chance events
``1..K`` whose outcomes leave positions ``x_1..x_K``, then the next decision
``s'``), every seat B other than A, all seats learners, every event recorded:

    move_luck_B + sum_k chance_luck_B,k
        = V_B(s') - sum_a' pi(a') W_B(s, a') - sum_k [R_B(x_k) - V_B(x_k)]

where ``R(x_k)`` is the afterstate value of the position ``x_k`` (the mean of
event ``k + 1`` for ``k < K``; ``V(s')`` for ``k = K``). The chance node's mean
enters once with a plus (in ``W(s, a)``) and once with a minus (in the first
event's luck) and cancels: what is left is the next decision's value minus its
expectation over the mover's policy and, through ``W``, over chance. The last
sum is zero whenever each outcome's position is itself a decision (then
``x_K = s'``, e.g. a card bought with something left to do, or a roll after
which the roller can act); otherwise it is the chance luck's own, older gap:
an outcome's position with a single legal action is valued by the critic
directly, not by what follows it (``luck/single_action_share``). Each of its
terms is fixed given the history up to its event, so the gap costs variance
reduction, never bias. For A itself the transition carries the chance luck
only. tests/test_luck_moves.py checks the identity on real rollouts.

What it does not cover, and costs:

* a decision with a single legal action is never a decision here (the engine
  plays it), so it adds no luck and no rows;
* self-play seats all share the rollout's network, so ``pi`` is the learner's
  own. A bot seat (``R``, ``V``) moves inside the engine: its moves are not
  corrected (its choice is left in the returns, and the afterstate of a
  learner's action is then the position before the bot's choice). A game with
  a single learner seat records no moves and spends no rows. There is no
  frozen-network opponent pool in this trainer;
* it is exact: every legal action is valued. Rows per decision are the legal
  actions' afterstate rows (``luck/move_rows_per_decision``), several times
  the chance rows; ``luck_fraction`` does not thin them;
* a recurrent network is refused, as for the chance luck.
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


def position_values(policy: Any, device: torch.device, observations: np.ndarray, observer: np.ndarray,
                    winner: np.ndarray, max_players: int, chunk: int) -> tuple[np.ndarray, int, int]:
    """Per-seat values [N, P] of encoded positions (``chance_rows()`` / ``move_rows()``): the
    critic's for a live row, the result for an ended game (all zero without a winner). Also
    the live rows and how many of them have a single legal action."""
    rows = int(observer.shape[0])
    values = np.zeros((rows, max_players), dtype=np.float64)
    won = np.flatnonzero((observer < 0) & (winner >= 0))
    values[won, winner[won]] = 1.0
    live = np.flatnonzero(observer >= 0)
    single = 0
    if live.size:
        model = policy.model
        lo, hi = model.mask_offset, model.mask_offset + model.num_actions
        with warnings.catch_warnings():  # a read-only view (valid until the next env step), only read
            warnings.simplefilter("ignore", UserWarning)
            observations = torch.from_numpy(observations)
        probs, present = [], []
        for at in range(0, live.size, chunk):
            index = live[at: at + chunk]
            obs = (observations[at: at + chunk] if live.size == rows
                   else observations[torch.from_numpy(index)]).to(device)
            p, here = policy.outcome_values(obs)
            single += int((obs[:, lo:hi].sum(dim=1) == 1).sum())
            probs.append(p.cpu().numpy())
            present.append(here.cpu().numpy())
        values[live] = seat_values(np.concatenate(probs), np.concatenate(present), observer[live])
    return values, int(live.size), single


def move_luck(alt_values: np.ndarray, policy_probability: np.ndarray, alt_move: np.ndarray, alt_actual: np.ndarray,
              move_seat: np.ndarray) -> np.ndarray:
    """Move luck [moves, P] for each seat from the alternatives' afterstate values [alts, P]
    and the mover's probabilities of them [alts]: the value after the action played minus the
    policy-weighted mean, and zero for the mover's own seat."""
    moves = int(move_seat.shape[0])
    luck = np.zeros((moves, alt_values.shape[1]), dtype=np.float64)
    np.add.at(luck, alt_move, alt_values * (alt_actual.astype(np.float64) - policy_probability)[:, None])
    luck[np.arange(moves), move_seat] = 0.0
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

    ``moves`` (``train.luck_moves``; the env built with ``luck_moves=True``) adds the move
    luck of the other seats' sampled actions: :meth:`observe` then needs the step's logits
    (the mover's distribution for the next transition) and values (the afterstate of an
    action that led straight to this step's decision).
    """

    def __init__(self, env: Any, *, horizon: int, chunk: int = 2048, moves: bool = False) -> None:
        if not getattr(env.vec, "chance_outcomes", False):
            raise ValueError("the luck baseline needs a VecEnv that records chance events (luck=True)")
        if moves and not getattr(env.vec, "move_outcomes", False):
            raise ValueError("the move luck needs a VecEnv that records moves (luck_moves=True)")
        self.moves = bool(moves)
        self.env = env
        self.max_players = int(env.max_players)
        self.num_envs = int(env.num_games)
        self.horizon = int(horizon)
        self.chunk = int(chunk)
        #: float32 [rows, horizon]: the luck of the transition into each stored step.
        self.luck = np.zeros((self.num_envs * self.max_players, self.horizon), dtype=np.float32)
        #: float32 [rows, horizon]: the share of ``luck`` that is move luck (None without ``moves``).
        self.move_luck = np.zeros_like(self.luck) if self.moves else None
        #: The mover's distribution at the last observed step [rows, actions] (the rollout's device).
        self._policy: torch.Tensor | None = None
        self.step = 0
        self._engine_start = float(env.vec.chance_seconds)
        self._move_engine_start = float(env.vec.move_seconds) if self.moves else 0.0
        self._reset_stats()

    def _reset_stats(self) -> None:
        self.forward_s = 0.0
        self.gather_s = 0.0
        self.rows = 0
        self.events = np.zeros(len(KINDS), dtype=np.int64)
        self.single_action = 0
        self.live_rows = 0
        self.ended = 0
        self.move_count = 0
        self.move_alternatives = 0
        self.move_rows = 0
        self.move_forward_s = 0.0
        self.move_mass_error = 0.0

    def begin(self) -> None:
        """Start an epoch's rollout: the next :meth:`observe` is step 0."""
        self.step = 0
        self.luck.fill(0.0)
        if self.moves:
            self.move_luck.fill(0.0)
            self._policy = None

    def observe(self, policy: Any, device: torch.device, logits: torch.Tensor | None = None,
                values: torch.Tensor | None = None) -> None:
        """Value the last env step's chance outcomes (and, with ``moves``, the afterstates of
        the legal actions of the decision it applied) with ``policy`` and store the rows'
        luck at this rollout step. ``logits`` [rows, actions] and ``values`` [rows] are this
        step's, as ``forward_eval`` returns them (``moves`` only).

        Step 0's transition comes from the previous epoch's last step: no advantage of this
        epoch reads it (and the weights have changed since), so it is not valued."""
        if self.step >= self.horizon:
            raise RuntimeError("more rollout steps than the horizon: LuckBaseline.begin was not called")
        step, self.step = self.step, self.step + 1
        if self.moves and (logits is None or values is None):
            raise ValueError("the move luck needs the step's logits and values")
        if step > 0:
            means = self._observe_chance(policy, device, step)
            if self.moves:
                self._observe_moves(policy, device, step, means, values)
        if self.moves:
            # what the next env step's actions are sampled from (pufferlib.pytorch.sample_logits)
            self._policy = torch.softmax(logits.detach().double(), dim=1)

    def _observe_chance(self, policy: Any, device: torch.device, step: int) -> np.ndarray | None:
        """The chance luck of the transition into ``step``; with ``moves`` also every event's
        odds-weighted mean value [events, P] (None otherwise, or without events)."""
        start = time.perf_counter()
        chance = self.env.vec.chance_rows()
        events = int(chance["event_env"].shape[0])
        if not events:
            self.gather_s += time.perf_counter() - start
            return None
        observer = chance["observer"]
        rows = int(observer.shape[0])
        self.gather_s += time.perf_counter() - start

        start = time.perf_counter()
        values, live, single = position_values(policy, device, chance["observations"], observer, chance["winner"],
                                               self.max_players, self.chunk)
        self.forward_s += time.perf_counter() - start

        start = time.perf_counter()
        luck = event_luck(values, chance["probability"], chance["event"], chance["actual"], events)
        self.luck[:, step] = row_luck(luck, chance["event_env"], self.num_envs)
        self.rows += rows
        self.events += np.bincount(chance["event_kind"], minlength=len(KINDS))
        self.single_action += single
        self.live_rows += live
        self.ended += rows - live
        means = None
        if self.moves:
            means = np.zeros((events, self.max_players), dtype=np.float64)
            np.add.at(means, chance["event"], values * chance["probability"][:, None])
        self.gather_s += time.perf_counter() - start
        return means

    def _observe_moves(self, policy: Any, device: torch.device, step: int, event_means: np.ndarray | None,
                       step_values: torch.Tensor) -> None:
        """The move luck of the transition into ``step``, added to the rows of the seats that
        did not move."""
        start = time.perf_counter()
        moved = self.env.vec.move_rows()
        moves = int(moved["move_env"].shape[0])
        if not moves or self._policy is None:
            self.gather_s += time.perf_counter() - start
            return
        self.gather_s += time.perf_counter() - start

        start = time.perf_counter()
        values, _, _ = position_values(policy, device, moved["observations"], moved["observer"], moved["winner"],
                                       self.max_players, self.chunk)
        spent = time.perf_counter() - start
        self.forward_s += spent
        self.move_forward_s += spent

        start = time.perf_counter()
        alt_move, source = moved["alt_move"], moved["alt_source"]
        alt_env = moved["move_env"][alt_move]
        afterstate = np.zeros((alt_move.shape[0], self.max_players), dtype=np.float64)
        np.add.at(afterstate, moved["alternative"], values * moved["probability"][:, None])
        node = np.flatnonzero(source >= 0)  # the action played led to a recorded chance event: its mean
        if node.size:
            afterstate[node] = event_means[source[node]]
        decision = np.flatnonzero(source == -2)  # ... or straight to this step's decision: its stored values
        if decision.size:
            now = step_values.detach().double().cpu().numpy().reshape(self.num_envs, self.max_players)
            afterstate[decision] = now[alt_env[decision]]
        mover = torch.from_numpy((alt_env * self.max_players + moved["move_seat"][alt_move]).astype(np.int64))
        action = torch.from_numpy(moved["alt_action"].astype(np.int64))
        probability = self._policy[mover.to(self._policy.device), action.to(self._policy.device)].cpu().numpy()
        mass = np.zeros(moves, dtype=np.float64)
        np.add.at(mass, alt_move, probability)
        luck = move_luck(afterstate, probability, alt_move, moved["alt_actual"], moved["move_seat"])
        rows = row_luck(luck, moved["move_env"], self.num_envs)
        self.move_luck[:, step] = rows
        self.luck[:, step] += rows.astype(np.float32)
        self.move_count += moves
        self.move_alternatives += int(alt_move.shape[0])
        self.move_rows += int(moved["observer"].shape[0])
        self.move_mass_error = max(self.move_mass_error, float(np.abs(mass - 1.0).max()))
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
        if self.moves:
            engine = float(self.env.vec.move_seconds)
            engine_s, self._move_engine_start = engine - self._move_engine_start, engine
            out.update({
                "moves_per_decision": self.move_count / decisions,
                "move_actions_per_decision": self.move_alternatives / decisions,
                "move_rows_per_decision": self.move_rows / decisions,
                "move_forward_s": self.move_forward_s,
                "move_engine_thread_s": engine_s,
                "move_mass_error": self.move_mass_error,
            })
        self._reset_stats()
        return out

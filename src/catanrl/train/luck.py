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

The luck rows on the search's kernels (``train.luck_kernels``)
--------------------------------------------------------------

The luck rows are inference only, several per decision, and by default (``torch``) run through
the rollout's own module. ``fused`` / ``fused16`` value them with the search's CUDA kernels
instead (:class:`~catanrl.models.graph.kernels.FusedGraph` / ``FusedGraph16``, the same
network from the same weights; float32 up to summation order, or with its layers' GEMMs in
half precision): :class:`LuckKernels`.

* **The weights of the moment.** The kernels read copies of the weights (transposed, stacked,
  folded, rounded), and every update moves the weights, so :meth:`LuckKernels.refresh` folds
  them again before each rollout (``PufferPolicy.begin_rollout``). The compiled extension is
  cached per width: nothing is built or compiled again (``luck/refresh_s``).
* **One evaluator per luck term.** A luck is unbiased with any value function as long as the
  outcome that happened and the mean it is held against are valued by the same one. The
  kernels' values are not the module's bits (and in half not its float32), so with them no
  term of a luck may come from the rollout's stored values. The chance luck never did (the
  outcome that happened has a row of its own among the event's). The move luck did: an action
  that led straight to the step's decision took that decision's stored value as its
  afterstate. With ``own_values`` (set with the kernels) the baseline values that decision's
  row with the luck evaluator too, and is not handed the stored values at all. The values in
  the residuals around the luck (``reward + V' - V``) stay the rollout's: they are not part
  of a luck term, so the mean is untouched; the two evaluators' difference only leaves a
  little of the variance the same evaluator would have removed
  (tools/luck_rows_bench.py measures it).
* **A half past its range.** ``fused16`` flags a forward in which a half was not finite. The
  whole rollout step (its chance rows, move rows and decision rows) is then valued again with
  the float32 kernels, so that no event mixes the two (``luck/exact_steps``).
* **Value only.** The luck reads no logits: the kernels' forward stops at the value head
  (``FusedGraph.value_only``).
* **Identical rows.** The engine already merges the outcomes of one event that leave the
  same position (a roll that pays nobody and another such roll are one row with their odds
  added), so byte-identical luck rows are rare: on a rollout of graph-m-2p-luck-warm's epoch
  3,500 (tools/luck_rows_bench.py on the CPU, 2026-12-15) 0 of 4,726 chance rows, and with
  ``luck_moves`` 123 of 10,890 chance and move rows (1.1%). Valuing each distinct row once
  would save that share at most, so the trainer does not do it; it only counts them
  (``count_duplicates``, set with the kernels: a 64-bit hash of every valued row's bits on
  the device, :func:`row_hashes`) and logs ``luck/duplicate_share``, the share of the live
  luck rows whose hash another row of the same forward call had. Should the share ever be
  large, ``LuckBaseline(dedup=True)`` values each distinct row once, exactly:
  :func:`distinct_rows` groups by the hash and then compares each row bitwise with its
  group's first row (a collision costs a forward, never a value), and every row takes its
  group's value.

Refused: a CPU device (the kernels are CUDA's), a recurrent network, a seat-set network, and
what ``FusedGraph`` refuses (a split or aux-headed network, a width that is not a multiple of
32): :func:`check_luck_kernels`.
"""

from __future__ import annotations

import contextlib
import time
import warnings
from collections import deque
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


#: Rows hashed at a time by :func:`distinct_rows` (an int64 temporary of rows x width).
HASH_ROWS = 4096
_HASH_WEIGHTS: dict[tuple[str, int], torch.Tensor] = {}


def _hash_weights(width: int, device: torch.device) -> torch.Tensor:
    """Fixed odd int64 multipliers per column (a generator of their own: no global RNG is drawn)."""
    key = (str(device), int(width))
    if key not in _HASH_WEIGHTS:
        generator = torch.Generator().manual_seed(0x1F0C)
        weights = torch.randint(-2**62, 2**62, (width,), generator=generator, dtype=torch.int64) * 2 + 1
        _HASH_WEIGHTS[key] = weights.to(device)
    return _HASH_WEIGHTS[key]


def row_hashes(rows: torch.Tensor) -> torch.Tensor:
    """A 64-bit hash [N] of each float32 row's bits (wrapping int64 arithmetic)."""
    bits = rows.contiguous().view(torch.int32)
    weights = _hash_weights(rows.shape[1], rows.device)
    if not rows.shape[0]:
        return torch.zeros(0, dtype=torch.int64, device=rows.device)
    return torch.cat([(bits[at: at + HASH_ROWS].to(torch.int64) * weights).sum(dim=1)
                      for at in range(0, rows.shape[0], HASH_ROWS)])


def distinct_rows(rows: torch.Tensor, hashes: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """The byte-identical rows of ``rows`` [N, D] (float32): ``(first [U], group [N])`` with
    ``rows[first[group[i]]]`` bit for bit ``rows[i]``, ``first`` the index of a group's first
    row. Rows are grouped by a 64-bit hash of their bits (:func:`row_hashes`; ``hashes``: any
    int64 [N] in its place) and then compared bitwise with their group's first row; a row
    that differs from it (a hash collision) becomes a group of its own, so the grouping is
    exact whatever the hash does."""
    if rows.dtype != torch.float32 or rows.dim() != 2:
        raise ValueError("distinct_rows reads float32 rows [N, D]")
    count = rows.shape[0]
    if not count:
        empty = torch.zeros(0, dtype=torch.int64, device=rows.device)
        return empty, empty
    bits = rows.contiguous().view(torch.int32)
    _, group = torch.unique(row_hashes(rows) if hashes is None else hashes, return_inverse=True)
    index = torch.arange(count, device=rows.device)
    groups = int(group.max()) + 1
    first = torch.full((groups,), count, dtype=torch.int64, device=rows.device)
    first.scatter_reduce_(0, group, index, reduce="amin")
    same = (bits == bits[first[group]]).all(dim=1)
    if not bool(same.all()):  # a collision: those rows stand alone
        alone = torch.nonzero(~same).squeeze(1)
        group = group.clone()
        group[alone] = groups + torch.arange(alone.numel(), device=rows.device)
        first = torch.cat((first, alone))
    return first, group


def distinct_position_values(policy: Any, device: torch.device, observations: np.ndarray, observer: np.ndarray,
                             winner: np.ndarray, max_players: int, chunk: int
                             ) -> tuple[np.ndarray, int, int, int]:
    """:func:`position_values` with each byte-identical live row valued once
    (:func:`distinct_rows`): the values, the live rows, those with a single legal action, and
    the rows the critic valued."""
    rows = int(observer.shape[0])
    values = np.zeros((rows, max_players), dtype=np.float64)
    won = np.flatnonzero((observer < 0) & (winner >= 0))
    values[won, winner[won]] = 1.0
    live = np.flatnonzero(observer >= 0)
    single = valued = 0
    if live.size:
        model = policy.model
        lo, hi = model.mask_offset, model.mask_offset + model.num_actions
        with warnings.catch_warnings():  # a read-only view (valid until the next env step), only read
            warnings.simplefilter("ignore", UserWarning)
            observations = torch.from_numpy(observations)
        obs = (observations if live.size == rows else observations[torch.from_numpy(live)]).to(device)
        single = int((obs[:, lo:hi].sum(dim=1) == 1).sum())
        first, group = distinct_rows(obs)
        valued = int(first.numel())
        probs, present = [], []
        for at in range(0, valued, chunk):
            p, here = policy.outcome_values(obs[first[at: at + chunk]])
            probs.append(p)
            present.append(here)
        probs, present = torch.cat(probs)[group], torch.cat(present)[group]
        values[live] = seat_values(probs.cpu().numpy(), present.cpu().numpy(), observer[live])
    return values, int(live.size), single, valued


class _Hashed:
    """A critic whose valued rows are hashed (:func:`row_hashes`): :meth:`distinct` is how
    many different hashes its calls saw (64 bits: two different rows with one hash are not
    to be expected in a run)."""

    def __init__(self, policy: Any) -> None:
        self.policy, self.model, self.hashes = policy, policy.model, []

    def outcome_values(self, observations: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        self.hashes.append(row_hashes(observations))
        return self.policy.outcome_values(observations)

    def distinct(self) -> int:
        return int(torch.unique(torch.cat(self.hashes)).numel()) if self.hashes else 0


def check_luck_kernels(model: Any, kernels: str, device: Any, key: str = "train.luck_kernels") -> None:
    """Refuse what ``train.luck_kernels: fused / fused16`` cannot run, before anything touches
    the device: a device that is not CUDA, a recurrent network, a seat-set network, and the
    networks :class:`~catanrl.models.graph.kernels.FusedGraph` refuses. ``key`` is the config
    key the errors name (``train.rollout_kernels`` has the same limits)."""
    if kernels not in ("fused", "fused16", "fast16"):
        raise ValueError(f"{key} is torch, fused, fused16 or fast16, not {kernels!r}")
    if getattr(model, "recurrent", False):
        raise ValueError(f"{key}: {kernels} needs a feed-forward network (the luck baseline refuses "
                         "a recurrent one: each chance outcome would need its memory)")
    if torch.device(device).type != "cuda":
        raise ValueError(f"{key}: {kernels} runs on CUDA (the fused kernels are CUDA's), not on "
                         f"{torch.device(device).type}: set runtime.device: cuda or {key}: torch")
    spec = getattr(model, "spec", {})
    if spec.get("class") == "seat":
        raise ValueError(f"{key}: {kernels} is not built for a seat-set network (model class seat: "
                         f"no value-only forward on catanrl.models.seat.kernels): use {key}: torch")
    if spec.get("class") != "graph" or not getattr(model, "shared", False) or getattr(model, "aux", False):
        raise ValueError(f"{key}: {kernels} runs shared-trunk graph networks without an aux head "
                         f"(model class {spec.get('class')!r}, shared {bool(getattr(model, 'shared', False))}, "
                         f"aux {bool(getattr(model, 'aux', False))}): use {key}: torch")
    hidden = int(model.backbone.hidden)
    if hidden < 32 or hidden % 32:
        raise ValueError(f"{key}: {kernels} needs a trunk width that is a multiple of 32 (the graph "
                         f"kernels'), not {hidden}: use {key}: torch")
    if int(model.value_head.num_players) != int(model.num_players):
        raise ValueError(f"{key}: {kernels} needs a value slot per seat")


class LuckKernels:
    """``train.luck_kernels``: the luck rows' values on the fused kernels.

    ``kernels(observations)`` is :meth:`PufferPolicy.outcome_values`' pair for rows on the
    device: per-slot win probabilities [N, P] (zero for absent seats) and the seats present
    [N, P]. :meth:`refresh` folds the model's weights of the moment (call it before every
    rollout: the trainer's ``begin_rollout`` does). ``value_only`` (default) stops the forward
    at the value head.

    ``fused16``: a forward that flags a half overflow sets :attr:`overflowed`; its values are
    not to be used. :class:`LuckBaseline` then values the whole step again after
    ``begin_step(exact=True)`` (the float32 kernels on the same weights), so one step's luck
    never mixes the two. A topology the kernels cannot hold (a node with more than three
    edges) raises, as does a value that is not finite in float32.
    """

    def __init__(self, model: Any, kernels: str, device: Any, *, value_only: bool = True) -> None:
        check_luck_kernels(model, kernels, device)
        from catanrl.models.graph.kernels import fused_forward

        self.model = model
        self.kernels = kernels
        self.value_only = bool(value_only)
        self.net = fused_forward(model, kernels)
        self.exact = False
        self.overflowed = False
        self.refresh_s = 0.0
        self.refreshes = 0

    def refresh(self) -> None:
        """The kernels' weights again from the model's (no build; timed with the device idle)."""
        torch.cuda.synchronize()
        start = time.perf_counter()
        self.net.refresh(self.model)
        torch.cuda.synchronize()
        self.refresh_s += time.perf_counter() - start
        self.refreshes += 1

    def begin_step(self, exact: bool = False) -> None:
        """Start a rollout step's luck rows: half precision (``fused16``) unless ``exact``."""
        self.exact = bool(exact)
        self.overflowed = False

    def launch(self, observations: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The pair of :meth:`__call__` and the forward's flag (int32 scalar on the device; bit 1:
        a board the kernels cannot hold, bit 2: a half or a value that is not finite), without
        waiting for the device: the caller reads the flag."""
        net = self.net
        half = self.kernels != "fused" and not self.exact
        if self.value_only:
            run = net.value_only if half or self.kernels == "fused" else net.exact_value_only
            values, overflow = run(observations)
        else:
            run = net.forward if half or self.kernels == "fused" else net.exact
            _, values, overflow = run(observations)
        flag = overflow.reshape(()).int() | (~torch.isfinite(values).all()).int() * 2
        return values, self._present(observations), flag

    def _present(self, observations: torch.Tensor) -> torch.Tensor:
        net = self.net
        start, width = net.spans["players"][0], net.spans["players"][1][-1]
        return observations[:, start: start + net.P * width].reshape(observations.shape[0], net.P,
                                                                     width)[..., net.present]

    def __call__(self, observations: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        half = self.kernels != "fused" and not self.exact
        values, present, flag = self.launch(observations)
        flag = int(flag)
        if flag & 1:
            raise RuntimeError("train.luck_kernels: a luck row's board has a node with more than three neighbours, "
                               "edges or tiles, which the fused kernels cannot hold (use train.luck_kernels: torch)")
        if flag & 2:
            if not half:
                raise RuntimeError("train.luck_kernels: the float32 kernels' values are not finite")
            self.overflowed = True
        return values, present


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

    ``background`` (``runtime.luck_async``, with ``own_values`` and without moves): a step's rows
    are copied to the device and their forward launched on a stream of its own
    (:meth:`_submit`), so the engine and the policy's forward do not wait for them; at most
    ``max_pending`` steps are out at a time, and :meth:`finish` (the trainer calls it after the
    rollout) stores what is left. The same rows go through the same kernels with the same
    weights: the luck is the one without it. Duplicates are not counted.

    ``own_values`` (``train.luck_kernels`` fused / fused16): the luck rows' evaluator
    (``policy.outcome_values``) is not the function behind the rollout's stored values, so no
    luck term may read those: :meth:`observe` then takes the step's observations in place of
    its values and the afterstate of an action that led straight to the step's decision is
    that decision's row valued by ``policy.outcome_values``, like every other term of the
    move's luck. ``count_duplicates``: the valued rows are hashed and the rows whose hash
    another row of the same call had are counted (``luck/duplicate_share``); ``dedup``:
    byte-identical luck rows are valued once (:func:`distinct_position_values`; the share is
    then exact). A ``policy`` with a ``luck_kernels`` attribute
    (:class:`LuckKernels`) whose half forward overflowed has the whole step valued again in
    float32.
    """

    #: The counters a step valued twice (a half overflow) must not count twice.
    COUNTERS = ("rows", "events", "single_action", "live_rows", "ended", "move_count", "move_alternatives",
                "move_rows", "move_mass_error", "move_live_rows", "valued_rows", "distinct_rows",
                "decision_rows")

    def __init__(self, env: Any, *, horizon: int, chunk: int = 2048, moves: bool = False,
                 own_values: bool = False, dedup: bool = False, count_duplicates: bool = False,
                 background: bool = False, max_pending: int = 24) -> None:
        if not getattr(env.vec, "chance_outcomes", False):
            raise ValueError("the luck baseline needs a VecEnv that records chance events (luck=True)")
        if moves and not getattr(env.vec, "move_outcomes", False):
            raise ValueError("the move luck needs a VecEnv that records moves (luck_moves=True)")
        self.moves = bool(moves)
        self.own_values = bool(own_values)
        self.dedup = bool(dedup)
        self.count_duplicates = bool(count_duplicates) and not self.dedup  # dedup counts them itself
        #: Whether the luck rows go through :meth:`_position_values` (anything but the plain path).
        self.counted = self.own_values or self.dedup or self.count_duplicates
        if background and (not own_values or moves or dedup):
            raise ValueError("background luck rows need own_values (train.luck_kernels fused / fused16) and neither "
                             "the move luck nor dedup")
        #: ``runtime.luck_async``: the steps handed to the device whose luck is not stored yet.
        self.background = bool(background)
        if self.background:
            self.count_duplicates = False
        self.max_pending = int(max_pending)
        self._pending: deque[dict[str, Any]] = deque()
        self._streams: tuple[Any, Any] | None = None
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
        self.move_live_rows = 0  # counted: the move rows that are live positions
        self.valued_rows = 0     # ... the luck rows the critic valued (dedup: the distinct ones)
        self.distinct_rows = 0   # ... the luck rows no earlier row of their forward call equals
        self.decision_rows = 0   # own_values: decision rows valued for the move luck
        self.exact_steps = 0     # steps valued again in float32 (a half overflow)

    def begin(self) -> None:
        """Start an epoch's rollout: the next :meth:`observe` is step 0."""
        if self._pending:
            raise RuntimeError("the last rollout's luck rows were not collected: LuckBaseline.finish was not called")
        self.step = 0
        self.luck.fill(0.0)
        if self.moves:
            self.move_luck.fill(0.0)
            self._policy = None

    def observe(self, policy: Any, device: torch.device, logits: torch.Tensor | None = None,
                values: torch.Tensor | None = None, observations: torch.Tensor | None = None) -> None:
        """Value the last env step's chance outcomes (and, with ``moves``, the afterstates of
        the legal actions of the decision it applied) with ``policy`` and store the rows'
        luck at this rollout step. ``logits`` [rows, actions] and ``values`` [rows] are this
        step's, as ``forward_eval`` returns them (``moves`` only). With ``own_values`` the
        step's ``observations`` [rows, D] come in place of ``values``, which are refused.

        Step 0's transition comes from the previous epoch's last step: no advantage of this
        epoch reads it (and the weights have changed since), so it is not valued."""
        if self.step >= self.horizon:
            raise RuntimeError("more rollout steps than the horizon: LuckBaseline.begin was not called")
        step, self.step = self.step, self.step + 1
        if self.own_values:
            if values is not None:
                raise ValueError("own_values: the luck is not to read the rollout's stored values (pass the step's "
                                 "observations instead)")
            if self.moves and (logits is None or observations is None):
                raise ValueError("the move luck with own_values needs the step's logits and observations")
        elif self.moves and (logits is None or values is None):
            raise ValueError("the move luck needs the step's logits and values")
        if step > 0:
            kernels = getattr(policy, "luck_kernels", None)
            if self.background:
                self._submit(kernels, device, step)
            elif kernels is None:
                self._observe_step(policy, device, step, values, observations)
            else:
                counters = {name: np.copy(getattr(self, name)) if name == "events" else getattr(self, name)
                            for name in self.COUNTERS}
                kernels.begin_step()
                self._observe_step(policy, device, step, values, observations)
                if kernels.overflowed:  # a half past its range: the whole step again, in float32
                    for name, value in counters.items():
                        setattr(self, name, value)
                    self.luck[:, step] = 0.0
                    if self.moves:
                        self.move_luck[:, step] = 0.0
                    kernels.begin_step(exact=True)
                    self._observe_step(policy, device, step, values, observations)
                    kernels.begin_step()
                    self.exact_steps += 1
        if self.moves:
            # what the next env step's actions are sampled from (pufferlib.pytorch.sample_logits)
            self._policy = torch.softmax(logits.detach().double(), dim=1)

    # ------------------------------------------------------------ runtime.luck_async

    def _on(self, which: int) -> Any:
        """The context of the copy stream (0) or of the luck rows' compute stream (1)."""
        return contextlib.nullcontext() if self._streams is None else torch.cuda.stream(self._streams[which])

    def _submit(self, kernels: Any, device: torch.device, step: int) -> None:
        """Copy the last env step's outcome rows to the device and launch their forward on a
        stream of its own, without waiting for it: the engine plays on meanwhile. The rows
        stay on the device until :meth:`_settle` has read the forward's flag."""
        start = time.perf_counter()
        if device.type == "cuda" and self._streams is None:
            self._streams = (torch.cuda.Stream(device), torch.cuda.Stream(device))
        while self._pending and (len(self._pending) >= self.max_pending or self._done(self._pending[0])):
            self._settle(kernels)
        chance = self.env.vec.chance_rows()
        if not int(chance["event_env"].shape[0]):
            self.gather_s += time.perf_counter() - start
            return
        # views, valid until the next env step: the small ones are copied here
        item = {name: np.array(chance[name]) for name in ("event_env", "event_kind", "event", "actual", "probability",
                                                          "observer", "winner")}
        item.update(step=step, rows=None, event=None, chance_event=item["event"])
        live = np.flatnonzero(item["observer"] >= 0)
        if live.size:
            with warnings.catch_warnings():  # a read-only view, only read
                warnings.simplefilter("ignore", UserWarning)
                host = torch.from_numpy(chance["observations"])
            with self._on(0):
                # a copy of its own even on the CPU: the engine writes over its rows at the next step
                rows = host.to(device, copy=True)
                index = None if live.size == item["observer"].size else torch.from_numpy(live).to(device)
            with self._on(1):
                if self._streams is not None:
                    self._streams[1].wait_stream(self._streams[0])
                    rows.record_stream(self._streams[1])
                    if index is not None:
                        index.record_stream(self._streams[1])
                if index is not None:
                    rows = rows.index_select(0, index)
                kernels.begin_step()
                item["rows"] = rows
                item["out"] = self._launch(kernels, rows)
                if self._streams is not None:
                    item["event"] = self._streams[1].record_event()
        self._pending.append(item)
        self.forward_s += time.perf_counter() - start

    def _launch(self, kernels: Any, rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """[N, 2 P] values and seats present of the rows, and [flag, rows with a single legal action]."""
        model = kernels.model
        lo, hi = model.mask_offset, model.mask_offset + model.num_actions
        parts, flags = [], []
        for at in range(0, rows.shape[0], self.chunk):
            obs = rows[at: at + self.chunk]
            values, present, flag = kernels.launch(obs)
            parts.append(torch.cat((values.float(), present.float()), dim=1))
            flags.append(flag.reshape(()).long())
        flag = flags[0]
        for other in flags[1:]:
            flag = flag | other
        single = (rows[:, lo:hi].sum(dim=1) == 1).sum()
        return torch.cat(parts), torch.stack((flag, single))

    @staticmethod
    def _done(item: dict[str, Any]) -> bool:
        return item["event"] is None or item["event"].query()

    def _settle(self, kernels: Any) -> None:
        """Store the luck of the oldest step handed over: wait for its forward, value the step
        again in float32 if a half overflowed."""
        item = self._pending.popleft()
        observer, winner = item["observer"], item["winner"]
        rows = int(observer.shape[0])
        values = np.zeros((rows, self.max_players), dtype=np.float64)
        won = np.flatnonzero((observer < 0) & (winner >= 0))
        values[won, winner[won]] = 1.0
        live = np.flatnonzero(observer >= 0)
        single = 0
        if live.size:
            if item["event"] is not None:
                item["event"].synchronize()
            with self._on(1):
                flag, single = item["out"][1].tolist()
                if flag & 2 and kernels.kernels != "fused":
                    self.exact_steps += 1
                    kernels.begin_step(exact=True)
                    item["out"] = self._launch(kernels, item["rows"])
                    kernels.begin_step()
                    flag, single = item["out"][1].tolist()
                if flag & 1:
                    raise RuntimeError("train.luck_kernels: a luck row's board has a node with more than three "
                                       "neighbours, edges or tiles, which the fused kernels cannot hold (use "
                                       "train.luck_kernels: torch)")
                if flag & 2:
                    raise RuntimeError("train.luck_kernels: the float32 kernels' values are not finite")
                out = item["out"][0].cpu().numpy()
            values[live] = seat_values(out[:, : self.max_players], out[:, self.max_players:], observer[live])
        events = int(item["event_env"].shape[0])
        luck = event_luck(values, item["probability"], item["chance_event"], item["actual"], events)
        self.luck[:, item["step"]] = row_luck(luck, item["event_env"], self.num_envs)
        self.rows += rows
        self.events += np.bincount(item["event_kind"], minlength=len(KINDS))
        self.single_action += int(single)
        self.live_rows += int(live.size)
        self.valued_rows += int(live.size)
        self.distinct_rows += int(live.size)
        self.ended += rows - int(live.size)

    def finish(self, policy: Any) -> None:
        """The end of a rollout: wait for the luck rows still on the device and store their luck.
        Nothing to do without ``background``."""
        start = time.perf_counter()
        while self._pending:
            self._settle(policy.luck_kernels)
        if self.background:
            self.forward_s += time.perf_counter() - start

    def _observe_step(self, policy: Any, device: torch.device, step: int, values: torch.Tensor | None,
                      observations: torch.Tensor | None) -> None:
        means = self._observe_chance(policy, device, step)
        if self.moves:
            self._observe_moves(policy, device, step, means, values, observations)

    def _position_values(self, policy: Any, device: torch.device, rows: Any) -> tuple[np.ndarray, int, int]:
        """counted: the per-seat values of engine rows (``chance_rows()`` / ``move_rows()``),
        their live rows and those with a single legal action."""
        if not self.dedup:
            critic = _Hashed(policy) if self.count_duplicates else policy
            values, live, single = position_values(critic, device, rows["observations"], rows["observer"],
                                                   rows["winner"], self.max_players, self.chunk)
            self.valued_rows += live
            self.distinct_rows += critic.distinct() if self.count_duplicates else live
            return values, live, single
        values, live, single, valued = distinct_position_values(
            policy, device, rows["observations"], rows["observer"], rows["winner"], self.max_players, self.chunk)
        self.valued_rows += valued
        self.distinct_rows += valued
        return values, live, single

    def _decision_values(self, policy: Any, observations: torch.Tensor, envs: np.ndarray) -> np.ndarray:
        """own_values: the per-seat values [len(envs), P] of this step's decision in each of
        ``envs``, from its acting row valued by the luck evaluator (``policy.outcome_values``)."""
        players = self.max_players
        if observations.shape[0] != self.num_envs * players:
            raise ValueError("the step's observations are every row of the rollout")
        model = policy.model
        distinct, back = np.unique(envs, return_inverse=True)
        index = torch.from_numpy(distinct.astype(np.int64)).to(observations.device)
        acting = (observations[:, model.mask_offset + model.noop] == 0).reshape(self.num_envs, players)[index]
        if not bool((acting.sum(dim=1) == 1).all()):
            raise RuntimeError("an action recorded as leading straight to this step's decision, in an env "
                               "without exactly one acting row")
        seat = acting.int().argmax(dim=1)
        rows = index * players + seat
        probs, present = [], []
        for at in range(0, rows.numel(), self.chunk):
            p, here = policy.outcome_values(observations[rows[at: at + self.chunk]])
            probs.append(p.cpu().numpy())
            present.append(here.cpu().numpy())
        self.decision_rows += int(rows.numel())
        self.valued_rows += int(rows.numel())
        self.distinct_rows += int(rows.numel())  # one row per env: no two alike
        values = seat_values(np.concatenate(probs), np.concatenate(present), seat.cpu().numpy().astype(np.int64))
        return values[back]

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
        if self.counted:
            values, live, single = self._position_values(policy, device, chance)
        else:
            values, live, single = position_values(policy, device, chance["observations"], observer,
                                                   chance["winner"], self.max_players, self.chunk)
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
                       step_values: torch.Tensor | None, observations: torch.Tensor | None = None) -> None:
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
        alt_move, source = moved["alt_move"], moved["alt_source"]
        alt_env = moved["move_env"][alt_move]
        decision = np.flatnonzero(source == -2)  # the action played led straight to this step's decision
        decided = None
        if self.counted:
            values, live, _ = self._position_values(policy, device, moved)
            self.move_live_rows += live
            if self.own_values and decision.size:  # that decision, by the evaluator of the other afterstates
                decided = self._decision_values(policy, observations, alt_env[decision])
        else:
            values, _, _ = position_values(policy, device, moved["observations"], moved["observer"],
                                           moved["winner"], self.max_players, self.chunk)
        spent = time.perf_counter() - start
        self.forward_s += spent
        self.move_forward_s += spent

        start = time.perf_counter()
        afterstate = np.zeros((alt_move.shape[0], self.max_players), dtype=np.float64)
        np.add.at(afterstate, moved["alternative"], values * moved["probability"][:, None])
        node = np.flatnonzero(source >= 0)  # the action played led to a recorded chance event: its mean
        if node.size:
            afterstate[node] = event_means[source[node]]
        if decided is not None:
            afterstate[decision] = decided
        elif decision.size:  # ... or straight to this step's decision: its stored values
            if self.own_values:
                raise RuntimeError("own_values: a decision's afterstate without the luck evaluator's value")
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
        if self.counted:
            live = self.live_rows + self.move_live_rows + self.decision_rows
            out.update({"valued_rows_per_decision": self.valued_rows / decisions,
                        "exact_steps": float(self.exact_steps)})
            if self.dedup or self.count_duplicates:
                out["duplicate_share"] = 1.0 - self.distinct_rows / live if live else 0.0
        self._reset_stats()
        return out

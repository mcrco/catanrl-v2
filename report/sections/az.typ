#import "../macros.typ": *

= AlphaZero <sec:az>

Marco's note on the idea: "currently agreement is really high, doesn't seem to yield many gains". The loop (`train.algo: alphazero`) warm-starts from a PPO checkpoint, self-plays through the batched search with Gumbel roots and trains on a replay buffer of (position, visit-count policy, per-seat outcome).

Marco's rule: judge a run inside the search, with MCTS(new) and MCTS(old) each playing the raw start on the same games, paired by McNemar's test, not by raw head to head (@exp:az-e8-search). No run has beaten its start: the raw policy always got worse, and inside the search the trained networks played the same (e8) or worse (the soft run), most likely because of the targets' shape.

== First runs and cost

=== 30-minute sanity run from a weak PPO net #chip("done") <exp:az-from-ppo>
#meta(
  dates: "2026-10-14",
  owner: "marco",
  config: "configs/experiments/az-from-ppo.yaml",
  wandb: (),
  records: (),
)
#tldr[A first end-to-end test from a weak 40-minute PPO net (57.8% vs F): fitting noisy 64-sim targets, its raw policy fell to 18.5% vs F. It says nothing about strong nets or bigger searches.]

*Question.* Does the loop run, and does a weak net learn from 64-sim search?

#lead[Setup.]
- 30 minutes (25 iterations) of `az-from-ppo`'s AlphaZero stage from a 40-minute PPO sanity net, not `puffer-graph2`, in a since-deleted scratch directory (no records, no W&B).
- Oracle search (`dets: 0`); Gumbel targets at 64 sims on a quarter of moves, 16 on the rest; pure self-play; learning rate 5e-5; no head to head against the start.

#lead[Result.]
#figure(
  btable(
    columns: (1fr, auto, auto),
    align: (left, right, right),
    header: ([Player], [Score vs F], [Games]),
    [Start, raw policy], [57.8], [],
    [Start, 64-sim search], [63.5], [100],
    [Trained raw policy, three successive checkpoints], [46.6 → 24.4 → 18.5], [600 each],
  ),
  caption: [`az-from-ppo`'s AlphaZero stage against F. No records survive, so no intervals.],
)

#lead[Reading.]
- *Noisy targets.* With Q min-max rescaled over the root's moves, a near-single-visit Q gap swings a target by \~6.5 logits; two search seeds agree on the top move 87% of the time (60% on discards).
- *It fit the noise:* entropy rose from 0.42 to 0.82 until the argmax drifted to end-turn; knight-before-roll fell from 0.90 to 0.27.
- A small bug (the Gumbel temperature-0 finalist, fixed in cppanatron `5d9dda9`) does not touch the targets.
- v1 never trained above 512 sims; its EX-1d, distilling an 8 × 64-sim search, did not move an 87% network (+1.3 vs F, 50.6% head to head, both null).

#repro(```sh
# PPO stage (50M steps), then 300 AlphaZero iterations; the original ran only 25,
# from a 40-minute PPO net
catanrl run configs/experiments/az-from-ppo.yaml
```)

=== Self-play cost study (CPU) #chip("done") <exp:az-cost>
#meta(
  dates: "2026-10-21",
  owner: "assistant",
  wandb: (),
  records: (),
)
#tldr[On CPU, only an eval cache across one self-play step would make self-play cheaper (31–46% fewer network forwards). A config-only first run at 1024-sim targets costs \~13–22 GPU hours for 60 iterations.]

*Question.* What makes self-play expensive, and what would a first run cost?

*Setup.* CPU self-play searches in 2p and 4p; 2p under the engine's default rules (10 VP, discard above 7), not `base-2p`'s (15 VP, discard above 9).

#lead[Result.]
#figure(
  btable(
    columns: (auto, 1fr),
    align: (left, left),
    header: ([Lever], [Effect on self-play]),
    [Tree reuse, as built], [Survives 43% (2p) to 53% (4p) of moves, but `advance` resets the budget: no leaves saved.],
    [Engine top-up budget \ #sub[search only sims − kept visits]], [15–20% fewer leaves; kept visits are worth about their count, so reuse cannot halve the budget.],
    [Transpositions], [Nothing: they fight reuse (restarting the new root's shared children); off.],
    [Eval cache across one \ self-play step], [31–46% fewer forwards; hashing must move into the engine.],
  ),
  caption: [CPU measurements of self-play search.],
)
A 1024-sim move costs \~1,000 leaf rows and \~80 ms of engine CPU; the run estimate assumes 1024-sim Gumbel targets on every move, 512 games, from `puffer-graph2/public`.

*Reading.* The eval cache is the real lever, and it needs engine work. Marco chose to go straight to 2048 sims and do engine work only after a positive result (@exp:az-2p-2048).

#repro(```sh
# Not reproducible: one-off CPU measurements; no script for them is in the repo
```)

== The 2p specialist at 2048-sim targets

=== Self-play from the 2p specialist: `az-2p-2048` #chip("stopped") <exp:az-2p-2048>
#meta(
  dates: "2026-10-21 15:40–18:53",
  owner: "marco",
  config: "configs/experiments/az-2p-2048.yaml",
  wandb: (("az-2p-2048-main-7e569a67", "az-2p-2048/main"),),
  records: ("e34b2057", "fa218f06", "14f41aa1"),
)
#tldr[Marco's pick: the best 2p network into self-play with 2048-sim targets on every move. Its raw policy lost to its start (48.0 and 48.2 head to head), and the stop rule ended the run at e8. Likely cause: Gumbel's target puts ≥ 0.99 on one move in most decisions, whatever the real gap.]

*Question.* Do 2048-sim targets improve an already strong network (95% vs F)?

#lead[Setup.]
- Start `puffer-graph2/public@e3600` (actor and critic), `base-2p`, 512 games in flight; fair Gumbel search on every move (`dets: 1`, m = 16).
- 30 iterations × 16,384 targets planned, learning rate 5e-5: \~12 h (iteration 1 took 24 min at 23.6k leaves/s).
- Every 2 iterations the raw policy plays its start on `select-2p-2k`; search finals only if positive. Stop rule: two heads to head ≤ 48.5 in a row.
- Logging-only monitors: out-of-sample value loss, how often the search overrules the argmax, and drift on a fixed 4,096-position probe.
- A CPU probe (`base-2p`) came first: 2048-sim targets cut the prior's total-variation distance to an 8192-sim reference from 0.295 to 0.197 (noise floor 0.179) and change the top move at 20% of positions, barely better than 1024 sims (−0.016 #ci[−0.034][0.001]). Robber moves and hidden opponent VP cards stay noisy.

*Result.* Stopped at e8 (3.2 h); best stayed e0, so no finals.
#figure(
  btable(
    columns: (1fr, auto, auto, auto),
    align: (left, right, right, left),
    header: ([Raw policy vs its start], [Score], [Games], [Record]),
    [e0 (the same weights)], [50.0 #ci[48.5][51.5]], [4,000], [`e34b2057`],
    [e6], [*48.0* #ci[46.5][49.5]], [4,000], [`fa218f06`],
    [e8], [*48.2* #ci[46.7][49.7]], [4,000], [`14f41aa1`],
  ),
  caption: [`az-2p-2048`'s selects on `select-2p-2k`. e2 and e4 equal e0: the first update came in iteration 5.],
)
From e0 to e8 entropy rose from 0.088 to 0.125, the search overruled the argmax more often instead of less (0.18 → 0.23), and knight-before-roll on the probe fell from 0.53 to 0.43.

*Reading.* The sanity run's failure, slower:
- *Not the critic.* Its value loss rose from 0.20 to 0.54 only because longer games finish later; on the same rows the start scores 0.375 / 0.508 / 0.387 (iterations 6–8) and the trained net 0.359 / 0.538 / 0.402.
- *The targets, as far as one look can say.* Gumbel's σ(Q) = (50 + max visits) · 0.1 · Q, with Q min-max rescaled to [0, 1] over the root's moves, gives a \~100-logit spread at 2048 sims whatever the win-probability gap. So ≥ 0.99 landed on one move in all 16,153 two-move decisions in the replay (mostly knight or roll) and in 81% of those with more than eight legal moves. On knight-or-roll, where the start was ≥ 90% sure 98% of the time, the targets overruled its argmax 21% of the time and played the knight 44% of the time (start: 53%): the drift the network learned.
- *Not the moves.* The same search over the start's weights beats the raw policy 62.4% (`831eea84`, @exp:az-e8-search), far above PUCT (54.9% at 1,024 sims, 55.2% at 4,096; @sec:search).

#repro(```sh
catanrl run configs/experiments/az-2p-2048.yaml
```)

=== e8 judged inside the search #chip("done") <exp:az-e8-search>
#meta(
  dates: "2026-10-21 18:56 – 2026-10-22 02:59",
  owner: "marco",
  config: "configs/experiments/gumbel-edge-2p-e8.yaml",
  wandb: (("gumbel-edge-2p-main-efda50ac", "gumbel-edge-2p, eval only"), ("gumbel-edge-2p-e8-main-6e1d1ef0", "gumbel-edge-2p-e8, eval only")),
  records: ("831eea84", "c4ea7b52"),
)
#tldr[Marco's test, inside the search: in the same 2048-sim search against the raw start, e8 scores 61.8% and the start's weights 62.4%: −0.6 pp paired, no difference.]

*Question.* Does e8 search better than its start despite its worse raw policy?

*Setup.* A 2048-sim Gumbel search (`dets: 1`, m = 16, `c_puct` 0.75) with e0 or e8 inside, each against the raw start `puffer-graph2/public@e3600` on the same 1,000 games (first 500 boards of `heldout-2p`, both seat orders); McNemar via `tools/search_probe.py --pair`.

#lead[Result.]
#figure(
  btable(
    columns: (1fr, auto, auto),
    align: (left, right, left),
    header: ([Network inside the search], [Score vs the raw start], [Record]),
    [Start (e0)], [62.4 #ci[59.4][65.3]], [`831eea84`],
    [e8 of `az-2p-2048`], [61.8 #ci[58.7][64.8]], [`c4ea7b52`],
    mid,
    [e8 − e0, paired], [*−0.6 pp* #ci[−3.7][2.5]], [McNemar p = 0.75],
  ),
  caption: [2048-sim Gumbel search against the raw start on `heldout-2p` (1,000 games).],
)
124 games were won only by e8, 130 only by e0.

*Reading.* Stopping at e8 cost nothing, by luck. Only a quarter of the pairs differ, so pairing roughly halves the interval of two independent rows. This paired test is the template for every later AlphaZero run and the critic refit (@sec:critic).

#repro(```sh
# The e8 row's YAML names runs/az-2p-2048/main/checkpoints/e000008.pt by absolute path
catanrl run configs/experiments/gumbel-edge-2p.yaml      # Start's weights in the search: 831eea84
catanrl run configs/experiments/gumbel-edge-2p-e8.yaml   # e8 in the search: c4ea7b52
uv run python tools/search_probe.py --pair c4ea7b5234eb6a50 831eea84f04c89d8
```)

== Softer targets

=== Softer targets through a tempered prior: `az-2p-2048-soft` #chip("stopped") <exp:az-soft>
#meta(
  dates: "2026-10-22 15:49 – 2026-10-23 01:57",
  owner: "marco",
  config: "configs/experiments/az-2p-2048-soft.yaml",
  wandb: (("az-2p-2048-soft-main-8105fbb1", "az-2p-2048-soft/main"),),
  records: ("856a0421", "ae5a4000", "f016fee8", "8906dcf7"),
)
#tldr[Marco's next step: softer targets, same loop and search. Tempering the prior inside the target, best on CPU, flattened the network: its search fell from 57.4% to 46.7% against the raw start by e15, and Marco stopped the run. The prior temperature (Claude's proposal) is the likely culprit.]

*Question.* Do softer targets give a better search network?

*Setup.* The trainer rebuilds Gumbel's improved policy from each search's visits, Q and root outputs (`train.policy_target: gumbel`); at the engine's constants it matches the engine's target to \~3e-8.

The softening was picked on a CPU probe (600 positions of the start's `base-2p` self-play, two 2048-sim searches each, scored by −log of the target's mass on an 8192-sim search's move). A gentler σ alone softens nothing: the prior is one-hot (a median gap of 47 nats between its top two logits on knight-or-roll). Tempering it does: softmax(logits / 10 + (50 + max visits) · 0.15 · Q), Q unrescaled (Claude's proposal, approved by Marco).
#figure(
  btable(
    columns: (1fr, auto, auto, auto, auto),
    align: (left, right, right, right, right),
    header: ([Target], [Score vs engine \ (nats)], [Agrees with \ 8192-sim move], [Entropy], [≥ 0.99 on \ one move]),
    [Engine \ #sub[σ on rescaled Q, `c_scale` 0.1]], [], [81.4%], [0.05], [87%],
    [Best σ-only setting], [−0.10 #ci[−0.24][0.03]], [], [], [],
    [Tempered prior \ #sub[logits / 10, `c_scale` 0.15, Q unrescaled]], [*−1.12* #ci[−1.39][−0.86]], [80.5%], [0.64], [22%],
  ),
  caption: [CPU probe, 600 positions. Score relative to the engine's target; lower is better.],
)
That is calibration, not better moves: two 8192-sim searches agree on only 86% of moves, and the softer target's expected regret is slightly worse (+0.05 #ci[0.01][0.08] win points).

Otherwise as `az-2p-2048`, judged in the search as Marco asked:
- Every 5th iteration the checkpoint, in a 512-sim Gumbel search, plays the raw start on `select-2p-500`, paired with e0.
- Planned finals: best and last checkpoints in the 2048-sim search on `831eea84`'s games, paired with it (Holm over the two).
- Stop only on collapse: two selects in a row more than 4 pp below e0 (about 2.5 paired SDs). Planned cost \~19 h, then 4–8 h of finals.

#lead[Result.]
#figure(
  btable(
    columns: (auto, auto, auto, auto, auto, auto),
    align: (left, right, right, right, right, left),
    header: ([Checkpoint], [Score vs \ raw start], [Paired \ vs e0], [Won only by \ e0 / eN], [McNemar p], [Record]),
    [e0], [57.4 #ci[54.3][60.4]], [], [], [], [`856a0421`],
    [e5], [56.0 #ci[52.9][59.0]], [−1.4 pp], [129 / 115], [0.41], [`ae5a4000`],
    [e10], [53.8 #ci[50.7][56.9]], [−3.6 pp], [158 / 122], [0.036], [`f016fee8`],
    [e15], [*46.7* #ci[43.6][49.8]], [*−10.7 pp*], [225 / 118], [< 10⁻⁶], [`8906dcf7`],
  ),
  caption: [`az-2p-2048-soft`'s selects: 512-sim search against the raw start on `select-2p-500`.],
)
By e13 entropy was 0.68 (start 0.09), probe agreement with the start's argmax 72%, and search overrules 41% (start 18%); at e15 entropy was 0.92 and search depth 8.2 (start 11). The collapse rule also needed e20; Marco stopped the run after e15 ("it is sucking balls"), so no finals.

*Reading.* The softer target flattened the prior faster than the search's Q could replace what it knew. Canopy never tempers the policy its search reads (@exp:az-canopy-diff).

#repro(```sh
catanrl run configs/experiments/az-2p-2048-soft.yaml   # Marco stopped it by hand after the e15 select
uv run python tools/search_probe.py --pair 8906dcf7adfc1c96 856a0421185ce86f   # e15 vs e0, paired
```)

== What next

=== What Canopy did, and where we diverge #chip("done") <exp:az-canopy-diff>
#meta(
  dates: "2026-10-23",
  owner: "marco",
  wandb: (),
  records: (),
)
#tldr[Marco asked how Canopy trained its AlphaZero network: from scratch, with a recipe close to ours, but no published win rates and no evidence it helps a strong network. Likeliest causes of our failures: the target's Q scaling and the soft run's prior temperature.]

*Question.* Which differences from Canopy could explain our two failed runs?

*Setup.* cullback/canopy's code and history, checked against source, plus one measurement on the probe of @exp:az-soft.

#lead[Result.]
#figure(
  btable(
    columns: (auto, 1fr, 1fr),
    align: (left, left, left),
    header: ([], [Canopy], [Ours (`az-2p-2048`)]),
    [Start], [2.4M-parameter nexus-v3 net, likely from random weights], [`puffer-graph2/public@e3600`, 95% vs F],
    [Rules], [1v1 Colonist (balanced dice, friendly robber)], [`base-2p`],
    [Search], [Gumbel, m = 6; 1,600 sims on a quarter of moves, 64-sim value-only on the rest; improved-policy interior], [Gumbel, m = 16; 2,048 sims on every move],
    [Hidden cards], [Opponent's dev cards resampled every simulation], [One tracker world per search],
    [Q in the target], [Divided by the span of values the search saw, `c_scale` 1], [Min-max rescaled over the root's moves, `c_scale` 0.1],
    [Softening], [Soft-policy side output (π^(1/4), weight 8) the search never reads], [None; `az-2p-2048-soft` tempers the prior inside the target],
    [Value], [Win/draw/loss outcome blended toward the search's Q (to 85% over 60 iterations)], [Per-seat outcome],
    [Replay, \ optimizer], [500k positions; AdamW 5e-4 → 1e-4], [400k positions; 5e-5, a fresh optimizer on a Muon-trained net],
    [Length], [\~315 iterations (\~47M positions, inferred from checkpoint name)], [8 and 15 iterations],
  ),
  caption: [Canopy's AlphaZero recipe next to ours.],
)
Canopy publishes no win rates, Elo or opponents, only a README line ("we believe ... the strongest public 1v1 catan agent"); v1's graph checkpoints scored 23–33% against it at 64 sims (48 games each). The divergences that likely matter:
+ *Q scaling.* Our rescaling turns any Q lead on a two-move decision into a \~107-logit lead; Canopy's keeps near-ties near. On the probe a Canopy-shaped target (unrescaled Q, `c_scale` 1, no temperature) overrules the start on knight-or-roll 2.2% of the time (engine: 18.9%) with the same agreement with the 8192-sim move (88.1 vs 87.8%) and entropy 0.08; the −log score missed this.
+ *Prior temperature.* Canopy softens only through a separate output; our temperature flattened the soft run.
+ *The start.* Canopy's targets were always far better than its prior; from 95% the search's gain is near its noise, and the hand-off also switches the critic's objective and the optimizer.
+ *Hidden cards.* One world per search vs per-simulation resampling.

*Reading.* v1's run of Canopy's PUCT recipe raised a 55%-vs-F graph net to 70.5% raw vs F in 10 iterations, never from ≥ 90%. Divergences 1 and 4 are the candidate next runs (@exp:az-followups).

#repro(```sh
# Not reproducible: a code reading of cullback/canopy plus the CPU probe, whose script is not in the repo
```)

=== Follow-ups not run #chip("todo") <exp:az-followups>
#meta(
  owner: "assistant",
  wandb: (),
  records: (),
)
#tldr[All Claude's suggestions. Marco moved AlphaZero to the bottom of the queue on 2026-10-24: Canopy loses to our PPO-plus-search bot, so PPO into search is the path.]

#lead[Plan.]
- A Canopy-shaped target (divergence 1 of @exp:az-canopy-diff). Tested offline in @exp:az-gate: no effect inside the search.
- Per-simulation world resampling (divergence 4). (Claude's suggestion, not queued)
- An offline distillation gate: fits to one fixed set of search targets, as a cheap test of whether there is anything to distill. Done as @exp:az-gate (approved by Marco on 2026-11-09): null for all three targets, the control included.
- Cheaper self-play: the engine top-up budget and eval cache (@exp:az-cost). (Claude's suggestion, not queued)
- The warm-start critic is discounted V-trace while AlphaZero trains undiscounted win/loss, so the value head drifts; the critic refit (@sec:critic) measures that.

`az-2p-2048`'s search finals (`configs/experiments/az-2p-2048-search.yaml`: best and init in the 2048-sim search) were never played.

== The offline distillation gate

=== Fit fr3 once to fixed 2048-sim searches: `az-gate-2p` #chip("done") <exp:az-gate>
#meta(
  dates: "2026-11-10 08:14 – 13:32",
  owner: "marco",
  config: "configs/experiments/az-gate-2p.yaml",
  wandb: (("az-gate-2p-positions-b6aa1044", "positions"), ("az-gate-2p-engine-f61f6a78", "engine"), ("az-gate-2p-canopy-dc666ac0", "canopy"), ("az-gate-2p-canopy-anchor-f6be5e75", "canopy-anchor")),
  records: ("3a55789c", "41389abf", "5757cfc6", "ec88ecb4", "b407cba0", "c6027c5d", "08b96b96"),
)
#tldr[Claude's design, approved by Marco on 2026-11-09. Search 102,400 of fr3’s own positions once with `az-2p-2048`’s search, fit fr3 to three target shapes at `az-2p-2048`’s e6 dose, and judge each fit inside the search against fr3’s own search on the same 2,000 games. Null: inside the search the three fits score −0.15, −0.25 and −0.65 pp against fr3 (each ±2.3 pp). The control did not lose either, so at this dose the gate cannot see what broke `az-2p-2048`. Neither could the search harness for `az-2p-2048`'s own e8 (@exp:az-e8-search). By the rule fixed before launch, no full AlphaZero loop follows.]

*Question.* Do 2048-sim search targets hold anything that makes fr3 a better search network, and which target shape keeps the network intact?

#lead[Setup.]
- *Start.* fr3 (`2p-graph-s-3`, `ppo-2p-fr3/full@e4350`): `graph-s` with one shared trunk, `full` observation level, trained on `base-2p-fr`.
- *Positions.* 5,120 games of fr3’s raw self-play (moves sampled as PPO samples them) on its own 4,096 training boards. From each game, 20 decisions drawn uniformly from those with more than one legal move: 102,400 positions. 512 games (10%) are held out for validation.
- *Search.* Each position is searched once with `az-2p-2048`’s search (Gumbel root, 2,048 sims, m = 16, `c_puct` 0.75) on the true game (`dets: 0`): fr3 reads the true state, so its targets should be about it. The dataset keeps everything needed to rebuild a target offline (fr3’s root logits and values, visits, Q, the engine's own target), with its sha256.
- *Targets.* Three fits, each from fr3:
  - `engine`: the engine's Gumbel target (Q min-max rescaled, `c_scale` 0.1), which `az-2p-2048` trained on. The control: it should reproduce that run's drop.
  - `canopy`: Q unrescaled, `c_scale` 1, no prior temperature. The Canopy-shaped target of the CPU probe (@exp:az-canopy-diff).
  - `canopy-anchor`: half `canopy`, half fr3’s own policy, i.e. a KL anchor to the start.
- *Fit.* Cross-entropy to the target, plus a BCE that holds the value head at fr3’s own win probabilities (the trunk is shared). AdamW at `az-2p-2048`’s settings (lr 5e-5, minibatches of 512). Every target gets 128 updates, `az-2p-2048`’s dose at its e6 select (learning had run twice by then, 64 updates each): 0.71 passes over the training positions. W&B logs held-out cross-entropy, KL from fr3, entropy, argmax agreement with fr3 and with the target, and value drift.
- *Finals.* `heldout-2p-fr`’s first 1,000 boards in both seat orders, 2,000 games a row, the same games in every row:
  - search harness (Marco's rule): each fit inside a 512-sim Gumbel search (`dets=1`, m = 16, fused kernels) against fr3’s fair raw bot (`BELIEF:worlds=16`), and fr3 itself in the same search as the baseline;
  - raw screen (secondary): each fit as `BELIEF:worlds=16` against fr3.

#lead[Decision rule.] Each target's harness row against the baseline, paired by McNemar's test over the shared games, Holm at 0.05 over the three targets.
- A clear loss: that target breaks the net. `engine` should lose; if it doesn't, the gate cannot see what broke `az-2p-2048`.
- A clear win: run the full AlphaZero loop with that target.
- Otherwise no effect of about 3.5 pp or more. About a quarter of paired games split (@exp:az-e8-search), so 2,000 games give a paired SE of about 1.1 pp.
The raw screen is read alongside the harness, never alone.

#lead[Result.]
#figure(
  btable(
    columns: (1fr, auto, auto, auto),
    align: (left, right, right, right),
    header: ([Network inside the search], [Score vs fr3's fair raw bot], [Paired vs fr3 inside], [Raw: `BELIEF` vs fr3's]),
    [fr3 (the baseline) \ #sub[`3a55789c`]], [55.60 #ci[53.41][57.76]], [–], [–],
    [`engine`, the control \ #sub[`41389abf`, raw `b407cba0`]], [55.45 #ci[53.26][57.62]], [−0.15 #ci[−2.49][2.19] \ #sub[284/287, p = 0.93]], [49.45 #ci[47.26][51.64]],
    [`canopy` \ #sub[`5757cfc6`, raw `c6027c5d`]], [55.35 #ci[53.16][57.52]], [−0.25 #ci[−2.48][1.98] \ #sub[256/261, p = 0.86]], [50.80 #ci[48.61][52.99]],
    [`canopy-anchor` \ #sub[`ec88ecb4`, raw `08b96b96`]], [54.95 #ci[52.76][57.12]], [−0.65 #ci[−2.78][1.48] \ #sub[229/242, p = 0.58]], [50.90 #ci[48.71][53.09]],
  ),
  caption: [`heldout-2p-fr`'s first 1,000 boards in both seat orders, 2,000 games a row, the same games in every row. The search is 512-sim Gumbel (`dets=1`, m = 16, fused kernels). "Paired" counts games won only by the fit / only by the baseline (McNemar).],
)
- *Rule.* No target is a clear loss or a clear win (smallest p 0.58; Holm needs 0.017). Between 24% and 29% of the paired games split, so the paired 95% intervals are about ±2.3 pp.
- *Raw screen.* No fit is clearly off fr3 as a fair raw bot. `engine`'s 49.45 fits either no change or `az-2p-2048`'s 48.0 at e6. Paired with each other, `engine` trails `canopy` by 1.35 pp (p = 0.27) and `canopy-anchor` by 1.45 pp (p = 0.24).

#lead[What the fits did.] On the 512 held-out games, after the 128 updates:
- *Targets.* `engine`'s target overrules fr3's argmax at 13.8% of positions, `canopy`'s at 6.2% and `canopy-anchor`'s at 3.5%. Each puts ≥ 0.99 on one move at 92%, 90% and 85% of positions.
- *Movement.* KL from fr3 is 0.24, 0.030 and 0.015. Argmax agreement with fr3 is 94.8, 98.2 and 98.8%. `engine` moved most on dev-card decisions (KL 0.48, mostly knight or roll), least on the robber (0.03).
- *Not toward the target's moves.* Argmax agreement with the target fell slightly (86.4 → 85.1%, 93.9 → 93.6%, 96.6 → 96.5%), though the cross-entropy to it fell (3.20 → 2.48 for `engine`). The changed argmaxes mostly did not land on the moves the search preferred.
- *Value held.* Mean value drift was 0.004 or less.

#lead[Reading.]
- At `az-2p-2048`'s e6 dose, `engine`'s target changed about 1 in 20 of fr3's argmaxes, and the 512-sim search absorbed it: no change of 2.5 pp or more either way. The search harness did not see `az-2p-2048`'s damage either (e8 −0.6 pp, @exp:az-e8-search), so the gate's blind spot is the harness's, not the fits'.
- With no clear win, the rule gives no full AlphaZero loop with any of these targets.
- Cost: 5.3 h. Collection 1.5 h (204M leaf evaluations at 38k a second, 1.08 GB dataset, sha256 `95d4c7c4`); fits under a minute; each harness row with its raw row about 55 min.

#lead[Cost, as planned.] About 7–8 h of GPU with the card alone: 1.8–2.5 h of searching (210M leaf evaluations; `az-2p-2048` ran 23.6k a second), a minute per fit, about 1.15 h per harness row (from `search-depth-2p`’s cells; 4.6 h for four) and about 5 minutes per raw row. A CPU smoke of the whole pipeline passed; a 10-minute GPU smoke comes first.

#repro(```sh
catanrl run configs/experiments/az-gate-2p.yaml   # positions (then the baseline row), engine, canopy, canopy-anchor
uv run python tools/search_probe.py --pair <a fit's harness record> <the baseline record>
```)

== KataGo's way of spending compute

=== Self-play from fr3 at KataGo's visit counts: `az-2p-kata` #chip("done") <exp:az-kata>
#meta(
  dates: "2026-11-11 05:59 – 2026-11-12 15:27",
  owner: "marco",
  config: "configs/experiments/az-2p-kata.yaml",
  wandb: (("az-2p-kata-main-2e3b1866", "az-2p-kata/main"),),
  records: ("e917f9bb", "809619df", "aa1df609", "efdaab77", "8e47f012", "b7f9c1f4"),
)
#tldr[Marco's idea (2026-11-10): the earlier runs trained on 605 to 5,120 games where KataGo used 4.2M, so spend the compute KataGo's way, from fr3. Self-play now plays about 3,300 games an hour (`az-2p-2048`: 190). In a first smoke, five learning steps on the root's visit counts took the net inside the search from 52.7% to 27.0% against fr3's raw policy: fr3's policy is saturated, and the visits forced by Dirichlet noise sit 10 nats of KL from it. With those visits pruned from the target (Marco's choice) the same smoke holds, 52.7% to 55.1% on the same 256 games, at the same learning rate. The long run (300 iterations, 55,143 games) is the first AlphaZero run here that improves the search: on 2,000 held-out games against fr3's raw policy, the 1,024-sim search scores 57.7% with the trained net and 53.85% with fr3's (paired +3.85 pp, p = 0.003). On the select games the gain grew with training: +4.4, +4.8 and +6.2 pp at e100, e200 and e300. The value loss never moved, so the gain is the policy's. Not measured: deeper search, and the two searches head to head.]

*Question.* Does AlphaZero from fr3 improve it once the data scale is closer to KataGo's?

#lead[Setup.]
- *Start.* fr3 (`2p-graph-s-3`, `ppo-2p-fr3/full@e4350`), actor and critic, on `base-2p-fr` and its own 4,096 training boards.
- *Self-play.* 512 games in flight, PUCT roots (`c_puct` 0.75) on the true game (`dets: 0`). A quarter of the moves get 600 visits with Dirichlet noise at the root (α 0.3, weight 0.25) and are the only ones recorded. The rest get 100 visits without noise and are only played. Moves are sampled at temperature 1 falling to 0 over the first 30.
- *Target.* `policy_target: pruned`: the root's visit distribution without the visits the noise forced, and the game's outcome for the value head. The most visited move $c$ keeps its visits. With $S$ its PUCT score, another move $a$ keeps all its visits if $Q_a >= S$, and otherwise at most $ceil(c_"puct" P_a sqrt(T + 1) \/ (S - Q_a) - 1)$, where $P$ is the net's prior without noise and $T$ the root's visits; a move cut to one visit keeps none. The first smoke used the plain visit distribution (`engine`).
- *Learning.* An iteration is 64 steps (32,768 moves, about 8,200 recorded) and 64 updates of 512 rows: about 4 uses per position, KataGo's ratio. AdamW, learning rate 5e-5. Replay of 500,000 positions (1M did not fit this box's memory); learning starts at 50,000.
- *Trainer changes* (merged): a search sends up to 24 leaves per network round (4 in a fast search), so a step costs about 50 rounds, not 601; the forwards run on the fused kernels, rebuilt after every learning step and checked against the torch module.
- *Evals* (Marco's rule). Each checkpoint inside the deployed search (1,024 sims, `dets=1`, tree reuse, transpositions) against fr3's fair raw bot (`BELIEF:worlds=16`), 2,000 games a row (±2.2 pp). The start in the same search is the baseline.
- *Smokes* (2026-11-11, 00:18 – 01:24 and 04:41 – 05:45). The same config for 8 iterations with learning from 3,000 positions (iteration 3 on, five learning steps), a 256-game row before and after, W&B off, in a scratch directory: first with the visit-count target, then with the pruned one as the gate for the long run. Metrics and records are in `report/data/az-kata-smoke/` and `report/data/az-kata-gate/`.
- *Long run.* 300 iterations (16.7 h of self-play), a checkpoint every 25, a select at e0, e100, e200 and e300 (about 2 h each), then three final rows on `heldout-2p-fr`'s first 1,000 boards: best, last and the start, each in the search. About 31 h in all.

#lead[Result.]
#figure(
  btable(
    columns: (1fr, auto, auto),
    align: (left, right, right),
    header: ([Network inside the 1,024-sim search], [Score vs fr3's fair raw bot], [Wins of 256]),
    [fr3, the start (e0)], [52.7 #ci[46.6][58.8]], [135],
    [e8, visit-count target], [27.0 #ci[21.9][32.7]], [69],
    [e8, pruned target (the gate)], [55.1 #ci[49.0][61.1]], [141],
  ),
  caption: [The smokes' select rows: 128 boards in both seat orders, the same games in every row. Both smokes' e0 rows are the same 135 wins.],
)
- *Gate.* With the pruned target e8 scores 55.1% where the start scores 52.7% (6 more wins of 256, inside the noise), so the net holds and the long run follows. The pruning removes 15–18% of the root's visits. The pruned targets sit 0.2–0.7 nats of KL from the net (the raw visit counts 10–13) with 0.04–0.06 nats of entropy, and their top move differs from the net's at 0.5–1.5% of positions. After five learning steps the net agrees with fr3's top move at 97.3% of 4,096 probe positions (KL from fr3 0.04) and its entropy is still 0.04–0.05 nats.
- *Speed* (the same in both smokes). 199–203 s an iteration, 3 s of it learning and the kernel rebuild; 36,000–37,500 leaves a second (`az-2p-2048`: 23,600); about 180 games and 8,100 recorded positions an iteration once games finish, 3,300 games an hour.
- *Visit-count target: strength.* The start scores 52.7% and e8 27.0%: 26 points lost in 320 updates.
- *Visit-count target: what moved.* Against fr3's own policy, the visit targets of the first iteration have 0.59 nats of entropy where fr3 has 0.05, a KL of 10.0 nats, and a different top move at 0.9% of positions. After five learning steps the net's entropy is 0.5–0.6 nats, it agrees with fr3's top move at 65.8% of 4,096 probe positions (KL from fr3 1.47), and the search overrules it at 9.1% of positions. The policy loss fell from 12.2 to 2.8.
- *Visit-count target: why.* fr3's policy is saturated. On the probe positions with a choice, the top move has probability above 0.999997 at three quarters of them, the second move's median log-probability is −31 and the median other legal move's is −86. The noise makes the search visit such moves, the visits enter the target, and fitting them means moving logits by tens of nats through the shared trunk.
- *Eval cost.* A 256-game row took 17.0 min at 256 games in flight, so about 2 h for 2,000 games (an estimate from the row's finish times). The long run's four selects and three finals are about 14 h.
- *Memory.* The host's free memory fell from 22.2 to 14.6 GB in self-play and to 9.7 GB during the second row; the GPU held at most 2.9 of 8 GB. A full 1M replay is another 5.8 GB, copied once more at each checkpoint, so the run uses a 500,000-position replay. The gate smoke left at least 8.3 GB free; the long run is launched under a guard that stops it below 3 GB.

#lead[Reading.]
- The data scale is fixed: 17× the games per hour of `az-2p-2048`. The plain visit-count target was the problem. KataGo's nets learn from visit counts from their first game and never saturate; a PPO policy at 0.05 nats is far from any visit distribution a noisy root produces.
- Learning rate (Marco asked whether it is too high, and whether this is a collapse). It was a collapse and not a fit of a better policy: the visit targets' top move differs from fr3's at 0.9% of positions, and the net's top move changed at 34%. The gate answers the rest: at the same learning rate (5e-5, gradient norm clipped at 1.0) and the same value loss (0.32–0.38), the net holds once the target is pruned. The policy target caused the drop, not the step size or the value head.
- The first smoke learned from a small replay (3.3 uses per position by e8 against about 4 planned), but the targets in fresh self-play were as far from the net as the replayed ones (KL 1.8 and 2.1 at e8), so it was not overfitting.
- The pruned targets differ from fr3 at about 1% of positions, so the policy will learn slowly; whether 54,000 games move the net inside the search is what the long run measures (±2.2 pp a row).

#lead[Result: the long run.] 300 iterations in 24.8 h with the selects (launched from commit `c021778`): 55,143 games, 2.45M recorded positions. The finals took 6.3 h more.
#figure(
  btable(
    columns: (1fr, auto, auto, auto, auto),
    align: (left, right, right, right, right),
    header: ([Network inside the 1,024-sim search], [Score vs fr3's fair raw bot], [Wins of 2,000], [Paired vs the start], [p]),
    tgroup(5)[Finals: `heldout-2p-fr`, first 1,000 boards],
    [fr3, the start], [53.85 #ci[51.7][56.0]], [1,077], [], [],
    [e300 (best and last)], [57.70 #ci[55.5][59.8]], [1,154], [+3.85 pp (369 vs 292)], [0.003],
    tgroup(5)[Selects: `select-2p-fr-1000`],
    [fr3, the start (e0)], [51.75 #ci[49.6][53.9]], [1,035], [], [],
    [e100 (18,400 games)], [56.10 #ci[53.9][58.3]], [1,122], [+4.35 pp (329 vs 242)], [0.0003],
    [e200 (36,700 games)], [56.55 #ci[54.4][58.7]], [1,131], [+4.80 pp (374 vs 278)], [0.0002],
    [e300 (55,100 games)], [57.90 #ci[55.7][60.0]], [1,158], [+6.15 pp (425 vs 302)], [0.000006],
  ),
  caption: [Within a suite every row plays the same 2,000 games (1,000 boards in both seat orders); McNemar's exact test on the games only one of the pair won. Between select checkpoints: e200 against e100 253 vs 244 (p = 0.72), e300 against e200 244 vs 217 (p = 0.23), e300 against e100 337 vs 301 (p = 0.17).],
)
- *Strength.* On held-out boards the trained net lifts the search by 3.85 pp over the start's net (p = 0.003). On the select boards the gain is +4.35, +4.80 and +6.15 pp at e100, e200 and e300; e300 was picked as best on those games, so its select number is the optimistic one. The steps between checkpoints are not significant on their own, so whether the net was still improving at e300 is open.
- *Net.* At iteration 300 it agrees with fr3's top move at 90.2% of the probe positions (KL from fr3 0.29) and its entropy is 0.20 nats (start 0.05). The pruned targets' KL from the net fell from 0.42 to 0.08, and the policy loss from 0.47 to 0.24. The value loss stayed flat (0.38–0.39), on fresh games too (0.35–0.43): the gain is the policy's.
- *Speed.* Iterations took 194–203 s for most of the run, but about 280 s from iteration 44 to 100 and 227–238 s for a while after e200's select, with the same leaves, rounds and depth per step. The baseline final row took 248 min where the other 2,000-game rows took 131–137. Cause unknown: nothing else used the GPU or a CPU core, and the host was not swapping.
- *Not measured.* The trained net's search against fr3's search head to head, and any depth past 1,024 sims (the OpenHex bot searches 2#super[17]).
- Marco chose the pruned target over two other options Claude put forward (training from scratch, parking). Set by Claude from the smokes' costs: `dets: 0` in self-play, 300 iterations, a select every 100.

#repro(```sh
catanrl run az-2p-kata
# the smokes (W&B off, a scratch runs dir); the first one adds --set train.policy_target=engine
CATANRL_RUNS_DIR=<scratch> WANDB_MODE=disabled catanrl run az-2p-kata \
  --set train.iterations=8 --set train.min_replay=3000 --set train.checkpoint_interval=8 --set eval.select.every=8 \
  --set 'eval.select.suite={name: smoke-select-128, purpose: select, seed: 123, boards: 128, scenarios: [{game: base-2p-fr}], turn_limit: 500}'
```)

=== 600 more iterations from e300: `az-2p-kata/main+600` #chip("done") <exp:az-kata-more>
#meta(
  dates: "2026-11-13 01:18 – 2026-11-14 05:39",
  owner: "marco",
  config: "runs/az-2p-kata/main+600/config.json, then main+600-fast and main+600-fast-noselect (forks of configs/experiments/az-2p-kata.yaml)",
  wandb: (("az-2p-kata-main-600-6ffee9f3", "az-2p-kata/main+600"), ("az-2p-kata-main-600-fast-a21eb778", "az-2p-kata/main+600-fast"), ("az-2p-kata-main-600-fast-noselect-69e27214", "az-2p-kata/main+600-fast-noselect")),
  records: ("1ab3df39", "c7276581", "a28af73d", "4411825a"),
)
#tldr[Marco (2026-11-13): keep the KataGo-style training going for about two days and see how it goes. This run continues @exp:az-kata from e300 with nothing changed, to iteration 900 (three times the games). At e410 (2026-11-13 08:23) Marco had it stopped and continued as `main+600-fast` on the faster self-play of @exp:az-speed: the same visit counts, targets and learning rate, 82 s an iteration instead of 197 s. Selects: e450 scores 58.55%, level with e300's 57.90% on the same games (p = 0.59); e600 60.85%, +2.95 pp over e300 (p = 0.015); e750 59.60%, +1.70 pp over e300 (p = 0.18) and level with e600 (p = 0.26). Every checkpoint is well past the start (e750: +7.85 pp, p = 2e-8). At e750 Marco had the selects removed (they were half of the wall-clock) and the last 150 iterations ran as `main+600-fast-noselect`. Final: on the 2,000 held-out games e900 (165,348 games of self-play) scores 60.30%, against 57.70% for e300 (paired +2.60 pp, p = 0.041) and 53.85% for the start (+6.45 pp, p = 2e-6). More of the same self-play kept improving the search, slowly: about 2.6 pp for three times the games.]

*Question.* Does the search keep improving with more of the same self-play, or was e300 the plateau?

#lead[Setup.]
- *Run.* A fork of `az-2p-kata/main` at e300: the weights, the optimizer state and the replay buffer carry over, and the recipe is the same (pruned targets, 600 and 100 visits, learning rate 5e-5). 600 more iterations, about 110,000 more games.
- *Eval.* The first run's, so its rows are the baseline: the checkpoint in the 1,024-sim search against fr3's fair raw bot on the same 2,000 select games at e450, e600, e750 and e900 (e300 scored 57.90%, the start 51.75%), paired by game. Finals for the best and the last checkpoint on the same 2,000 held-out games (e300 57.70%, the start 53.85%). A paired comparison on 2,000 games detects about 3.4 pp at 80% power.
- *Cost.* 600 iterations at about 200 s (33 h), four selects (9 h), finals 2–4 h: about 46 h. The time limit is a 60 h guard.
- *Switch at e410* (Marco: "kill the current run and continue from latest checkpoint possible"). `main+600` was stopped at iteration 410 (75,282 games) and forked as `main+600-fast` with `train.reuse: true`, `train.kernels: fused16` and two search groups; weights, optimizer and replay carry over again. Iterations 411–413 took 82–86 s at 69,000 leaves a second, with 46% of searches starting from a kept tree; policy loss 0.26–0.27 and value loss 0.38–0.39, as in the last iterations before the switch. The 490 iterations left take about 11 h, the selects 9 h and the finals 4–5 h.
- *What the switch changes for the question.* From e411 the games come from searches on reused trees and fp16 forwards, so a change in the trend after e410 could be either more self-play or the new self-play. The evals are the same search on the same games (unchanged bit for bit), and e450's select is the first to include the new games (40 of its 450 iterations).
- *Finals.* The fork's finals are the best and the last checkpoint only: the start's row is not played again (the merge changed the eval code id), and both pair by game with the stored row (fr3 in the search, 53.85%).
- *No selects after e750* (Marco, 2026-11-13: "can we remove the evals then or at least do them more rarely? i think it's safe to say the method works."). From e410 to e750 the three selects took 7.5 h and the self-play 7.8 h. `main+600-fast` was stopped when e750's select ended (2026-11-13 23:58) and forked as `main+600-fast-noselect` with `eval.select` removed: 150 iterations (3.4 h), then one final row, e900 in the search on the 2,000 held-out games (2.5 h), paired with the stored rows of e300 and the start. No `best` is picked in this fork. Set by Claude: keeping that one row, and letting e750's select (two-thirds played when the change was made) finish.
- *Fix on the way.* `catanrl fork` failed on an AlphaZero run from a network: it resolved the stored config again, where each scenario holds the game's definition instead of its name. Fixed in `50236e3`, with a test.
- Set by Claude: 900 iterations and a select every 150, to fit Marco's two days.

#lead[Result.]
#figure(
  btable(
    columns: (1fr, auto, auto, auto, auto),
    align: (left, right, right, right, right),
    header: ([Network inside the 1,024-sim search], [Score vs fr3's fair raw bot], [Wins of 2,000], [Paired vs e300], [p]),
    tgroup(5)[Final: `heldout-2p-fr`, first 1,000 boards],
    [fr3, the start], [53.85 #ci[51.7][56.0]], [1,077], [], [],
    [e300], [57.70 #ci[55.5][59.8]], [1,154], [], [],
    [e900 (165,300 games)], [60.30 #ci[58.1][62.4]], [1,206], [+2.60 pp (338 vs 286)], [0.041],
    tgroup(5)[Selects: `select-2p-fr-1000`],
    [fr3, the start (e0)], [51.75 #ci[49.6][53.9]], [1,035], [], [],
    [e300 (55,100 games)], [57.90 #ci[55.7][60.0]], [1,158], [], [],
    [e450 (82,500 games)], [58.55 #ci[56.4][60.7]], [1,171], [+0.65 pp (254 vs 241)], [0.59],
    [e600 (110,200 games)], [60.85 #ci[58.7][63.0]], [1,217], [+2.95 pp (316 vs 257)], [0.015],
    [e750 (137,900 games)], [59.60 #ci[57.4][61.7]], [1,192], [+1.70 pp (317 vs 283)], [0.18],
  ),
  caption: [Within a suite every row plays the same 2,000 games (1,000 boards in both seat orders); McNemar's exact test on the games only one of the pair won. Held-out, e900 against the start: +6.45 pp (424 vs 295, p = 2e-6). Selects against the start: e450 +6.80 pp (446 vs 310, p = 9e-7), e600 +9.10 pp (474 vs 292, p = 5e-11), e750 +7.85 pp (468 vs 311, p = 2e-8). e600 against e450: +2.30 pp (282 vs 236, p = 0.048). e750 against e600: −1.25 pp (213 vs 238, p = 0.26); against e450: +1.05 pp (308 vs 287, p = 0.41). The faster self-play played e450's last 40 iterations and everything since.],
)
- *e450.* 58.55%, level with e300 (+0.65 pp, p = 0.59): 150 more iterations (27,400 games) did not move the search by an amount this eval can see (it detects about 3.4 pp). Against e100 and e200 it is +2.45 pp (p = 0.06) and +2.00 pp (p = 0.11).
- *e600.* 60.85%, the first checkpoint past e300 on these games: +2.95 pp (p = 0.015, not corrected for the two looks so far). The search is still improving with more self-play, and 190 iterations on reused trees and fp16 forwards did not stop it. The net keeps moving away from fr3 slowly: it agrees with fr3's top move at 88.3% of the probe positions (90.2% at e300; KL 0.32 from 0.29).
- *e750.* 59.60%, between e450 and e600 and level with both; `best` stays e600. Against e300 it is +1.70 pp (p = 0.18), so e600's +2.95 pp is not repeated at the next checkpoint: the three looks since e300 are +0.65, +2.95 and +1.70 pp, all positive, one significant on its own. The search has gained since e300, by an amount at the edge of what a 2,000-game row detects (about 3.4 pp). The net agrees with fr3's top move at 87.7% of the probe positions (KL 0.33).
- *e900, held-out.* 60.30% (1,206 of 2,000; 64.3% moving first, 56.3% second): +2.60 pp over e300 on the same games (p = 0.041) and +6.45 pp over the start's net (p = 2e-6). This is the one comparison of the run on games no checkpoint was picked on, and the only look at them. It agrees with the selects: the search gained 2–3 pp from e300 to e900, against 3.85 pp from the start to e300 on a third of the games. The net agrees with fr3's top move at 86.8% of the probe positions (KL 0.35); policy loss 0.29, value loss 0.39, as throughout.
- *Time.* 28.4 h in all: `main+600` e300–e410 7.1 h of self-play (the tests of @exp:az-speed ran beside its last hours), `main+600-fast` e410–e750 7.8 h of self-play and 7.5 h of selects, `main+600-fast-noselect` 3.5 h of self-play and 2.2 h for the final row.
- *Not measured.* e900 against e300 or fr3 search against search, any depth past 1,024 sims, and whether the reused-tree, fp16 self-play learns as well per game as the old one (the switch and the extra games are confounded).
- *Where the time goes* (read off the live run at iteration 313, nothing profiled). Self-play is 194 s of each 197 s iteration. A step is 46.5 network rounds of about 2,430 leaves, 65 ms a round, 27 µs a leaf. The GPU is busy 64% of the time (about 40 ms a round, the 16 µs a leaf of @exp:search-depth-2p); in the other 25 ms the CPU walks the trees and moves the rows, and each side waits for the other. The process uses 3.0 of 16 hardware threads: the main thread a whole one (it spins while the GPU works), the 22 workers 6–12% each. Forwards are already 512 rows, about five to a round.

#repro(```sh
catanrl fork az-2p-kata/main --as main+600 --set train.iterations=900 --set eval.select.every=150 \
  --set runtime.time_limit_hours=60
catanrl run az-2p-kata/main+600
# at e410: stop it (SIGINT saves a checkpoint at the current iteration), then
catanrl fork az-2p-kata/main+600 --as main+600-fast --set train.reuse=true --set train.kernels=fused16 \
  --set 'eval.final=[<the best and latest rows of the parent, with the fork's name>]'
catanrl run az-2p-kata/main+600-fast
# at e750, after its select: stop it, then
catanrl fork az-2p-kata/main+600-fast --as main+600-fast-noselect --set eval.select=null \
  --set 'eval.final=[<the latest row only, with the fork's name>]'
catanrl run az-2p-kata/main+600-fast-noselect
```)

=== 900 more iterations from e900: `az-2p-kata/main+1500` #chip("done") <exp:az-kata-1800>
#meta(
  dates: "2026-11-14 11:55 – 2026-11-15 11:12",
  owner: "marco",
  config: "runs/az-2p-kata/main+1500/config.json (a fork of main+600-fast-noselect at e900)",
  wandb: (("az-2p-kata-main-1500-22e5f5af", "az-2p-kata/main+1500"),),
  records: ("ea257443",),
)
#tldr[Marco (2026-11-14): keep training. The run of @exp:az-kata-more continues from e900 to iteration 1,800 with nothing changed, 164,000 more games in 21 h, with no evals on the way and one held-out row at the end. e1800 (329,221 games of self-play) scores 62.95% on the 2,000 held-out games: +2.65 pp over e900 (p = 0.031), +5.25 pp over e300 (p = 7e-5) and +9.10 pp over the start's net (p = 4e-11). The search is still gaining, at about half the rate per game: 2.6 pp for the 110,000 games from e300 to e900, and 2.65 pp for the 164,000 from e900 to e1800.]

*Question.* Does the search keep gaining with twice the self-play again, and at what rate? From e300 to e900 it gained 2.60 pp on the held-out games.

#lead[Setup.]
- *Run.* A fork of `az-2p-kata/main+600-fast-noselect` at e900: weights, optimizer and replay carry over; the recipe and the faster self-play of @exp:az-speed are unchanged (82 s an iteration).
- *Eval.* One row: e1800 in the 1,024-sim search against fr3's fair raw bot on the 2,000 held-out games, paired by game with the stored rows of e900 (60.30%), e300 (57.70%) and the start (53.85%). A paired comparison on 2,000 games detects about 3.4 pp at 80% power, so a gain over e900 at the earlier rate (2.6 pp per 600 iterations) may not be significant on its own; the comparison with e300 will be.
- *Cost.* 900 iterations at 82 s (20.5 h) and the final row (2.2 h): about 23 h. No selects (Marco, @exp:az-kata-more), so no `best`: the row is for the last checkpoint. A stop at any iteration keeps a checkpoint there.
- Set by Claude: 900 more iterations and the single final row.

#lead[Result.]
#figure(
  btable(
    columns: (1fr, auto, auto, auto, auto),
    align: (left, right, right, right, right),
    header: ([Network inside the 1,024-sim search], [Score vs fr3's fair raw bot], [Wins of 2,000], [e1800 paired against it], [p]),
    [fr3, the start], [53.85 #ci[51.7][56.0]], [1,077], [+9.10 pp (471 vs 289)], [4e-11],
    [e300 (55,100 games)], [57.70 #ci[55.5][59.8]], [1,154], [+5.25 pp (398 vs 293)], [0.00007],
    [e900 (165,300 games)], [60.30 #ci[58.1][62.4]], [1,206], [+2.65 pp (317 vs 264)], [0.031],
    [e1800 (329,200 games)], [62.95 #ci[60.8][65.0]], [1,259], [], [],
  ),
  caption: [`heldout-2p-fr`, first 1,000 boards in both seat orders, the same 2,000 games in every row; McNemar's exact test on the games only one of the pair won.],
)
- *Strength.* 62.95% (67.8% moving first, 58.1% second). Each doubling of the self-play has added to the search on games no checkpoint was picked on: +3.85 pp by e300, +2.60 pp more by e900, +2.65 pp more by e1800. The two later steps are each significant at 5% on their own (p = 0.041 and 0.031), neither by much; together, e1800 over e300 is +5.25 pp (p = 7e-5).
- *Rate.* Per game the gain is falling: 3.85 pp for the first 55,000 games, 2.60 pp for the next 110,000, 2.65 pp for the next 164,000. No plateau is visible at 1,800 iterations.
- *Net.* It agrees with fr3's top move at 84.3% of the probe positions (86.8% at e900; KL 0.42 from 0.35). Policy loss 0.29 and value loss 0.38, flat since e300; fresh targets are as close to the net as replayed ones (KL 0.036 and 0.037).
- *Time.* 23.3 h: 21.0 h of self-play (84 s an iteration with checkpoints) and 2.3 h for the row.
- *Not measured.* e1800 against e900 or fr3 search against search, any depth past 1,024 sims, and the raw policy without search.

#repro(```sh
catanrl fork az-2p-kata/main+600-fast-noselect --as main+1500 --set train.iterations=1800
catanrl run az-2p-kata/main+1500
```)

=== Faster self-play: tree reuse, half-precision kernels, pipelined rounds #chip("done") <exp:az-speed>
#meta(
  dates: "2026-11-13",
  owner: "marco",
  config: "train.reuse, train.kernels: fused16, runtime.search_groups (src/catanrl/train/alphazero.py, src/catanrl/search/pipeline.py)",
  wandb: (),
  records: (),
)
#tldr[Three changes to AlphaZero self-play, proposed by Claude from the timing in @exp:az-kata-more and approved by Marco: keep a game's search tree between its decisions, run the network's large matrix products in half precision, and let two groups of games take turns on the GPU so it works while the CPU walks the other group's trees. Together an iteration of the KataGo-style run takes 82 s instead of 197 s (2.4×). Old configs, their hashes and every existing code path are bit for bit unchanged. What the changes do to learning is not measured yet: the run's next selects are the first evidence.]

*Question.* The GPU was busy 64% of each round and every decision searched from an empty tree. How much faster can the same self-play run on this box?

#lead[What changed.]
- *Tree reuse* (`train.reuse: true`; off by default). The tree of a game's last search is kept, and the next search starts from the child the played move leads to when the game is where that child says it is. The visit count becomes a cap: a search that carries _n_ visits adds 600 − _n_ (100 − _n_ in a fast search). Full searches still get fresh Dirichlet noise at the root, and the pruned target still reads the root's priors without noise. Only with `root: puct`, `dets: 0` and the `engine` or `pruned` targets. Trees are dropped at a game's end and at the end of each iteration's steps. The engine gained per-search options, `reroot` and `root_priors` (cppanatron `b926970`).
- *Half-precision kernels* (`train.kernels: fused16`). The fused forward with its large matrix products in fp16; a forward whose halves overflow is flagged and evaluated again in float32 (counted in `exact_forwards`). Evals keep `kernels=fused`.
- *Pipelined rounds with pinned buffers* (`runtime.search_groups`, default 2, not hashed). Game _e_ searches in group _e_ mod 2. While the GPU evaluates one group's leaves the CPU collects the other's, straight into page-locked memory, with non-blocking copies both ways.

#lead[Measured] (each piece alone, on e300's net, beside the live run, so indicative).
#figure(
  btable(
    columns: (auto, 1fr, auto),
    align: (left, left, right),
    header: ([Piece], [Measure], [Gain]),
    [Tree reuse], [leaves per decision 224.9 → 171.3 (32 games, 16,000 decisions an arm)], [1.31×],
    [fp16 kernels], [a 512-row forward 25.7 → 17.2 µs a row; 1.18–1.24× on a whole step, where the CPU is the limit], [1.5×],
    [Two groups], [a network round 86–88 → 55–57 ms], [1.5–1.6×],
    [All three], [an iteration of the run, GPU to itself: 197 → 82 s], [2.4×],
  ),
  caption: [The last row is the live run before and after the switch at e410 (@exp:az-kata-more): 69,000 leaves a second against 37,300, and fewer leaves per decision.],
)
- *Reuse covers under half the searches.* 43–45% of searches start from a kept tree: the environment plays the dice roll itself, so a tree only survives between decisions of the same turn and in initial placement. A kept tree brings 16% of a full search's cap and 40% of a fast one's; 15–16% of fast searches need no new visits at all. Re-rooting through the roll (a chance node) is not built.
- *fp16 agrees with float32.* On the same rows against `fused`: mean KL 1.6e-6 and 3.8e-6 on two position sets, the same top move at 99.98% and 99.97%, values within 1.4e-3.
- *Three groups, a thread per group and larger forwards* did not help.
- *Memory.* Kept trees are about 0.7 MB a game. The 512-game pre-flight peaked at 3.7 GB of RAM without the replay and 1.6 GB of GPU memory.

#lead[Checks.]
- With the new options off, nothing moves: 38,340 engine arrays, 336 arrays from the eval harness's search, self-play and short training runs, and 20 GPU evaluator outputs are bit for bit those of the build before the merge. `az-2p-kata`'s config hash is unchanged (`2e3b1866f7a37e4a`, asserted in a test).
- Reuse in one, two and three groups plays and records the same games (strict mode, CPU). On CUDA in fast mode two groups are deterministic but not bit-equal to one, because the forwards' sizes differ.
- Pre-flight before the switch: a fork of a copy of the live run at e325 with all three on ran two iterations at 122–129 s beside the live run, policy loss 0.257 and value loss 0.384 (the live run then: 0.26–0.27 and 0.38–0.39).
- Tests on the merged build: the CPU suite (999 tests) passes except one bridge test that failed once under load and passes alone; the 47 GPU tests pass; of the 81 train-marked tests five `test_smoke` cases fail, as they do on main (their scratch runs dir lacks `ppo-2p-fr3/full`). The first full run also caught a pipeline test that the merge with the fp16 kernels broke (fixed in `f0e65a7`).
- *Eval records.* The merge changes the eval code id, so cached rows are not found again: new rows are played again and old ones paired by hand. The eval search itself is unchanged bit for bit.

#lead[Caveats.]
- No evidence yet that training on reused trees and fp16 forwards learns as well. With reuse a full search's 600 visits include carried ones that were chosen without this root's noise, and the target's visit counts start from them.
- PyTorch 2.14.1 frees cuBLAS workspaces that a captured CUDA graph still uses; `fused16` clears them around each capture. `fused` is left as it was, and its evaluator's workspace grows by about 1 GiB over a run.

#repro(```sh
catanrl run az-2p-kata --set train.reuse=true --set train.kernels=fused16   # two groups is the default
catanrl run az-2p-kata --set runtime.search_groups=1                        # the old round loop
pytest tests/test_search_pipeline.py tests/test_alphazero.py tests/test_graph_kernels.py -q
```)

=== Where the time goes: a faster card, more cores and the main thread #chip("done") <exp:az-hardware>
#meta(
  dates: "2026-11-15",
  owner: "marco",
  config: "tools/gpu_bench.py, tools/modal_bench.py (wt/modal, unmerged)",
  wandb: (),
  records: (),
)
#tldr[Marco: would a new GPU help, and would a GPU simulator pay on a big card? Measured on rented cards (Modal, \$1.53). AlphaZero self-play on `graph-s` is not limited by the GPU: on an L40S, which runs the network 4.3× faster than the RTX 2070 Super, an iteration takes 82.7 s against 83.3 s here, and 32 cores instead of 8 give 1.29×. A profile finds why: only a third of the time is work spread over threads, and the main thread alone spends 19% of the wall-clock freeing finished search trees. `graph-m` PPO is the opposite: 96–98% of an epoch is the network, and an L40S-speed card would give 2.7×.]

*Question.* What would a faster GPU or more cores buy for the two workloads, self-play on `graph-s` and PPO on `graph-m`?

#lead[Setup.]
- *Machines.* This box (RTX 2070 Super, Ryzen 3700X, 16 threads); Modal's A10G and L40S with 8 cores, and the L40S with 32. The same torch and CUDA; W&B off; nothing left deployed.
- *Self-play.* e1800's stored config for 5 iterations, learning from 4,096 positions so the learning step is timed; medians of the last two.
- *PPO.* `graph-m-2p-lr`'s config from scratch for 8 epochs in full and half precision; medians of the last five.
- *Prediction for a new card in this box.* Self-play: the recorded trace of GPU calls replayed with a faster device. PPO: the forwards and the update scaled by the card's measured speed, the rest unchanged.
- *Profile.* `perf` on the main thread of the live self-play process (the GPU check of @exp:az-bundle), 2,567 stack samples, and the CPU time of every thread.

#lead[Result.]
#figure(
  btable(
    columns: (1fr, auto, auto, auto),
    align: (left, right, right, right),
    header: ([], [This box], [A10G], [L40S]),
    tgroup(4)[Network alone, rows a second],
    [`graph-s` forward, fused half precision], [120,756], [175,628 (1.45×)], [520,328 (4.31×)],
    [`graph-m` update, full precision], [13,038], [16,429 (1.26×)], [37,037 (2.84×)],
    [`graph-m` update, half precision], [19,703], [27,718 (1.41×)], [54,006 (2.74×)],
    tgroup(4)[AlphaZero self-play, `graph-s`: seconds an iteration],
    [8 cores (this box: 8 cores, 16 threads)], [83.3], [], [82.7],
    [32 cores], [], [], [64.2],
    [A card of that speed in this box (predicted)], [83.3], [69.6], [67.7],
    tgroup(4)[`graph-m` PPO: steps a second],
    [Full precision], [6,092], [], [18,470],
    [Half precision], [11,717], [], [28,356],
    [Full precision, that card in this box (predicted)], [6,092], [7,620], [16,700],
    [Half precision, that card in this box (predicted)], [11,717], [16,300], [30,600],
  ),
  caption: [The two workloads on this box and on rented cards. Ratios are against this box.],
) <tab:az-hardware>

#figure(
  btable(
    columns: (1fr, auto, auto),
    align: (left, right, left),
    header: ([Main thread of self-play on this box], [Share of wall-clock], [Runs on]),
    [Growing the trees and applying the network's results], [34%], [all 12 threads of a group],
    [Freeing finished search trees (`SearchPool::remove`)], [19%], [the main thread],
    [Waiting for the GPU], [17%], [the main thread],
    [Python and the rest], [12%], [the main thread],
    [Off the CPU], [15%], [not broken down],
  ),
  caption: [Where a second of self-play goes. The main thread is on the CPU 85% of the time; each of about 22 worker threads 17%; the process uses 4.7 of 16 logical cores.],
) <tab:az-profile>

*Reading.*
- *Self-play is limited by one thread.* On the L40S the card is idle 80% of the time and the main thread never waits for it. Only about a third of the time is spread over threads, which is why four times the cores give 1.29×.
- *Freeing trees.* Each tree node holds a copy of the game, and the board keeps its road networks and buildable spots in `std::set<int>`: many small allocations a node. Allocating and freeing is a third of the main thread's time.
- *A new card.* For self-play on `graph-s`, about 1.2×. For `graph-m` PPO, 1.25× (A10G speed) to 2.7× (L40S speed); half precision on the present card already gives 1.9× (@exp:fp16).
- *A GPU simulator* is not supported by these numbers: the time goes to tree bookkeeping on one thread, not to stepping games.
- *Limits.* 5 iterations and 8 epochs a cell; this box was measured with other processes on the CPU (load average 3.0 before the self-play benchmark); Modal's cores are 0.83× this box's on one thread; `graph-m` in self-play (@exp:az-graph-m) was not measured.

*Next* (Claude's suggestions). Free trees on the worker threads, a small engine change that leaves results as they are: built, 1.22× (@exp:az-free-trees). Keep the board's sets as bit masks, a larger change that removes most allocations: built at Marco's request, 1.04× on the GPU (@exp:az-bitboard). Then the whole state in place: built, the CPU's share of an iteration falls from 90 s to 32 s (@exp:az-flat-state).

#repro(```sh
# from the wt/modal worktree
python tools/gpu_bench.py a --out OUT --runs RUNS     # then: b1 --iterations 5 | b2 --epochs 8 --precision float16
modal run tools/modal_bench.py --job l40s-b1 --out OUT   # cpu | a10g-a | l40s-a | l40s-b1-t8 | l40s-b1-t32 | l40s-b2
perf record -F 149 -t <pid of catanrl run> --call-graph dwarf,32768 -- sleep 20
```)

=== What a new card would buy: the GPU's time by operation on `graph-m` #chip("done") <exp:az-gpu-profile>
#meta(
  dates: "2026-11-27",
  owner: "Marco (\"profile the gpu passes in general so that ik how to pick out a new graphics card to buy\")",
  config: "tools/gpu_bench.py all (main at aecf706); 2p-graph-m-3; leg three's self-play config",
  wandb: (),
  records: (),
)
#tldr[One 29-minute run on this box's RTX 2070 Super times every workload on today's `graph-m` nets and splits the card's time by operation. Self-play now keeps the card busy 87–91% of the time (it was the CPU's main thread on `graph-s`, @exp:az-hardware), but the CPU's share is a floor: a card twice as fast gives *1.62×* an iteration, three times as fast 1.77×, an infinitely fast one 1.84×. The card's time in a forward is 40% our own gather kernels, 35% half-precision matrix products and 19% small float32 products. Memory is not a limit: 3.2 GB at peak in self-play, 4.6 GB in PPO.]

*Question.* Where does the card's time go in each workload, and what would a faster card give?

#lead[Setup.]
- *Machine.* RTX 2070 Super (8 GB, PCIe gen 3 ×16), Ryzen 3700X, 12 engine threads, nothing else on the GPU.
- *Self-play.* Leg three's config (@exp:az-graph-m-deeper) from `2p-graph-m-3` for 7 iterations; medians of the last four. The position cache is on.
- *Eval row.* The standard row's search agent (1,024 sims, half-precision kernels, 512 positions a forward) on 64 held-out games with 64 in flight.
- *Deployed-style search.* One game, 32,768 sims, full-precision kernels, 64 positions a forward.
- *PPO.* `graph-m-2p-lr`'s config from scratch, full and half precision.
- *One forward by operation.* Each call of a recorded forward is issued again many times between two device timestamps; the parts sum to 100% of the forward.
- *Prediction.* The recorded forwards made s times as fast, everything else (engine, Python, transfers) as measured.

#lead[Result.]
#figure(
  btable(
    columns: (1fr, auto, auto, auto, auto, auto, auto),
    align: (left, right, right, right, right, right, right),
    header: ([Workload], [Now], [Card busy], [2× card], [3× card], [Any card, at most], [Peak memory]),
    [Self-play iteration (with its learning step)], [113.2 s], [85–89%], [1.62×], [1.77×], [1.84×], [3.2 GB],
    [Standard eval row's search agent], [14.5 games/min], [70–75%], [1.54×], [1.87×], [3.33×], [0.9 GB],
    [Deployed-style search], [13,672 sims/s], [67–72%], [1.51×], [1.82×], [3.08×], [0.4 GB],
    [`graph-m` PPO, full precision], [6,092 steps/s], [98%], [1.96×], [], [], [4.6 GB],
    [`graph-m` PPO, half precision], [11,719 steps/s], [96%], [1.92×], [], [], [3.7 GB],
  ),
  caption: [Each workload now and with a faster card (predicted). Card busy: the forwards alone, and with the transfers around them. The PPO shares and speedups are upper bounds.],
) <tab:az-gpu-profile>

#figure(
  btable(
    columns: (1fr, auto, auto, auto),
    align: (left, right, right, right),
    header: ([One half-precision forward of 512 positions], [ms], [Share], [GFLOP/s]),
    [Our kernels (gather neighbours, sum, normalise)], [4.24], [40.4%], [],
    [Half-precision matrix products, the four layers], [2.95], [28.2%], [20,400],
    [Half-precision matrix products, the heads], [0.77], [7.3%], [24,100],
    [Float32 matrix products, the first layer], [1.72], [16.5%], [],
    [Float32 matrix products, the heads], [0.29], [2.8%], [],
    [Other (mostly `relu`)], [0.51], [4.9%], [],
    [*The forward*], [*10.47*], [*100%*], [],
  ),
  caption: [The card's time in one forward of `2p-graph-m-3` (49,064 positions a second). Moving the 512 positions to the card (5.5 MB) takes 0.50 ms more and the answers back 0.14 ms.],
) <tab:az-gpu-profile-ops>

*Reading.*
- *Self-play is limited by the card up to a CPU floor.* Of an iteration's 113.2 s, 61.4 s is engine and Python work that no card removes. A card three times as fast already gets 1.77× of the possible 1.84×; beyond that only a faster CPU or engine work helps.
- *PPO scales with the card.* On the rented L40S (@exp:az-hardware) the update ran 2.8× as fast and the whole epoch 3.0×.
- *What in a card matters.* Two things carry three quarters of the forward: half-precision matrix products (tensor cores) and our kernels, which copy and sum rows and so follow the card's memory speed (the memory controller is busy 55% of the time). The float32 products are small ones the card runs far below its peak rate.
- *What does not matter.* Memory beyond 8 GB (peak 4.6 GB), and the slot: transfers are 4–6% of the card's busy time.
- *Half precision is worth 1.8×.* At 64 positions a forward: 1.70 ms in half precision, 3.07 ms in float32. A card or driver that cannot run half-precision products inside the recorded forward (the open question for AMD's ROCm, Marco's 2026-11-24 question) loses most of that.
- *Power.* 117 W mean in self-play, 132 W in PPO, 168 W at peak.
- *Two kernel ideas from the list Marco pasted, sized.* Bias-free head products: the head products already run as fast as the layers' (24,100 against 20,400 GFLOP/s), so there is little to win. Folding the dice weights into the first layer touches about 1% of the forward. Neither is worth a new baseline row.
- *Limits.* Predictions scale the forwards only and assume the CPU side stays as measured; the rented-card ratios of @exp:az-hardware are on `graph-s` forwards and `graph-m` updates, not this forward; no other card was measured here.

*Next* (Claude's suggestion, not queued). The same per-operation run on a rented A10G and L40S (under \$1) would turn "a card s times as fast" into measured cards.

#repro(```sh
python tools/gpu_bench.py all --out OUT          # 29 min; --quick: a few seconds a part
python tools/gpu_bench.py summary --out OUT      # the tables again from OUT's JSON
```)

=== Freeing search trees on the pool's threads #chip("done") <exp:az-free-trees>
#meta(
  dates: "2026-11-21",
  owner: "Claude (suggested in the hardware study; taken up from a list of recommendations Marco passed on)",
  config: "src/catanrl/search/pool.py, engine v2 at d779ee8",
  wandb: (),
  records: (),
)
#tldr[The main thread spent 19% of self-play freeing finished search trees (@exp:az-hardware). The search pool now hands them to its worker threads. `graph-s` self-play on this box: *82.9 → 68.0 s an iteration (1.22×)*, the same games and positions. In main since 2026-11-21 (Marco). The OpenHex runner refuses a tagged bot from code that is not its tag's, so the bots need a new tag (or `--allow-dirty`) to run from it.]

*Question.* Does moving the freeing of trees off the main thread give the 1.2× the profile promised?

#lead[Change.]
- *What.* `remove`, `advance` and `reroot` no longer free the trees they drop. The pool keeps them in a list and its worker threads free them in parallel at the start of the next `collect`, or at once when more than `free_backlog` nodes wait (65,536 by default, about 160 MB; 0 is the old behaviour).
- *Not a background thread.* A dedicated thread that frees while the search runs was measured slower: it fights the workers for the allocator.
- *Results unchanged.* `free_backlog` enters no agent key or eval id; set by `CATANRL_FREE_BACKLOG`. Tests: the engine's C++ and Python suites, the search and AlphaZero tests of this repo, thread and address sanitizers clean.

*Setup.* `tools/gpu_bench.py b1`: e1800's stored `graph-s` config (512 games, 600 and 100 sims, tree reuse), 6 iterations an arm, medians of iterations 4 to 6, W&B off, nothing else on the GPU.

#lead[Result.]
#figure(
  btable(
    columns: (1fr, auto, auto, auto),
    align: (left, right, right, right),
    header: ([], [Old (`free_backlog` 0)], [New (65,536)], [New (1,048,576)]),
    [Seconds an iteration], [82.9], [*68.0*], [67.6],
    [of which self-play], [80.0], [65.1], [64.7],
    [Main thread on the CPU, s], [65.0], [50.6], [50.2],
    [GPU busy, s], [55.5], [55.5], [55.5],
    [GPU busy share], [70%], [86%], [86%],
    [Leaves a second], [69,100], [85,000], [85,500],
    [Games an hour], [8,920], [10,960], [11,030],
  ),
  caption: [`graph-s` self-play on this box with the trees freed by the main thread and by the pool's threads. All three arms played the same 837 games (36,889 positions, the same network rows).],
) <tab:az-free-trees>
- *1.22×, the profile's bound.* The 15 s saved are all main-thread time.
- *A larger bound adds nothing* (0.6%) and lets an idle pool hold gigabytes; the default stays 65,536.
- *The card matters more now.* Replaying the trace with a card 1.5× as fast gives 51.1 s (1.26×); before the change, 65.6 s from 79.1 (1.21×).
- *Not measured:* `graph-m` self-play (the same trees, so about the same seconds off a 127 s iteration, near 12%) and evals. The deployed search frees one tree's cut branches a move, by this run's rate about 0.3 s of a 16 s move: no visible gain there.

#repro(```sh
CATANRL_FREE_BACKLOG=0 python tools/gpu_bench.py b1 --iterations 6 --runs RUNS-off --out OUT-off --tag off
python tools/gpu_bench.py b1 --iterations 6 --runs RUNS-on --out OUT-on --tag on
```)

=== A position cache for self-play's searches #chip("done") <exp:az-eval-cache>
#meta(
  dates: "2026-11-24",
  owner: "Marco (\"we should totally do the position caching stuff\")",
  config: "runtime.eval_cache_mb (unset: off); engine v2 at a4f69e1, main at cfd2276",
  wandb: (),
  records: (),
)
#tldr[The search pool now remembers the network's answer for every position it has sent to the GPU and reuses it when the same position comes up again before the weights change. On `graph-m` self-play at the continued run's settings, 21% of the positions are answered from the cache and self-play makes *1.21× the decisions a second* (258 → 312). With the cache on and off a strict-mode run plays the same games. In main since 2026-11-24 and on in the continued run's second leg (@exp:az-graph-m-deeper).]

*Question.* How often does self-play ask the network about a position it has already evaluated, and how much time does skipping those forwards save?

#lead[How often positions repeat] (CPU count, 24 games at the continued run's settings, one iteration). 23.9% of the positions a search sends to the network were already sent earlier in the same iteration:
#figure(
  btable(
    columns: (1fr, auto),
    align: (left, right),
    header: ([Where the earlier copy was], [Share of all positions]),
    [The same search, an earlier round], [14.6%],
    [The same game, an earlier move's search (a fresh tree)], [7.5%],
    [The same game, an earlier move's search (the kept tree)], [1.0%],
    [The same round of the same search], [0.8%],
    [Another game], [0%],
    [*Any*], [*23.9%*],
  ),
  caption: [Positions evaluated more than once inside one iteration of `graph-m` self-play. Games never share positions: each is on its own board.],
) <tab:az-eval-cache-repeats>

#lead[Change.]
- *What.* The engine keeps a table from a position's input row (a 128-bit hash of its bytes) to the network's output for it. A search still expands the same leaves in the same order; only rows the table does not hold go to the GPU, and their answers are stored. Roots are always forwarded.
- *When it is emptied.* At every learning step, since the weights change. Within an iteration the weights are fixed, so a stored answer is the answer the network would give.
- *Size.* One `graph-m` entry is 1,296 bytes: 256 MB hold 207,000 positions. Counted on the CPU, the table answers 6.9% of the positions at 16 MB, about 14% at 64 MB, about 21% at 256 MB and 23.6% with no limit.
- *Off by default.* `runtime.eval_cache_mb` is not part of a config's hash, so no stored config or record changes. Logged: `selfplay/cache_hits`, `selfplay/cache_replaced`.

#lead[Result] (this box's GPU, the continued run's config and its iteration-900 net, 512 games, 64 steps after 150 warm-up steps).
#figure(
  btable(
    columns: (1fr, auto, auto),
    align: (left, right, right),
    header: ([], [No cache], [256 MB]),
    [Decisions a second], [258.3], [*311.9*],
    [Seconds a step (512 moves)], [1.98], [1.64],
    [Positions searched a second], [38,260], [46,146],
    [Share sent to the GPU], [100%], [78.8%],
    [Host memory (GB)], [3.3], [4.1],
  ),
  caption: [`graph-m` self-play with and without the cache, half-precision kernels. The two arms do not play the same games in this mode (results depend on batch composition).],
) <tab:az-eval-cache>
- *1.21× the decisions a second*, for 0.8 GB of host memory. An iteration of the continued run should fall from about 139 s to about 115 s.
- *Same games in strict mode.* With full-precision kernels and strict determinism, 8 steps with the cache on and off played identical games (and were 1.11× as fast).
- *Not done:* the cache in the evals' search agent, which still skips repeats by hashing rows in Python (16% of an eval's time; @exp:search-eval-groups).

#repro(```sh
python tools/eval_cache_check.py --config runs/az-2p-graph-m-uniform/main+300/config.json \
  --ckpt runs/az-2p-graph-m-uniform/main/checkpoints/e000900.pt --cache-mb 0 256 --out OUT.json
# the bit check: add --mode strict --kernels fused --steps 8
# in a run: catanrl fork ... --set runtime.eval_cache_mb=256
```)

=== The board's sets as bit masks: a copy of the game allocates twice, not 77 times #chip("done") <exp:az-bitboard>
#meta(
  dates: "2026-11-28",
  owner: "Marco (2026-11-28: \"have we implemented bitboard yet? would also be interested in that\"); Claude's suggestion in @exp:az-hardware; built by a subagent in a worktree",
  config: "engine v2 at 73eb978, main at the merge of wt/bitboard; tools/bench_game_copy.cpp, tools/eval_cache_check.py",
  wandb: (),
  records: (),
)
#tldr[Every node of a search tree holds its own copy of the game. The board kept its buildings, roads and road networks in `std::map` and `std::set`, so one copy made 77 heap allocations. They are now fixed-size slot arrays and bit masks inside the game: *2 allocations and 309 ns a copy instead of 2,101 ns*. A CPU-only search with a stand-in network runs 1.9× as fast. *Self-play on the GPU gains 4%* (1.63 → 1.57 s a step): the network and the rest of the main thread set its pace. Every game is identical to the old engine's. Merged.]

*Question.* How much of self-play's time goes to copying games, and does removing the allocations show up on the GPU?

#lead[What changed.] Only the engine; its Python interface is byte-identical.
#figure(
  btable(
    columns: (1fr, 1fr, 1fr),
    align: (left, left, left),
    header: ([Held per game], [Before], [Now]),
    [Buildings, roads], [`std::map`, a heap node each], [one optional value per node or edge slot],
    [Each colour's road networks], [`std::vector` of `std::set<int>`], [up to 4 bit masks over the node slots, inline],
    [Buildable spots], [`std::set<int>`], [one bit mask],
    [Seats, pieces, deck, discards, trade answers], [`std::vector`], [inline arrays sized by the rules' limits],
    [Legal actions], [`std::vector`], [unchanged (the second allocation)],
  ),
  caption: [The inline storage covers 128 land nodes and 192 land edges (the base map has 54 and 72); a larger map, a ninth city or a fifth road network falls back to the heap.],
) <tab:az-bitboard-members>

#lead[Proof that play is unchanged.]
- *Old build against new, 2,500 seeded games* over 25 configurations (maps of 24 to 216 land nodes, 2 to 6 players, base, extension and OpenHex rules, seats that leave): identical digests of 2,646,102 decisions with their ordered legal actions and state, 3,227,464 observations and 10,692 batched searches (visits, chosen action, values, policy targets).
- *The check can fail:* a build that drops nodes when two road networks merge changes 9 of 25 one-game digests.
- *Tests:* the engine's 693 Python tests and 6 C++ binaries pass (GCC 16, Clang 22, and under the address and undefined-behaviour sanitizers); the repo's CPU suite passed once on the new build (1,376 passed). One game per configuration is pinned as a golden test recorded on the old build.
- *On the GPU:* old and new self-play search the same 4,851,083 leaves in 64 steps (fast mode) and the same 600,504 in 8 strict-mode steps.

#lead[Result.] CPU numbers are medians of 15 interleaved old and new pairs on 2-player base games, GCC 16 (Clang, which builds the Python extension, gives 5.8× and 1.9×). The GPU rows are two interleaved pairs of 64 self-play steps with `2p-graph-m-3` at the continued runs' settings (512 games, 1,600-sim recorded searches, half-precision kernels, 256 MB cache).
#figure(
  btable(
    columns: (1fr, auto, auto, auto),
    align: (left, right, right, right),
    header: ([Measure], [Before], [Now], [Ratio]),
    [Allocations per copy of a mid-game game], [77], [2], [],
    [Copy and destroy (ns)], [2,101], [309], [6.5×],
    [A child node: copy, play a move, destroy (ns)], [2,501], [688], [3.6×],
    [Allocations per simulation], [210], [30], [],
    [Search with a stand-in network, 1 thread (sims/s)], [69,145], [131,355], [1.9×],
    [The same, pool of 4 threads (sims/s)], [127,886], [222,885], [1.9× (noisy: 1.4 to 2.3)],
    [*Self-play on the GPU (s per step)*], [*1.635*], [*1.572*], [*1.04×*],
    [Self-play decisions per second], [313.2], [325.7], [1.04×],
  ),
  caption: [The four GPU runs: 1.638 and 1.631 s a step before, 1.573 and 1.571 after.],
) <tab:az-bitboard>
- *The engine alone is nearly twice as fast; self-play is 4% faster.* With a real network a step waits on the GPU's forwards and on the main thread's packing and bookkeeping, and the trees were already freed on the worker threads (@exp:az-free-trees). An iteration of the continued runs goes from about 116 s to about 112 s.
- *Where it matters more:* anything that searches with a cheap evaluator or on the CPU alone. The search evals: the next standard row (@exp:az-graph-m-revive) ran at 24.5 games a minute against 23.6 and 23.3 for the two rows before it, about 1.04×; different nets, so not a clean pair.
- *Cost:* a game object grew from 3,232 to 7,920 bytes because the storage is inline. A 256-simulation tree takes 1.74 MB against 1.64 MB at 2 players and 1.86 against 1.93 MB at 4.
- *Provenance:* the engine's code hash changes, so records and caches made after the merge carry a new hash for identical play.

#repro(```sh
# engine: copy cost and CPU search, old against new
cmake --build build-bench --target cppanatron_copy_bench cppanatron_search_bench
build-bench/cppanatron_copy_bench 2 11 32 256 1
build-bench/cppanatron_search_bench pool 2 256 256 4
pytest engine/cppanatron/tests/python      # golden trajectories among them
# self-play on the GPU, run once in a checkout of each engine
python tools/eval_cache_check.py --config runs/az-2p-graph-m-uniform/main+1500/config.json \
  --ckpt runs/az-2p-graph-m-uniform/main+900/checkpoints/e001800.pt --cache-mb 256
```)

=== The engine's state in place: no allocation in a board copy #chip("done") <exp:az-flat-state>
#meta(
  dates: "2026-12-12 to 2026-12-13",
  owner: "Marco (\"let's do 1\", after a look at Elliot Arledge's C and CUDA environments)",
  config: "engine branch flat-state at e11f589 (from 5367621); branch wt/flat-state; merged into main on 2026-12-13 as engine 33f50a4",
  wandb: (),
  records: ("report/data/az-flat-state-b1-old.json", "report/data/az-flat-state-b1-flat.json"),
)
#tldr[Marco asked how Elliot Arledge's GPU environments (Counter-Strike 2, Minecraft, Craftax) get their speed and whether Catan could have the same. A CUDA engine would not pay here: the network, not the engine, limits PPO, and tree bookkeeping limits self-play. The part of his recipe that does apply is the state: one flat struct per game, no pointers, nothing allocated per step. The engine now keeps its state that way. A copy of a game was 7.7 KB in about a hundred heap blocks and is one block of 8 KB plus the list of legal actions. The games are the same, bit for bit. On yang (GTX 1080, i7-7700K) `graph-s` self-play goes from *120.5 to 104.8 s an iteration (1.15×)* and the card is now the limit (95% busy, from 83%); the CPU's own time in an iteration falls from *90 s to 32 s*, so with a card twice as fast the trace predicts 52 s against 91 s. Built on a branch; not merged, and the bots need a new tag to run from it.]

*Question.* Does keeping the game's state in fixed arrays, as the fast C environments do, remove the CPU cost of search that @exp:az-hardware found?

#lead[How his environments work] (read from his repositories on 2026-12-12; none of it run here).
- *Three designs.* `craftax.cu` steps the game on the GPU, one thread an environment: 312M steps a second alone, about 30M with a small policy in the loop and 7 to 8M while training (RTX PRO 6000). `netherite` (Minecraft 1.7.10) steps its worlds on the CPU and uses the GPU for the ray-cast observation and the policy: 283,000 steps a second with the learner on (RTX 3090). `cs2.c`'s 945,000 frames a second are mostly its ray-traced 64×64 renderer.
- *What they share.* Each environment is one flat struct with no pointers and no allocation per step, the same source for CPU and GPU; every optimisation is held to a bit-exact reference by a trajectory hash; the trainer is native, around a policy of a few hundred units.
- *His own rule for placement:* small flat state goes on the GPU, large branching worlds step faster on CPU cores, and a CUDA rewrite is worth it only when stepping is over 60% of training time.
- *For us.* Catan's state is small and would fit the GPU. But a `graph-m` PPO epoch is 96 to 98% network (@exp:az-hardware), and the engine alone already steps 300,000 decisions a second on yang's 8 threads against the 6,000 to 60,000 a second our trainers use. His numbers say the same from the other side: 312M steps a second become 7M once a small network learns from them.

#lead[Change] (engine only; nothing under `src/catanrl` changes).
- *Board.* Buildings, roads, the spots still open and every color's road networks were `std::map` and `std::set`; they are arrays and bit sets indexed by the map's node and edge slots. The map gained each node's neighbors and edges by slot.
- *Game.* Seats, their pieces, the deck, the discards owed and the trade's answers were `std::vector`; they are fixed arrays with a length.
- *Left as it was.* The list of legal actions is still a `std::vector` (an action can hold a list of cards), and the random generator is still the 2.5 KB Mersenne Twister, which the golden tests fix.
- *Merged into main, 2026-12-13* (Marco: "merge the yang speedups into main"). Main's engine already held an earlier rewrite of the same code (@exp:az-bitboard), so the gain over main is smaller than over the old base. On this box, one thread, beside a training run: a search of 512 simulations in 64 games runs at 208,500 simulations a second against main's 141,500 (1.47 times); a copy of a game takes 123 ns against 307 ns; two-player self-play in the vector env is level (69,200 against 66,800 decisions a second, inside the #sym.plus.minus 5% spread). All 36 recorded games and main's golden games keep their digests. Main's bit-mask header `slots.hpp` is removed, the merged layout replaces it. The limits on a map are raised to 256 land nodes and 320 land edges, since main's golden six-player extension map has 216 and 306; a game is 8,208 bytes for it instead of 7,680.
- *New limits.* As written on yang, before the merge raised the first two: a board plays on at most 192 land nodes and 256 land edges (a hexagon of radius 4 has 150 and 210; our largest map, a 30-tile blob, at most 122 and 151) and holds at most 48 road networks; a seat has at most 32 roads, 16 settlements and 16 cities, a deck at most 64 cards. Rules or maps past them are refused.

#lead[The same games.]
- *Template maps.* A new tool, `cppanatron_trajectory_hash`, hashes everything each step of a random game shows (state, legal actions, road networks, the copies played on from): 36 cells of players (2, 3, 4, 6), maps and rules (base, OpenHex's, the extension's bank and deck), 1.0M steps. The hashes are those of the engine before.
- *Generated maps.* 408,000 steps of random games on blob, extension and hexagon maps through the Python API, both rule sets: the same.
- *VecEnv.* Every array of 1,500 steps of four scenarios (self-play, against F, against R, mixed maps): the same.
- *Self-play.* Both arms of the timing below sent the same 5,866,500 rows to the network in iteration 1 and had the same replay sizes after every iteration.
- *Tests.* The engine's C++ suites and its 667 Python tests (the differential tests against Catanatron among them), this repo's fast tier (1,331 passed), and the board, search and hash runs under the address and undefined-behaviour sanitizers. A new test counts allocations: none in a board copy, one in a game copy.

#lead[Result.]
#figure(
  btable(
    columns: (1fr, auto, auto, auto),
    align: (left, right, right, right),
    header: ([], [Before], [In place], [Ratio]),
    tgroup(4)[Search alone, a network that answers at once (`cppanatron_search_bench`, 2p)],
    [Simulations a second, 1 thread], [72,500], [201,000], [2.8×],
    [Simulations a second, 8 threads], [231,000], [439,000], [1.9×],
    [A round of self-play's remove and search, 256 trees of 1,024, s], [1.79], [0.65], [2.8×],
    [The same with tree reuse, s], [1.28], [0.49], [2.6×],
    tgroup(4)[VecEnv, decisions a second in `step`, 8 threads],
    [2p self-play], [300,800], [369,500], [1.23×],
    [2p against F], [19,900], [61,000], [3.1×],
    [4p mixed maps, self-play], [245,300], [296,400], [1.21×],
    [4p mixed maps, against R], [168,200], [252,100], [1.50×],
    tgroup(4)[`graph-s` self-play on yang, `tools/gpu_bench.py b1` (iterations 4 and 5)],
    [Seconds an iteration], [120.5], [*104.8*], [1.15×],
    [Leaves a second], [47,700], [55,200], [1.16×],
    [GPU busy share], [83%], [95%], [],
    [Main thread waiting for the GPU], [21%], [68%], [],
    [CPU time in an iteration (the trace with an instant card), s], [90.5], [31.9], [2.8×],
    [Predicted with a card 2× as fast, s], [90.8], [52.4], [1.7×],
    [Predicted with a card 4.3× as fast (an L40S against a 2070 Super), s], [90.5], [32.0], [2.8×],
  ),
  caption: [The engine before (5367621) and with its state in place (e11f589) on yang: GTX 1080, i7-7700K, 8 threads. Search and VecEnv rows are medians of runs in the order old, new, new, old. The predictions replay each arm's recorded GPU calls with a faster device.],
) <tab:az-flat-state>
- *Self-play is now limited by the card.* Before, an iteration on yang needed 90 s of CPU whatever the card; now 32 s. On the GTX 1080 that buys 1.15×; the rest shows only with a faster card or a cheaper network.
- *Against F the engine is 3× as fast:* F copies the game for every move it weighs.
- *Where search time goes now* (`perf`, the search benchmark): 29% in the tree's own selection and backup, 6% copying games, 3.5% in `malloc`. The engine is no longer the place to look.

#lead[Limits of the measurement.] One run of five iterations an arm, the old arm first, with another session's jobs on the CPU (load average 3 to 5 in both). Not measured: this box's RTX 2070 Super, `graph-m` self-play, PPO (whose collection was 2 to 4% of an epoch), evals and the deployed search.

*Next.* Merge the engine branch and bump the submodule (Marco's call; tagged bots need a new tag). A CUDA engine stays unsupported by these numbers. If search in the learned model loses to search in the engine, an exact engine on the GPU under a GPU tree is the fallback, and this struct is what it would start from.

#repro(```sh
# engine, from engine/cppanatron: the gate and the benchmarks, each build in its own directory
cmake -S . -B build/flat -DCMAKE_BUILD_TYPE=Release && cmake --build build/flat -j
./build/flat/cppanatron_trajectory_hash 20 4000        # the same lines from both builds
./build/flat/cppanatron_search_bench pool 2 64 2048 1  # then: pool 2 256 2048 8 | churn 2 256 1024 8 4 6 | reuse ...
.venv/bin/python engine/cppanatron/tools/bench_vec_env.py --envs 1024 --steps 200 --threads 1 8
env -u WANDB_API_KEY WANDB_MODE=disabled .venv/bin/python tools/gpu_bench.py b1 --iterations 5 --runs RUNS --out OUT
.venv/bin/python tools/gpu_bench.py predict OUT/b1.trace.npz --speedup 2 --speedup 4.3
```)

=== Several self-play processes on one rented card, and what \$100 buys #chip("done") <exp:az-modal-scale>
#meta(
  dates: "2026-11-17",
  owner: "marco",
  config: "tools/modal_bench.py, jobs l40s-b1-x4, -x6, -x8 (wt/modal 752d2e4, unmerged)",
  wandb: (),
  records: (),
)
#tldr[Marco (2026-11-16): how fast and how expensive would AlphaZero training be on Modal with an L40S and 64 vCPUs, what would \$100 buy, and would training from random weights make sense? Measured for \$2.70. One self-play process leaves the L40S idle 75 to 82% of the time (@exp:az-hardware), so several independent trainers share one card: 4, 6 and 8 of them make 164, 198 and 207 iterations an hour together, against this box's 42.7. The card is full from about six. At \$3.97 an hour that is \$19 to \$20 per 1,000 iterations: \$100 buys about 5,000 iterations (0.9M games, 41 to 43M recorded positions) in 25 h, and the whole fr3 line so far (2,700 iterations) would take 13 h and \$52. It needs a multi-process trainer, which is not built. From random weights \$100 is about one Canopy-sized run, which likely ends below fr3. Nothing is queued.]

*Question.* How many self-play processes does one L40S feed, and what does an iteration then cost?

#lead[Setup.] K full trainers at once on one L40S with 32 physical cores (64 vCPUs) and 64 GiB, each running e1800's stored config for 5 iterations (512 games × 64 steps, 600-visit full searches on a quarter of the moves, fused half-precision kernels) with 32 / K threads. They share nothing but the card, so this measures the hardware, not a trainer.

#lead[Result.]
#figure(
  btable(
    columns: (auto, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr),
    align: (left, right, right, right, right, right, right),
    header: ([Processes × threads], [s an iteration, each], [Iterations an hour, all], [× this box], [Leaves a second, all], [Card busy], [\$ per 1,000 iterations]),
    [1 × 8], [82.7], [43.5], [1.02], [69,700], [18%], [59],
    [1 × 32], [64.2], [56.1], [1.31], [87,900], [25%], [71],
    [4 × 12], [87.7], [164.2], [3.85], [259,900], [77%], [24.2],
    [6 × 8], [108.9], [198.4], [4.65], [314,300], [98%], [20.0],
    [8 × 6], [139.2], [206.9], [4.85], [328,200], [100%], [19.2],
  ),
  caption: [One L40S. The first two rows are from @exp:az-hardware (2026-11-15; the first on 8 cores at \$2.58 an hour); the others cost \$3.97 an hour (32 cores, 64 GiB). This box makes 42.7 iterations an hour. Peak GPU memory 8.0, 11.6 and 16.8 GiB; a batch's round trip takes 3.6, 7.0 and 13.6 ms, and the main threads wait for the card 2–3%, 6–7% and 19–21% of the time.],
) <tab:az-modal-scale>

*Reading.*
- *Why it stops at about six.* The processes are not batched together: each has its own CUDA context and the card runs one batch at a time. A real evaluator call, with its uploads and downloads, runs at about 302,000 rows a second, and one process asks for 70,000 to 88,000, so four or five fill the card.
- *Why one process does not use more threads.* Only about a third of its main thread's time is spread over threads (@exp:az-hardware): four times the cores give 1.29×.
- *A correction.* An estimate given to Marco before this was read, that one shared inference process could give up to 1.6× more, used the bare forward's 520,000 rows a second. The call the search makes is 302,000, so that gain is not supported. What would raise the ceiling is cheaper transfers (42% of a call) or a second card.
- *What \$100 buys.* 25.2 h at \$3.97 an hour: 5,000 to 5,200 iterations, 41 to 43M recorded positions, about 0.9M games, or five days of this box in a day. The fr3 line's 2,700 iterations: about 13 h and \$52.
- *From random weights* (Marco's thought, for a less sharp start). Canopy's run from scratch was about 47M recorded positions (@exp:az-canopy-diff), the size \$100 buys; its raw net scores 30.5% against ours and its search 33.0% (@exp:canopy-raw-vs-raw, @exp:canopy-search-gpu). fr3's PPO made 1.0B decisions in 32 h on this box for free, and PPO makes about 44× the decisions a second of searched self-play. Visit-count targets sharpen any net as it trains, and pruned targets already handle fr3's sharp start (@exp:az-kata). So \$100 from scratch likely ends below fr3.
- *Other savings, not measured.* Fewer cores and less memory per process; evals at home; freeing trees off the main thread matters less once the card is the limit. An H100 would need more than twice the L40S's throughput to pay.
- *Not built.* A trainer with several self-play processes feeding one learner and one replay, and an AlphaZero resume tested on Modal. The trainer is one process today.

*Next* (Claude's suggestion, not queued). If a softer start is the aim, start AlphaZero from an early PPO checkpoint instead of random weights: most of PPO's cheap games, a policy that is not yet saturated.

#repro(```sh
# from the wt/modal worktree
modal run tools/modal_bench.py --job l40s-b1-x6 --out OUT   # l40s-b1-x4 | l40s-b1-x8
```)

=== Auxiliary targets: each seat's final VP and the turns left #chip("done") <exp:az-aux>
#meta(
  dates: "2026-11-15",
  dates-label: "proposed",
  owner: "assistant",
  wandb: (),
  records: (),
)
#tldr[Claude's suggestion, approved by Marco on 2026-11-15. KataGo trains its trunk on more than win or loss: ownership and score heads give many labels per position and are dropped at play time (about 1.65× training speed in its ablation). Catan's analogs: each seat's final VP and the number of turns left. Trained in the bundled run (@exp:az-bundle): the head learned its targets, and the search gained no measurable amount.]

- *Why.* A game gives the value head one bit. Final VP and game length are known for every stored position once its game ends, at no extra self-play.
- *Heads.* Two small heads on the pooled state, trained with small weights beside the policy and value losses and never read at play time: the search, the kernels and the deployed bots use the same logits and values as without them.
- *Readouts.* Both losses on W&B, with the mean error in VP and in turns.

#lead[As built.]
- *Switch.* `model.args.outcome: true`, off by default; merged 2026-11-15.
- *Head.* One extra head beside the policy and value heads, 135,938 parameters on `graph-s`, run only by the trainer's learning step. Targets: each seat's final VP over the points to win and the turns left over 100, Huber loss.
- *Weights.* `outcome_vp_coef` and `outcome_turns_coef`, both 0.5 in the bundle: an estimate, not tuned.
- *Labels.* Stored with each replay position once its game ends (6 more bytes; 6,033 a position with the dice input); positions of games cut at the turn limit are masked.
- *Check on the GPU.* With the head in the network, self-play and the evals give the same logits and values as without it. In 6 learning steps the mean error fell from 6.9 to 2.0 VP and from 19 to 7.6 turns (2.1 and 8.0 on positions not trained on).
- *Logged.* `train/outcome_vp_loss`, `train/outcome_turns_loss`, `train/outcome_vp_mae` (in VP), `train/outcome_turns_mae` (in turns) and the same under `oos/`.

*Result (@exp:az-bundle).* The head learned its targets: 1.6 VP and 6.6 turns of error on positions not trained on, from 2.2 and 8.5 early in the run. The value head is about 1% more accurate than e1800's on shared positions (Brier 0.1148 against 0.1159, @exp:az-similarity), and the search gained +0.75 pp (interval −1.6 to +3.1), with the dice input in the same run. Its own effect is not separated.

=== 900 more iterations with the dice input and auxiliary targets: `az-2p-bundle` #chip("done") <exp:az-bundle>
#meta(
  dates: "2026-11-15 19:20 – 2026-11-16 19:24",
  owner: "marco",
  config: "configs/experiments/az-2p-bundle.yaml",
  wandb: (("az-2p-bundle-main-da6d1382", "az-2p-bundle/main"),),
  records: ("b5483151",),
)
#tldr[Marco (2026-11-15): bundle everything into the continued training first and ablate later; the goal is the best 1v1 bot. e1800 continues for 900 iterations with the dice input (@exp:dice-input) and the auxiliary targets (@exp:az-aux) on. After 160,906 more games the last checkpoint scores 63.70% on e1800's 2,000 held-out games: +0.75 pp over e1800 (interval −1.6 to +3.1, p = 0.56). No measurable gain; the 900 iterations before it gained 2.65 pp. The network does read the dice state, the new head learned its targets, the critic is about 1% more accurate (@exp:az-similarity) and the raw policy is 3.8 pp stronger (@exp:az-raw).]

*Question.* How strong is the search after 900 more iterations with both additions?

#lead[Setup.]
- *Run.* From `az-2p-kata/main+1500@e1800` (`2p-graph-s-6`) under its own recipe (@exp:az-kata-1800), with the new input weights at zero and the new heads beside the old ones, so iteration 0 plays exactly as e1800. The replay starts empty: e1800's stored positions have neither the dice state nor the new labels.
- *Eval.* No selects. One row at the end: the last checkpoint in the 1,024-sim search against `BELIEF(fr3, 16 worlds)` on e1800's 2,000 held-out games (62.95% there), paired by game. The paired difference has a standard error of about 1.2 pp, so about 3.4 pp is detectable at 80% power.
- *What the row can say.* The gain over e1800 mixes the input, the targets and 900 more iterations; the last 900 iterations alone gained 2.65 pp. The row says how good the new bot is, not what each part gave: that is for the ablations.
- *Start.* The optimizer and the replay start fresh; the first learning step comes when 50,000 positions are stored, after about 6 iterations.
- *Cost.* About 21 h of self-play at 84 s an iteration (measured in the GPU check: 68,300 leaves a second, 98.5% of e1800's pace) and 2.3 h for the row, about 10% of the wall-clock. Due about 19:00 on 2026-11-16.
- *Not in the bundle.* `graph-m` (@exp:az-graph-m: the fused kernels do not fit it yet) and the search changes of @exp:search-stratified and @exp:search-paired-root, parked after @exp:search-noise.

#lead[GPU check before the launch.]
- *Tool.* `tools/bundle_smoke.py`: 8 iterations of the real config, learning from 2,000 positions.
- *Iteration 0 is e1800.* The e0 checkpoint holds e1800's weights, zeros on the dice input and the new head; on the fused kernels (full precision, the eval's; half precision, self-play's) its logits and values equal e1800's bit for bit on 1,032 positions.
- *Kernels against plain PyTorch.* With trained dice weights the fused kernels are within 4e-6 on the values, the same as e1800 without the input (4.4e-6).
- *Learning.* All losses finite; the two new losses fall (@exp:az-aux); the dice weights leave zero (@exp:dice-input).
- *Two thresholds corrected.* The tool first printed FAIL: it asked plain PyTorch on the GPU for bit equality (off by 3e-6, the same best move) and the fused values for 1e-6 of plain PyTorch. e1800 itself misses both, so they now stand at rounding and at the kernel tests' 1e-5.

#lead[Result.]
#figure(
  btable(
    columns: (1fr, auto, auto, auto, auto),
    align: (left, right, right, right, right),
    header: ([Network inside the 1,024-sim search], [Score vs fr3's fair raw bot], [Wins of 2,000], [Bundle paired against it], [p]),
    [fr3, the start], [53.85 #ci[51.7][56.0]], [1,077], [+9.85 pp (484 vs 287)], [1e-12],
    [e300 (55,100 games)], [57.70 #ci[55.5][59.8]], [1,154], [+6.00 pp (414 vs 294)], [0.000007],
    [e900 (165,300 games)], [60.30 #ci[58.1][62.4]], [1,206], [+3.40 pp (360 vs 292)], [0.009],
    [e1800 (329,200 games)], [62.95 #ci[60.8][65.0]], [1,259], [+0.75 pp (301 vs 286)], [0.56],
    mid,
    [Bundle, 900 more (490,100 games)], [63.70 #ci[61.6][65.8]], [1,274], [], [],
  ),
  caption: [`heldout-2p-fr`, first 1,000 boards in both seat orders, the same 2,000 games in every row; McNemar's exact test on the games only one of the pair won.],
) <tab:az-bundle>
- *Strength.* 63.70% (69.2% moving first, 58.2% second). Against e1800 on the same games: +0.75 pp, interval −1.6 to +3.1, 301 games won only by the bundle and 286 only by e1800.
- *Reading.* The two additions and 900 more iterations together did not move the search by an amount this row can see. The row cannot tell "nothing" from "the earlier rate": e900 to e1800 gained 2.65 pp, which is inside the interval. A gain above about 3 pp is ruled out.
- *Dice input.* The network uses it, a little. Its weights grew from zero to norm 2.25. On 512 probe positions, the network with the true dice state against the same network told the dice are fair: a different top move on 3.3% of positions, policies 0.017 nats apart on average (0.57 at most), values 0.018 apart.
- *Auxiliary targets.* On positions not trained on, the head's error fell from 2.2 to 1.6 VP and from 8.5 to 6.6 turns over the run. On each run's own fresh games the value head's Brier score is the same (0.129 against e1800's 0.128); on one shared set of positions it is slightly better, 0.1148 against 0.1159 (paired interval −0.0020 to −0.0003, @exp:az-similarity).
- *Net.* It picks e1800's top move at 94.1% of probe positions. Policy loss 0.276 (0.288 at e1800's end), value loss 0.384 (0.385).
- *Time.* 24.1 h: 21.2 h of self-play (84 s an iteration, 68,300 leaves a second, 7.36M recorded positions) and 2.4 h for the row, 10% of the wall-clock.
- *Without the search* (@exp:az-raw). The bundle's raw policy is better than e1800's: 53.4% against raw fr3 where e1800 scores 49.6%, +3.82 pp on the same 5,000 games (p = 1.5e-6). The gain shows without the search and barely inside it.
- *Caveats.* The replay and the optimizer started fresh, which the earlier 900 iterations did not have to pay for: the replay took about 60 iterations to fill. One row against one opponent at one search size; the parts are not separated.
- *Registered* as `2p-graph-s-7` (`az-2p-bundle/main@e900#ad8c2caf507b`). OpenHex keeps e1800 (`catanrl-1v1-search-v3.1`): the row gives no reason to swap.

#repro(```sh
python tools/bundle_smoke.py --runs <scratch dir>   # the GPU check, ~15 min
catanrl run configs/experiments/az-2p-bundle.yaml
```)

=== Does the better search net play better without the search? #chip("done") <exp:az-raw>
#meta(
  dates: "2026-11-16 19:27 – 20:18",
  owner: "marco",
  config: "configs/experiments/az-raw-2p.yaml",
  wandb: (("az-raw-2p-main-33c6f1fc", "az-raw-2p/main"),),
  records: ("8acb3c3d", "cc9d754a", "753ffd65", "fef53cfd"),
)
#tldr[Marco (2026-11-16): compare the raw policies of the checkpoints, to see whether a net that is better inside the search is also a better raw policy. Through e1800 it is not: without search e300, e900 and e1800 score 47.6%, 49.1% and 49.6% against raw fr3, while inside the search they gained 3.85 to 9.10 pp. The bundle's net is the exception: 53.4% raw, +3.8 pp over e1800 (p = 1.5e-6), though inside the search it gained only +0.75 pp.]

*Question.* From fr3 to e300, e900 and e1800 the search gained 3.85, 6.45 and 9.10 pp against the fair raw fr3 bot. Did the raw policy gain too?

#lead[Setup.]
- *Bots.* The fair raw bot (`BELIEF:worlds=16`) of e300, e900, e1800 and the bundled run's last checkpoint, each against the same of fr3. No search on either side.
- *Games.* All 2,500 boards of `heldout-2p-fr` in both seat orders, 5,000 games a row: ±1.4 pp at 50%, and between two checkpoints 2 to 3 pp is detectable at 80% power (2.8 pp unpaired; about 2 pp if pairing by game works as well as in the search rows, not checked for raw bots). The first 1,000 boards are the search rows' boards.
- *Reading.* Each checkpoint gets two numbers against the same opponent, with the search and without. Raw scores that rise with the search scores say self-play improves the policy itself; flat raw scores say the gain lives in what the search does with the net (its value, or its second and third choices).
- *Cost.* About 13 min a row (2.7 min per 1,000 games in @exp:recipe-transitivity), under 1 h for the four rows.
- *Not planned.* A round robin among the checkpoints (6 more pairs).
- *Config.* `configs/experiments/az-raw-2p.yaml`, launched once with the four rows; e900 is `az-2p-kata/main+600-fast-noselect@e900#713c7a0a818a`.
#lead[Result.]
#figure(
  btable(
    columns: (auto, auto, auto, 1fr, auto),
    align: (left, right, right, right, right),
    header: ([Network], [Raw], [Wins of 5,000], [Paired with the row above], [In the search]),
    [fr3, the start], [50 by symmetry], [], [], [53.85],
    [e300], [47.58 #ci[46.2][49.0]], [2,379], [], [57.70],
    [e900], [49.06 #ci[47.7][50.4]], [2,453], [+1.48 pp (866 vs 792), p = 0.07], [60.30],
    [e1800], [49.60 #ci[48.2][51.0]], [2,480], [+0.54 pp (800 vs 773), p = 0.51], [62.95],
    [Bundle], [53.42 #ci[52.0][54.8]], [2,671], [+3.82 pp (876 vs 685), p = 1.5e-6], [63.70],
  ),
  caption: [Score in % against fr3's fair raw bot. Raw: the network as a fair raw bot (`BELIEF`, 16 worlds, no search) on all 2,500 boards of `heldout-2p-fr` in both seat orders, the same 5,000 games in every row; McNemar's exact test. In the search: the 1,024-sim rows of @tab:az-bundle (2,000 games).],
) <tab:az-raw>
- *Through e1800: no.* The raw policy did not follow the search. e300 is below fr3 (47.58%, p = 0.0007 against 50%); e900 and e1800 are level with it. From e300 to e1800 the raw policy recovered 2.0 pp (p = 0.018) while the search gained 5.25 pp. By the reading set before the rows, the search's gain lives in what the search does with the net (its value, or its second and third choices), not in a better first choice.
- *The bundle: yes.* 53.42%, above fr3 (p = 1e-6) and +3.82 pp over e1800 (interval +2.3 to +5.4). Against e900 it is +4.36 pp and against e300 +5.84 pp.
- *Likely the dice input, not shown.* A raw bot has no chance nodes, so the dice state reaches its move only through the input; the search already rolls from the exact odds, and there the bundle gained +0.75 pp. The 900 iterations before the bundle, without the input, moved the raw policy by +0.54 pp. The outcome head and the fresh replay are in the same run, so the row does not separate them.
- *Seats.* Moving first and second: e300 50.8% and 44.4%, e900 52.6% and 45.5%, e1800 53.9% and 45.3%, the bundle 57.6% and 49.2%.
- *Cost.* 13 min a row, 51 min in all. No game hit the turn limit.
- *Not measured.* The checkpoints against each other, and the raw bot of the bundle told the dice are fair (which would test the dice reading).

#repro(```sh
catanrl run configs/experiments/az-raw-2p.yaml
```)

=== How the checkpoints differ: value and policy similarity over training #chip("done") <exp:az-similarity>
#meta(
  dates: "2026-11-16 20:19 – 20:22",
  owner: "marco",
  config: "tools/checkpoint_similarity.py; report/data/az-similarity.json",
  wandb: (),
  records: (),
)
#tldr[Marco (2026-11-16): a difference measure between the critics of the checkpoints, and a similarity matrix between checkpoints over time. 111 checkpoints from fr3 to the end of the bundled run read the same 20,000 positions. The critic changed once, in the first 25 iterations, and its accuracy has been flat from e150 to e1800; the bundle moved it a little and made it slightly more accurate (Brier 0.1148 against 0.1159, paired interval −0.0020 to −0.0003). The policy has drifted at a steady pace the whole way, with no jump where the recipe changed.]

*Question.* How far does each checkpoint's value and policy sit from every other's, and does the net drift steadily, settle, or jump where the recipe changed (e410's faster self-play, the bundle's new input and head)?

#lead[Setup.]
- *Checkpoints.* Every 25 iterations: 74 from fr3 to e1800 and 37 of the bundled run.
- *Positions.* About 20,000, a few from each of 2,000 games on boards outside the training pool, played by the raw policies of fr3, e900, e1800 and the bundle's last checkpoint in equal shares, so that no one checkpoint's style sets the sample. Each position is encoded with and without the dice state, for the nets that read it and those that do not.
- *Value matrix.* For each pair of checkpoints, the mean absolute difference between their win probabilities for the seat to move.
- *Policy matrix.* For each pair, the share of positions where both prefer the same move, and the mean divergence between the two policies.
- *Against the outcome.* Each checkpoint's value scored against who won the game (Brier score and log loss), to tell a critic that moved from one that got better.
- *Cost.* Network forwards only: minutes on the GPU.
- *As run.* 2,000 games (none cut at the turn limit), 20,000 positions, 111 checkpoints: 45 s to play and under 2 min to score on the GPU. Tool: `tools/checkpoint_similarity.py` (`play`, `score`, `report`; 12 tests).

#lead[Result.]
#figure(
  grid(columns: (1fr, 1fr), gutter: 6pt,
    image("../figures/az-similarity-value.png", width: 100%),
    image("../figures/az-similarity-policy.png", width: 100%),
  ),
  caption: [Every checkpoint against every other on the same 20,000 positions, by iteration (the bundle is 1,800 to 2,700). Left: mean absolute difference of the win probabilities; darker is further apart. Right: share of positions with the same preferred move; darker is closer. Lines mark where one run hands over to the next.],
) <fig:az-similarity>
#figure(
  btable(
    columns: (1fr, auto, auto, auto, auto),
    align: (left, right, right, right, right),
    header: ([Checkpoint], [Brier vs who won], [Value distance to fr3], [Same top move as fr3], [Same top move as e1800]),
    [fr3 (e0)], [0.1244 #ci[0.1201][0.1288]], [0], [100%], [84.3%],
    [e150], [0.1165 #ci[0.1111][0.1218]], [0.064], [93.3%], [],
    [e300], [0.1160 #ci[0.1106][0.1214]], [0.066], [90.7%], [86.6%],
    [e900], [0.1156 #ci[0.1103][0.1210]], [0.066], [87.1%], [91.8%],
    [e1800], [0.1159 #ci[0.1103][0.1216]], [0.077], [84.3%], [100%],
    [Bundle, 900 more], [0.1148 #ci[0.1093][0.1203]], [0.072], [83.0%], [93.1%],
  ),
  caption: [Brier score of the win probability against the game's winner, with intervals from a bootstrap over games (the rows share positions, so differences are far tighter than the intervals: see the text). Value distance: mean absolute difference of the win probabilities.],
) <tab:az-similarity>
- *The critic changed once.* 25 iterations of self-play moved fr3's win probabilities by 0.069 on average, the largest step between neighbouring checkpoints anywhere (the median step is 0.011). Its Brier score fell by 0.0080 by e150 (interval −0.0093 to −0.0067). fr3's critic was the less decided one: its win probabilities sit 0.26 from one half on average, the later ones 0.32.
- *Then it wandered.* From e300 to e1800 any two critics are about 0.02 apart whether 300 or 900 iterations lie between them, not far above the 0.011 between neighbours, and the Brier score did not move (e1800 against e300: −0.0001, interval −0.0008 to +0.0006). The 5.25 pp the search gained over those iterations did not come from a more accurate critic on these positions.
- *The bundle moved it.* The bundle's critics form a block of their own: 0.027 from the earlier ones, where 900 iterations used to give 0.021. They are slightly more accurate: e900 of the bundle against e1800, −0.0011 in Brier (interval −0.0020 to −0.0003, paired over games), about 1%. Which of the dice input and the outcome head did it is not separated.
- *The policy drifts steadily.* Neighbouring checkpoints prefer the same move on 98.6% of positions, 300 iterations apart on 95.9%, 900 apart on 91.1%, and the agreement with fr3 keeps falling: 90.7% at e300, 87.1% at e900, 84.3% at e1800, 83.0% at the bundle's end. No jump at e410 (the faster self-play) or at the bundle's start; the bundle's policy moved no faster than before (93.1% agreement with e1800 after 900 iterations).
- *With @exp:az-raw.* The policy kept moving while the critic's accuracy and the raw policy's strength stood still through e1800. What the search gained from those nets is not visible in either readout.
- *Caveats.* The positions come from raw policies sampled at temperature 1, not from search self-play or from the search's own nodes, where the nets are actually read. Top-move agreement ignores how close the alternatives are.

#repro(```sh
python tools/checkpoint_similarity.py play --games 2000 --device cuda --out positions.npz \
  --players az-2p-kata/main@e0 az-2p-kata/main+600-fast-noselect@e900 az-2p-kata/main+1500@e1800 az-2p-bundle/main@e900
python tools/checkpoint_similarity.py score positions.npz --device cuda --out scores.npz \
  --run az-2p-kata/main --run az-2p-kata/main+600 --run az-2p-kata/main+600-fast \
  --run az-2p-kata/main+600-fast-noselect --run az-2p-kata/main+1500 --run az-2p-bundle/main
uv run --no-project --with numpy --with matplotlib python tools/checkpoint_similarity.py report scores.npz \
  --json similarity.json --figures figures/
```)

=== Is self-play exploring enough? The training search against a longer, wider one #chip("parked") <exp:az-explore>
#meta(
  dates: "built 2026-11-16; not run",
  dates-label: "parked",
  owner: "assistant",
  config: "tools/explore_diag.py",
  wandb: (),
  records: (),
)
#tldr[Marco (2026-11-16) asked whether the PPO policy is fuzzy enough to explore, or whether the root noise covers it. It was not fuzzy, the noise reaches the root only, and since e900 the search's target has sat almost on the net. Claude's suggestion, approved by Marco ("yeah let's try it"): on 3,000 self-play positions of the bundle's net, compare the training search with a 16× longer one and with a 16× longer one whose prior is widened at every node, and let playouts say whether the moves they find are better. Marco's addition: a sweep of budgets up to 16,384 sims at several temperatures on the logits, which Marco wants at game level like @exp:search-depth-2p (about 17 h for three temperatures up to 4,096 sims at 1,000 games a cell, about 17 h more per 16,384 cell). Parked by Marco the same evening, before anything ran: "good for research validation and formalities but not what i need since i just want a really good bot". The tool is merged; the search agent's temperature option was started in `wt/prior-temp` and left unfinished.]

*Question.* Has the net reached what a 600-visit search can teach it, or is the search too narrow to find the moves that would still help?

#lead[Why.]
#figure(
  btable(
    columns: (1fr, auto, auto, auto, auto),
    align: (left, right, right, right, right),
    header: ([In self-play], [fr3], [e300], [e1800], [Bundle's end]),
    [Net's entropy (nats)], [0.05], [0.20], [0.28], [0.27],
    [Search prefers another move than the net], [1.0%], [2.9%], [3.7%], [3.5%],
    [Target's distance from the net (KL, nats)], [0.41], [0.075], [0.036], [0.033],
  ),
  caption: [From the runs' own logs (`search/net_entropy`, `target/overrule`, `target/kl_net`; means of the last 20 iterations, fr3: iteration 9). The target is the pruned visit distribution.],
) <tab:az-explore-why>
- *The start was saturated.* fr3's top move has probability above 0.999997 at three quarters of the positions with a choice (@exp:az-kata).
- *What the noise covers.* The root of a full search (a quarter of the moves): every legal move is tried, and the raw visit counts have 0.75 nats of entropy. The pruned target keeps a noise-forced move only if its value earns it (15–18% of the root's visits are removed). Below the root there is no noise: the prior decides, at `c_puct` 0.75.
- *It stopped moving.* Entropy has been flat since about e900 and the target is 0.03 nats from the net: the search mostly confirms the net. The logs cannot say whether that is convergence or narrowness.

#lead[Setup.] `tools/explore_diag.py`, four steps; no change to the trainer or the engine (the prior is widened through the logits the engine is handed).
- *Positions.* 3,000 decisions with at least two legal moves, a few a game, from 1,000 games of self-play as training plays it (full and fast searches, noise, temperature schedule, the true game) by `az-2p-bundle/main@e900`, on boards outside the training pool. Each is stored as board, seed and moves so far and restored exactly.
- *Arms*, each on a fresh tree per position; an arm's move is the top of its pruned target:
  - A1, A2: training's full search (600 visits, root noise), two seeds. Their disagreement is the floor.
  - C, long and narrow: 9,600 visits, otherwise as A.
  - B, long and wide: 9,600 visits and, at every node, the prior mixed 0.75 to 0.25 with a uniform one over the legal moves.
- *Grid* (Marco: "a search sweep up to 16384 sims deep on networks with different temperature applied to the action logits"): visits 600, 2,400, 9,600 and 16,384 × temperatures 1, 1.5, 2 and 4 on the logits at every node, without root noise, on the same positions. The entropy of each tempered prior is recorded, so the curves can be read against nats added (on 24 test positions: 0.29 nats at 1, 0.44 at 1.5, 0.59 at 2, 1.12 at 4; the 0.25 mix 1.06).
- *Referee.* Where arms chose different moves, each distinct move is played and the game finished 32 times by the net's own sampled policy for both seats, with the same chance seed across a position's moves. The measure is the mover's win rate after the arm's move minus after A1's, with a bootstrap over positions.
- *Reading.* If B's or C's moves differ from A1's no more often than A2's do, or win no more in the playouts, exploration is not the limit. If B finds better moves that A1 gave no visits, wider self-play is worth a run; if C finds them as well, visits are the limit, not width.
- *Power.* A 5% disagreement rate is known to ±0.8 pp. The referee's mean difference is known to about ±2.6 pp over 150 differing positions and ±1.8 pp over 300 (assumed spread, 32 playouts); 128 playouts are affordable.
- *Cost (estimates, unmeasured for big trees).* Positions about 15 min, the four arms about 15 min (61M leaves), the grid about 90 min (348M leaves), the referee minutes. A 16,384-visit tree takes about 150 MB, so 78 positions are in flight at that budget.
- *Why not at game level.* A 16,384-sim cell took 16–18 h per 1,000 games in @exp:search-depth-2p; four temperatures at three budgets and 2,000 games a cell are about 200 GPU hours. Game-level rows follow only for the cells the positions flag, first at 1,024 sims (2.4 h a row, paired with the existing rows).
- *Caveats.* Fresh trees, where training re-roots the last search's tree. Playouts by the raw policy measure a move's worth under raw play, not under the search. A temperature cannot revive a move the net puts at $e^(-31)$; the uniform mix can.
- *Status.* Built and tested on the CPU only (14 tests; the four steps chained on 24 real positions). Not verified there: the half-precision kernels under the logit wrapper, speed and memory with big trees.

#repro(```sh
python tools/explore_diag.py positions --ckpt "az-2p-bundle/main@e900#ad8c2caf507b" --out pos.npz --games 1000 --envs 500
python tools/explore_diag.py search --positions pos.npz --out search.npz --tree-gb 12
python tools/explore_diag.py search --positions pos.npz --out search.npz --tree-gb 12 --no-defaults \
  --grid-visits 600,2400,9600,16384 --grid-temps 1,1.5,2,4
python tools/explore_diag.py referee --positions pos.npz --search search.npz --out referee.npz --playouts 32
python tools/explore_diag.py report --search search.npz --referee referee.npz --out report.json
```)

=== Six more KataGo pieces in one continued run: `az-2p-tricks` #chip("done") <exp:az-tricks>
#meta(
  dates: "2026-11-17 07:15 – 2026-11-18 03:37",
  owner: "marco",
  config: "configs/experiments/az-2p-tricks.yaml",
  wandb: (("az-2p-tricks-main-e2ac082a", "az-2p-tricks/main"),),
  records: ("cc4ccbcc",),
)
#tldr[Marco (2026-11-17) asked which other KataGo tricks would help. Of Claude's list Marco approved four ("let's try 1-4 since they seem like they would increase computational efficiency") and added two for exploration ("forced playouts and root temperature could also help?"). Weight averaging was declined. All six go into one run of 900 iterations continued from the bundle's end, as in @exp:az-bundle: bundle first, ablate later. All six are built and measured on the bundle's net. The measurements say 3 needed a much smaller weight, 4 will touch about 40% of the moves, and 1, 5 and 6 will change little. *Result:* in the 1,024-sim search the new net (`2p-graph-s-8`) scores 64.65% against fr3's raw bot, +0.95 pp over the bundle on the same games (p = 0.47) and +1.70 pp over e1800 (p = 0.20): no gain this row can see. The 900 iterations took 15% less time than the bundle's (18.0 h against 21.2 h).]

*Question.* Does the bundle's net gain more from 900 further iterations with these six pieces than e1800 gained from the bundle's 900 (+0.75 pp, p = 0.56)?

#lead[Setup.] From `az-2p-bundle/main@e900` (weights only, fresh optimizer, empty replay), the bundle's config plus:
#figure(
  btable(
    columns: (auto, 1fr, 1fr),
    align: (left, left, left),
    header: ([Piece], [What changes], [Setting]),
    [1. Lower-noise value target], [The value target is the game result mixed with the search's own value of the position (Canopy mixes to 85% over 60 iterations). The search's value is weighted by the pruned visits, so noise-forced visits do not drag it.], [50% search value, ramped in over the first 60 iterations],
    [2. Policy surprise weighting], [Replay rows are drawn more often where the search disagreed with the net's prior: half the draws uniform, half in proportion to the KL of the target from the prior (KataGo).], [share 0.5; a row's weight capped at 10× the mean],
    [3. Soft policy side head], [A second policy head trained on the target raised to the power 1/4. The search never reads it; it starts as a copy of the policy head.], [temperature 4; loss weight 0.125, not KataGo's and Canopy's 8 (measured below)],
    [4. Smaller searches in decided games], [Once one seat's search value has been at least 0.9 for three searches in a row, full searches drop from a quarter to a sixteenth of the moves and fast searches from 100 to 50 visits. Recorded targets stay 600-visit ones.], [0.9, 3 searches, 1/16, 50 visits],
    [5. Forced playouts], [At the root of a full search a move that already has a visit gets at least $sqrt(2 P N)$ visits (P its prior with noise, N the root's visits). The pruned target already removes those its value does not earn.], [k = 2 (KataGo)],
    [6. Root temperature], [The root's prior is raised to the power 1/T before the noise is mixed in, in full searches only.], [T = 1.25 (KataGo's early-game value)],
  ),
  caption: [The six pieces. Every one is an optional key that leaves older configs and their hashes unchanged.],
) <tab:az-tricks>
- *What 5 and 6 can and cannot do.* Both act at the root only. The root is already the best explored node: the noise tries every legal move, the raw root visits have 0.75 nats of entropy against the net's 0.27, and 15 to 18% of root visits are pruned as noise-forced (@exp:az-explore). Below the root nothing widens the prior. A temperature of 1.25 also barely moves a prior that puts 0.999 on one move. Measured below.
- *Not included.* Weight averaging (declined). A temperature on the prior at every node, which is the piece that would reach below the root (Claude's suggestion; the knob of the parked sweep in @exp:az-explore): declined by Marco on 2026-11-17 ("let's just go with katago").

#lead[Measured before the launch (pieces 1 to 4).] The bundle's net on the CPU, the bundle's search, 6 games in flight: 1,428 decisions, 292 recorded positions, 6 finished games. A small sample; the tails are rough.
#figure(
  btable(
    columns: (auto, 1fr, 1fr),
    align: (left, right, right),
    header: ([Loss term alone], [Loss], [Gradient norm]),
    [Policy], [0.277], [0.58],
    [Value, game result only], [0.288], [0.72],
    [Value, half search value], [0.343], [0.37],
    [Bundle's whole loss], [0.571], [0.93],
    [Soft policy at weight 1], [2.471], [4.68],
  ),
  caption: [Gradient norms over all parameters on the 292 positions. The run clips the gradient at 1.0.],
) <tab:az-tricks-grad>
- *Piece 3: weight 8 would swamp the update.* At weight 1 the soft loss's gradient is already 8× the policy's and 5× the clip; at 8 the clipped update would be almost all soft policy. The soft target has 1.00 nats of entropy against the policy target's 0.23. Weight 0.125 puts it level with the policy term at the start.
- *Piece 2: the surprise is concentrated.* Mean 0.043 nats, median 0.0025, 99th percentile 1.04; 74% of positions are below 0.01. Without a cap the weighted draws have an effective sample size of 10% of the buffer and one position is drawn 43× as often as under uniform draws; with the cap at 10× it is 31%. The cap stays (Claude's guard, not KataGo's).
- *Piece 4: a large share of play is decided.* At 0.9 for three searches, 37 to 41% of decisions fall in decided games (25 to 29% at 0.95, 56 to 61% at 0.8). Their searches shrink, so iterations get faster, and they supply a quarter as many recorded positions as before.
- *Piece 1: expect little.* The search's value is barely closer to the game's result than the net's own (mean absolute gap 0.211 against 0.219) and sits 0.031 from the net. Half of the target is then nearly the net's own output: the result's signal and its noise both halve, and what is added is the search's small correction.
- *Start.* The outcome head has to be named in `init_from` to come along (`parts: [actor, critic, outcome]`, new); before this the bundle's head would have restarted from fresh weights. Checked on the CPU: all 119 of the bundle's tensors arrive unchanged, the soft head equals the policy head, and the net's outputs match the bundle's bit for bit.

#lead[Measured before the launch (pieces 5 and 6).] The bundle's net, 120 positions with at least two legal moves from 4 self-play games on held-out boards, a new 600-visit search per position with noise on, four arms on the same positions and seeds.
#figure(
  btable(
    columns: (auto, 1fr, 1fr, 1fr, 1fr, 1fr),
    align: (left, right, right, right, right, right),
    header: ([Arm], [Raw visit entropy (nats)], [Visits pruned], [Target entropy (nats)], [Target's top move differs], [Visits of the top move]),
    [As today], [0.827], [21.1%], [0.196], [–], [436.8],
    [Forced playouts, k = 2], [0.852], [21.4%], [0.195], [0 of 120], [435.2],
    [Root temperature 1.25], [0.861], [22.7%], [0.194], [2 of 120], [428.4],
    [Both], [0.885], [23.1%], [0.196], [3 of 120], [426.4],
  ),
  caption: [Root searches of 600 visits with and without pieces 5 and 6. "Target" is the pruned policy target. The share of legal moves that get a visit is 81 to 82% in every arm.],
) <tab:az-tricks-root>
- *Both are small.* Together they move about 10 of 600 visits off the top move and add 0.06 nats to the raw visits. The pruned target, which is what the net learns, has the same entropy in every arm and a different top move in 3 of 120 positions.
- *KataGo's rule forces only moves that already have a visit.* The first build forced unvisited moves too (Claude's brief, not KataGo's rule). That version reached every legal move and added 0.21 nats, and its target was just as unchanged (entropy 0.193 to 0.194, top move different in 2 of 120). Switched to KataGo's rule after Marco's "let's just go with katago".
- *Where an effect can come from.* Not the target. The move played is sampled from the raw visits over a game's first 30 moves (at a temperature falling from 1 to 0), so games vary slightly more, and the extra visits give a few side moves a better value estimate.

#lead[GPU check before the launch] (2026-11-17 07:04, `tools/tricks_smoke.py`, 8 iterations in a scratch directory, W&B off). Passed.
- *Same net as the bundle.* This run's epoch 0 gives the bundle's logits and values bit for bit on 1,032 positions, on the CPU and on the GPU through the plain, `fused` and `fused16` evaluators; the search ignores the soft head.
- *Faster.* 67 s an iteration against the bundle's 84 s (53.5 iterations an hour against 42.7), at 65,600 leaves a second (the bundle: 68,300). Piece 4 does it: 17% of the moves get a full search where the bundle's 25% did.
- *Fewer recorded positions.* About 6,000 an iteration against the bundle's 8,185, with the same 64 updates of 512 rows, so a recorded position is drawn about 5.4 times where the bundle drew it 4 times.
- *Pieces as configured.* Full searches run with forced playouts 2 and root temperature 1.25, fast and decided searches without; the value blend rises to 0.5; the surprise weights stay under the cap of 10; the outcome head starts at the bundle's errors (2.0 points, 7.9 turns).

#lead[Evals.] As the bundle: no in-run evals, one final row: the last checkpoint in the deployed search (1,024 sims) against raw fr3 on heldout-2p-fr's first 1,000 boards × 2 seats, paired by game (exact McNemar) with the bundle's row `b5483151` (63.70%) and e1800's `ea257443` (62.95%). 2,000 games give #sym.plus.minus 2.2 pp on the row and detect a paired difference of about 2.7 pp.

#lead[Result.]
#figure(
  btable(
    columns: (1fr, auto, auto, auto, auto),
    align: (left, right, right, right, right),
    header: ([Network inside the 1,024-sim search], [Score vs fr3's fair raw bot], [Wins of 2,000], [This run paired against it], [p]),
    [fr3, the start], [53.85 #ci[51.7][56.0]], [1,077], [+10.80 pp (488 vs 272)], [4e-15],
    [e300 (55,100 games)], [57.70 #ci[55.5][59.8]], [1,154], [+6.95 pp (409 vs 270)], [1e-7],
    [e900 (165,300 games)], [60.30 #ci[58.1][62.4]], [1,206], [+4.35 pp (385 vs 298)], [0.001],
    [e1800 (329,200 games)], [62.95 #ci[60.8][65.0]], [1,259], [+1.70 pp (351 vs 317)], [0.20],
    [Bundle, 900 more (490,100 games)], [63.70 #ci[61.6][65.8]], [1,274], [+0.95 pp (313 vs 294)], [0.47],
    mid,
    [This run, 900 more (650,000 games)], [64.65 #ci[62.5][66.7]], [1,293], [], [],
  ),
  caption: [`heldout-2p-fr`, first 1,000 boards in both seat orders, the same 2,000 games in every row; McNemar's exact test on the games only one of the pair won. Records `809619df`, `e917f9bb`, `4411825a`, `ea257443`, `b5483151`, `cc4ccbcc`.],
) <tab:az-tricks-result>
- *Strength.* 64.65% (68.1% moving first, 61.2% second), the highest row of the line. Against the bundle on the same games: +0.95 pp, interval −1.5 to +3.4. Against e1800: +1.70 pp, interval −0.8 to +4.2.
- *Reading.* The six pieces and 900 more iterations did not move the search by an amount this row can see, and the step is the size of the bundle's own (+0.75 pp). The line is flattening: +6.45 pp over the first 900 iterations, +2.65 pp over the next 900, +1.70 pp over the last 1,800 together (p = 0.20).
- *Speed.* 69.8 s an iteration (median) against the bundle's 84.4 s, at 66,300 leaves a second: 18.0 h for 900 iterations against 21.2 h. Piece 4 does it: 38% of decisions were in decided games and 18% of the moves got a full search (the bundle: 25%). The run played 159,919 games (the bundle: 160,906) and recorded 5.27M positions (the bundle: 7.36M), so each recorded position was drawn about 5.6 times.
- *Health.* No game was cut at the turn limit in any iteration. Value loss flat at 0.545 from iteration 100 on (the target is half search value, so it is not comparable with the bundle's 0.384); policy loss 0.679 at iteration 261 and 0.654 at the end; soft policy loss 1.42. The net picks the bundle's top move on 89.1% of probe positions at the end. The surprise-weighted draws kept an effective sample size of 47% of the buffer.
- *What it does not say.* Which piece did what: all six went in together (bundle first, ablate later), and pieces can cancel. A gain above about 3.4 pp over the bundle is ruled out; a loss is not.
- *Name.* `2p-graph-s-8` (`az-2p-tricks/main@e900#8f4cb767d188`). Not deployed: the bot on OpenHex is still e1800.

#lead[Cost.] Planned: the bundle ran 42.7 iterations an hour, which would make 900 iterations 21 h. With piece 4 the run makes about 53: about 17 h on the local GPU, plus 2.4 h for the final row (an eighth of the wall-clock). Launched at 07:15 on 2026-11-17 after `horizon-2p` was stopped (@exp:recipe-horizon) and the branches were merged. Actual: 18.0 h of self-play (51.5 iterations an hour) and 2.4 h for the row, 12% of the 20.4 h.

=== 900 more iterations for `graph-m` on deeper recorded searches, and 600 that added nothing: `az-2p-graph-m-uniform/main+300`, `main+900`, `main+1500` #chip("done") <exp:az-graph-m-deeper>
#meta(
  dates: "2026-11-23 19:30 – 2026-11-26 17:42",
  owner: "Marco (from a list of recommendations by another model, which Marco passed on)",
  config: "configs/experiments/az-2p-graph-m-uniform.yaml, forked with the overrides below",
  wandb: (("az-2p-graph-m-uniform-main-300-b441114b", "az-2p-graph-m-uniform/main+300"), ("az-2p-graph-m-uniform-main-900-5728c09a", "az-2p-graph-m-uniform/main+900"), ("az-2p-graph-m-uniform-main-1500-62ba2db7", "az-2p-graph-m-uniform/main+1500")),
  records: ("af97f759", "348e9bb4", "e0d783da", "b68edd64", "bfa482f5", "bac68ddb", "00823d23", "5340d1ac"),
)
#tldr[`2p-graph-m-2` (@exp:az-graph-m) continued from iteration 900 with three changes kept from the list (Marco, 2026-11-23: "ok yes lets do it"): recorded searches of 1,600 simulations on a tenth of the moves (were 600 on a quarter), a quarter of the fast-searched moves stored as value-only rows (were none), and learning rate 1.5e-5 (was 5e-5). *Leg one (300 iterations at 1.5e-5, 11.8 h): no gain*, 65.45% against 67.00% on the same 2,000 games (p = 0.17); the net hardly moved. *Leg two (600 more at the parent's 5e-5, 19.8 h; Marco: "lets do higher lr"): +3.0 pp.* On the rules the engine plays since 2026-11-24, iteration 1,800 scores *69.40%* in the 1,024-sim search against 66.40% for `2p-graph-m-2` on the same 2,000 games (337 games won only by the new net, 277 only by the old; p = 0.017). Registered as `2p-graph-m-3`: the best 1v1 search net so far. *Leg three (600 more on the same settings, 19.3 h): no further gain*, 69.00% against `2p-graph-m-3`'s 70.10% on the same 2,000 games (p = 0.37); `2p-graph-m-3` stays the best.]

*Question.* Does `2p-graph-m-2` (67.00% in the 1,024-sim search against fr3's fair raw bot) gain from 900 more iterations on this recipe, and is the gain already visible after 300?

#lead[Setup.] A fork of `az-2p-graph-m-uniform/main` at iteration 900: the same weights, optimizer moments and replay (500,000 positions), the same config except:
#figure(
  btable(
    columns: (auto, 1fr, 1fr, 1.7fr),
    align: (left, left, left, left),
    header: ([Change], [Before], [Now], [Why]),
    [1. Deeper recorded searches], [600 sims on 25% of the moves (6.25% in decided games), 24 leaves a round], [1,600 sims on 10% (2.5% in decided games), 64 leaves a round], [The net is trained to match its own search. This net gains 3.75 pp from 1,024 to 4,096 sims (@exp:az-graph-m), so a deeper search is a better teacher than the 600-sim one, at about the same simulations per move.],
    [2. Lower learning rate], [5e-5], [1.5e-5], [A step down for the late stretch of the same run. The optimizer's moments are kept.],
    [3. Value-only rows], [Fast-searched moves are played, not stored], [25% of them are stored without a policy target (6.25% in decided games)], [With fewer full searches the replay would get fewer positions. Fast moves cost nothing extra and still carry the game's result for the value head.],
  ),
  caption: [The three changes. Fast searches stay at 100 sims (50 in decided games). Everything else is the parent's config.],
) <tab:az-graph-m-deeper>
- *Value-only rows.* Their value target is the game's result alone; rows with a full search keep the half-and-half mix with the search's value. The policy loss is averaged over the rows that have a target.
- *Not included.* The list's other items; ablations of these three (later, if the bundle helps).

#lead[Two code changes first] (in main at `af5d52a`, tests pass).
- *`train.record_fast_prob`* (new, optional; unset stores every fast move as before, with no extra random draw, so older configs and their hashes are unchanged). In a decided game the probability is scaled by as much as the full searches are. Logged: `selfplay/recorded_full`, `selfplay/recorded_fast`, `train/policy_rows`.
- *A continued run now learns at its own config's learning rate.* Before, a fork restored the optimizer's stored rate and weight decay over the config's: `--set train.learning_rate=…` on a fork was silently ignored (confirmed by a test before the fix). No earlier fork here changed either value.

#lead[GPU check before the launch] (2026-11-23 19:20, the same fork in a separate runs folder, four iterations, W&B off). Passed.
#figure(
  btable(
    columns: (1fr, auto, auto),
    align: (left, right, right),
    header: ([Per iteration], [Parent at iteration 900], [Check, iterations 2 to 4]),
    [Time (s)], [129], [128 to 143],
    [Simulations per move], [132], [139 to 159],
    [Moves with a full search], [18.0%], [6.4 to 7.4%],
    [Rows with a policy target], [about 5,900], [2,110 to 2,430],
    [Value-only rows], [0], [4,840 to 5,690],
    [Share of moves in decided games], [37.8%], [31 to 47%],
    [Mean depth of a full search], [9.0], [10.6],
    [Full searches whose top move is not the net's], [4.4%], [3.5 to 6.4%],
  ),
  caption: [The fork's first iterations against the parent's last. The games restart at the fork, so the check's first iterations hold more early-game moves than the parent's last one.],
) <tab:az-graph-m-deeper-check>
- *Cost per iteration is unchanged*, as planned: about 133 s against 129 s.
- *Fewer, deeper policy targets.* About 2,300 policy rows an iteration against 5,900, each from 2.7× the simulations, plus about 5,300 value-only rows: 7,600 rows an iteration, each drawn about 4.3 times by the 64 updates of 512 rows (the parent: 5.6 times). About 30% of new rows carry a policy target.
- *Learning rate* 1.5e-5 in every logged row. *Memory:* 8.2 GB of RAM left free, at most 3.2 GB on the GPU.

#lead[Evals.] No in-run evals (the in-run hook cannot use the held-out boards). Each leg ends with one row: its last checkpoint in the deployed search (1,024 sims, one sampled world) against fr3's fair raw bot on the lineage's 2,000 held-out games, paired by game (exact McNemar) with `2p-graph-m-2`'s row `af97f759` (67.00%). A row is #sym.plus.minus 2.1 pp and detects a paired difference of about 2.7 pp. After leg one's row (iteration 1,200) Marco can stop or go on; leg two is a second fork to iteration 1,800.

#lead[Cost.] Local GPU. 900 iterations at about 133 s are 33 h, and the two rows 3.8 h each: about 41 h in all, 19% of it evals. The estimate given to Marco before the check was 35 h.

#lead[Leg one: no gain] (300 iterations, 2026-11-23 19:30 to 2026-11-24 07:19 at 139 s an iteration; the row took 3.7 h).
#figure(
  btable(
    columns: (1fr, auto, auto, auto),
    align: (left, right, right, right),
    header: ([Net in the 1,024-sim search], [Score against fr3's fair raw bot], [95% interval], [Record]),
    [`2p-graph-m-2` (iteration 900, the start)], [67.00%], [#ci[64.9][69.0]], [`af97f759`],
    [Leg one's end (iteration 1,200)], [65.45%], [#ci[63.3][67.5]], [`348e9bb4`],
  ),
  caption: [The same 2,000 held-out games. Paired by game: 220 won only by the new net, 251 only by the start, −1.55 pp, exact McNemar p = 0.17.],
) <tab:az-graph-m-deeper-leg1>
- *Not a real drop, and no gain:* 11.8 h of self-play bought nothing the row can see.
- *The net hardly moved.* It picks the same move as the iteration-900 net on 85.8% of a fixed set of positions at the end, against 86.8% a few iterations into the leg.
- *Health was steady* over the last 150 iterations (25-iteration means, first to last): policy loss 0.324 to 0.334, entropy of the search targets 0.258 to 0.269 nats, value loss 0.499 to 0.495, the search's top move differing from the net's on 6% of full searches. No truncated games.
- *The replay at the end* (500,000 positions, the last 65 iterations, about 11,000 games). 99.2% of the positions are distinct. 30.5% carry a policy target; 48% of those targets put all their weight on one move and their mean entropy is 0.27 nats.

#lead[Leg two: the parent's learning rate] (Marco, 2026-11-24: "lets do higher lr. but maybe also we should sample more per iteration? maybe our games arent diverse enough"). A fork of leg one's end (weights, optimizer moments, replay), 600 iterations to iteration 1,800.
- *Learning rate 5e-5*, the rate of the first 900 iterations (leg one: 1.5e-5). Everything else in the training config is leg one's.
- *Sampling more per iteration: not changed.* Each update draws from the whole replay, not from the last iteration, so more games per learning step would not widen what the learner sees; it would only make the steps rarer. More updates per iteration (64 → 128, about 4% more time, each position drawn 8.6 times instead of 4.3) is held back so that the learning rate is judged alone.
- *Diversity: not changed.* The replay's positions are 99.2% distinct. Moves are sampled from the search's visits for the first 30 decisions of a game of about 193 (the temperature falls from 1 to 0 over them); after that the most visited move is played, and the variety comes from the dice, the cards and the root noise of the full searches. Options if Marco wants more (Claude's suggestions, not queued): a longer temperature schedule, more than 4,096 training boards.
- *Position cache on* (`runtime.eval_cache_mb=256`; @exp:az-eval-cache). First iterations: 107 to 110 s (leg one: 139 s), 20 to 22% of the positions answered from the cache.
- *New rules.* On 2026-11-24 the engine followed OpenHex's rules of 2026-11-22 (engine `ec0792b`: the balanced dice's refill and streak, the friendly robber's shields, the short bank). Leg two trains on them; its replay starts with leg one's positions from the old rules, which leave it within 65 iterations.
- *Evals.* The stored rows above were played on the old rules, so leg two's row has no stored baseline. Two rows at the end, both on the new rules and the same 2,000 games: leg two's last checkpoint, then `2p-graph-m-2`, each in the 1,024-sim search against fr3's fair raw bot (each #sym.plus.minus 2.1 pp; a paired difference of about 2.7 pp is detectable).
- *Cost.* About 18.5 h of self-play and 7.5 h for the two rows: 26 h, 29% of it evals.
- *First iterations* (1,201 to 1,203): learning rate 5e-5 in every logged row, policy loss 0.33 to 0.34, value loss 0.49, no truncated games.

#lead[Leg two: +3.0 pp] (600 iterations, 2026-11-24 12:52 to 2026-11-25 08:38 at 119 s an iteration, 101,600 games; each row took 3.8 h).
#figure(
  btable(
    columns: (1fr, auto, auto, auto),
    align: (left, right, right, right),
    header: ([Net in the 1,024-sim search, new rules], [Score against fr3's fair raw bot], [95% interval], [Record]),
    [`2p-graph-m-2` (iteration 900)], [66.40%], [#ci[64.3][68.4]], [`b68edd64`],
    [*`2p-graph-m-3`* (leg two's end, iteration 1,800)], [*69.40%*], [#ci[67.3][71.4]], [`e0d783da`],
  ),
  caption: [The same 2,000 held-out games on the rules of 2026-11-24. Paired by game: 337 won only by the new net, 277 only by `2p-graph-m-2`, +3.0 pp, exact McNemar p = 0.017.],
) <tab:az-graph-m-deeper-leg2>
- *A real gain at the higher learning rate.* Leg one at 1.5e-5 left the net where it was; leg two at 5e-5 moved it and it got stronger. Both legs together: 31.6 h of self-play for 3.0 pp.
- *The net moved.* Agreement with the iteration-900 net fell from 85.3% to 82.9% over the leg (25-iteration means); policy loss rose from 0.342 to 0.380 with the entropy of its targets (0.272 to 0.315 nats): the targets got softer, the fit to them did not get worse by more than that. Value loss flat (0.495 to 0.497). No truncated games; 21% of positions answered from the cache throughout.
- *The rules moved the baseline little:* `2p-graph-m-2` scores 66.40% on the new rules against 67.00% on the old (different games, not paired).
- *Not separated:* leg two differs from leg one by its learning rate and by 600 against 300 iterations; whether 300 more at 1.5e-5 would also have gained is not known.
- *Registered* as `2p-graph-m-3` (`az-2p-graph-m-uniform/main+900@e1800#313282dc2c53`). Not deployed. Its row on the half-precision kernels, the baseline for later nets: 70.10% (`00823d23`; @exp:search-eval-speed).

#lead[The raw policies against `2p-graph-m-1`] (Marco, 2026-11-25: "is rhe raw policy for 2p graph m 1 better confirmed tho?"; 2026-11-25 20:05, the rules of 2026-11-24, 5,000 held-out games a row, both nets reading the true hands as in the earlier check).
#figure(
  btable(
    columns: (1fr, auto, auto, auto, auto),
    align: (left, right, right, right, right),
    header: ([Raw policy against `2p-graph-m-1`'s], [Score], [95% interval], [p against 50%], [Record]),
    [`2p-graph-m-2` (iteration 900)], [52.20%], [#ci[50.8][53.6]], [0.002], [`bfa482f5`],
    [`2p-graph-m-3` (iteration 1,800)], [52.12%], [#ci[50.7][53.5]], [0.003], [`bac68ddb`],
  ),
  caption: [The same 5,000 games in both rows. Paired, the two search-trained nets are level: 890 games won only by `2p-graph-m-3`, 894 only by `2p-graph-m-2` (p = 0.94).],
) <tab:az-graph-m-deeper-raw>
- *`2p-graph-m-1`'s raw policy is not the better one.* Both search-trained nets beat it by about 2 pp without a search, a small edge that 5,000 games do resolve. On the old rules `2p-graph-m-2` had 51.0% #ci[49.6][52.4] (`b7f7ed96`), inside the noise.
- *Leg one and two did not move the raw policy* (52.2% → 52.1%); their +3.0 pp is in the search.
- *best-2p moved to `2p-graph-m-3`* (Marco, 2026-11-25): ahead of `2p-graph-m-1` by 2 pp raw and by about 13 pp in the 1,024-sim search (57.25% → 67.00% on the old rules, then +3.0 pp). The search line's rows keep fr3's fair raw bot as their opponent, so that they pair with the stored baseline.

#lead[Leg three: 600 more iterations, the same settings] (Marco, 2026-11-25: "just do 1 and 3 for now"; 2026-11-25 20:13 to 2026-11-26 15:53, then the row until 17:42).
- *Setup.* A fork of leg two's end (weights, optimizer moments, replay) to iteration 2,400. Nothing else changes: learning rate 5e-5, 1,600-sim recorded searches, the position cache on. Estimate from leg two: 119 s an iteration, about 20 h.
- *Eval.* One row at the end, in the run: the last checkpoint in the 1,024-sim search on the half-precision kernels against fr3's fair raw bot, the lineage's 2,000 held-out games, paired by game with `2p-graph-m-3`'s row `00823d23` (70.10%). The row is #sym.plus.minus 2.0 pp and detects a paired difference of about 2.7 pp; about 1.8 h, 8% of the run's time.
#figure(
  btable(
    columns: (1fr, auto, auto, auto),
    align: (left, right, right, right),
    header: ([Net in the 1,024-sim search, half-precision kernels], [Score against fr3's fair raw bot], [95% interval], [Record]),
    [*`2p-graph-m-3`* (iteration 1,800, the start)], [*70.10%*], [#ci[68.1][72.1]], [`00823d23`],
    [Leg three's end (iteration 2,400)], [69.00%], [#ci[66.9][71.0]], [`5340d1ac`],
  ),
  caption: [The same 2,000 held-out games on the rules of 2026-11-24. Paired by game: 267 won only by the new net, 289 only by `2p-graph-m-3`, −1.1 pp, exact McNemar p = 0.37.],
) <tab:az-graph-m-deeper-leg3>
- *No further gain.* 19.3 h of self-play (600 iterations at 116 s, 101,000 games) and a 1.8 h row; the row would have shown a gain of leg two's size. Leg two's +3.0 pp did not repeat on the same settings.
- *The net kept moving, slowly.* Agreement with the iteration-900 net fell from 82.7% to 81.6% (25-iteration means, first to last); leg two moved it 2.4 points.
- *Health steady:* policy loss 0.383 to 0.384, entropy of its targets 0.317 to 0.322 nats, value loss 0.493 to 0.495, the search's top move differing from the net's on 7% of full searches, 21% of positions answered from the cache, no truncated games. Nothing collapsed; nothing improved.
- *Not registered.* `2p-graph-m-3` stays best-2p and the baseline row. The checkpoint is kept (`az-2p-graph-m-uniform/main+1500@e2400#6c3f1e5194f0`).
- *What it means for a next leg.* More iterations on these settings alone are not a good use of 20 h. Changes on the table, none decided: 128 learning steps per iteration instead of 64 (about 30% of the rows carry a policy target, so each target is drawn about 4 times), a longer temperature schedule, more training boards.

#repro(```sh
catanrl fork az-2p-graph-m-uniform/main --as main+300 --set train.iterations=1200 \
  --set train.sims=1600 --set train.full_search_prob=0.1 --set train.decided_full_search_prob=0.025 \
  --set train.pending=64 --set train.learning_rate=1.5e-5 \
  --set train.record_fast=true --set train.record_fast_prob=0.25
catanrl run az-2p-graph-m-uniform/main+300     # 300 iterations, then the row
# leg two, after the row (main at cfd2276: the new rules and the position cache)
catanrl fork az-2p-graph-m-uniform/main+300 --as main+900 --set train.iterations=1800 \
  --set train.learning_rate=5e-5 --set runtime.eval_cache_mb=256
catanrl run az-2p-graph-m-uniform/main+900     # 600 iterations, then the row
# the raw policies against 2p-graph-m-1's (bac68ddb, bfa482f5)
catanrl eval --suite heldout-2p-fr --boards 2500 --device cuda --num-envs 512 \
  "POLICY:ckpt=az-2p-graph-m-uniform/main+900@e1800#313282dc2c53" "POLICY:ckpt=graph-m-2p-lr/main@e22711#673425d606b5"
# leg three (main at 5920a7c): the final row on the half-precision kernels
catanrl fork az-2p-graph-m-uniform/main+900 --as main+1500 --set train.iterations=2400 \
  --set 'eval.final=[{suite: {name: heldout-2p-fr, boards: 1000}, lineup: ["MCTS:ckpt=az-2p-graph-m-uniform/main+1500@latest:sims=1024:dets=1:pending=64:reuse=true:transpositions=true:kernels=fused16", "BELIEF:ckpt=ppo-2p-fr3/full@e4350#43eca7ffdd41:worlds=16"]}]'
catanrl run az-2p-graph-m-uniform/main+1500
# the baseline replayed on the new rules
catanrl eval --suite heldout-2p-fr --boards 1000 --num-envs 256 --threads 12 --infer-rows 512 \
  "MCTS:ckpt=az-2p-graph-m-uniform/main@e900#73249d10e959:sims=1024:dets=1:pending=64:reuse=true:transpositions=true:kernels=fused" \
  "BELIEF:ckpt=ppo-2p-fr3/full@e4350#43eca7ffdd41:worlds=16"
```)

=== A wider leg from `2p-graph-m-3`: twice the learning steps, a longer temperature schedule, four times the boards: `az-2p-graph-m-uniform/main+1500-wide` #chip("done") <exp:az-graph-m-wide>
#meta(
  dates: "2026-11-27 16:19 – 2026-11-28 14:26",
  owner: "Marco (2026-11-27: \"im down to to do 128 updates, longer temp, and more boards\"; the values were proposed by Claude and approved: \"go with those values\")",
  config: "configs/experiments/az-2p-graph-m-uniform.yaml, forked with the overrides below",
  wandb: (("az-2p-graph-m-uniform-main-1500-wide-df3d8cb7", "az-2p-graph-m-uniform/main+1500-wide"),),
  records: ("00823d23", "e24359e6", "5340d1ac"),
)
#tldr[Leg three repeated leg two's settings for 600 iterations and added nothing (@exp:az-graph-m-deeper). This leg starts again from `2p-graph-m-3` (iteration 1,800) for 600 iterations with three changes, all Marco's picks from the options left on the table: 128 learning steps per iteration (64), moves sampled from the search over a game's first 60 decisions (30), and 16,384 training boards (4,096). *No gain:* after 20.7 h of self-play the last checkpoint scores 70.55% in the 1,024-sim search against `2p-graph-m-3`'s 70.10% on the same 2,000 games (+0.45 pp, p = 0.74). The net moved more than in leg three (agreement with the iteration-900 net fell 2.7 points against 1.1) without getting stronger. Not registered; `2p-graph-m-3` stays best-2p. The changes cost 5% in time, all of it the learning step.]

*Question.* Does `2p-graph-m-3` gain from 600 more iterations when each position is learned from twice as often and the games cover more openings and more boards? Leg three's 600 iterations on the old settings did not gain (69.00% against 70.10%, p = 0.37).

#lead[Setup.] A fork of `az-2p-graph-m-uniform/main+900` at iteration 1,800 (`2p-graph-m-3`: the same weights, optimizer moments and replay of 500,000 positions), not of leg three's end. The config is leg three's except:
#figure(
  btable(
    columns: (1.15fr, auto, auto, 2.4fr, 1.1fr),
    align: (left, left, left, left, left),
    header: ([Change], [Leg three], [Now], [Why], [Cost in time]),
    [1. Learning steps per iteration], [64], [128], [An iteration adds about 7,650 rows and only 30% of them carry a policy target. 64 steps of 512 rows draw each row about 4.3 times before it leaves the replay; 128 draw it 8.6 times.], [The learning step doubles, 6.6 s to about 13 s of a 116 s iteration: about +6%.],
    [2. Temperature schedule (`temperature_moves`)], [30 decisions], [60 decisions], [The schedule is per game, not over training: in every game the move is sampled from the search's visits with a temperature that falls from 1 to 0 over the game's first decisions, and after that both seats play the most visited move. A game is about 193 decisions. With a sharp net (the search's top move differs from the net's on 7% of full searches) the games after decision 30 follow a narrow band of lines; 60 widens the set of mid-game positions the net sees. The price is noisier game results as value targets for the early rows.], [None directly. Indirect effects (less tree reuse, longer games) were to be read off the first iterations.],
    [3. Training boards], [4,096], [16,384], [The held-out rows are played on boards the net never trained on. Board $j$ keeps its seed, so the new pool holds the old 4,096 boards and 12,288 new ones.], [None expected; the position cache's hit rate was to be read off the first iterations.],
  ),
  caption: [The three changes. Everything else is leg three's config: learning rate 5e-5, 1,600-sim recorded searches on a tenth of the moves, a quarter of the fast moves stored as value-only rows, 512 games in flight, the 256 MB position cache.],
) <tab:az-graph-m-wide>
- *Not included:* a floor on the temperature (Claude's suggestion; Marco chose the three above). The temperature still ends at 0.
- *Not separated.* The three changes run together (Marco: bundle first, ablate later). A gain would not say which of them made it.
- *The replay starts as `2p-graph-m-3`'s:* positions from the old boards and the old schedule, which leave it within about 65 iterations.

#lead[One code change first] (in main at `3e53460`, tests pass). A resume refuses a run whose board pool differs from the one in its stored state, and a fork starts from its parent's state, so a fork could not change its boards. Now the fork's first launch plays its own config's pool while the state is still the parent's; its first commit stores the new pool, which later resumes must match.

#lead[Eval.] No in-run selects. One row at the end, in the run: the last checkpoint in the 1,024-sim search on the half-precision kernels against fr3's fair raw bot, the lineage's 2,000 held-out games, paired by game (exact McNemar) with `2p-graph-m-3`'s row `00823d23` (70.10%). The row is #sym.plus.minus 2.0 pp and detects a paired difference of about 2.7 pp. It runs with two search groups (@exp:search-eval-pipeline; the same games as with one): about 1.5 h, 7% of the run's time.

#lead[Cost.] Local GPU. 600 iterations at about 123 s are 20.5 h, and the row 1.5 h: about 22 h.

#lead[First iterations] (1,802 to 1,808; both runs restart their games at the fork, so the same iterations are compared).
#figure(
  btable(
    columns: (1fr, auto, auto),
    align: (left, right, right),
    header: ([Mean of iterations 1,802 to 1,808], [Leg three], [This leg]),
    [Iteration (s)], [113.8], [120.4],
    [of it self-play (s)], [105.7], [105.8],
    [Decisions that start from the last search's tree], [45.8%], [45.8%],
    [Positions answered from the cache], [20.7%], [20.8%],
    [Simulations per decision], [150], [150],
    [Policy loss], [0.383], [0.382],
    [Value loss], [0.494], [0.493],
    [Entropy of the search targets (nats)], [0.316], [0.314],
    [Full searches whose top move is not the net's], [7.2%], [7.4%],
    [Truncated games], [0], [0],
  ),
  caption: [Seven iterations of each run from the same start. Learning rate 5e-5 in every logged row; board pool `f8a801667b7e18a7` (leg three: `89b41ee04292bc42`).],
) <tab:az-graph-m-wide-first>
- *Speed as predicted:* +6.6 s an iteration (+6%), all in the learning step; self-play itself is level.
- *The longer schedule and the larger pool cost no speed:* tree reuse, cache hits and simulations per decision are where leg three's were.
- *Health as at the start of leg three.* Too early to see the changes in the losses: the replay still holds the parent's rows.
- *Memory:* 8.9 GB of RAM left free during self-play, at most 3.2 GB on the GPU.

#lead[Result: no gain] (600 iterations, 2026-11-27 16:19 to 2026-11-28 13:00 at 122 s an iteration, 100,665 games; the row took 85 minutes, 6% of the run's time).
#figure(
  btable(
    columns: (1fr, auto, auto, auto),
    align: (left, right, right, right),
    header: ([Net in the 1,024-sim search, half-precision kernels], [Score against fr3's fair raw bot], [95% interval], [Record]),
    [*`2p-graph-m-3`* (iteration 1,800, the start)], [*70.10%*], [#ci[68.1][72.1]], [`00823d23`],
    [Leg three's end (the old settings)], [69.00%], [#ci[66.9][71.0]], [`5340d1ac`],
    [This leg's end (iteration 2,400)], [70.55%], [#ci[68.5][72.5]], [`e24359e6`],
  ),
  caption: [The same 2,000 held-out games on the rules of 2026-11-24. Paired by game with `2p-graph-m-3`: 297 won only by this leg's net, 288 only by `2p-graph-m-3`, +0.45 pp, exact McNemar p = 0.74. With leg three's end: 312 against 281, +1.55 pp, p = 0.22.],
) <tab:az-graph-m-wide-result>
- *No gain the row can see.* The row detects a paired difference of about 2.7 pp; +0.45 pp is inside its noise. The three changes together did not do what leg two's learning rate did.
- *Not worse than leg three, not shown better:* 1.55 pp above leg three's end on the same games, p = 0.22.
- *The net moved more, to no effect.* Agreement with the iteration-900 net fell from 82.6% to 79.9% over the leg (25-iteration means, first to last); leg three: 82.7% to 81.6%. Twice the learning steps changed the net about twice as much, and the row did not move.
- *Health steady:* policy loss 0.382 to 0.388 with the entropy of its targets (0.317 to 0.328 nats), value loss 0.491 to 0.492, the search's top move differing from the net's on 8% of full searches, no truncated games.
- *Speed as in the first iterations:* 121.7 s an iteration over the whole leg against leg three's 116.0 s (+5%); tree reuse 45.6% and cache hits 20.9%, both leg three's. Games were not longer (81.5 turns against 81.0).
- *Not registered.* `2p-graph-m-3` stays best-2p and the baseline row. The checkpoint is kept (`az-2p-graph-m-uniform/main+1500-wide@e2400#8712de5dbbba`).
- *Taken with leg three:* two legs of 600 iterations from `2p-graph-m-3`, 40 h of self-play, 4,000 held-out games, and neither is above it. On this recipe (the net's size, 1,600-sim recorded searches, learning rate 5e-5) the row has stopped moving since iteration 1,800.

*Next.* The mean of this leg's checkpoints was played: no gain (@exp:az-graph-m-average).

#repro(```sh
catanrl fork az-2p-graph-m-uniform/main+900 --as main+1500-wide --set train.iterations=2400 \
  --set train.updates_per_iteration=128 --set train.temperature_moves=60 \
  --set 'env.scenarios=[{game: base-2p-fr, turn_limit: 1000, maps: 16384}]' \
  --set 'eval.final=[{suite: {name: heldout-2p-fr, boards: 1000}, lineup: ["MCTS:ckpt=az-2p-graph-m-uniform/main+1500-wide@latest:sims=1024:dets=1:pending=64:reuse=true:transpositions=true:kernels=fused16:groups=2", "BELIEF:ckpt=ppo-2p-fr3/full@e4350#43eca7ffdd41:worlds=16"]}]'
catanrl run az-2p-graph-m-uniform/main+1500-wide     # 600 iterations, then the row
```)

=== The mean of the wider leg's checkpoints: `2p-graph-m-wide-mean24` #chip("done") <exp:az-graph-m-average>
#meta(
  dates: "2026-11-28 17:18 – 18:44",
  owner: "Marco (2026-11-28: \"yeah let's try averaging\", which reverses the no of 2026-11-17); the idea came from a second opinion by Gemini; the window was picked by Claude from the offline table below",
  config: "no training; tools/average_checkpoints.py",
  records: ("b17cbdb6", "00823d23", "e24359e6", "5340d1ac"),
)
#tldr[Two legs of 600 iterations from `2p-graph-m-3` at a constant learning rate added nothing, and the wider leg fits its replay better while its error on fresh positions rose. If the weights circle a good point, their mean over the leg should sit closer to it. The mean of the wider leg's 24 checkpoints (iterations 1,825 to 2,400) fits unseen positions better than any single checkpoint, but *in the search it scores 70.05%*, level with `2p-graph-m-3` (70.10%, p = 1.0) and the leg's end (70.55%, p = 0.68). Not registered.]

*Question.* Is the plain mean of the wider leg's checkpoints a stronger net in the search than `2p-graph-m-3`?

#lead[Setup.] Every weight is the mean over the checkpoints; no training, no change to the search. Which checkpoints: picked offline on 4,096 evenly spaced positions of leg three's replay, which the wider leg never trained on (the two legs share only the start).
#figure(
  btable(
    columns: (1fr, auto, auto),
    align: (left, right, right),
    header: ([Net, on leg three's replay], [Value loss (BCE)], [KL from the search's policy]),
    [`2p-graph-m-3` (iteration 1,800)], [0.4982], [0.1282],
    [Wider leg, iteration 2,400], [0.4986], [0.1337],
    [Mean of its last 3 checkpoints], [0.4977], [0.1297],
    [Mean of its last 9 (Gemini's proposal)], [0.4973], [0.1258],
    [Mean of its last 17], [0.4977], [0.1167],
    [*Mean of all 24 (iterations 1,825 to 2,400)*], [*0.4978*], [*0.1090*],
  ),
  caption: [Offline fit of the wider leg's nets on positions from the other leg. The search policies are leg three's own, so the KL also counts how far the two legs' searches differ.],
) <tab:az-graph-m-average-offline>
- *The policy fit improves with every checkpoint added* (0.134 to 0.109, below both ends of the leg); the value loss does not move (0.4973 to 0.4986 for every net in the table). The longest window was played.
- *Leg three's own checkpoints gain nothing from averaging* on the wider leg's replay: 0.1289 for its end, 0.126 to 0.128 for every window.
- *Means across the two legs were not judged:* each leg trained on its own replay, so no stored position is unseen by both.

#lead[Eval.] The standard row: the 1,024-sim search on the half-precision kernels, two search groups, against fr3's fair raw bot on the lineage's 2,000 held-out games, paired by game (exact McNemar). #sym.plus.minus 2.0 pp; a paired difference of about 2.7 pp is detectable. 86 minutes on the local GPU.

#lead[Result: no gain.]
#figure(
  btable(
    columns: (1fr, auto, auto, auto, auto),
    align: (left, right, right, right, right),
    header: ([Net in the 1,024-sim search], [Score], [95% interval], [Games only the mean won / only this net], [Record]),
    [*Mean of the wider leg's 24 checkpoints*], [*70.05%*], [#ci[68.0][72.0]], [], [`b17cbdb6`],
    [`2p-graph-m-3`], [70.10%], [#ci[68.1][72.1]], [252 / 253, p = 1.0], [`00823d23`],
    [Wider leg's end], [70.55%], [#ci[68.5][72.5]], [240 / 250, p = 0.68], [`e24359e6`],
    [Leg three's end], [69.00%], [#ci[66.9][71.0]], [277 / 256, p = 0.39], [`5340d1ac`],
  ),
  caption: [Scores against fr3's fair raw bot on the same 2,000 held-out games (rules of 2026-11-24), each net paired by game with the mean.],
) <tab:az-graph-m-average>
- *The better offline fit does not show in play.* A policy 18% closer to another leg's search targets, and the search with it wins the same games in number (1,401 of 2,000).
- *Four nets within 1.6 pp.* `2p-graph-m-3`, both legs' ends and the mean score 69.0% to 70.6% on these games. Whatever separates them is below what 2,000 games resolve.
- *Not registered.* The file is kept: `runs/_averages/2p-graph-m-wide-mean24-e1825-e2400.pt#1eee6e524e89`.
- *Limits.* One window, one leg; a mean across legs and a decaying average kept during training were not tried.

*Next* (Marco, 2026-11-28). A leg from `2p-graph-m-3` at a constant learning rate of 1.5e-5 with the heads' dead units revived: done, no gain either (69.30%, p = 0.51; @exp:az-graph-m-revive).

#repro(```sh
refs=$(for e in $(seq 1825 25 2400); do printf "az-2p-graph-m-uniform/main+1500-wide@e%d " $e; done)
python tools/average_checkpoints.py runs/_averages/2p-graph-m-wide-mean24-e1825-e2400.pt $refs \
  --score runs/az-2p-graph-m-uniform/main+1500/trainer_state.pt
catanrl eval --suite heldout-2p-fr --boards 1000 --device cuda --num-envs 256 --threads 12 --infer-rows 512 \
  "MCTS:ckpt=runs/_averages/2p-graph-m-wide-mean24-e1825-e2400.pt#1eee6e524e89:sims=1024:dets=1:pending=64:reuse=true:transpositions=true:kernels=fused16:groups=2" \
  "BELIEF:ckpt=ppo-2p-fr3/full@e4350#43eca7ffdd41:worlds=16"
```)

=== Dead units in the heads, and reviving them when a run is forked #chip("done") <exp:az-revive>
#meta(
  dates: "2026-11-28 16:37 – 18:53",
  owner: "Marco (2026-11-28: \"can you check that when we did our weight modifications to include the new dice roll features … that the changes actually worked, and didn't lead to dead neurons?\"; then \"yeah we should revive the weights\"); built by a subagent in a worktree, reviewed by Claude",
  config: "train.revive_dead_units (off unless set); src/catanrl/train/revive.py; tools/revive_check.py",
  records: (),
)
#tldr[The dice inputs added on 2026-11-17 are in use: every dice feature that varies in a 1v1 game has non-zero weights. But *a fifth of the network's head and input units never fire* on any stored position, and the count has grown through training: 1,237 of 5,696 on `2p-graph-m-3`. A ReLU unit that never fires gets no gradient, so it stays dead. A fork can now restart them at its first launch without changing a single output (`train.revive_dead_units`). A leg with them restarted and a lower learning rate kept them alive and played the same (@exp:az-graph-m-revive): no sign that they cost strength.]

*Question.* Did the inputs added to the PPO net work, and has the net lost units since?

#lead[The dice inputs work.] `2p-graph-m-1` got its dice inputs as new columns that start at zero. In `2p-graph-m-3` all 51 global dice features and all 4 per-tile ones that can vary in a two-player game carry weights; the 60 columns still at zero (56 global, 4 per tile) describe seats 3 to 6. The norm of the global dice weights grew from 0 to 1.28.

#lead[Dead units.] A unit is dead if its input to the ReLU is at or below zero on every sampled position and every valid node, tile or edge. Counted on 2,048 positions of the wider leg's replay:
#figure(
  btable(
    columns: (1fr, auto, auto, auto, auto, auto, auto),
    align: (left, right, right, right, right, right, right),
    header: ([Where], [Units], [Start], [50], [900], [1,800], [2,400]),
    [Message-passing layers], [2,304], [2], [3], [7], [7], [7],
    [Edge input projection], [192], [134], [134], [134], [134], [134],
    [Policy, other actions, layer 1], [256], [90], [119], [137], [151], [154],
    [Policy, other actions, layer 2], [256], [11], [10], [39], [60], [70],
    [Policy, roads, layer 2], [256], [22], [36], [48], [73], [81],
    [Value, layer 1], [256], [27], [35], [36], [35], [36],
    [Value, layer 2], [256], [129], [126], [111], [108], [104],
    [Outcome head (VP and turns)], [1,024], [108], [133], [166], [204], [228],
    [Soft policy, other actions, layer 1], [256], [90], [131], [138], [136], [139],
    [Soft policy, other actions, layer 2], [256], [11], [198], [229], [230], [230],
    [Soft policy, roads, layer 2], [256], [22], [102], [120], [124], [109],
  ),
  caption: [Units that never fire, by iteration of the `graph-m` search line. Start is `2p-graph-m-1` with its new inputs; 1,800 is `2p-graph-m-3`; 2,400 is leg three's end.],
) <tab:az-dead-units>
- *The trunk is healthy.* 7 of 2,304 units in the message-passing layers. The edge input projection has had 134 of 192 dead since the PPO run: an edge has few distinct inputs.
- *The heads lose units as training goes on.* The policy head's first layer went from 90 to 154 dead of 256, the outcome head from 108 to 228 of 1,024. The soft policy head lost 187 units of its second layer in its first 50 iterations.
- *The value head did not lose units* (156 to 140 over the line), so dead units are not why the value loss stopped falling.
- *Not shown:* that any of this costs strength. A head with half its units can still be wide enough.

#lead[The revive.] With `train.revive_dead_units: true` a fork's first launch, before its first game:
- finds the dead units on 8,192 evenly spaced positions of the parent's replay, in the heads' hidden layers, the robber blocks and the node, tile and edge input projections (23 places; the message-passing layers are left alone and only counted);
- gives each a new random input row at the median size of its layer's live rows, and a bias that makes it fire on as many positions as the layer's median live unit (kept between 5% and 50%);
- *sets its outgoing weights to exactly zero*, so no output changes (checked on the sample; the launch stops above 1e-5), and resets its optimizer state to the layer's median;
- does it once: a resume after the fork's first checkpoint does nothing; a run that is not a fork with the parent's optimizer is refused.
The readers of a revived unit get a gradient at the first update, and the unit's own weights from the second.

#lead[Dry run on `2p-graph-m-3`.] On the CPU in 2 min 18 s, nothing saved: *1,237 of 5,696 units revived* (input projections 175, policy 263, value 120, outcome 184, soft policy 495); none dead afterwards; the largest change of any output is 0.0; 1,232 of them get a gradient into their outgoing weights in one step.

#lead[Monitoring.] Every AlphaZero run now logs its dead units at each checkpoint (`units/dead_trunk`, `units/dead_inputs`, `units/dead_policy`, `units/dead_value`, `units/dead_outcome`, `units/dead_soft_policy`), and a revival logs `revive/units` and `revive/max_output_diff`. An existing config's hash does not change.

*Used* (Marco, 2026-11-28) in the leg from `2p-graph-m-3` at learning rate 1.5e-5 (@exp:az-graph-m-revive): the units stayed alive (73 dead after 300 iterations, from 1,237) and the net scored the same, 69.30% against 70.10% (p = 0.51).

#repro(```sh
# what a revival would do to a checkpoint, without doing it
CUDA_VISIBLE_DEVICES= python tools/revive_check.py az-2p-graph-m-uniform/main+900@e1800 \
  runs/az-2p-graph-m-uniform/main+900/trainer_state.pt
# in a fork
catanrl fork az-2p-graph-m-uniform/main+900 --as NAME --set train.revive_dead_units=true
pytest tests/test_revive.py
```)

=== A leg from `2p-graph-m-3` at a third of the learning rate, with the dead units revived: `az-2p-graph-m-uniform/main+1200-revive` #chip("done") <exp:az-graph-m-revive>
#meta(
  dates: "2026-11-28 19:21 – 2026-11-29 06:18",
  owner: "Marco (2026-11-28: \"yeah we should revive the weights\" and \"down for the constant lr\"); the lower learning rate follows a second opinion by Gemini",
  config: "fork of az-2p-graph-m-uniform/main+900 at iteration 1,800; config hash 3b83b060",
  wandb: (("az-2p-graph-m-uniform-main-1200-revive-3b83b060", "az-2p-graph-m-uniform/main+1200-revive"),),
  records: ("ac1961e1", "00823d23"),
)
#tldr[Two legs of 600 iterations from `2p-graph-m-3` at learning rate 5e-5 and the mean of one leg's checkpoints all score within 1.6 pp of it. This leg starts from `2p-graph-m-3` again with two changes: *the learning rate is 1.5e-5* (5e-5), constant, and *the 1,237 dead units are restarted* at the launch (@exp:az-revive). After 300 iterations (9.4 h): *69.30%, no gain* against `2p-graph-m-3`'s 70.10% on the same 2,000 games (p = 0.51). The revived units stayed alive (73 dead at the end, on the same count) and the net plays the same. Not registered; `2p-graph-m-3` stays best-2p.]

*Question.* Does `2p-graph-m-3` get stronger in the search when it trains on with smaller steps and with every head unit alive?

#lead[Setup.] A fork of `2p-graph-m-3` (iteration 1,800) with its optimizer and its replay of 500,000 positions, to iteration 2,100. Everything else is leg two's recipe: 1,600-sim recorded searches on a tenth of the moves, 64 learning steps of 512 rows per iteration, moves sampled over a game's first 30 decisions, 4,096 training boards, weight decay 1e-4.
- *Learning rate 1.5e-5, constant.* The reasoning: at 5e-5 the weights keep moving (the agreement with the iteration-900 net fell from 82.6% to 79.9% in the wider leg) without the row moving; smaller steps may let them settle. On this line the rate was used once before, in `main+300`, where the search settings changed at the same launch: no gain then (65.45% against 67.00%, p = 0.17).
- *Revived units.* The launch log: "revived 1237 dead units on 8192 replay positions (inputs 175, policy 263, value 120, outcome 184, soft_policy 495); largest output change 0.0e+00".
- *Two changes at once* (bundle first): a gain would not say which one earned it.
- The engine is the bit-mask build (@exp:az-bitboard), merged before the launch.

#lead[Eval.] One standard row at the end, run by the run itself: the 1,024-sim search on the half-precision kernels, two search groups, against fr3's fair raw bot on the lineage's 2,000 held-out games, paired by game with `2p-graph-m-3`'s row (`00823d23`, 70.10%). #sym.plus.minus 2.0 pp; a paired difference of about 2.7 pp is detectable. No in-run selects.

#lead[Planned cost.] About 110 s an iteration, so 9.2 h of self-play and learning, plus the row's 85 minutes: 13% of the wall-clock is evaluation. Local GPU, no rented time.

#lead[First iterations.] Iterations 1,801 to 1,804. The games are leg three's (same seed and start), so the numbers can be read side by side:
#figure(
  btable(
    columns: (1fr, auto, auto),
    align: (left, right, right),
    header: ([Iterations 1,802 to 1,804], [Leg three (5e-5)], [This leg]),
    [Seconds per iteration], [113.8], [110.2],
    [Value loss], [0.4949], [0.4947],
    [Policy loss], [0.3809], [0.3792],
    [Soft policy loss], [1.1587], [1.1584],
    [Truncated games], [0], [0],
    [Positions answered from the cache], [20.7%], [20.6%],
  ),
  caption: [Means over three iterations. The first iteration of a launch is slower (134 s) and left out.],
) <tab:az-graph-m-revive-start>
- *Healthy:* no truncated games, losses where the parent left them, policy entropy 0.37.
- *3% faster than leg three* on the same games: the bit-mask engine.

#lead[Result: no gain.]
#figure(
  btable(
    columns: (1fr, auto, auto, auto, auto),
    align: (left, right, right, right, right),
    header: ([Net in the 1,024-sim search], [Score], [95% interval], [Games only this leg won / only that net], [Record]),
    [*This leg's end* (iteration 2,100)], [*69.30%*], [#ci[67.2][71.3]], [], [`ac1961e1`],
    [`2p-graph-m-3`], [70.10%], [#ci[68.1][72.1]], [247 / 263, p = 0.51], [`00823d23`],
    [Wider leg's end], [70.55%], [#ci[68.5][72.5]], [289 / 314, p = 0.33], [`e24359e6`],
    [Mean of the wider leg's checkpoints], [70.05%], [#ci[68.0][72.0]], [255 / 270, p = 0.54], [`b17cbdb6`],
    [Leg three's end], [69.00%], [#ci[66.9][71.0]], [269 / 263, p = 0.83], [`5340d1ac`],
  ),
  caption: [Scores against fr3's fair raw bot on the same 2,000 held-out games, each net paired by game with this leg's end (exact McNemar).],
) <tab:az-graph-m-revive>
- *Five nets within 1.6 pp.* `2p-graph-m-3` and everything trained from it since score 69.0% to 70.6% on these games: 600 iterations on the same recipe, 600 with a wider dose, their mean, and now 300 at a third of the learning rate with the dead units restarted.
- *By seat:* 72.0% moving first, 66.6% second. No truncated or forfeited games.
- *Not registered.* The checkpoint is `az-2p-graph-m-uniform/main+1200-revive@e2100#89064894d389`.

#lead[The revived units stayed alive.] Counted as at the launch, on 8,192 positions spread over the replay:
#figure(
  btable(
    columns: (1fr, auto, auto, auto),
    align: (left, right, right, right),
    header: ([Never-firing units], [Of], [`2p-graph-m-3`], [This leg's end]),
    [Input projections], [576], [175], [5],
    [Policy head], [1,792], [263], [25],
    [Value head], [512], [120], [4],
    [Outcome head], [1,024], [184], [17],
    [Soft policy head], [1,792], [495], [22],
    [*All*], [*5,696*], [*1,237*], [*73*],
  ),
  caption: [`tools/revive_check.py` on each checkpoint with its own run's replay. Message-passing layers: 7 and 6 of 2,304.],
) <tab:az-graph-m-revive-units>
- On the run's own probe positions (a smaller, fixed set) the count went from 110 at iteration 1,825 to 122 at 2,100: a few units die again, slowly.
- *So the dead units were not what held the net back,* at least not within 300 iterations: 1,164 more units fire and the search with the net wins as often.

#lead[Training numbers at the end.] Means over each leg's iterations 2,051 to 2,100, beside `2p-graph-m-3`'s last 50:
#figure(
  btable(
    columns: (1fr, auto, auto, auto, auto),
    align: (left, right, right, right, right),
    header: ([Measure], [`2p-graph-m-3`], [Leg three], [Wider leg], [This leg]),
    [Value loss on the iteration's new positions], [0.495], [0.503], [0.502], [0.493],
    [KL from the search's target to the net, new positions], [0.646], [0.648], [0.668], [0.670],
    [Final-VP error (VP)], [1.84], [1.83], [1.85], [1.83],
    [Turns-left error (turns)], [7.10], [7.05], [7.02], [7.04],
    [Policy loss on the replay], [0.382], [0.384], [0.384], [0.372],
    [Policy entropy on the replay (nats)], [0.370], [0.374], [0.376], [0.364],
    [Top-move agreement with the iteration-900 net (probe)], [82.9%], [82.3%], [81.2%], [81.9%],
  ),
  caption: [New positions are scored before the net trains on them. A leg's 50-iteration means of the value loss wander by about 0.005.],
) <tab:az-graph-m-revive-train>
- *Nothing out of sample moved beyond the wobble.* The value loss on new positions ends lowest (0.493), inside the range leg three's windows cover (0.494 to 0.503). The search's targets sit as far from the net as in the wider leg.
- *The replay is fit slightly better* (policy loss 0.372 against 0.382 to 0.384), which the smaller steps would explain; it does not carry over to new positions or to play.
- *The net moved about as far as in leg three* despite a third of the step size (agreement 81.9% against 82.3%); the restarted units are a likely part of that, not separated.

#lead[Cost.] 300 iterations in 9.38 h (112.6 s each; leg three's same iterations took 115.8 s), 50,532 games and 2.28M recorded positions. The row took 81.6 minutes at 24.5 games a minute. 10.9 h in all, 12% of it evaluation.

#lead[Limits.] One row against one opponent at one search size. Two changes at once and neither helped, so they are not separated. 300 iterations is half the earlier legs' length.

*Next.* Four attempts to improve `2p-graph-m-3` by training it on (same recipe, wider dose, averaging, smaller steps with revived units) all land within the row's noise. Marco chose a wider net next (@exp:az-widen, @exp:az-graph-m-w384).

#repro(```sh
catanrl fork az-2p-graph-m-uniform/main+900 --as main+1200-revive --set train.iterations=2100 \
  --set train.learning_rate=1.5e-5 --set train.revive_dead_units=true \
  --set 'eval.final=[{suite: {name: heldout-2p-fr, boards: 1000}, lineup: ["MCTS:ckpt=az-2p-graph-m-uniform/main+1200-revive@latest:sims=1024:dets=1:pending=64:reuse=true:transpositions=true:kernels=fused16:groups=2", "BELIEF:ckpt=ppo-2p-fr3/full@e4350#43eca7ffdd41:worlds=16"]}]'
catanrl run az-2p-graph-m-uniform/main+1200-revive     # 300 iterations, then the row
# the dead units at the end, counted as at the launch
python tools/revive_check.py az-2p-graph-m-uniform/main+1200-revive@e2100 \
  runs/az-2p-graph-m-uniform/main+1200-revive/trainer_state.pt --device cuda
```)

=== Widening a net without changing its outputs when a run is forked #chip("done") <exp:az-widen>
#meta(
  dates: "2026-11-29 07:30 – 22:10",
  owner: "Marco (2026-11-29: \"yeah lets go with that\", on growing 2p-graph-m-3 wider); the idea came from a second opinion by Gemini; built by a subagent in a worktree, reviewed by Claude",
  config: "train.widen_from_parent (off unless set); src/catanrl/train/widen.py; tools/widen_check.py",
  records: (),
)
#tldr[A fork can now train *a wider net than its parent that starts as exactly the same player* (`train.widen_from_parent`). Every wide unit is a copy of a narrow one, and whatever read a unit reads its copies with shares of the old weight that sum to 1. The trunk can only grow by a whole multiple (192 to 384, not 288): its layers normalise across all of their channels. On `2p-graph-m-3` grown to trunk 384, heads 512 and global vector 192 (3.5M to 13.7M weights) the outputs differ by at most 1e-4, rounding only, and the best move is the same on all 8,192 positions checked. *The wide net costs 2.2 times the narrow one per iteration* on this card (244 s against 110 s), more than the 1.7 times predicted from forward times.]

*Question.* Can `2p-graph-m-3` be made wider and still start where it is, so that a continued run tests width and nothing else?

#lead[How.] For a width that grows from n to m units, wide unit c is a copy of narrow unit c mod n.
- *Into a unit:* each copy gets the narrow unit's incoming weights and bias, so the copies compute the same value.
- *Out of a unit:* a reader's weight on the narrow unit is shared among the copies. The shares sum to 1 and are drawn for every single weight (two copies: 0.5 + u and 0.5 − u, u uniform in ±0.25). With one share per unit the copies would get proportional gradients and stay copies; drawn per weight they part at the first steps.
- *The trunk grows by a whole multiple only.* Its message-passing layers and input injections apply a LayerNorm over all trunk channels. With every channel copied the same number of times the mean and variance are unchanged; with 192 to 288 they are not, and no exact start exists. The heads and the global vector have no normalisation and can take any larger width.
- *At a fork's first launch,* while the state is still the parent's: the run keeps the parent's replay and probe positions and gets a new optimizer (the parent's moments describe weights the wide net does not have). A resume loads the wide net as usual.
- *Checked at the launch* on 8,192 replay positions: in float64 before the weights are rounded (bound 1e-9 of each output's scale) and in float32 (bound 1e-3); above either, the launch stops.
- A config without the key keeps its hash. With `train.revive_dead_units` too, the dead units are restarted after the widening (@exp:az-revive).

#lead[On `2p-graph-m-3`.] To trunk 384, global vector 192, heads 512: 3,483,177 to 13,671,305 weights, on 8,192 of the 500,000 replay positions.
#figure(
  btable(
    columns: (1fr, auto, auto),
    align: (left, right, right),
    header: ([Output], [Largest difference, float32], [Float64, share of scale]),
    [Policy logits (up to 62)], [9.5e-5], [4.8e-15],
    [Value logits], [4.8e-5], [3.0e-15],
    [Outcome head], [7.2e-7], [1.0e-15],
    [Soft policy logits], [2.1e-5], [1.0e-14],
  ),
  caption: [Narrow against wide. The best move is the same on all 8,192 positions. Eight more widenings (four other seeds, and the widths 192/192/512, 576/96/256 and 384/150/300) give the same picture: at most 1.4e-4 in float32.],
) <tab:az-widen-check>
- *The half-precision kernels are no worse on the wide net:* against its own PyTorch module, logit gap 4.0e-2 (narrow 4.5e-2), same best move on 99.96% (narrow 99.96%), no chunk fell back to float32. The kernels build per trunk width; 384 needed no change.
- *Dead units double* (1,237 to 2,474): a copy of a dead unit is dead.

#lead[Cost.] Forward and learning-step times are for random-weight nets; the iteration times are 10 real iterations each, forked from `2p-graph-m-3` in a scratch runs directory with the revive leg's settings (median of iterations 4 to 10).
#figure(
  btable(
    columns: (1fr, auto, auto, auto, auto, auto),
    align: (left, right, right, right, right, right),
    header: ([Trunk / global / heads], [Weights], [Forward, 512 rows], [Learning step], [Iteration], [GPU memory]),
    [192 / 96 / 256 (today)], [3.5M], [10.1 ms], [96 ms], [109.9 s], [],
    [192 / 192 / 512], [6.8M], [11.7 ms], [127 ms], [127.7 s], [4.0 GB],
    [288 / 192 / 512 (no exact start)], [9.9M], [19.1 ms], [197 ms], [not run], [],
    [384 / 192 / 512], [13.7M], [24.3 ms], [251 ms], [244.3 s], [5.9 GB],
  ),
  caption: [RTX 2070 Super. Forward: one replay of the half-precision kernels. Learning step: forward, backward and AdamW on 512 rows in float32. GPU memory: the peak, reached in the learning steps. The narrow net's iteration time is the revive leg's first ten.],
) <tab:az-widen-cost>
- *The prediction was too low.* From the forward times (2.4 times) and the CPU's share of an iteration (61 s of 113 s; @exp:az-gpu-profile) I predicted 188 s for trunk 384. Measured: 244 s, 224 s of it self-play. Leaves per second fell from 47,800 to 21,900.
- *Widening only the heads and the global vector is cheap:* 16% more per iteration for twice the weights.

#lead[Limits.]
- Only the graph net on a shared trunk without an aux head.
- The first learning steps run on a new optimizer, as in any run started from another net's weights.
- The float32 difference (1e-4) is rounding of the shared weights, below the half-precision kernels' own error.

*Used* by `az-2p-graph-m-uniform/main+1350-w384` (@exp:az-graph-m-w384): the widened net trained normally and, after 450 iterations, played the same as its parent.

#repro(```sh
# the check alone, on 2p-graph-m-3 (writes nothing)
python tools/widen_check.py runs/az-2p-graph-m-uniform/main+900/checkpoints/e001800.pt \
  runs/az-2p-graph-m-uniform/main+900/trainer_state.pt \
  --hidden 384 --global-hidden 192 --head-hidden 512 --device cuda
# in a run
catanrl fork RUN --as NAME --set model.args.hidden=384 --set model.args.global_hidden=192 \
  --set model.args.head_hidden=512 --set train.widen_from_parent=true
pytest tests/test_widen.py
```)

=== A leg from `2p-graph-m-3` grown to twice the width: `az-2p-graph-m-uniform/main+1350-w384` #chip("done") <exp:az-graph-m-w384>
#meta(
  dates: "2026-11-29 22:15 – 2026-12-01 08:33",
  owner: "Marco (2026-11-29: \"yeah lets go with that\" on the wider net, and \"i apporve the 31 hr for 384\"); widening was among the options of a second opinion by Gemini",
  config: "fork of az-2p-graph-m-uniform/main+900 at iteration 1,800; config hash bd1abcbb",
  wandb: (("az-2p-graph-m-uniform-main-1350-w384-bd1abcbb", "az-2p-graph-m-uniform/main+1350-w384"),),
  records: ("0652ca4c", "00823d23"),
)
#tldr[Four ways of training `2p-graph-m-3` on left it where it was. This leg changes the net instead: *`2p-graph-m-3` grown to twice the width* (trunk 384, heads 512, global vector 192; 13.7M weights against 3.5M), starting as exactly the same player (@exp:az-widen), with its dead units restarted. 450 iterations at leg three's settings (31.3 h): *70.05%, no gain* against `2p-graph-m-3`'s 70.10% on the same 2,000 games (289 games only this leg won, 290 only `2p-graph-m-3`; p = 1.0). The wide net does sit closer to its search's targets on unseen positions (0.612 against 0.651), the first leg to move that number, and it plays the same. At 2.2 times the time per move it is the worse net per hour. Not registered; `2p-graph-m-3` stays best-2p.]

*Question.* Is `2p-graph-m-3` held back by its width: does the same training make a wider copy of it stronger in the search?

#lead[Setup.] A fork of `2p-graph-m-3` (iteration 1,800) with its replay of 500,000 positions, to iteration 2,250. The recipe is leg three's (@exp:az-graph-m-deeper): learning rate 5e-5, 1,600-sim recorded searches on a tenth of the moves, 64 learning steps of 512 rows per iteration, 4,096 training boards, weight decay 1e-4.
- *Widened at the launch.* The log: "widened the parent's network (hidden 192 -> 384, global_hidden 96 -> 192, head_hidden 256 -> 512; 3,483,177 -> 13,671,305 parameters) on 8192 replay positions: largest output difference 1.0e-04 in float32, 1.0e-14 of the scale in float64, the same best move on 100.00%".
- *Dead units restarted* after it: "revived 2474 dead units on 8192 replay positions (inputs 350, policy 526, value 240, outcome 368, soft_policy 990); largest output change 0.0e+00".
- *A new optimizer* (the widening's).
- *450 iterations, not 600.* Marco approved 31 h on a predicted 188 s an iteration; the measured time is 244 s, so 600 iterations would take 41 h. 450 fit the approved time. A fork can add the other 150.
- *Three changes at once* (bundle first): width, revived units, a new optimizer. Leg three (same recipe, narrow net, 600 iterations: 69.00%) and the revive leg are the nearest controls.

#lead[Eval.] One standard row at the end, run by the run itself: the 1,024-sim search on the half-precision kernels, two search groups, against fr3's fair raw bot on the lineage's 2,000 held-out games, paired by game with `2p-graph-m-3`'s row (`00823d23`, 70.10%). #sym.plus.minus 2.0 pp; a paired difference of about 2.7 pp is detectable. No in-run selects.

#lead[Planned cost.] About 244 s an iteration, so 30.5 h of self-play and learning. The row on the wide net is not yet timed: about 3 h if it slows as self-play did (82 minutes on the narrow net). About 9% of the wall-clock is evaluation. Local GPU, no rented time.

#lead[First iterations.] The games are leg three's (same seed and start):
#figure(
  btable(
    columns: (1fr, auto, auto),
    align: (left, right, right),
    header: ([Iterations 1,802 to 1,804], [Leg three (narrow)], [This leg]),
    [Seconds per iteration], [113.8], [241.3],
    [Value loss], [0.4949], [0.4949],
    [Policy loss], [0.3809], [0.3858],
    [Soft policy loss], [1.1587], [1.1605],
    [Agreement with the iteration-900 net], [82.9%], [82.3%],
    [Truncated games], [0], [0],
    [Positions answered from the cache], [20.7%], [20.6%],
  ),
  caption: [Means over three iterations. The first iteration of a launch is slower (298 s) and left out.],
) <tab:az-graph-m-w384-start>
- *Healthy:* no truncated games, value loss where the parent left it, policy entropy 0.37. The policy loss starts 0.005 above leg three's on the same games (the restarted units and the new optimizer).
- *Memory:* 2.2 GB of the card in self-play. The box had 8 GB of RAM free at iteration 4; the timing runs' low was 4.4 GB at a state save, and the launcher stops the run under 3 GB.

#lead[Result: no gain.]
#figure(
  btable(
    columns: (1fr, auto, auto, auto, auto),
    align: (left, right, right, right, right),
    header: ([Net in the 1,024-sim search], [Score], [95% interval], [Games only this leg won / only that net], [Record]),
    [*This leg's end* (iteration 2,250, twice the width)], [*70.05%*], [#ci[68.0][72.0]], [], [`0652ca4c`],
    [`2p-graph-m-3`], [70.10%], [#ci[68.1][72.1]], [289 / 290, p = 1.0], [`00823d23`],
    [Leg three's end (same recipe, narrow)], [69.00%], [#ci[66.9][71.0]], [289 / 268, p = 0.40], [`5340d1ac`],
    [Wider-dose leg's end (`main+1500-wide`)], [70.55%], [#ci[68.5][72.5]], [294 / 304, p = 0.71], [`e24359e6`],
    [Mean of that leg's checkpoints], [70.05%], [#ci[68.0][72.0]], [275 / 275, p = 1.0], [`b17cbdb6`],
    [Revive leg's end], [69.30%], [#ci[67.2][71.3]], [295 / 280, p = 0.56], [`ac1961e1`],
  ),
  caption: [Scores against fr3's fair raw bot on the same 2,000 held-out games, each net paired by game with this leg's end (exact McNemar).],
) <tab:az-graph-m-w384>
- *Six nets within 1.6 pp.* Four times the weights and 450 iterations on them change the row by 0.05 pp.
- *By seat:* 72.8% moving first, 67.3% second. No truncated or forfeited games.
- *Not registered.* The checkpoint is `az-2p-graph-m-uniform/main+1350-w384@e2250#ad63296042af`.

#lead[Training numbers at the end.] Means over each leg's iterations 2,201 to 2,250, beside `2p-graph-m-3`'s last 50:
#figure(
  btable(
    columns: (1fr, auto, auto, auto, auto),
    align: (left, right, right, right, right),
    header: ([Measure], [`2p-graph-m-3`], [Leg three], [Wider dose], [This leg]),
    [Value loss on the iteration's new positions], [0.495], [0.501], [0.491], [0.500],
    [KL from the search's target to the net, new positions], [0.646], [0.651], [0.665], [0.612],
    [Final-VP error (VP)], [1.84], [1.83], [1.83], [1.86],
    [Turns-left error (turns)], [7.10], [6.99], [7.03], [6.86],
    [Policy loss on the replay], [0.382], [0.384], [0.390], [0.400],
    [Policy entropy on the replay (nats)], [0.370], [0.375], [0.382], [0.394],
    [Top-move agreement with the iteration-900 net (probe)], [82.9%], [81.9%], [80.3%], [80.8%],
  ),
  caption: [New positions are scored before the net trains on them. A leg's 50-iteration means of the value loss wander by about 0.005.],
) <tab:az-graph-m-w384-train>
- *The wide net predicts its search better on unseen positions.* The KL fell from 0.642 over the first 50 iterations to about 0.60 from iteration 2,000 on and stayed there (last five windows 0.602, 0.608, 0.598, 0.608, 0.612). Leg three's twelve windows all lie between 0.643 and 0.654. No earlier leg from `2p-graph-m-3` moved this number down.
- *It did not turn into wins.* The same search with this net wins as often. A better fit to the search's targets is not strength at this resolution; the value loss on new positions did not move at all (0.500).
- *The policy is softer* (entropy 0.394 against 0.375) and the replay's policy loss is higher (0.400 against 0.384).

#lead[The restart did not hold: 862 units dead at the end.] Counted as at the launch, on 8,192 positions spread over the replay:
#figure(
  btable(
    columns: (1fr, auto, auto, auto),
    align: (left, right, right, right),
    header: ([Never-firing units], [Of], [At the launch, after widening], [This leg's end]),
    [Input projections], [1,152], [350], [77],
    [Policy head], [3,584], [526], [186],
    [Value head], [1,024], [240], [28],
    [Outcome head], [2,048], [368], [441],
    [Soft policy head], [3,584], [990], [130],
    [*All*], [*11,392*], [*2,474*], [*862*],
  ),
  caption: [`tools/revive_check.py`. All 2,474 were restarted at the launch, so the right column is units that died during the leg. Message-passing layers: 14 and 19 of 4,608.],
) <tab:az-graph-m-w384-units>
- *862 dead after 450 iterations at learning rate 5e-5,* against 73 of 5,696 after the revive leg's 300 at 1.5e-5. On the run's own probe positions the count rose all the way: 356 at iteration 1,825, 800 at 2,000, 1,046 at 2,250.
- *The outcome head ends with more dead units than it started with* (441 against 368): half of all the dead units, in the head that predicts final VP and turns left.

#lead[Cost.] 450 iterations in 31.3 h (median 248 s; `2p-graph-m-3`'s recipe on the narrow net takes about 115 s), 76,095 games and 3.40M recorded positions. The row took 177.4 minutes at 11.3 games a minute (the narrow net: 82 minutes). 34.3 h in all, 9% of it evaluation.
- *Per hour the wide net is the worse one.* It moves at 2.2 times the cost and scores the same at the same number of simulations. In the same time the narrow net could search about twice as much, and four times the search was worth 3.75 pp on `2p-graph-m-2` (@exp:az-graph-m).

#lead[Limits.] One row against one opponent at one search size. 450 iterations, not the 600 of leg three and of the wider-dose leg; the KL stopped falling 250 iterations before the end. Width, restarted units and a new optimizer came together and are not separated.

*Next.* Open, for Marco. Five ways of training `2p-graph-m-3` on, the last with four times the weights, all land within the row's noise.

#repro(```sh
catanrl fork az-2p-graph-m-uniform/main+900 --as main+1350-w384 --set train.iterations=2250 \
  --set model.args.hidden=384 --set model.args.global_hidden=192 --set model.args.head_hidden=512 \
  --set train.widen_from_parent=true --set train.revive_dead_units=true \
  --set 'eval.final=[{suite: {name: heldout-2p-fr, boards: 1000}, lineup: ["MCTS:ckpt=az-2p-graph-m-uniform/main+1350-w384@latest:sims=1024:dets=1:pending=64:reuse=true:transpositions=true:kernels=fused16:groups=2", "BELIEF:ckpt=ppo-2p-fr3/full@e4350#43eca7ffdd41:worlds=16"]}]'
catanrl run az-2p-graph-m-uniform/main+1350-w384     # 450 iterations, then the row
# the dead units at the end (8,192 positions of the wide net do not fit the 8 GB card at once)
python tools/revive_check.py az-2p-graph-m-uniform/main+1350-w384@e2250 \
  runs/az-2p-graph-m-uniform/main+1350-w384/trainer_state.pt --device cpu
```)

=== What the pruned policy target keeps of a search, and how many rounds a search takes #chip("done") <exp:az-target-audit>
#meta(
  dates: "2026-12-01",
  owner: "Marco (2026-12-01: \"see docs/audit-2026-12-01.md\", an outside review of the repo by Gemini; then \"let's make all the valid fixes\")",
  config: "scratch fork of az-2p-graph-m-uniform/main+900 at iteration 1,800, self-play only, outside runs/",
  wandb: (),
  records: (),
)
#tldr[An outside review claimed the policy target throws away better moves the search found, and that full searches waste network rounds. Both checked on 7,374 full searches of `2p-graph-m-3` at the line's self-play settings. *The target claim holds:* in 26% of searches the most visited move is not the best valued one, and pruning cuts the better move's share of the target from 17% to 13%, to nothing in 12% of those searches. The target ends up sharper than the net's own policy (entropy 0.30 against 0.35) and only 0.065 nats from it. *The rounds claim holds with a different cause:* a full search takes 43 to 44 network rounds where 25 would do, because a round ends at the first leaf that is still waiting for the network. Fixes for both are in @exp:az-audit-fixes.]

*Question.* Does `policy_target: pruned` remove moves that the search valued above its most visited move, and how many network rounds does a 1,600-sim search take against the 25 that 64 leaves a round allow?

#lead[Setup.] A fork of `2p-graph-m-3` run for self-play only with a recorder on every full search: per legal move the raw prior, the prior the search used (temperature 1.25 and root noise), visits, value and the visits the target kept. 7,374 searches with at least two legal moves; c_puct 0.75, 1,600 sims, 64 leaves a round, forced playouts 2.0.

#lead[The rule.] The most visited move is kept whole. Its PUCT score with the *raw* prior is the bar. Every other move below the bar keeps only the visits PUCT with the raw prior would have given it, and none if that is one or fewer. A move the search reached through the root noise has a raw prior near zero, so it keeps nothing whatever its value.

#lead[The target loses moves the search valued higher.]
#figure(
  btable(
    columns: (1fr, auto),
    align: (left, right),
    header: ([Of 7,374 full searches], [Share]),
    [Most visited move is not the best valued one (among moves with 50 visits or more)], [26.3%],
    [#h(1em) that better move's share of the target, before pruning → after], [17.25% → 12.69%],
    [#h(1em) that better move cut to nothing], [11.8% of them],
    [A move valued above the most visited one (16 visits or more) loses visits], [24.9%],
    [#h(1em) and is cut to nothing], [8.1%],
    [Visits removed from higher-valued moves, of all visits], [2.9%],
    [Visits removed from moves valued at or below the most visited one, of all visits], [10.8%],
  ),
  caption: [A fifth of the visits pruning removes (21%) come from moves the search valued higher than the move it visited most.],
) <tab:az-target-audit>
- *The moves cut to nothing are the ones the noise found.* Their raw prior is at most 0.0025 (median 1.1e-4); the prior the search used for them had a median of 0.013.
- *The value edges are small.* Median 0.005, largest 0.046; no move more than 0.05 better was cut. The bar sits 0.027 above the most visited move's value on average.

#lead[The target is sharper than the net.]
#figure(
  btable(
    columns: (1fr, auto, auto),
    align: (left, right, right),
    header: ([Distribution over moves], [Entropy (nats)], [KL to the net's policy]),
    [The net's raw policy], [0.354], [],
    [The prior the search used], [0.996], [],
    [Raw visits], [0.735], [0.638],
    [Target, `pruned` (today)], [0.300], [0.065],
    [Target, never cutting a move valued at least as high as the most visited one], [0.362], [0.14],
  ),
  caption: [Means over the 7,374 searches. The alternative rule differs from today's target at 26.1% of searches (mean total variation 0.028) and still removes 79% of the visits today's rule removes (10.8% of all visits against 13.7%).],
) <tab:az-target-audit-entropy>
- *Training mostly tells the net to agree with itself more firmly.* The pruned target is 0.065 nats from the policy that produced it and has less entropy than it.

#lead[Full searches take 43 to 44 rounds, not 25.] A round collects up to 64 leaves per search and stops for a search at the first descent that reaches a leaf still waiting for the network. 75 to 77% of a full search's rounds before its last end that way, at a mean of 35 leaves.
- *The cause is ordinary collisions in a young tree,* not the forced-playout loop the review blamed: skipping waiting children there is worth about one round.
- *`selfplay/rounds` on W&B is not this number.* It is the slowest search of a step, the larger of the two groups.

#lead[The review's other claims, checked against data the project already had.] No games played; the 7,374 searches, the replay of `2p-graph-m-3` (500,000 rows, 11,046 games), the legs' logged metrics and the net run on the CPU.
#figure(
  btable(
    columns: (auto, 1fr, auto),
    align: (left, left, left),
    header: ([Claim], [Evidence], [Costs strength]),
    [1.5 Moves sampled from unpruned visits], [1,582 full-search opening moves: value given up 0.0036 a move against 0.0007 from the pruned target, nearly all in the 8 setup moves; about 0.009 of win probability a game], [Unlikely],
    [2.3 Fast searches store no search value], [On 7,536 full-search rows the 1,600-sim search value predicts the result no better than the net (Brier 0.1672 against 0.1675; correlation 0.985)], [Unlikely],
    [2.3 Policy loss on 30% of rows], [The leg with twice the learning steps gained nothing (@exp:az-graph-m-wide)], [Unlikely],
    [2.3 Games marked decided too early], [Search values are calibrated (at 0.90–0.95 the leader wins 92.9%); at a game's first value of 0.9 the leader later loses 4.7%; the last tenth of a game holds 8.2% of rows against 9.1–11.0% for the others], [Unlikely],
    [2.3 Blend ramp counts from iteration 1], [No fork switched the blend on after iteration 60], [No],
    [2.2 No warm-up after widening], [First-iteration losses within 0.005 of the sibling leg's; no spike in the first 100 iterations], [Unlikely],
    [1.3 Values skewed inside a round], [None either way; exact at a round's end], [Unknown],
    [1.4 Transpositions; 2.4 one world kept over a turn], [Evals and deploy only. Earlier rows of 200 games lean 1 to 3.5 pp negative, none significant (@exp:search-reuse-dedup)], [Unknown],
    [2.1 Non-negative residual updates, mean pooling], [Activations do not blow up (RMS 1.2 to 4.3 over four layers); later layers write to few entries (12%, 4.5%, 3.5%, 2.8% of node entries)], [Unknown],
    [3.3 Encoder features], [Road building is on in 1.45% of rows; the distance feature unmeasured], [Unknown, small],
  ),
  caption: [Weight decay (1.6) is confirmed by arithmetic: 5e-9 of a weight a step. Speed only: a larger eval cache is worth at most about 3% (21% hits at 256 MB against 23.6% unlimited) and half-precision learning about 3% (learning is 6.3 s of a 116 s iteration).],
) <tab:az-target-audit-rest>
- *Nothing else explains the plateau.* The side finding is that the search value adds almost nothing to the net's own value as a predictor of the result, so `value_search_blend` is probably close to inert.
- *Open and needing the GPU:* a row with transpositions off, one with reuse off as well, one at 16 leaves a round (scripts in `inv/` beside the records). Not run.

#lead[Limits.] One net, one set of settings, three iterations of self-play. The measurement says what the target contains, not what training on a different target does to strength.

#repro(```sh
# recorder, analysis and the records (7,374 searches) are kept outside the repo:
ls ~/.cache/catanrl-audit-2026-12-01/   # driver.py analyze_targets.py analyze_rounds.py records.npz records_rounds.npz
python ~/.cache/catanrl-audit-2026-12-01/analyze_targets.py ~/.cache/catanrl-audit-2026-12-01/records.npz
```)

=== A policy target that keeps better-valued moves, weight decay on weight matrices only, and searches that carry on past a collision #chip("done") <exp:az-audit-fixes>
#meta(
  dates: "2026-12-01",
  owner: "Marco (2026-12-01: \"let's make all the valid fixes\")",
  config: "new optional settings, off by default; no existing config hash or stored eval key moves",
  wandb: (),
  records: (),
)
#tldr[The fixes for what @exp:az-target-audit confirmed, built and merged; first used by the leg of @exp:az-graph-m-audit. *Policy target:* `policy_target: pruned_keep_better` never cuts a move valued at least as high as the most visited one. *Weight decay:* `weight_decay_matrices_only` decays weight matrices and nothing else. *Search rounds:* `collision_retries: 4` brings a full search from 43.2 rounds to 25.5, and an iteration from 109.5 s to 104.5 s (5%): the GPU was already full, so half the rounds carry twice the rows each. The search's result stays within what a different seed changes.]

#lead[Settings.]
#figure(
  btable(
    columns: (auto, 1fr),
    align: (left, left),
    header: ([Setting], [What it does]),
    [`train.policy_target: pruned_keep_better`], [`pruned`, except that a move whose value is at least the most visited move's keeps all its visits. With no such move the two rules give the same target bit for bit.],
    [`train.weight_decay_matrices_only: true`], [Two optimizer groups: parameters of two or more dimensions at `weight_decay`, the rest (biases, LayerNorm) at none. A fork that sets it keeps its parent's optimizer moments.],
    [`train.collision_retries: R`], [A descent that reaches a leaf still waiting for the network is given up and the next is made at once; the round ends after more than R in a row. The given-up descent's visits stay until the round ends, which is what turns the next one elsewhere, then are taken back. The simulation budget stays exact.],
    [`train.exclude_inflight: true`], [Leaves in flight are kept out of value means (the review's claim 1.3). Built and measured; not recommended, see below.],
  ),
  caption: [All four are self-play settings. Eval and deploy searches are unchanged: 80 searches over five configurations are byte-identical before and after with the options off.],
) <tab:az-audit-fixes-keys>
- *The review's example.* Raw prior 0.99, value 0.50, 900 visits against raw prior 0.0005, value 0.52, 400 visits: `pruned` leaves the second move 0 visits, `pruned_keep_better` all 400.

#lead[Carrying on past a collision halves the rounds and saves 5% of an iteration.] Scratch forks of `2p-graph-m-3`, the line's self-play settings, 8 timed iterations each, run one after another.
#figure(
  btable(
    columns: (1fr, auto, auto, auto),
    align: (left, right, right, right),
    header: ([Self-play], [Today], [Retries 4], [Retries 8, in-flight excluded]),
    [Rounds per full search (25 is the least)], [43.2], [25.5], [25.6],
    [Leaves per search per round (of 64)], [34.9], [59.4], [58.9],
    [Rounds cut short], [75.1%], [8.3%], [8.9%],
    [Network batches per step], [117.7], [61.0], [63.2],
    [Rows per batch], [514], [995], [961],
    [Leaves per second (thousands)], [47.3–48.6], [50.5–52.0], [50.5–52.3],
    [Seconds per iteration, median], [109.5], [104.5], [103.5],
    [Positions over 8 iterations], [55,226], [55,277], [55,554],
  ),
  caption: [The gain over today's search is 6.5 s an iteration on average and positive in all 8 iterations.],
) <tab:az-audit-fixes-rounds>
- *Rounds were not the cost.* A step's batch was already 514 rows; with half the rounds each batch is twice as large and the leaves per second rise by about 7%.

#lead[The search's result at equal simulations.] 2,250 self-play positions, fresh trees, 1,600 sims, each arm against today's search with the same seed.
#figure(
  btable(
    columns: (1fr, auto, auto, auto, auto),
    align: (left, right, right, right, right),
    header: ([Arm], [Rounds], [Same most visited move], [Pruned target, total variation], [Root value, mean change]),
    [Today, another seed (noise reference)], [45.7], [95.1%], [0.0225], [−0.0001],
    [Retries 1], [29.7], [97.3%], [0.0178], [−0.0002],
    [Retries 4], [27.1], [96.9%], [0.0200], [−0.0006],
    [Retries 16], [26.3], [96.7%], [0.0212], [−0.0010],
    [Retries 64], [25.8], [96.0%], [0.0246], [−0.0013],
    [In-flight excluded alone], [54.7], [95.1%], [0.0271], [+0.0012],
    [Retries 8, in-flight excluded], [27.1], [95.4%], [0.0260], [+0.0011],
  ),
  caption: [Mean depth falls from 9.84 to 9.74 at 4 retries and 9.54 at 64.],
) <tab:az-audit-fixes-quality>
- *Four retries change the target less than a new seed does* (0.020 against 0.0225).
- *Excluding leaves in flight is not worth turning on.* Alone it adds collisions (54.7 rounds): counting a leaf in flight as a loss is what steers the next descent away. With retries it gives the same speed and moves the target more than a seed does.

#lead[Smaller fixes, not behind a setting.]
- *Self-play bookkeeping.* Two games ending in one step would label the first game's rows with the second's winner. No current config can reach it; such rows are now dropped and counted.
- *PPO.* A segment's last step, whose advantage is never computed, is out of the policy loss. The training library uses one mask, so it is also out of the entropy bonus and the logged KL.
- *Search agents answer within the mask.* If the search picks a move the OpenHex mask has removed (a Year of Plenty the bank cannot pay), the agent answers the most visited allowed move, not the default.
- *An OpenHex Knight keeps time for its robber.* A decision with a playable Knight stops at 75% of the move's remaining time. Every such decision that does not play the Knight searches a quarter less; takes effect at the next deploy.

#lead[Limits.] No games played: the search comparison is of visit counts and values, not of strength. One timing run per arm. The forced-playout skip of waiting children is bundled with the retries. Not fixed: a PPO reward on a segment's first step is never read (needs the PufferLib fork).

*Next.* Done: the leg from `2p-graph-m-3` with the first three settings is @exp:az-graph-m-audit (level on the common row, 52.98% head to head).

#repro(```sh
catanrl fork az-2p-graph-m-uniform/main+900 --as NAME --set train.policy_target=pruned_keep_better \
  --set train.weight_decay_matrices_only=true --set train.collision_retries=4
# the engine's measurement scripts, logs and arrays (outside the repo)
ls ~/.cache/catanrl-audit-engine-2026-12-01/
```)

=== How early a self-play game is decided, and what stopping decided games would save #chip("done") <exp:az-resign-measure>
#meta(
  dates: "2026-12-07",
  owner: "Marco (2026-12-07: \"it would also be interesting to see the autocorrelation for winrate. if its high, we could stop playing out games that are lopsided\")",
  config: "offline, on the replay of az-2p-graph-m-uniform/main+900 at iteration 1,800 (500,000 rows, 11,046 games, 152,709 full searches)",
  wandb: (),
  records: (),
)
#tldr[The search's value is a calibrated early call of the winner: once the leader is at 0.98 it loses 0.4% of the time, with a median of 15 turns still to play. *Stopping there would cut 13% of all self-play turns*, about 8% of the search work, since the line already searches decided positions more cheaply. At 0.90 it is 32% of turns for 4.7% wrong calls. Not built.]

*Question.* How well does the search's win probability at one point of a game predict its end, and how much of self-play is played after the end is known?

#lead[Setup.] Every full-search row of `2p-graph-m-3`'s replay: the search value of the side ahead (the leader) against who won. A game's length is its turns; the median game has 80.

#lead[The value's link to the result grows steadily through a game.]
#figure(
  btable(
    columns: (1fr, auto, auto, auto, auto),
    align: (left, right, right, right, right),
    header: ([Part of the game played], [Correlation of value and result], [Leader wins], [Leader at 0.90 or more], [At 0.98 or more]),
    [0–10%], [0.26], [59.1%], [0.6%], [0.1%],
    [20–30%], [0.43], [68.5%], [3.8%], [0.3%],
    [40–50%], [0.56], [74.8%], [14.0%], [3.1%],
    [60–70%], [0.64], [78.6%], [25.0%], [10.8%],
    [80–90%], [0.74], [83.7%], [38.3%], [23.9%],
    [90–100%], [0.84], [90.1%], [57.2%], [41.5%],
  ),
  caption: [Full-search rows by tenth of the game, every second tenth shown. The mean leader value tracks the share of leaders that win within 0.03 in every tenth.],
) <tab:az-resign-phase>

#lead[Stopping at the first full search with the leader at a threshold.]
#figure(
  btable(
    columns: (auto, auto, auto, auto, 1fr),
    align: (right, right, right, right, right),
    header: ([Threshold], [Games reaching it], [Leader then loses], [Turns left, median], [Share of all turns played after it]),
    [0.80], [97.2%], [11.7%], [44], [52.7%],
    [0.90], [85.4%], [4.7%], [29], [31.8%],
    [0.95], [71.9%], [1.4%], [20], [19.8%],
    [0.98], [59.8%], [0.39%], [15], [13.4%],
    [0.99], [53.0%], [0.15%], [13], [10.6%],
    [0.995], [46.6%], [0.08%], [12], [8.5%],
  ),
  caption: [11,046 games. Full searches are a tenth of the moves, and a fortieth once a game is marked decided, so a threshold is often crossed before the row that shows it: the shares of turns are lower bounds.],
) <tab:az-resign-threshold>
- *The line already spends less on these turns.* After three decisions at 0.90 a game is marked decided: full searches drop from 10% to 2.5% of its moves and it is recorded at a quarter of the rate. By the settings a decided move costs about 138 sims against 250, so the turns after 0.98 are about 8% of the search work and those after 0.90 about 21% (computed from the settings, not timed).
- *What stopping would lose.* Positions where a won game is closed out. The eval search has to play those, so some games must still be played to the end.

#lead[Limits.] One net's self-play. The side ahead is read from the value alone, so swings of the lead are not followed move by move. No training run tests whether stopping changes strength.

*Next.* Not built: Gemini and Claude both advise against it for now (@exp:az-gemini-next-leg), since the turns after 0.98 are only about 4% of the training rows.

=== A second opinion on the next leg: three rounds with Gemini #chip("done") <exp:az-gemini-next-leg>
#meta(
  dates: "2026-12-08",
  owner: "Marco (\"ask gemini … what it thinks\"; \"challenge it where you think it's wrong … have a debate\")",
  config: "Gemini 4 Neon (XHigh) through the agy command line; prompts and replies in ~/.cache/catanrl-gemini-2026-12-08/",
  wandb: (),
  records: (),
)
#tldr[Gemini was given the numbers of @exp:az-resign-measure, the audit fixes (@exp:az-audit-fixes) and the Gumbel rows (@exp:search-pick-value), then challenged by Claude on the project's records. Where both ended: *do not stop decided games* (too little to gain), run *one PUCT leg with the three fixes* next, and keep *Gumbel on the full searches only* as the following leg. Its replies are an opinion, not a measurement.]

*Where Gemini and Claude agree after the debate.*
- *Stopping decided games: skip.* Decided turns are already recorded at a quarter of the rate, so the turns after 0.98 are about 4% of the training rows (0.13 × 0.25 over 0.68 + 0.32 × 0.25); removing them barely changes what the net trains on.
- *Weight decay 0.05 is mild.* Gemini first called it a 500× jump, then conceded: with AdamW the shrink per step is the learning rate times the decay, about 9% over a 600-iteration leg. It would pick 0.02 and calls 0.05 fine.
- *The next leg is PUCT with the target fix, weight decay and the collision fix.* Gemini first ranked Gumbel self-play first; told of @exp:az-2p-2048 and @exp:az-soft it ranked the PUCT fix ahead, because the fix is a measured fault on 26% of roots and keeps tree reuse.
- *If Gumbel self-play is run:* on the full searches only (fast searches keep PUCT and tree reuse), the value's min-max rescale off, prior temperature 1, m = 16, and a slope of 20 to 35 logits per unit of win probability (`target_c_visit` 200, `target_c_scale` 0.035) against about 107 in @exp:az-2p-2048.
- *Leave `value_search_blend` at 0.5.* No change on the value side outranks the policy target; the critic reads as near the dice's ceiling.

*Gemini's early-warning numbers for a Gumbel leg* (first 20 iterations, its thresholds, untested here): target entropy below 0.18 or above the net's; a target with ≥ 0.99 on one move in over 35% of rows (25% of two-move roots); KL from the net above 0.35 or below 0.02; the target's top move differing from the net's in over 25% of rows.

*Where it still disagrees.* Before a Gumbel leg it wants two checks: 1,600 sims against 100 sims and the raw policy on `2p-graph-m-3` (is there search headroom left?), and the new leg head to head against `2p-graph-m-3` (the common-opponent row may hide progress). The first is close to the parked @exp:az-explore; the second is the open direct row. Both are Marco's to decide.

*Corrected on the way.* Two of Gemini's first claims did not fit this line: fast-searched moves are stored at a quarter rate (not discarded), and the auxiliary targets it proposed were tried in @exp:az-aux.

*Next.* Marco (2026-12-08, "ok let's do both") asked for both of Gemini's checks: the first is @exp:az-search-headroom, the second follows the leg `az-2p-graph-m-uniform/main+1500-audit` and is filed with it (@exp:az-graph-m-audit).

=== Is there search headroom left? 1,600 sims against 100 sims against the raw policy #chip("done") <exp:az-search-headroom>
#meta(
  dates: "2026-12-08",
  owner: "Gemini's check (@exp:az-gemini-next-leg); Marco: \"ok let's do both\"",
  config: "configs/experiments/best-search-headroom.yaml",
  wandb: (("best-search-headroom-main-2c96338b", "best-search-headroom, eval only"),),
  records: ("270205e50ef98ddd", "e1a2d3955f336214"),
)
#tldr[Self-play teaches the net to copy a search stronger than itself. With `2p-graph-m-3` on both sides, *the 1,600-sim search beats the 100-sim search 57.9%, and the 100-sim search beats the raw policy 57.95%* (2,000 games each, ±2.2 pp). So the recorded searches are still clearly stronger than what the net does alone: the plateau is not for lack of a teacher.]

#figure(btable(
  columns: (1fr, auto, auto, auto),
  [Row (same net on both sides)], [Wins], [Win rate], [95% interval],
  [1,600-sim PUCT search against 100-sim PUCT search], [1,158 / 2,000], [57.90%], [#ci[55.7][60.0]],
  [100-sim PUCT search against the raw policy], [1,159 / 2,000], [57.95%], [#ci[55.8][60.1]],
), caption: [`heldout-2p-fr`, first 1,000 boards in both seat orders. Fair search (`dets=1`), reuse and transpositions on; 64 leaves a forward at 1,600 sims, 4 at 100 as in self-play's fast searches. No truncations or forfeits.]) <tab:az-search-headroom>

#lead[Reading.] Each step is worth about 8 points head to head: 16 times the simulations buy as much as the first 100 did. That is headroom a better policy target could still use. It does not say the pruned visits pass that strength on well, which is what the leg with the target fix tests (@exp:az-graph-m-audit).

#lead[Limits.] One net, PUCT only, one opponent each. Self-play searches the true game (`dets: 0`); these rows search a sampled world.

#repro(```sh
catanrl run configs/experiments/best-search-headroom.yaml   # 2.6 h + 21 min
```)

=== A leg from `2p-graph-m-3` with the three fixes (a target that keeps better-valued moves, weight decay 0.05, searches past a collision): `az-2p-graph-m-uniform/main+1500-audit` #chip("done") <exp:az-graph-m-audit>
#meta(
  dates: "2026-12-08 14:06 – 2026-12-09 09:43; head to head 2026-12-10 03:52 – 06:35",
  owner: "Marco (2026-12-08: \"let's build weight decay + bundle + gumbel self play\"); the head to head is Gemini's second check (Marco: \"ok let's do both\")",
  config: "fork of az-2p-graph-m-uniform/main+900 at iteration 1,800; config hash 4f3fb686; head to head: configs/experiments/audit-leg-vs-best.yaml",
  wandb: (("az-2p-graph-m-uniform-main-1500-audit-4f3fb686", "az-2p-graph-m-uniform/main+1500-audit"), ("audit-leg-vs-best-main-992d2f27", "audit-leg-vs-best, eval only")),
  records: ("e9e4a5eb", "00823d23", "1ba55bcb"),
)
#tldr[Leg three's recipe again from `2p-graph-m-3`, with the three fixes of @exp:az-audit-fixes on: 600 iterations in 18.2 h. Against the common opponent: *69.90%, no gain* on `2p-graph-m-3`'s 70.10% on the same 2,000 games (285 games only this leg won, 289 only `2p-graph-m-3`; p = 0.90). *Head to head it beats `2p-graph-m-3` 52.98%* over 2,000 games, both in the 1,024-sim search (1,059 wins to 940, p = 0.008, about 21 Elo): the first of six legs from `2p-graph-m-3` to show a gain, and only in the direct match, which the other five never played. The new target changed the net a great deal: the policy's entropy rose from 0.37 to 0.65 nats and settled there, the net's distance to its search's targets on unseen positions halved (KL 0.646 to 0.304), and its searches got one move shallower. Not registered; whether it becomes `2p-graph-m-4` is Marco's call.]

*Question.* Do the three fixes turn the same 600 iterations into a stronger net?

#lead[Setup.] A fork of `2p-graph-m-3` (iteration 1,800) with its replay of 500,000 positions, to iteration 2,400. Leg three's recipe and seed (@exp:az-graph-m-deeper: learning rate 5e-5, 1,600-sim recorded searches on a tenth of the moves, 64 learning steps of 512 rows per iteration, 4,096 training boards), with three settings changed:
- *`policy_target: pruned_keep_better`* (was `pruned`): a move valued at least as high as the most visited one keeps all its visits.
- *`weight_decay: 0.05` with `weight_decay_matrices_only: true`* (was 1e-4 on every parameter). The optimizer's moments are the parent's.
- *`collision_retries: 4`:* a search carries on past a leaf that is still waiting for the network.
- *Three changes at once* (bundle first). Leg three (`main+1500`: same start, same recipe without the fixes, 600 iterations, 69.00%) is the control.

#lead[Eval.] One standard row at the end, run by the run itself: the 1,024-sim search on the half-precision kernels, two search groups, against fr3's fair raw bot on the lineage's 2,000 held-out games, paired by game with `2p-graph-m-3`'s row (`00823d23`, 70.10%). #sym.plus.minus 2.0 pp; a paired difference of about 2.7 pp is detectable. No in-run selects.

#lead[Result against the common opponent: no gain.]
#figure(
  btable(
    columns: (1fr, auto, auto, auto, auto),
    align: (left, right, right, right, right),
    header: ([Net in the 1,024-sim search], [Score], [95% interval], [Games only this leg won / only that net], [Record]),
    [*This leg's end* (iteration 2,400)], [*69.90%*], [#ci[67.9][71.9]], [], [`e9e4a5eb`],
    [`2p-graph-m-3`], [70.10%], [#ci[68.1][72.1]], [285 / 289, p = 0.90], [`00823d23`],
    [Leg three's end (same recipe, no fixes)], [69.00%], [#ci[66.9][71.0]], [287 / 269, p = 0.47], [`5340d1ac`],
  ),
  caption: [Scores against fr3's fair raw bot on the same 2,000 held-out games, each net paired by game with this leg's end (exact McNemar).],
) <tab:az-graph-m-audit>
- *The paired difference to `2p-graph-m-3` is −0.2 pp* (95% interval −2.5 to +2.1).
- *By seat:* 73.2% moving first, 66.6% second. No truncated or forfeited games; a game lasts 78.7 turns against 78.8 in `2p-graph-m-3`'s row.
- *Not registered.* The checkpoint is `az-2p-graph-m-uniform/main+1500-audit@e2400#e1779781eb09`.

#lead[Training numbers.] Means over 50 iterations: the last 50 of `2p-graph-m-3` and of leg three, the first and the last 50 of this leg.
#figure(
  btable(
    columns: (1fr, auto, auto, auto, auto),
    align: (left, right, right, right, right),
    header: ([Measure], [`2p-graph-m-3`], [Leg three], [This leg, first 50], [This leg, last 50]),
    [Value loss on the iteration's new positions], [0.495], [0.494], [0.497], [0.498],
    [KL from the search's target to the net, new positions], [0.646], [0.647], [0.577], [0.304],
    [Policy entropy on the replay (nats)], [0.370], [0.377], [0.411], [0.649],
    [Target entropy on the replay (nats)], [0.316], [0.322], [0.347], [0.569],
    [Policy loss on the replay], [0.382], [0.385], [0.433], [0.655],
    [Full searches whose target's top move is not the net's], [7.3%], [7.3%], [7.2%], [11.0%],
    [Mean depth of a search (moves)], [10.16], [10.15], [9.98], [9.07],
    [Top-move agreement with the iteration-900 net (probe)], [82.9%], [81.6%], [82.4%], [78.3%],
    [Final-VP error (VP)], [1.84], [1.83], [1.84], [1.81],
    [Turns-left error (turns)], [7.10], [7.01], [7.20], [7.01],
    [Turns per self-play game], [81.7], [81.0], [79.5], [82.4],
  ),
  caption: [New positions are scored before the net trains on them. A leg's 50-iteration means of the value loss wander by about 0.005.],
) <tab:az-graph-m-audit-train>
- *The policy flattened, then held.* Its entropy on the replay by 50 iterations: 0.41, 0.51, 0.56, 0.59, 0.62, 0.63, 0.64, 0.64, 0.65, 0.65, 0.65, 0.65. Every earlier leg from `2p-graph-m-3` ended between 0.37 and 0.40.
- *The target is softer, and the net follows it.* The new target keeps visits the old one cut (its entropy on the replay: 0.32 to 0.57). A flatter net spreads the next searches' visits (a search is one move shallower), which softens the targets again until the two settle. Weight decay came in the same leg and is not separated.
- *The net predicts its search twice as well on unseen positions and scores the same on the common row.* The KL fell from 0.646 to 0.304, far more than in the wide leg (0.612; @exp:az-graph-m-w384). Part of that is the softer target. As there, a better fit to the targets did not move the common row.
- *Where the policy moved most:* agreement with the iteration-900 net fell from 79.9% to 67.2% on robber moves and from 68.2% to 50.5% on discards, decisions with many near-equal moves; on opening placements it barely moved (87.7% to 86.7%).
- *The value side did not move:* 0.498 on new positions against 0.495. No truncated game among the 98,492 of self-play.
- *Flagged on the way.* At iteration 2,031 the rising entropy was reported to Marco as a possible fault (@exp:az-soft looked alike at first), with the offer to pause for a row on a checkpoint. The leg ran on; the row shows no loss of strength.

#lead[Head to head against `2p-graph-m-3`: 52.98%.] Gemini's second check (@exp:az-gemini-next-leg): the row against a common opponent may hide a difference between two nets. This leg's net against `2p-graph-m-3`, both in the standard 1,024-sim search, on the same 1,000 held-out boards in both seat orders.
#figure(
  btable(
    columns: (1fr, auto, auto, auto),
    align: (left, right, right, right),
    header: ([This leg's net against `2p-graph-m-3`], [Wins / losses], [Score], [95% interval]),
    [*All 2,000 games*], [*1,059 / 940*], [*52.98%*], [#ci[50.8][55.2]],
    [Moving first (1,000 games)], [574 / 426], [57.40%], [#ci[54.3][60.4]],
    [Moving second (1,000 games)], [485 / 514], [48.55%], [#ci[45.5][51.6]],
  ),
  caption: [Record `1ba55bcb`. One game reached the 500-turn limit and counts as half a win for each side; no forfeits.],
) <tab:az-graph-m-audit-h2h>
- *About 21 Elo, p = 0.008* (exact binomial on the 1,999 decided games). By board: it won both seat orders on 237, lost both on 178 and split 584 (sign test p = 0.004).
- *The common-opponent row did not show it.* On one Elo scale 21 points would lift that row from 70.1% to about 72.5%; it measured −0.2 pp with an interval reaching +2.1. So part of the edge may be specific to playing its own parent, or one of the two rows sits at the edge of its noise.
- *Only this leg has a direct match.* Whether the five earlier legs would also beat `2p-graph-m-3` head to head is not known.

#lead[Cost.] 600 iterations in 18.2 h (109 s each), 98,492 games and 4.54M recorded positions. Self-play evaluated 51,200 leaves a second against 46,100 in leg three. The row took 83.3 minutes at 24.0 games a minute, the head to head 162.7 minutes at 12.3. 22.3 h in all, 18% of it evaluation.

#lead[Limits.] Two rows at one search size, and they disagree on whether there is a gain. No row of a net against itself at these settings checks the direct match for a bias (the seat orders cancel a seat's). The three fixes came together and are not separated.

*Next.* Marco (2026-12-11): 1,000 more iterations on these settings (@exp:az-graph-m-audit-2). Whether to register this net as `2p-graph-m-4` is still open.

#repro(```sh
catanrl fork az-2p-graph-m-uniform/main+900 --as main+1500-audit --set train.iterations=2400 \
  --set train.policy_target=pruned_keep_better --set train.weight_decay=0.05 \
  --set train.weight_decay_matrices_only=true --set train.collision_retries=4 \
  --set 'eval.final=[{suite: {name: heldout-2p-fr, boards: 1000}, lineup: ["MCTS:ckpt=az-2p-graph-m-uniform/main+1500-audit@latest:sims=1024:dets=1:pending=64:reuse=true:transpositions=true:kernels=fused16:groups=2", "BELIEF:ckpt=ppo-2p-fr3/full@e4350#43eca7ffdd41:worlds=16"]}]'
catanrl run az-2p-graph-m-uniform/main+1500-audit       # 600 iterations, then the row
catanrl run configs/experiments/audit-leg-vs-best.yaml  # the head to head, about 2.7 h
```)

=== 1,000 more iterations on the same settings: `az-2p-graph-m-uniform/main+2500-audit` #chip("done") <exp:az-graph-m-audit-2>
#meta(
  dates: "2026-12-11 16:06 – 2026-12-13 03:52",
  owner: "Marco (2026-12-11: \"train for 1000 more iterations\")",
  config: "fork of az-2p-graph-m-uniform/main+1500-audit at iteration 2,400; config hash b7671bca",
  wandb: (("az-2p-graph-m-uniform-main-2500-audit-b7671bca", "az-2p-graph-m-uniform/main+2500-audit"),),
  records: ("37faf29419a061dd", "5691d5b38f8efae1"),
)
#tldr[*No further gain.* The leg of @exp:az-graph-m-audit continued unchanged for 1,000 iterations, to iteration 3,400 (564,770 games in the line). The standard row gives 70.75% against 70.10% for `2p-graph-m-3` (paired p = 0.62) and 69.90% for the parent leg (p = 0.52). Head to head against `2p-graph-m-3` it wins 51.95% (1,039 of 2,000, p = 0.085), where the parent leg had 52.98%: the edge did not grow. 35.8 h in all.]

*Question.* Does the gain grow with more of the same training?

#lead[Setup.] A fork of `az-2p-graph-m-uniform/main+1500-audit` at iteration 2,400 with its replay of 500,000 positions and its optimizer. Every setting is that leg's: learning rate 5e-5, 1,600-sim recorded searches on a tenth of the moves, 64 learning steps of 512 rows per iteration, 4,096 training boards, `policy_target: pruned_keep_better`, weight decay 0.05 on weight matrices only, `collision_retries: 4`. The code is main with the Gumbel root merged and off (@exp:az-gumbel-full).

#lead[Eval.] Two rows at the end, 2,000 held-out games each, no in-run selects:
- *The standard row* against fr3's fair raw bot, paired by game with `2p-graph-m-3`'s (`00823d23`, 70.10%) and the parent leg's (`e9e4a5eb`, 69.90%). #sym.plus.minus 2.0 pp; a paired difference of about 2.7 pp is detectable.
- *Head to head against `2p-graph-m-3`,* both in the 1,024-sim search (the parent leg: 52.98%, `1ba55bcb`). #sym.plus.minus 2.2 pp.

#lead[Planned cost.] 109 s an iteration, so 30.4 h of self-play and learning; the rows take 83 and 163 minutes. 34.5 h in all, 12% of it evaluation. Local GPU, no rented time.

#lead[Watched at every check.] Policy entropy on the replay (0.65 at the start), value loss (0.49), truncated games (none so far in this line). At iteration 2,528: entropy 0.66, value loss 0.495, no truncated game.

#lead[Stopped once: the card ran out of memory.] At iteration 2,528 (2026-12-11 20:52 PST) the run ended with a CUDA out-of-memory error. Another session's jobs had joined the card from 20:06 (a world-model training capped at 3.0 GB, a test run at 1.3 GB, three small processes); with the leg's 3.1 GB that is all 7.6 GB. The same jobs keep about 12 of the 16 CPU cores busy, and the leg's iterations had slowed from 109 s to about 205 s. A launcher (outside the repo) resumes the run from its last saved state, iteration 2,525, once 4.3 GB are free, and again after any further out-of-memory stop, at most six times. Nothing of the other session was touched. Told of the collision, it stopped its GPU training at 21:01 and keeps its jobs off the card while the leg runs; the launcher resumed the leg at 21:03 (11 minutes and three iterations lost), back at 106 s an iteration.

#lead[Result.]
#figure(
  btable(
    columns: (1fr, auto, auto, auto),
    align: (left, right, right, left),
    header: ([Row, 2,000 held-out games], [This leg, iteration 3,400], [Parent leg, iteration 2,400], [Record]),
    [Standard row against fr3's fair raw bot], [*70.75* #ci[68.7][72.7]], [69.90], [`37faf294`],
    [Head to head against `2p-graph-m-3`, both searching], [*51.95* #ci[49.8][54.1]], [52.98], [`5691d5b3`],
  ),
  caption: [Both final rows of the leg. `2p-graph-m-3` has 70.10% on the standard row (`00823d23`).],
) <tab:az-graph-m-audit-2>
- *Standard row, paired by game.* Against `2p-graph-m-3`: 303 games only this leg won, 290 only the other (exact McNemar p = 0.62). Against the parent leg: 311 and 294 (p = 0.52).
- *Head to head.* 54.5% from the first seat, 49.4% from the second. Not different from even at the 5% level (p = 0.085), and not above the parent's 52.98%.
- *Training.* No truncated game; value loss 0.498 and policy entropy 0.66 at the end, where they started.

*Reading.* A thousand more iterations of the same recipe moved neither row. The plateau of this line holds with the fixed targets too.

*Next.* Registering a net as `2p-graph-m-4` is Marco's call; this leg's end is not better than its parent's. Marco's next experiment is the luck-corrected PPO run (@exp:recipe-luck).

#repro(```sh
catanrl fork az-2p-graph-m-uniform/main+1500-audit --as main+2500-audit --set train.iterations=3400 \
  --set 'eval.final=[{suite: {name: heldout-2p-fr, boards: 1000}, lineup: ["MCTS:ckpt=az-2p-graph-m-uniform/main+2500-audit@latest:sims=1024:dets=1:pending=64:reuse=true:transpositions=true:kernels=fused16:groups=2", "BELIEF:ckpt=ppo-2p-fr3/full@e4350#43eca7ffdd41:worlds=16"]}, {suite: {name: heldout-2p-fr, boards: 1000}, lineup: ["MCTS:ckpt=az-2p-graph-m-uniform/main+2500-audit@latest:sims=1024:dets=1:pending=64:reuse=true:transpositions=true:kernels=fused16:groups=2", "MCTS:ckpt=az-2p-graph-m-uniform/main+900@e1800#313282dc2c53:sims=1024:dets=1:pending=64:reuse=true:transpositions=true:kernels=fused16:groups=2"]}]'
catanrl run az-2p-graph-m-uniform/main+2500-audit     # 1,000 iterations, then both rows
```)

=== A Gumbel root in the full searches only: `train.full_root: gumbel` #chip("todo") <exp:az-gumbel-full>
#meta(
  dates: "2026-12-08",
  owner: "Marco (\"let's build … gumbel self play\"); shape from the debate in @exp:az-gemini-next-leg",
  config: "in main since 2026-12-11 (merge 7dfda96; engine 4ab3bfe); off by default",
  wandb: (),
  records: (),
)
#tldr[Built, tested and merged; no training run uses it yet. With `train.full_root: gumbel` the 1,600-sim searches use a Gumbel root and train on its improved policy, while the fast searches keep PUCT and tree reuse. *Self-play is as fast as today* (58 s for 64 steps either way). At the soft constants from the debate *the target teaches less than today's*: it sits 0.015 to 0.022 nats from the net (pruned visits: 0.034 to 0.070) and overrules its top move on 2 to 4% of rows (5 to 8%).]

*What it does.* An optional setting; existing runs' hashes do not change. The engine picks the root per search, so one pool holds both kinds. A game's kept tree is dropped before a full search and the next fast search re-roots into the Gumbel search's tree. The run would set `policy_target: gumbel`, `target_rescale: false`, `target_c_visit: 200`, `target_c_scale: 0.035`, m = 16. Per iteration it logs the share of targets with ≥ 0.99 on one move (`target/sharp`, also on two-move roots).

#figure(btable(
  columns: (1fr, auto, auto),
  [Three self-play iterations from `2p-graph-m-3`, fixed weights (range over the three)], [Today (PUCT, pruned visits)], [Gumbel full searches],
  [Seconds for 64 steps (third iteration)], [57.9], [58.0],
  [Target entropy (net on the same rows: 0.31 to 0.41)], [0.27 – 0.36], [0.28 – 0.36],
  [KL from the target to the net], [0.034 – 0.070], [0.015 – 0.022],
  [Target's top move differs from the net's], [5.2 – 7.7%], [1.7 – 4.1%],
  [Targets with ≥ 0.99 on one move], [36 – 46%], [39 – 47%],
  [Same, two-move roots], [53 – 67%], [61 – 69%],
), caption: [Self-play only, no learning; games start at move 0, so the positions are openings and midgames. About 1,100 to 1,570 full-search rows an iteration.]) <tab:az-gumbel-full>

#lead[Reading.] The fear from @exp:az-2p-2048 (one-hot targets) does not apply at these constants: the Gumbel target is no sharper than today's. The opposite risk does: by Gemini's own threshold (KL below 0.02) it is close to inert. A steeper slope would be needed before a leg is worth its 19 hours.

#lead[Open.] The search value under a Gumbel root is a visit-weighted mean that includes the candidates dropped early, so it sits low for the mover and feeds half the value target (`value_search_blend` 0.5); not quantified. Moves in the first 30 decisions are sampled from the engine's own sharp policy, not the trained target's.

#lead[Picking the slope offline.] The target is softmax(log prior + slope × value), with slope = (`target_c_visit` + the most visits of a move) × `target_c_scale`. Rebuilt on the 7,374 recorded full searches of @exp:az-target-audit (PUCT roots, so a stand-in for a Gumbel root's visits and values):

#figure(btable(
  columns: (1fr, auto, auto, auto, auto),
  [Target], [KL to the net], [Top move differs], [Entropy], [≥ 0.99 on one move],
  [Today's pruned visits], [0.065], [6.8%], [0.300], [43.5%],
  [Slope 20 (the debate's constants)], [0.019], [3.0%], [0.310], [42.7%],
  [Slope 40], [0.045], [4.8%], [0.285], [46.4%],
  [Slope 60], [0.072], [6.3%], [0.269], [49.5%],
  [Slope 80], [0.099], [7.7%], [0.257], [51.6%],
  [Slope 100], [0.127], [8.9%], [0.247], [53.2%],
  [Slope 200], [0.280], [13.9%], [0.215], [59.5%],
), caption: [The net's own entropy on these roots is 0.354. Slope 20 gives the KL the GPU measurement found (0.015 to 0.022), so the stand-in agrees with a real Gumbel root there.]) <tab:az-gumbel-slope>

A slope of about 55 moves the net as much as today's target does (KL 0.065, top move differing on about 6% of roots), with a somewhat sharper target (entropy about 0.27 against 0.30). With `target_c_visit: 1000` and `target_c_scale: 0.04` the slope is 55 when the top move has 375 visits (16 candidates) and 72 when it has 800 (two moves).

*Next.* A Gumbel leg, if Marco wants one now that the PUCT leg is done (@exp:az-graph-m-audit: level on the common row, 52.98% head to head), would use `target_c_visit: 1000`, `target_c_scale: 0.04` (Claude's pick from the table).

#repro(```sh
python ~/.cache/catanrl-audit-2026-12-01/inv/slope_tune.py   # outside the repo
```)

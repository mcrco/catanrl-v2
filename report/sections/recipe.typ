#import "../macros.typ": *

= The PPO recipe <sec:recipe>

Self-play PPO from scratch on the `graph-s` net wins 95% against F in 2p, with or without the opponent's hidden cards, and takes a 78.55 score share against three F in 4p. Since then, only the critic changed: undiscounted lambda-return targets are the default.

== The recipe

/ Network: `graph-s`: Canopy nexus-v3-style heterogeneous message passing (node↔node, node↔tile, node↔edge), hidden 96, 3 layers, 541,540 parameters (@sec:arch compares other families). A shared trunk feeds a policy head and a per-seat value head (one sigmoid per seat: its win probability). The acting row's prediction fills the waiting seats' values, so per-seat GAE costs one network call per game step.
/ Training: PufferLib 3 PPO with two small patches (losses over acting rows only, a value-loss hook). Pure self-play: every seat learns. Muon at 5e-3 with a cosine to 5e-4, momentum 0.95; γ = 0.999 per decision, GAE λ = 0.95; 2 update epochs, clip 0.2, entropy 0.005; prioritized 64-step segments; fp32.
/ Batch: v1's graph2 run exactly: 1,032 games × 2 rows × 64 steps = 132,096 agent steps per epoch, 16 optimizer steps per epoch, 3,786 epochs. An agent step is one seat's row at one game step: two per 2p decision, four per 4p decision. `configs/experiments/puffer-graph2.yaml` lists every deviation from v1.
/ Critic: Undiscounted lambda-return targets (`critic_targets: lambda`, `critic_gamma: 1` in `configs/train/ppo.yaml`) since @exp:recipe-critic-fix. Earlier runs pin V-trace targets at γ = 0.999 in their YAMLs, so their config hashes and records are unchanged.
/ Budgets: 2p: 500M agent steps in 7.95 h. 4p: 1B agent steps (249M decisions) in 9.3 h. Ablation cells: 100M agent steps at 2p (about 1.6 h for the graph nets) and 750 epochs (49M decisions) at 4p (about 1.9 h).

#figure(
  image("../figures/select-curves.png", width: 100%),
  caption: [The argmax policy against F on the `select-*` suites, every 50 epochs of training. Every run still improves late in the cosine, so matched comparisons need the whole budget; 2p `public` (orange) tracks `full` (blue). W&B: #wb("puffer-graph2-full-2fdb6f44")[puffer-graph2/full], #wb("puffer-graph2-public-3ec072be")[puffer-graph2/public], #wb("ppo-4p-main-6349dc93")[ppo-4p/main] (no local mirror), #wb("ppo-mixed-main-f4b771c0")[ppo-mixed/main] (the generalist, @sec:generalist).],
) <fig:curves>

== Two players

=== 2p at the `full` level: `puffer-graph2/full` #chip("done") <exp:recipe-2p-full>
#meta(
  dates: "2026-10-14 12:37–20:34 (training); 2026-10-17 – 2026-10-18 (finals)",
  owner: "marco",
  config: "configs/experiments/puffer-graph2.yaml",
  wandb: (("puffer-graph2-full-2fdb6f44", "puffer-graph2/full"),),
  records: ("ff8528a4", "67869e7a"),
)
#tldr[v1's graph2 run, reproduced from scratch at the `full` level, beats F 95.16% played raw (unfair: it sees F's dev cards) and 95.06% belief-averaged (fair): 5 points above v1's warm-started reference.]

*Question.* Does v2's PPO stack, from scratch, reach v1's graph2 result?

*Setup.* The recipe and 2p budget above at the `full` level, graph2's own setting; best checkpoint e3350 by `select-2p` (96.8).

*Result.* Both rows are in the table of @exp:recipe-2p-public (`heldout-2p`, 5,000 games each): raw (`ff8528a4`) and belief-averaged over 16 worlds (`67869e7a`).

*Reading.* As in v1, the fair policy loses nothing against the oracle; without DAgger, v2 beats v1's reference (89.65, @exp:v1-reference). Belief-averaged, this net is the deployed 1v1 bot (@sec:deploy); its search rows `04fd2c25` and `2aaf2eb7` are in @sec:search.

#repro(```sh
catanrl run configs/experiments/puffer-graph2.yaml --only full
# Its finals include the two search rows (MCTS 1024 and 4096 sims), about 11.5 h of GPU on top of training
```)

=== 2p at the `public` level: `puffer-graph2/public`, the fair raw bot #chip("done") <exp:recipe-2p-public>
#meta(
  dates: "2026-10-18 18:03 – 2026-10-19 02:06",
  config: "configs/experiments/puffer-graph2.yaml",
  wandb: (("puffer-graph2-public-3ec072be", "puffer-graph2/public"),),
  records: ("dc8a611a",),
)
#tldr[At the `public` level, fair in 2p without belief averaging, the plain policy beats F 94.96%, level with the `full` net. One forward pass, no sampled worlds, no tracker: the bot to serve raw.]

*Question.* Can a fair network skip belief averaging and lose nothing?

*Setup.* Same recipe and budget as `full`, which adds only the opponent's dev cards (@sec:front): 7.95 h at 17.8k steps/s. Best checkpoint e3600 (select 96.5, against `full`'s 96.8 at e3350; mean over epochs ≥ 3000: 94.4 against 95.1); the curves overlap (@fig:curves).

#lead[Result.]
#figure(
  btable(
    columns: (1fr, auto, auto, auto, auto),
    align: (left, left, right, right, left),
    header: ([Agent], [Information], [Games], [Score vs F], [Record]),
    [`public` net, raw \ #sub[`POLICY`, e3600]], [Fair], [5,000], [*94.96* #ci[94.3][95.5]], [`dc8a611a`],
    [`full` net, belief-averaged \ #sub[`BELIEF`, 16 worlds, e3350]], [Fair], [5,000], [95.06 #ci[94.42][95.63]], [`67869e7a`],
    [`full` net, raw \ #sub[e3350]], [Sees F's dev cards], [5,000], [95.16 #ci[94.53][95.72]], [`ff8528a4`],
  ),
  caption: [The `public` and `full` nets against F on `heldout-2p`.],
)

*Reading.* The opponent's dev cards, all that `public` lacks, are worth nothing measurable in 2p. The hidden-feature head agrees: the hand is inferable, the dev cards are not, and the policy didn't need them (@sec:hidden). Search rows: `72819d1a`, `0ef1b81e`, `831eea84` (@sec:search).

#repro(```sh
catanrl run configs/experiments/puffer-graph2.yaml --only public
```)

=== The 1v1 bot on OpenHex's 1v1 rules: \~1B more steps, judged against its start #chip("done") <exp:recipe-2p-openhex>
#meta(
  dates: "2026-10-24 10:46 – 2026-10-25 03:56",
  owner: "marco",
  config: "configs/experiments/ppo-2p-fr.yaml",
  wandb: (("ppo-2p-fr-full-fef9516c", "ppo-2p-fr/full"),),
  records: ("e435b80e", "6c4f23cb", "3cd19d23", "fa618736", "36bd2384", "db519a9e", "8a137f56", "ffcc5c1a"),
)
#tldr[Continued for \~1B steps on OpenHex's 1v1 rules (friendly robber, balanced dice), the deployed 1v1 net beats its start 63.2% (\~61.7% after correcting for the start's untrained friendly-robber input) and F 98.8% (the start: 97.3%), and was still improving at the end.]

*Question.* Does the deployed 1v1 net still improve with \~1B more steps on OpenHex's rules?

#lead[Setup.]
- *Rules* (Marco: train on OpenHex's rules from now on). Only 2p moves, to `base-2p-fr` (@sec:front): OpenHex's 4p queue (10 VP, discard above 7, normal robber, random dice) is already our `base-4p`.
- *Friendly robber.* Our engine shielded opponents with *actual* points < 3, counting hidden VP cards: a mismatch with OpenHex's *public* points ≤ 2, and a leak of VP cards through the legal moves. It now uses OpenHex's rule, judging a knight on the points before largest army.
- *Balanced dice* (Marco: "do balanced dice before 1v1 retrain") follow OpenHex's code: a 36-card deck refilled at 13 or fewer, a penalty on totals from the last 5 rolls, per-player seven balancing. Only the search reads the dice state (chance nodes use the state's odds); the network has no dice input. OpenHex's two recorded games say balanced but used fair dice (an OpenHex bug, since fixed); the bridge falls back to fair dice when a roll is impossible under the deck.
- *Run.* `puffer-graph2/full@best` (e3350, the deployed 1v1 net) continued for 7,600 epochs (\~1B agent steps), cosine 0.0025 (half the original peak) → 0.00025, at \~17.8k agent steps/s (\~17.5 h with monitors and finals). It kept the start's V-trace critic at γ = 0.999 instead of the new default (@exp:recipe-critic-fix): Claude's choice, made without asking, and kept by both continuations below.
- *Baselines.* The start scores *96.3* #ci[94.9][97.3] against F on `select-2p-fr` (`8a137f56`). Its friendly-robber input was never on in training, and a copy with it zeroed beats the start *51.5* #ci[50.2][52.9] over 5,000 games (`ffcc5c1a`); the final head to head subtracts this 1.5 pp.
- *Identity.* The merge changed the code ids that key every record (catanrl `55ba5984`, engine `a9b40d9c`, train `55588933`); new rows pair with older records only through `tools/search_probe.py --pair`. Old-rule games are bit-identical.
- *Champion eval (Marco).* With the win rate against F near its 95% ceiling, every select also plays a champion (here the start): 1,000 games on fixed boards, ±3.1 pp, paired across checkpoints; 50.0 at e0 (`fa6ea360`).

*Result.* The champion row rose throughout; best is the last checkpoint, e7600.
#figure(
  btable(
    columns: (auto,) + (1fr,) * 7,
    align: (left,) + (right,) * 7,
    header: ([From], [e0], [e1000], [e2000], [e3000], [e4000], [e5000], [e6000]),
    [Vs the start], [49.5], [51.2], [54.4], [56.1], [57.9], [60.5], [61.9],
    [Vs F], [96.5], [97.2], [97.3], [97.6], [98.2], [98.0], [98.2],
  ),
  caption: [Monitors on `select-2p-fr`, each the mean of ten selects (10,000 games) from that checkpoint on (e0–450, e1000–1450, …). The last block, e7000–7600, reads 63.2–64.4 against the start and 98.4–98.6 against F.],
)
#figure(
  btable(
    columns: (auto, auto, auto, 1fr),
    align: (left, right, right, left),
    header: ([Agent], [e7600], [The start], [Comparison]),
    tgroup(4)[Against F],
    [`POLICY`], [*98.84* #ci[98.50][99.10] \ #sub[`e435b80e`]], [97.32 #ci[96.83][97.73] \ #sub[`3cd19d23`]], [+1.52 pp, 126 vs 50, p ≈ 1e-8],
    [`BELIEF` (16 worlds)], [*98.76* #ci[98.41][99.03] \ #sub[`6c4f23cb`]], [97.30 #ci[96.81][97.71] \ #sub[`fa618736`]], [+1.46 pp, 127 vs 54, p ≈ 6e-8],
    tgroup(4)[e7600 against the start],
    [`POLICY`], [*63.2* #ci[61.8][64.5] \ #sub[`36bd2384`]], [—], [≈ 61.7 after the 1.5 pp input correction],
    [`BELIEF`], [*62.2* #ci[60.9][63.5] \ #sub[`db519a9e`]], [—], [≈ 60.7 after the correction],
  ),
  caption: [Finals on `heldout-2p-fr`, 5,000 games each; the start is `puffer-graph2/full@e3350`. Against F: the paired difference, the games only one side won (e7600's first) and McNemar's p.],
)

*Reading.* Clearly stronger: roughly +85 Elo against its start after the input correction, and its losses to F more than halved (2.7% → 1.2%). A second billion steps at the floor learning rate gained little (@exp:recipe-2p-openhex-3). Nothing here is measured inside the search yet; the OpenHex bots then ran MCTS-1024 and BELIEF on the old engine and net (since replaced, @exp:deploy-openhex-v2).

#repro(```sh
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True catanrl run configs/experiments/ppo-2p-fr.yaml
```)

=== The same net, another \~1B steps from e7600 at the floor learning rate #chip("done") <exp:recipe-2p-openhex-3>
#meta(
  dates: "2026-10-25 18:49 – 2026-10-26 11:59",
  owner: "marco",
  config: "configs/experiments/ppo-2p-fr3.yaml",
  wandb: (("ppo-2p-fr3-full-e95ea1db", "ppo-2p-fr3/full"),),
  records: ("507970d7", "cbba2d10", "7c0d2f67", "b38e49dc", "32d82b76", "f2f3858d"),
)
#tldr[A second \~1B steps at `ppo-2p-fr`'s floor learning rate barely moved the net: flat against e7600 for 4,000 epochs, then a slow rise to \~52–53. The best checkpoint, e4350, is level with e7600 on held-out boards: 51.0 #ci[49.6][52.4] head to head, 98.9 vs 98.8 against F.]

*Question.* Does the net keep improving if training simply continues from e7600?

#lead[Setup.]
- *Run.* @exp:recipe-2p-openhex from e7600 with a fresh optimizer, the learning rate held at its floor (0.00025, no cosine): 7,600 epochs (\~1B agent steps), \~17 h.
- *Monitors.* Every 50th checkpoint plays e7600 (±3.1 pp) and F. At e0: 50.0 and 98.8; the first updates run at KL 0.0006–0.0009, where `ppo-2p-fr` ended.

#lead[Result.]
#figure(
  btable(
    columns: (auto,) + (1fr,) * 8,
    align: (left,) + (right,) * 8,
    header: ([From], [e0], [e1000], [e2000], [e3000], [e4000], [e5000], [e6000], [e7000]),
    [Vs e7600], [50.1], [50.0], [49.1], [49.9], [51.2], [51.9], [52.0], [52.8],
    [Vs F], [98.5], [98.7], [98.3], [98.5], [98.7], [98.6], [98.9], [98.7],
  ),
  caption: [Monitors on `select-2p-fr`, each the mean of ten selects (10,000 games, ±1 pp) from that checkpoint on (e0–450, e1000–1450, …). Blocks not shown read the same; the last three checkpoints, e7500–7600, read 51.1.],
)
#figure(
  btable(
    columns: (auto, auto, auto, 1fr),
    align: (left, right, right, left),
    header: ([Agent], [e4350 (best)], [e7600 (start)], [Comparison]),
    tgroup(4)[Against F],
    [`POLICY`], [*98.92* #ci[98.59][99.17] \ #sub[`507970d7`]], [98.84 \ #sub[`e435b80e`]], [+0.08 pp, 48 vs 44, p = 0.75],
    [`BELIEF` (16 worlds)], [*98.94* #ci[98.62][99.19] \ #sub[`cbba2d10`]], [98.76 \ #sub[`6c4f23cb`]], [+0.18 pp, 53 vs 44, p = 0.42],
    tgroup(4)[Against the deployed net, `puffer-graph2/full@e3350`],
    [`POLICY`], [*64.7* #ci[63.3][66.0] \ #sub[`32d82b76`]], [63.2 \ #sub[`36bd2384`]], [+1.5 pp, 779 vs 704, p = 0.055],
    [`BELIEF`], [*63.5* #ci[62.2][64.8] \ #sub[`f2f3858d`]], [62.2 \ #sub[`db519a9e`]], [+1.3 pp, 810 vs 744, p = 0.099],
    tgroup(4)[e4350 against e7600],
    [`POLICY`], [*51.0* #ci[49.6][52.4] \ #sub[`7c0d2f67`]], [—], [p = 0.16],
    [`BELIEF`], [*51.2* #ci[49.8][52.6] \ #sub[`b38e49dc`]], [—], [p = 0.098],
  ),
  caption: [Finals on `heldout-2p-fr`, 5,000 games each; rows against `puffer-graph2/full@e3350` pair game for game with `ppo-2p-fr`'s finals. Comparison as in @exp:recipe-2p-openhex (e4350's count first); for e4350 against e7600, p against an even score.],
)

*Reading.* The second billion bought \~15–20 Elo by e6000–7000, a fifth of the first billion's \~+100 against its start. Against e7600 the Elo slope is −0.4 ± 0.9 per 1,000 epochs over e0–4000 and +3.5 ± 0.4 over the run; `ppo-2p-fr` gained +10 to +17 per 1,000 epochs throughout. Every final favours e4350 slightly (1.0–1.5 pp head to head and against the old net, 0.1–0.2 pp against F), none significantly. e7600 is roughly where this recipe levels off on these rules.

*A lucky pick.* e4350 won on one select row of 55.5, the highest of 153 rows of ±3.1 pp; held out, it reads about its block's mean. The e6000–7000 checkpoints averaged 52–53 on select but have no held-out finals. Picking best by block means would avoid this (Claude's suggestion, not queued).

#repro(```sh
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True catanrl run configs/experiments/ppo-2p-fr3.yaml
```)

=== The first try: a fresh cosine from the peak learning rate #chip("stopped") <exp:recipe-2p-openhex-2>
#meta(
  dates: "2026-10-25 14:03 – 18:48 (stopped at e2010)",
  owner: "marco",
  config: "configs/experiments/ppo-2p-fr2.yaml",
  wandb: (("ppo-2p-fr2-full-0b305e27", "ppo-2p-fr2/full"),),
  records: (),
)
#tldr[Restarting the learning rate at its peak, 0.0025, dropped the continuation to 40–43% against its start within 50 epochs, where it stayed through e2000. Marco stopped it and restarted at the floor (@exp:recipe-2p-openhex-3).]

*Question.* The same as @exp:recipe-2p-openhex-3.

*Setup.* @exp:recipe-2p-openhex-3 with a fresh cosine (0.0025 → 0.00025 over 7,600 epochs), as `ppo-2p-fr` had used from its start.

*Result.* Stopped at e2010 (26%), before finals. The champion row fell to 43.5 by e50; its 10-checkpoint block means were 43.3, 41.2, 40.6, 42.1 and 40.0 (±1 pp each). Against F it fell from 98.8 to \~97.7.

*Reading.* The restart did this, not the extra steps: e7600 ended at the floor with KL 0.001 per update and entropy 0.048, and 0.0025 pushed KL to 0.02–0.03 at once, about 20 times larger. `ppo-2p-fr`'s restart from e3350 (entropy 0.084, a broader policy) ran at KL 0.015 and held 48–51. A sharp policy at a low learning rate loses \~8–10 pp when the rate jumps back to the peak; by e7600 this run would have tested a warm restart, not continued training. Lesson: set a continuation's learning rate from its start's final KL and entropy.

#repro(```sh
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True catanrl run configs/experiments/ppo-2p-fr2.yaml
```)

== Four players

=== 4p specialist: `ppo-4p/main` #chip("done") <exp:recipe-4p>
#meta(
  dates: "2026-10-14 20:55 – 2026-10-15 06:16",
  owner: "marco",
  config: "configs/experiments/ppo-4p.yaml",
  wandb: (("ppo-4p-main-6349dc93", "ppo-4p/main (no local mirror)"),),
  records: ("e5b302ee", "b07e5bd9", "95570c74"),
)
#tldr[On 4p BASE at the `private` level, the 2p recipe takes a 78.55 score share against three F (parity 25) and 100.0 against three random players. Its V-trace critic was biased high (@exp:recipe-critic-fix).]

*Question.* Does the 2p recipe carry over to four players unchanged?

*Setup.* The recipe and 4p budget above (3,800 epochs) on `base-4p`, all four seats learning, at the `private` level, the only fair one past two players. Best checkpoint e3650 by `select-4p`.

#lead[Result.]
#figure(
  btable(
    columns: (1fr, auto, auto),
    align: (left, right, left),
    header: ([Lineup], [Share of the policy's slots], [Record]),
    [Policy vs F, F, F], [*78.55* #ci[77.25][79.79]], [`e5b302ee`],
    [Two copies vs F, F], [93.2 together (40.45 + 52.75)], [`b07e5bd9`],
    [Policy vs R, R, R], [100.0 #ci[99.9][100.0]], [`95570c74`],
  ),
  caption: [The 4p specialist on `heldout-4p`, 4,000 games each.],
)

*Reading.* The identical copies split unevenly by slot order: slot 0 moves right after an F (@sec:front, @sec:generalist).

#repro(```sh
catanrl run configs/experiments/ppo-4p.yaml
```)

== The critic

=== The 4p critic fix: lambda-return targets, undiscounted #chip("done") <exp:recipe-critic-fix>
#meta(
  dates: "2026-10-18 14:58–16:00",
  config: "configs/experiments/ppo-4p-critic-fix.yaml",
  wandb: (("ppo-4p-critic-fix-lambda-3eb6d5cf", "lambda"), ("ppo-4p-critic-fix-lambda-critic-g1-57cb4f34", "lambda-critic-g1"), ("ppo-4p-critic-fix-lambda-g1-d5d2fc7f", "lambda-g1"), ("ppo-4p-critic-fix-lambda-adamw-e6f3dfe2", "lambda-adamw")),
  records: ("60cd10b6", "7d9374ed", "f4be1c20", "1d639013", "8e93695a"),
)
#tldr[`ppo-4p`'s four seat win probabilities summed well above the realized sum. Lambda-return critic targets put the sum on the truth within about 20 epochs (1.00 undiscounted) without moving the policy; they are now the default.]

*Question.* Why is the 4p critic biased high, and what fixes it without moving the policy?

*Diagnosis.* At epoch 300 the sum was about 1.2 against 0.87; at the end, 0.93 against 0.90. CPU replications found two causes:
- V-trace ratios on waiting rows: only the acting seat's row gets min(ρ, 1), the others get 1, so each seat's target values the game as if it alone played the improved policy, and the four one-sided gains compound through bootstrapping.
- Muon's fixed-size update of the 1 × 128 value output layer: the predicted sum alternates high and low every optimizer step, and the rollout network lands high every epoch.

*Setup.* 100-epoch fine-tunes of `ppo-4p/main@latest` at its final learning rate (5e-4, constant) with lambda-return critic targets (every ratio 1; the policy's advantages stay V-trace's). Four arms of about 15 minutes each, listed in the table.

#lead[Result.]
#figure(
  btable(
    columns: (auto, 1fr, auto, auto, auto),
    align: (left, left, right, right, left),
    header: ([Arm], [Critic targets], [Seat sum vs realized], [`select-4p`], [Record]),
    [Start (`ppo-4p/main`)], [V-trace, γ = 0.999], [0.93 vs 0.90], [79.9], [`60cd10b6`],
    mid,
    [`lambda`], [Lambda, γ = 0.999], [0.906 vs 0.899], [80.4], [`7d9374ed`],
    [`lambda-critic-g1`], [Lambda, critic γ = 1], [0.998 vs 1.000], [79.9], [`f4be1c20`],
    [`lambda-g1`], [Lambda, policy and critic γ = 1], [1.000 vs 1.000], [80.4], [`1d639013`],
    [`lambda-adamw`], [Lambda, γ = 0.999, output layer on AdamW], [0.906 vs 0.898], [79.1], [`8e93695a`],
  ),
  caption: [The arms after the 100-epoch fine-tune: seat sum (@sec:front), predicted vs realized. `select-4p`: the policy's share against F, F, F, n=800 per point (±2.8). `catanrl verify` needs the start's record by path (@sec:front), e.g. `runs/ppo-4p-critic-fix/lambda/evals/select-4p/60cd10b66aea063c.json`.],
)
Every arm stays on its realized sum (@fig:critic); `lambda` started at 0.920 against 0.914. The rollout-vs-trained gap falls from 0.004 to 0.000 everywhere. At the end of `lambda-critic-g1` the seat to move predicts 0.284 against a realized 0.276, the others within 0.004. Clip fraction, entropy and game length (79–80 turns) don't change.

#figure(
  placement: auto,
  image("../figures/critic-fix.png", width: 100%),
  caption: [Seat sum, predicted vs realized. Left, the `ppo-4p-critic-fix` fine-tunes (dashed: realized, about 0.90 at γ = 0.999 and 1 undiscounted). Right, from scratch (@exp:recipe-critic-from-scratch): `aux-hidden-4p/plain` (purple, lambda) against `ppo-4p/main`'s first 750 epochs (orange, V-trace; its realized sum is about 0.90, the dashed 1.0 is the lambda critic's).],
) <fig:critic>

*Reading.* The targets alone fix it. They also remove Muon's phase lock, so AdamW buys nothing. Over a 100-epoch fine-tune, γ = 1 leaves game length unchanged (from scratch it does not, @exp:recipe-discount). Seat values that sum to one are what the search's max#super[n] backups want, so `critic_targets: lambda` and `critic_gamma: 1` became the defaults in `configs/train/ppo.yaml`.

#repro(```sh
catanrl run configs/experiments/ppo-4p-critic-fix.yaml
# Four arms, about 15 min each; each fine-tunes ppo-4p/main@latest, so ppo-4p must be trained first
```)

=== The lambda critic from scratch #chip("done") <exp:recipe-critic-from-scratch>
#meta(
  dates: "2026-10-19",
  config: "configs/experiments/aux-hidden-4p.yaml",
  wandb: (("aux-hidden-4p-plain-f07eb81c", "aux-hidden-4p/plain"), ("aux-hidden-4p-aux-4dcfd020", "aux-hidden-4p/aux"), ("lstm-4p-main-4cae1a6d", "lstm-4p/main")),
  records: (),
)
#tldr[From scratch, the undiscounted lambda critic overshoots early (seat sum 1.83 at epoch 21) and sits on the realized 1.00 from epoch 220. `ppo-4p`'s V-trace critic overshoots too and never recovers (0.94 against 0.90 at epoch 3,800). The fine-tunes, starting from a trained critic, couldn't show this.]

*Question.* Does the new default calibrate from random weights?

*Setup.* The first from-scratch runs under the new default: the two `aux-hidden-4p` arms (a hidden-information experiment, @sec:hidden), `ppo-4p`'s recipe at 750 epochs (49.2M decisions), against `ppo-4p/main`'s first 750 epochs; `lstm-4p` (@sec:markov) repeats the check on the recurrent net. Numbers come from the training metric `critic/value_sum_4p`.

#lead[Result.]
#figure(
  btable(
    columns: (auto, 1fr, auto, 1fr),
    align: (left, left, left, left),
    header: ([Run], [Early overshoot], [On the realized sum], [Later]),
    [`aux-hidden-4p/plain` \ #sub[Lambda, γ = 1]], [1.83 at e21, 1.39 at e50, 1.31 at e100, 1.18 at e200], [1.00 by e220], [Mean 1.000 over e300–750, within 0.06 at every epoch],
    [`aux-hidden-4p/aux` \ #sub[Lambda, γ = 1]], [—], [—], [Mean 0.99],
    [`lstm-4p/main` \ #sub[Lambda, γ = 1]], [1.59 at e21], [1.00 by e250], [Mean 1.000 over e300–750],
    mid,
    [`ppo-4p/main` \ #sub[V-trace, γ = 0.999]], [1.27 at e100, 1.21 at e300, 1.09 at e500, 1.06 at e750], [Never], [0.94 against a realized 0.90 at e3800],
  ),
  caption: [Seat sum by epoch from random weights. The lambda critic's realized sum is 1.00; the V-trace critic's is about 0.90.],
)

*Reading.* The lambda critic recovers with the learning rate still four fifths of its peak. The V-trace critic is still 0.16 above its realized sum at epoch 750 (@fig:critic, right). Explained variance ends at 0.82–0.85, as before.

#repro(```sh
catanrl run configs/experiments/aux-hidden-4p.yaml --only plain
```)

== The discount

=== Discount vs no discount, from scratch #chip("done") <exp:recipe-discount>
#meta(
  dates: "2026-10-26 13:08 – 2026-10-27 23:05 pdt",
  owner: "marco",
  config: "configs/experiments/discount-2p.yaml",
  wandb: (("discount-2p-g999-s42-5057ed5a", "discount-2p/g999-s42"), ("discount-2p-g1-s42-5f1a556d", "discount-2p/g1-s42"), ("discount-2p-g999-s43-77e69c7e", "discount-2p/g999-s43"), ("discount-2p-g1-s43-12bb8a44", "discount-2p/g1-s43"), ("discount-2p-h2h-main-e52c5b42", "discount-2p-h2h")),
  records: ("57d449b3", "31ead730", "2109921e", "312910df", "9418974e", "05cc8756", "548ee03e", "e6bf7ad4", "98e98e0d", "e0b8011e"),
)
#tldr[*The discount makes games end faster*: trained without it (γ = 1 vs 0.999, from scratch on OpenHex's 1v1 rules, two seeds each), games against F run 4.6 and 2.6 turns longer (paired over 5,000 games, ±0.35) and 1.6–1.7 longer against the reference, against half a turn between two seeds of one arm. *It doesn't change strength*: head to head 50.02% and 49.94% per seed, level against F and the reference too.]

*Question.* Does the discount make games end faster (Marco's main question), and does dropping it play better?

*Why it might.* The recipe's γ = 0.999 comes from v1, but Catan needs no discount: every game ends, the only reward is the final win, and GAE's λ = 0.95 already cuts most of the variance. But γ < 1 turns the objective from p(win) into E[γ#super[T] · win], worth \~0.85 at the opening of a 160-decision game, which may favour faster, riskier wins. The only earlier test (`lambda-g1`, @exp:recipe-critic-fix: same game length and select score) was 100 fine-tune epochs, far too short.

#lead[Setup.]
- *Arms.* The recipe above from scratch on `base-2p-fr` at the `full` level, 500M agent steps (3,800 epochs, cosine 0.005 → 0.0005), with γ = 0.999 (`g999`) or 1 (`g1`) for policy and critic alike. Both use lambda-return critic targets, so only the discount differs.
- *Seeds.* 42 and 43 per arm (the seed also draws the 4,096 training boards). The seed spread was unknown, so an arm difference counts only if both seeds agree in sign and the pooled head to head clears it.
- *Monitors* every 50 epochs on `select-2p-fr` (±3.1 pp at 50%), against F and a fixed reference, `ppo-2p-fr3/full@e4350`.
- *Finals* on `heldout-2p-fr`, 5,000 games each, on each cell's *last* checkpoint (fixed in advance: no winner's curse), against F (±0.3 pp near 98) and the reference (±1.4 pp at 50%); then `g1` against `g999` within each seed (paired MDE \~2 pp at 80%).
- *Game length* (Marco's main readout). All finals share 5,000 game ids, so turns pair up game by game within a seed: against F (won 98–99%) they show how fast a net closes out a won game, against the reference the length of a close game. A paired difference resolves to about ±0.45 turns (95%; sd 11.5 vs F in `g999-s42`'s finals) even if games on one board are uncorrelated; the yardstick is the gap between two seeds of one arm.
- *Cost.* \~8.4 h per cell, \~34 h in all.

#lead[Result.]
#figure(
  btable(
    columns: (1fr, auto, auto, auto, auto, auto),
    align: (left, right, right, right, right, right),
    header: ([Arm], [Score vs F], [Score vs ref], [Turns vs F], [Turns vs ref], [Self-play length]),
    tgroup(6)[Seed 42],
    [`g999` \ #sub[γ = 0.999]], [98.56 #ci[98.19][98.85] \ #sub[`57d449b3`]], [43.38 #ci[42.01][44.76] \ #sub[`31ead730`]], [70.85], [77.42], [77.7],
    [`g1` \ #sub[γ = 1]], [98.60 #ci[98.24][98.89] \ #sub[`2109921e`]], [44.20 #ci[42.83][45.58] \ #sub[`312910df`]], [75.48], [79.07], [81.0],
    tgroup(6)[Seed 43],
    [`g999` \ #sub[γ = 0.999]], [98.56 #ci[98.19][98.85] \ #sub[`9418974e`]], [44.76 #ci[43.39][46.14] \ #sub[`05cc8756`]], [71.31], [77.24], [77.3],
    [`g1` \ #sub[γ = 1]], [98.08 #ci[97.66][98.43] \ #sub[`548ee03e`]], [42.80 #ci[41.43][44.18] \ #sub[`e6bf7ad4`]], [73.96], [78.97], [82.2],
  ),
  caption: [Finals on `heldout-2p-fr` at each cell's last checkpoint (e3786), 5,000 games each; ref = `ppo-2p-fr3/full@e4350`. Turns: mean per game (sd 11.5 vs F, 13.3 vs ref). Self-play length: `environment/length`, last 200 epochs.],
)
#figure(
  btable(
    columns: (auto,) + (1fr,) * 8,
    align: (left,) + (right,) * 8,
    header: ([Cell], [e0], [e500], [e1000], [e1500], [e2000], [e2500], [e3000], [e3500]),
    tgroup(9)[Score vs the reference (`select-2p-fr`)],
    [`g999-s42`], [9.8], [22.4], [27.4], [31.0], [35.0], [39.2], [40.9], [42.1],
    [`g1-s42`], [9.1], [22.5], [27.9], [30.8], [35.4], [39.7], [42.0], [43.3],
    [`g1-s43`], [8.7], [20.7], [26.6], [31.1], [35.8], [37.7], [41.1], [42.2],
    tgroup(9)[Score vs F (`select-2p-fr`)],
    [`g999-s42`], [72.9], [92.6], [94.5], [96.0], [96.8], [97.2], [97.9], [98.3],
    tgroup(9)[Self-play length (`environment/length`)],
    [`g999-s42`], [105.6], [83.0], [82.2], [80.6], [79.5], [78.2], [77.3], [77.5],
    [`g999-s43`], [103.9], [83.4], [81.7], [81.4], [79.2], [78.0], [78.1], [77.7],
    [`g1-s42`], [107.4], [85.5], [84.6], [84.2], [82.6], [82.5], [82.1], [81.0],
    [`g1-s43`], [112.2], [87.0], [84.5], [83.7], [85.3], [83.9], [82.8], [82.0],
  ),
  caption: [Training curves: the mean of each 500-epoch block from the epoch shown (the last ends at e3786).],
)

The monitors were still climbing at the end; the reference has about 2B steps behind it (500M on the old rules, 1.5B on these) against 500M per cell.

#block(sticky: true)[*Game length.* Longer without the discount on both seeds, paired game by game:]
#figure(
  btable(
    columns: (auto, 1fr, 1fr, 1fr, 1fr),
    align: (left, right, right, right, right),
    header: ([Seed], [Vs F, all games], [Vs F, both won], [Vs ref, all games], [Vs ref, both won]),
    [42], [+4.64 ± 0.35], [+4.65 ± 0.35 (4,867)], [+1.64 ± 0.43], [+2.68 ± 0.82 (1,237)],
    [43], [+2.64 ± 0.36], [+2.65 ± 0.36 (4,839)], [+1.73 ± 0.43], [+2.92 ± 0.83 (1,270)],
  ),
  caption: [Turns per game, `g1` minus `g999` within a seed, with 95% intervals. "Both won" keeps the games both cells won (their count in brackets).],
) <tab:recipe-discount-length>

- *The arm, not the seed.* `g999-s43` plays 0.47 ± 0.35 turns longer than `g999-s42` against F and 0.18 ± 0.43 shorter against the reference. `g1`'s two seeds are 1.5 turns apart against F (75.5 and 74.0), under the smaller arm gap.
- *Self-play agrees from the start:* `g1` is longer in all 16 training blocks.
- *It is in how the nets win:* against F the gap is the same on games both won.

#block(sticky: true)[*Strength.* Level, head to head within each seed:]
#figure(
  btable(
    columns: (auto, auto, auto),
    align: (left, right, left),
    header: ([Seed], [`g1` vs `g999`], [Record]),
    [42], [50.02 #ci[48.63][51.41]], [`98e98e0d`],
    [43], [49.94 #ci[48.55][51.33]], [`e0b8011e`],
    [Pooled], [49.98 #ci[49.0][51.0]], [10,000 games],
  ),
  caption: [`g1` against `g999` on `heldout-2p-fr` at e3786, 5,000 games per seed. No game hit the turn limit.],
) <tab:recipe-discount-h2h>

Pooled over seeds, `g1` scores 98.34 against F and 43.5 against the reference, `g999` 98.56 and 44.1; all four cells' intervals overlap, and the monitors climbed alike. Head to head, games `g1` wins run 1.98 ± 0.75 (s42) and 1.33 ± 0.76 (s43) turns longer than those `g999` wins.

*Reading.* The discount does what its objective says: the net closes out games sooner, with no change in strength at 500M steps. The choice of γ comes down to the game length Marco wants.

#repro(```sh
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True catanrl run configs/experiments/discount-2p.yaml
catanrl run configs/experiments/discount-2p-h2h.yaml   # g1 vs g999 within each seed
```)

== Does training keep improving?

=== Transitivity: a round robin of one run's checkpoints #chip("done") <exp:recipe-transitivity>
#meta(
  dates: "2026-11-10 06:22 – 07:58",
  owner: "marco",
  config: "configs/experiments/transitivity-2p-belief.yaml",
  wandb: (("transitivity-2p-belief-main-5c004308", "main"), ("transitivity-2p-main-33604123", "CPU try, stopped")),
  records: ("8e14efa6", "cc266f20", "d2b1ad49", "b3c1bcaf", "621df948", "47ea4e27", "29fa4fcb", "13b5109a", "f74bb619", "2595a510", "55c023d1", "4285662e", "82126ac8", "b74388af", "083a92d1", "8f9847b1", "78bbfefb", "205d9634", "cbe77520", "00ccdeb3", "2f9b4206", "5e3e9a0a", "4934d6da", "cf845991", "0784ba13", "62e2451b", "a60863e6", "28383622", "650def09", "47385ae9", "2f5cc732", "a7ebe01b", "c5e3f944", "073b9564", "fdf88c50", "5bc5d392"),
)
#tldr[Self-play only ever plays the current net, so steady gains against F and fr3 don't rule out cycles between checkpoints. A round robin of eight checkpoints of one run plus the deployed net, 1,000 games a pair with the fair bot: training is transitive. Every later checkpoint beats or ties every earlier one, one Bradley–Terry rating fits all 36 pairs (p = 0.58), and there are no cycles. The gains shrink as training goes on.]

*Question.* Does every later checkpoint beat every earlier one, and do the results fit a single rating (Marco)?

#lead[Result.]
#figure(
  btable(
    columns: (auto,) + (1fr,) * 9,
    align: (left,) + (right,) * 9,
    header: ([], [250], [500], [1,000], [1,500], [2,000], [2,500], [3,000], [3,786], [fr3]),
    [250], [–], [33.7], [26.4], [21.8], [20.2], [19.4], [14.6], [15.4], [11.5],
    [500], [66.3], [–], [41.2], [36.0], [30.8], [28.3], [26.8], [23.5], [19.3],
    [1,000], [73.6], [58.8], [–], [43.6], [42.0], [38.4], [31.6], [31.0], [25.2],
    [1,500], [78.2], [64.0], [56.4], [–], [46.0], [42.5], [36.6], [37.0], [32.6],
    [2,000], [79.8], [69.2], [58.0], [54.0], [–], [49.8], [43.1], [41.6], [33.9],
    [2,500], [80.6], [71.7], [61.6], [57.5], [50.2], [–], [45.2], [43.2], [38.6],
    [3,000], [85.4], [73.2], [68.4], [63.4], [56.9], [54.8], [–], [50.0], [39.3],
    [3,786], [84.6], [76.5], [69.0], [63.0], [58.4], [56.8], [50.0], [–], [47.6],
    [fr3], [88.5], [80.7], [74.8], [67.4], [66.1], [61.4], [60.7], [52.4], [–],
  ),
  caption: [Row's score against column (%), 1,000 games a pair on `heldout-2p-fr`, `BELIEF:worlds=16` on both sides. Numbers are `discount-2p/g1-s42`'s epochs; fr3 is `ppo-2p-fr3/full@e4350`. ±3.1 pp at 50%.],
)
- *Later beats earlier.* The later checkpoint wins 26 of the 28 pairs within the run, each above 50% at 95%. The other two are level: 2,500 against 2,000 (50.2%, 47.1–53.3) and 3,786 against 3,000 (50.0%, 46.9–53.1). No earlier checkpoint wins a pair.
- *One rating.* A Bradley–Terry fit (8 free ratings) leaves a deviance of 26.0 on 28 df (p = 0.58). The largest of the 36 residuals is z = −2.3 (fr3 against 3,786).
- *No cycles.* No three players beat each other in a ring, even counting wins inside their intervals.
- *Shrinking gains.* Elo above epoch 250 (bootstrap sd about 6): 110 at 500, 174 at 1,000, 215 at 1,500, 245 at 2,000, 261 at 2,500, 298 at 3,000, 310 at 3,786, and 352 for fr3. Per 500 epochs that is 63, 41, 30, 16 and 36 Elo, then 13 over the last 786.
- *fr3.* It beats every checkpoint of the run, the last one 52.4% (41 Elo, 30–52). At the `full` level without belief averaging it scored 55.8% against the same checkpoint over 5,000 games (@exp:recipe-discount).

#lead[One pair off the rating.] The last 786 epochs (the end of the cosine, near 0.0005) helped against fr3 but not against epoch 3,000. On the same games fr3 scored 60.7% against 3,000 and 52.4% against 3,786 (215 against 132 games that differ, paired p = 1e-5), yet 3,786 and 3,000 tie. On one rating, 8 points gained against fr3 would mean about 58% against 3,000. This was picked after the fact as the largest residual, and the overall fit is fine.

#lead[Reading.] Within this run, self-play kept improving against all its past selves, with no sign of the cycling that self-play can fall into. One rating describes the run and fr3 well enough to rank checkpoints by a single number. The scope is one run, one seed and the fair bot.

#lead[Setup.]
- *Players.* `discount-2p/g1-s42` (`graph-s` from scratch on OpenHex's 1v1 rules, 3,786 epochs; @exp:recipe-discount) at epochs 250, 500, 1,000, 1,500, 2,000, 2,500, 3,000 and 3,786, plus the deployed `ppo-2p-fr3/full@e4350` from another lineage. All 36 pairs.
- *Agent.* The fair belief-averaged bot (`BELIEF:worlds=16`, the deployed 1v1 bot) on the GPU. A first launch on the CPU used the argmax `full`-level policy to leave the GPU to `graph-m`. It was stopped after 6 of 36 pairs (1.8 h projected) so the round robin waits for the GPU (Marco). The GPU run is a config of its own, `transitivity-2p-belief`, since the agents changed. The 36,000 games took 96 min.
- *Games.* `heldout-2p-fr`'s first 500 boards in both seat orders: 1,000 games a pair (±3.1 pp at 50%, Wilson 95%). A 4.4 pp difference has 80% power, so close late pairs may not separate on their own; the rating fit pools 8,000 games a player.
- *Analysis.* The score matrix; pairs where the earlier checkpoint wins; a Bradley–Terry fit and its goodness of fit (deviance on 36 − 8 = 28 df); any significant cycle.

#repro(```sh
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True catanrl run configs/experiments/transitivity-2p-belief.yaml
```)

=== Style statistics of the training games #chip("todo") <exp:recipe-style>
#meta(
  dates: "2026-11-16",
  dates-label: "built",
  owner: "marco",
  wandb: (),
  records: (),
)
#tldr[Marco (2026-11-16): cheap numbers about the games a run plays while it trains, logged next to the game length, "if the overhead isn't much". They describe how the bot plays, not how strong it is.]

- *Why not strength.* From fr3 to e1800 the net in the search gained 9.1 pp while the mean length of its self-play games stayed at 76–78 turns (@exp:az-kata-1800). Length fell only while a net learned the game (PPO `graph-m` from scratch: 200 to about 84 turns).
- *Counters, per finished game.* Final victory points of the winner and of the losers; development cards bought, and whether the deck ran out; how often the largest army and the longest road changed hands.
- *Rule.* Logging only: the same games, rows and checkpoints, and a cost under 1% of the environment's step time, measured before the merge.
- *Built* (`wt/style-counters`, both trainers; not merged). Counted in the vectorised environment on real moves only, so the search's node copies are untouched. Keys under `environment/`: `winner_vp`, `loser_vp`, `total_vp` (games with a winner), `dev_bought`, `dev_deck_empty`, `army_changes`, `road_changes`, `army_awarded`, `road_awarded` (all finished games). PPO logs them per scenario too.
- *Same games.* Three seeded rollouts (2p, 3p and 4p) hash the same before and after, and the pinned-weight training tests pass. The counters match a move-by-move recount in 2p, 3p and 4p games.
- *Overhead.* About 150 to 200 more instructions per environment step, 0.15–0.2% of the step. Wall time could not resolve it beside the live run (noise ±2%).
- *Not checked.* Self-play speed on the GPU, and a live W&B write. Both wait for the GPU.
- *Status.* The counters live in hashed code, so they merge after @exp:az-bundle ends and show in the runs after it.

== Rollout segments and λ

=== 256-step segments and λ = 1, from scratch #chip("stopped") <exp:recipe-horizon>
#meta(
  dates: "2026-11-17 01:24 – 06:58",
  owner: "marco",
  config: "configs/experiments/horizon-2p.yaml",
  wandb: (("horizon-2p-main-2e7799fa", "horizon-2p/main"),),
  records: ("e0a12151", "f295c9ce", "81cef9f0"),
)
#tldr[Every run so far cuts each env's rollout into 64-step segments with λ = 0.95, so a step's target is mostly the critic's estimate about 20 decisions later. The same run as `discount-2p/g1-s42` with 256-step segments and λ = 1, so most targets are the game's actual result. It trains far worse. At epoch 2,400 (317M of 500M steps) it scores 8.8% against fr3 where the baseline's epoch 2,400 scores 37.1% on the same 5,000 games (−28.3 pp), and 15.5% against that checkpoint head to head. Claude stopped it there to free the GPU for @exp:az-tricks; it can be resumed. The same idea for the mixed base on Modal also failed (@exp:recipe-horizon-mixed, @exp:recipe-horizon-big).]

*Question.* Do longer segments with λ = 1 train a stronger 1v1 net than 64 steps with λ = 0.95 (Marco)?

#lead[Why.] A 1v1 game is about 209 decisions (both seats, 88 turns), so a 64-step segment holds about a third of one. At the cut the targets fall back on the critic's value, and λ = 0.95 weighs a step k decisions ahead by 0.95#super[k] (0.36 at 20, 0.04 at 64). With 256 steps and λ = 1, a step's target is the actual result whenever its game ends inside the segment (about 59% of steps) and the critic's value at the cut otherwise. The critic's λ-return targets use the same λ. The graph nets have no memory, so the segment length changes only the targets.

#lead[Setup.]
- *Baseline.* `discount-2p/g1-s42` (@exp:recipe-discount): `graph-s` from scratch on `base-2p-fr`, γ = 1, seed 42, 500M steps on a cosine from 0.005 to 0.0005.
- *Changes.* Segment length 64 → 256, λ 0.95 → 1, and 1,032 → 258 envs, so each update still sees 132,096 steps (516 rows × 256) with the same 16 optimizer steps. Fewer games run in parallel. Both knobs change together, so a difference can't be pinned on either alone.
- *Monitors.* Every 50 epochs on `select-2p-fr` against fr3, on the same games as the baseline's monitors, so every epoch pairs with it game by game. No monitor or final against F, which sits near 98% (Marco).
- *Finals.* `heldout-2p-fr`, 5,000 games each, on the last checkpoint: against fr3, and head to head against the baseline's last checkpoint (±1.4 pp at 50%).
- *Cost.* The baseline took 7.9 h. Over the first 17 epochs this run makes 16,400 agent steps a second against the baseline's 17,800: collecting takes 2.2 s an epoch against 1.6 s (4× as many forwards of a quarter the rows), the update 5.8 s in both. About 8.5 h for the 500M steps. Needs the 8 GB card alone.

#repro(```sh
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True catanrl run configs/experiments/horizon-2p.yaml
# the rows at epoch 2,400 (the third: head to head)
catanrl eval --suite heldout-2p-fr POLICY:ckpt=horizon-2p/main@e2400 "POLICY:ckpt=ppo-2p-fr3/full@e4350#43eca7ffdd41"
catanrl eval --suite heldout-2p-fr POLICY:ckpt=discount-2p/g1-s42@e2400 "POLICY:ckpt=ppo-2p-fr3/full@e4350#43eca7ffdd41"
catanrl eval --suite heldout-2p-fr POLICY:ckpt=horizon-2p/main@e2400 POLICY:ckpt=discount-2p/g1-s42@e2400
```)

#lead[Result] (stopped at epoch 2,401 of 3,786: 317M steps, 5.6 h at 16,600 agent steps a second).
#figure(
  btable(
    columns: (auto, 1fr, 1fr, 1fr),
    align: (left, right, right, right),
    header: ([Epoch], [Agent steps], [`horizon-2p` against fr3], [Baseline against fr3]),
    [250], [33M], [3.0%], [11.0%],
    [500], [66M], [3.7%], [19.7%],
    [1,000], [132M], [5.4%], [26.4%],
    [1,500], [198M], [4.3%], [30.4%],
    [2,000], [264M], [6.8%], [33.2%],
    [2,400], [317M], [8.0%], [36.7%],
    [2,400, held-out boards, 5,000 games], [317M], [8.76% #ci[8.0][9.6]], [37.10% #ci[35.8][38.5]],
  ),
  caption: [Monitors on `select-2p-fr` (1,000 games each, the same games in both runs) and the rows on `heldout-2p-fr` at epoch 2,400. The baseline's last checkpoint (epoch 3,786) scored 44% in its monitors.],
) <tab:recipe-horizon>
- *Against fr3.* On the same 5,000 held-out games the run wins 438 and the baseline's checkpoint of the same epoch 1,855: −28.3 pp #ci[−29.8][−26.9], 213 games won only by the run against 1,630 only by the baseline. It was behind at every monitor: 7.4% against 35.1% over the last ten.
- *Head to head.* 15.5% #ci[14.5][16.5] against the baseline's epoch 2,400 over 5,000 games.
- *The targets look right.* The critic's targets sum to 1 over the two seats (0.99 to 1.00) and its predictions match the results nearly as well as the baseline's (cross-entropy 0.45 to 0.50 against 0.36 to 0.42). So the loss is in what the policy learns from. Reading, not tested: with λ = 1 a decision's advantage is its game's result minus the critic's value, so every decision of a won game is credited alike, where λ = 0.95 credits a decision with how the critic's value moved over the next 20 or so.
- *Stopped early (Claude).* The planned finals were on the last checkpoints at 500M steps. With the gap at 28 pp (each row ±1.4 pp) and the baseline gaining about 7 pp over its last third, the rest could not change the answer, and this box's card is the only one for @exp:az-tricks. So the finals were played at epoch 2,400 against the baseline's checkpoint of the same epoch. The run is resumable (about 3.4 h; `catanrl run configs/experiments/horizon-2p.yaml --allow-code-change`, since main's code has changed). Marco (2026-11-17): not resumed, "seems like horizon doesn't work".
- *Both knobs changed together*, so the result does not say whether the segment length or λ = 1 costs the strength.

=== 512-step segments, λ = 1 and no discount for the mixed base: `gen-base-h512` #chip("stopped") <exp:recipe-horizon-mixed>
#meta(
  dates: "2026-11-16 23:57 – 2026-11-17 06:51",
  owner: "marco",
  config: "configs/experiments/gen-base-h512.yaml (wt/player-set, 0a94e64)",
  wandb: (("gen-base-h512-main-25bfdbc8", "gen-base-h512/main"),),
  records: (),
)
#tldr[Marco (2026-11-16): "i've wanted to try to do a fuller horizon length training. could we run that for mixed ppo on modal and see if using the longer horizon with no discount improves ppo training?" The generalist base of @exp:gen-base-1 again with 512-step segments, λ = 1 and no discount, the rest unchanged, on a Modal L40S. It runs at 27,100 agent steps a second where `gen-base` ran at 47,500: holding the update at 262,144 steps meant 128 envs, and a forward on 512 rows costs nearly as much as one on 4,096. The run collapsed. From 131M steps its games stopped ending inside the 1,000-turn limit, at 2p first; by 168M steps every game at every player count was cut at the limit. A cut game pays nobody, so every return was 0, the critic predicted 0, and nothing was left to learn from: the next 540M steps trained on nothing. Claude did not look at the cut rate until 06:50 on 2026-11-17 and stopped the run then, at 706M steps: 6.87 h and \$17.76, about \$13 of it after the collapse. No finals.]

*Question.* Does the mixed base end stronger at the same 996M agent steps when most targets are the game's actual result?

#lead[Setup.]
- *Baseline.* `gen-base` (@exp:gen-base-1): 64-step segments, λ = 0.95, a policy discount of 0.999 a decision, an undiscounted critic, 1,024 envs.
- *Changes.* Segments 64 → 512, λ 0.95 → 1, the policy discount 0.999 → 1, and 1,024 → 128 envs, so an update still sees 262,144 steps (512 rows × 512) with the same 16 optimizer steps. The three knobs change together (one run, as asked), so a difference can't be pinned on one of them.
- *Why 512.* In `gen-base`'s last epoch a game was 208 decisions at 2p and 185 at 3p and 4p. A 512-step segment holds 2.5 to 2.8 games, and about 80% of its steps see their game's end (59 to 64% at 256 steps; about 16% at 64 steps even with λ = 1).
- *Evals.* None in the run. `gen-base`'s three finals on the last checkpoint (2,000 games at 2p, 3,000 at 3p, 4,000 at 4p; the same boards, seats and opponents), so every game pairs with `gen-base`'s.

#lead[Speed.]
#figure(
  btable(
    columns: (1fr, auto, auto, auto),
    align: (left, right, right, right),
    header: ([Per 262,144 agent steps, on an L40S], [`gen-base`], [`gen-base-h512`], [`gen-base-h512-big`]),
    [Envs (rows a forward)], [1,024 (4,096)], [128 (512)], [1,024 (4,096)],
    [Forwards while collecting], [64], [512], [64],
    [Collecting, s], [1.19], [4.97], [1.25],
    [#h(1em) of it the network], [0.56], [3.92], [0.65],
    [Update, s], [4.33], [4.70], [3.73],
    [Agent steps a second], [47,500], [27,100], [52,700],
  ),
  caption: [Medians of the runs' own timers (`gen-base-h512` over epochs 116 to 463, `gen-base-h512-big` over its whole run). A forward takes 8.8 ms on 4,096 rows and 7.6 ms on 512, so eight times the forwards cost seven times the network time.],
) <tab:recipe-horizon-speed>

- *Why it is slower.* The update costs the same. Collecting takes 4.2× as long, because the card is paid per forward, not per row, at these sizes.
- *Cost.* \$2.58 an hour (L40S, 8 cores, 32 GiB). 10.2 h of training and the finals: about \$27. The 8 h cap (worst case \$20.67) would have stopped it at a checkpoint about 77% through. Marco (2026-11-17) chose to leave it running and to run the big batch beside it (@exp:recipe-horizon-big). Spent: \$17.76.

#repro(```sh
# from the wt/modal worktree
python tools/modal_train.py launch configs/experiments/gen-base-h512.yaml --rev wt/player-set --gpu L40S --cpu 8 --memory 32 --max-hours 8 --set runtime.threads=8 \
  --ship graph-m-2p-lr/main@e22711 --ship ppo-mixed/main@e3550 --ship ppo-4p/main@e3650
python tools/modal_train.py resume gen-base-h512/main    # after the cap
```)

#lead[Result: collapsed, then stopped.]
#figure(
  btable(
    columns: (auto, 1fr, 1fr, 1fr, 1fr),
    align: (left, right, right, right, right),
    header: ([Agent steps], [Games cut at 1,000 turns], [Turns a game], [Policy entropy], [KL per update]),
    [99M], [0.4%], [123], [0.28], [0.04],
    [131M], [0%], [119], [0.20], [0.07],
    [138M], [10%], [220], [0.16], [0.07],
    [154M], [14%], [271], [0.09], [0.09],
    [158M], [25%], [347], [0.12], [0.22],
    [162M], [38%], [474], [0.11], [0.08],
    [197M], [100%], [1,000], [0.01], [0.02],
    [690M], [100%], [1,000], [0.23], [0.00],
  ),
  caption: [`gen-base-h512`, single epochs. `gen-base` at the same steps: no game cut, 82 to 92 turns a game, KL 0.03.],
) <tab:recipe-horizon-collapse>
- *What happened.* The policy's step per update grew (KL 0.03 at 80M steps, 0.07 at 131M, 0.22 at 158M) while its entropy fell to 0.1, and games grew longer until they ran into the 1,000-turn limit: the 2p games first (22% cut at 137M steps, all by 163M), the 3p and 4p games by 168M.
- *Why it could not recover.* A game cut at the limit pays nobody. With no discount and λ = 1 every step's target is then 0, the critic learns 0 within a few epochs, the advantages are 0, and only the entropy bonus moves the policy (the entropy returns to 0.23). No game ended again in 2,090 epochs.
- *Cause not established.* `gen-base` took steps of the same size (KL 0.03) and never lost a game to the limit; the two long-segment runs that held together took smaller ones (KL 0.01 in both @exp:recipe-horizon and @exp:recipe-horizon-big). A collection here is 512 rows, each carrying a couple of whole-game results: the likely cause is that noise at this step size. Not tested.
- *Checkpoints.* Every 100 epochs on the Volume. Epoch 400 (105M steps) is the last from before the games lengthened; not evaluated (a tenth of the budget).
- *Not caught for five hours.* The W&B mirror showed the cut rate and the 0 value loss from 02:00; neither the harness nor Claude watched them. The paired comparison with `gen-base` and with the big batch is lost. The harness now stops such a run by itself (the guard in @exp:recipe-modal).

=== The same with 8× the rows a collection and 8× the minibatch: `gen-base-h512-big` #chip("done") <exp:recipe-horizon-big>
#meta(
  dates: "2026-11-17 01:04 – 06:39",
  owner: "marco",
  config: "configs/experiments/gen-base-h512-big.yaml (wt/player-set, 8d75aa8)",
  wandb: (("gen-base-h512-big-main-fecb10f4", "gen-base-h512-big/main"),),
  records: ("41aedc82", "68886aef", "547b91e1"),
)
#tldr[Marco (2026-11-17): "why do we stay at 2^18 steps for each training? why not go more for 512 x 4096 or smth?", then "big batch should have bigger minibatch and the same number of updates". `gen-base-h512` with 1,024 envs, so a collection is 4,096 rows × 512 steps = 2,097,152 agent steps, and a minibatch of 262,144 (8×), so a collection still gets 16 optimizer steps. On a second L40S it ran at 52,700 agent steps a second, faster than `gen-base` (@tab:recipe-horizon-speed), and finished in 5.46 h for \$14.10 without collapsing. Over the same 996M steps it makes 7,600 optimizer steps where `gen-base` makes 60,800, at the same learning rate. The net is clearly weaker than `gen-base` on the same games at every player count: 24.5% against 36.2% at 2p, 26.8% against 36.2% at 3p, 15.0% against 25.5% at 4p.]

*Question.* Does the long-horizon base train as well in 475 large updates as in 3,800 small ones, at nearly twice the speed?

#lead[Setup.]
- *Changes from `gen-base-h512`.* Envs 128 → 1,024 and the minibatch 32,768 → 262,144; a checkpoint every 12 collections (about 25M steps, as before). Segments, λ, discount, the 996M steps, the seed and the finals are unchanged.
- *Updates.* 475 collections × 16 = 7,600 optimizer steps (`gen-base` and `gen-base-h512`: 60,800), each averaging 8× the rows. The learning rate is not rescaled: 0.005 on a cosine to 0.0005, which now moves once a collection. "The same number of updates" is read as per collection; keeping 60,800 in all would mean the small minibatch or 16 passes over each collection.
- *Memory.* The rollout buffer lives on the GPU in float32: 26.6 GiB here (3.3 GiB at 262,144 steps). It fits the L40S's 48 GB and not this box's 8 GB card. The minibatch does not change the peak: PufferLib backpropagates 4,096-row chunks and steps the optimizer every 64 of them.
- *Compare.* The same three finals: paired by game with `gen-base-h512` (the batch alone) and with `gen-base` (horizon and batch together).
- *Cost.* \$2.58 an hour, cap 9 h: worst case \$23.26. Spent: \$14.10 (5.46 h with the finals).

#lead[Result.]
#figure(
  btable(
    columns: (auto, 1fr, 1fr, 1fr),
    align: (left, right, right, right),
    header: ([Final], [`gen-base` (epoch 3,800)], [`gen-base-h512-big` (epoch 475)], [Paired difference]),
    [2p against best-2p made fair, 2,000 games], [36.20%], [24.45%], [−11.75 pp #ci[−14.3][−9.2]],
    [3p against two `ppo-mixed`, 3,000 games], [36.17%], [26.77%], [−9.40 pp #ci[−11.6][−7.2]],
    [4p against three best-4p, 4,000 games], [25.45%], [15.00%], [−10.45 pp #ci[−12.2][−8.7]],
  ),
  caption: [The same boards, seats and opponents in both columns. Games won by one net only (big batch : `gen-base`): 234 : 469, 454 : 736 and 418 : 836; exact McNemar p below 1e-15 in each row.],
) <tab:recipe-horizon-big>
- *Weaker everywhere, by 9 to 12 pp.* A net that matched its opponents would score 50%, 33% and 25%; `gen-base` is at 36%, 36% and 25%.
- *Stable.* No game was cut at the turn limit. The policy moved less per update (KL 0.01 falling to 0.001; `gen-base`: 0.03 to 0.002) and ended less decided (entropy 0.25 against 0.13), with longer games (84 turns against 78).
- *What it does not separate.* The run differs from `gen-base` in the targets (512 steps, λ = 1, no discount) and in an eighth of the optimizer steps at an unscaled learning rate. The 1v1 run changes only the targets and loses 28 pp at equal steps (@exp:recipe-horizon), so the targets alone can explain a loss of this size; whether the larger batch costs more on top is not known. The pairing with `gen-base-h512` that would have told is lost to that run's collapse.

#repro(```sh
# from the wt/modal worktree
python tools/modal_train.py launch configs/experiments/gen-base-h512-big.yaml --rev wt/player-set --gpu L40S --cpu 8 --memory 32 --max-hours 9 --set runtime.threads=8 \
  --ship graph-m-2p-lr/main@e22711 --ship ppo-mixed/main@e3550 --ship ppo-4p/main@e3650
```)

== Chance luck taken out of the returns

=== Luck-corrected returns in PPO, continued from `graph-m-2p-lr`'s epoch 8,000 #chip("done") <exp:recipe-luck>
#meta(
  dates: "2026-12-12 – 2026-12-15",
  owner: "Marco (\"incorporating dice luck subtraction into our ppo and then training another ppo run and comparing the policy compared to before\")",
  config: "configs/experiments/graph-m-2p-luck.yaml on branch wt/luck-baseline at 5b0d581 (engine 00d88d1), not merged; config hash e7880d0d92a751e4",
  wandb: (("graph-m-2p-luck-warm-main-46415110", "graph-m-2p-luck-warm/main"),),
  records: (),
)
#tldr[*Done 2026-12-15 06:19 PST: after 4,000 epochs the luck-corrected net is level with `2p-graph-m-1`, which took 14,711 epochs from the same start.* Raw policy on the held-out boards, 5,000 games a row: 55.1% against fr3, 49.4% against `2p-graph-m-1`, 57.6% against the earlier run at equal decisions (epoch 12,000), 47.7% against `2p-graph-m-3`. An epoch is 1.76 times slower with the correction (37.5 s against 21.3 s), so the same strength came in about 42 h where the earlier run needed about 87 h. Built and tested on a branch. At every dice roll, development card bought and robber theft between two of a seat's decisions, the critic values every outcome; the outcome that happened minus the odds-weighted average is that event's luck, and it is taken off the reward. With the weights of `2p-graph-m-1` the correction leaves 23 to 35% of the advantages' variance. It costs time: on the CPU a rollout takes 6 times as long and an epoch 1.65 times; the GPU cost is estimated at 1.5 to 1.65 times, not measured.]

#lead[Question.] Does a PPO run whose returns have the chance luck removed (the method Clairo's author reports, @exp:deploy-clairo) learn a stronger policy per hour than `graph-m-2p-lr` (@exp:arch-graph-m-2p-lr)?

#lead[What is built.]
- *Setting.* `train.luck_baseline: true`, off by default and absent from the config hash when unset; `train.luck_fraction` values only that share of the events. With it off, rollouts, targets and updates are bit for bit those of main (golden test).
- *Engine.* The vector env records every chance event a step plays, by any seat and in forced moves too: one row per distinct outcome with its exact odds (balanced dice deck, development deck, the victim's hand), the position after it encoded for the seat to move, and the winner where an outcome ends the game.
- *Trainer.* The outcome rows are valued by the rollout's own network without gradient. Luck is the value of the outcome that happened minus the odds-weighted mean, turned to each seat's view, and subtracted from the stored rewards, so the advantages and the critic's λ targets both use it. Each term has mean zero whatever the critic, so the returns stay unbiased.
- *Targets.* Not clamped to 0 to 1 with the setting on (clamping would bias them); 0 to 4% of an epoch's targets fall outside.
- *Not covered.* Events with one outcome, the board deal, the opponent's hidden cards. Recurrent models are refused.

#lead[Measured on the CPU] with the reference config shrunk to 64 envs and the weights of `graph-m-2p-lr/main` at its end, 4 threads:
#figure(
  btable(
    columns: (1fr, auto, auto, auto),
    align: (left, right, right, right),
    header: ([Setting], [Rollout per epoch], [Epoch], [Advantage variance left]),
    [Off], [6.0–6.7 s], [48 s], [—],
    [On], [38–40 s], [79 s (1.65 times)], [0.23–0.35],
    [On, `luck_fraction: 0.5`], [22 s], [62 s (1.3 times)], [0.57–0.66],
  ),
  caption: [Cost and effect of the luck correction, CPU, six epochs each. One epoch of the six left 0.52.],
) <tab:recipe-luck-cost>
A learner decision has 0.6 chance events and 4.4 outcome rows on average; the extra forwards are 81 to 86% of the rollout's time. The variance of the critic's targets falls little (ratio 0.84 to 0.98). 15 to 20% of the outcome rows are positions with one legal move, which the net never acts on in training.

#lead[Tests.] Odds sum to 1 and match an independent replay of the decks; luck averages zero under the engine's own draws; a hand-built case for sign and seat; a synthetic critic (same mean, variance ratio 0.08); the stored config hashes unchanged. Rerun on 2026-12-12: 32 pass (the two new files and the hash file). Two golden training tests (`adam-2p`, `muon-4p`) fail on the branch with and without the change; the cause is not found.

#lead[The run] (`graph-m-2p-luck-warm`, config hash 46415110; Marco, 2026-12-13: "why don't we start training from an existing checkpoint?").
- *Start.* The weights of `graph-m-2p-lr/main` at epoch 8,000 (1.06 billion decisions, 45.9% against fr3's raw policy on the select row), so the critic removes noise from the first epoch.
- *Length.* 4,000 epochs (528 million decisions): the stretch the earlier run covered from epoch 8,000 to 12,000.
- *Control.* The earlier run's own checkpoints over that stretch, on the same select row every 100 epochs (1,000 games, #sym.plus.minus 3 pp each): 44.7% at 10,000, 47.6% at 12,000.
- *Differences besides the luck setting.* A fresh optimizer state, and a cosine learning rate from 0.00188 to 0.00127, the earlier run's values at the two ends of the stretch (close to its curve, not equal).
- *First epochs.* 3,250 decisions a second against 6,092 without the correction (1.9 times slower; about 45 h for the run); 44% of the advantages' variance left; 0.58 chance events and 4.2 outcome rows a decision; 2.8% of targets outside 0 to 1; no truncated game.
- *Epoch 1,100 of 4,000* (2026-12-13 15:10, 11.0 h in). The 11 select rows from epoch 100 to 1,100 average 48.6% against fr3's raw policy; the earlier run's 11 rows at the same decision counts (epochs 8,100 to 9,100) average 45.8%: +2.9 pp on 11,000 games a side (standard error 0.7 pp). At equal training time the lead is about the same: the earlier run covered 1,830 epochs in 11.0 h, and its rows from epoch 9,300 to 9,800 average 47.0% against 49.3% for this run's from 600 to 1,100. Speed is 3,620 decisions a second (1.7 times slower, about 40 h for the run), 37% of the advantages' variance is left, no game is truncated, value loss 0.500, entropy 0.096.
- *A first attempt from scratch* (`graph-m-2p-luck`, 8 epochs, stopped): 2,750 decisions a second and no variance removed, since an untrained critic sees no luck and early games are long.

#lead[Result] (2026-12-15).
- *Interruption.* The machine was rebooted at epoch 3,577 (2026-12-14 18:11, not by the run); resumed 2026-12-15 01:13 from the trainer state of epoch 3,500. `metrics.jsonl` holds epochs 3,501 to 3,577 twice (launch 0 and 1).
- *Select rows* (raw policy against fr3's, 1,000 games each), averaged in blocks of five checkpoints, against the earlier run's rows at the same decision counts (its epoch 8,000 + N):
#figure(
  btable(
    columns: (1fr, auto, auto),
    align: (left, right, right),
    header: ([Epochs], [Luck-corrected], [Earlier run]),
    [100–500], [47.8%], [45.3%],
    [600–1,000], [49.1%], [46.3%],
    [1,100–1,500], [50.9%], [46.0%],
    [1,600–2,000], [51.4%], [46.4%],
    [2,100–2,500], [51.8%], [47.6%],
    [2,600–3,000], [53.1%], [47.7%],
    [3,100–3,500], [54.5%], [48.1%],
    [3,600–4,000], [55.0%], [48.1%],
    [All 40], [51.7%], [47.0%],
  ),
  caption: [Select rows of the luck-corrected run and of `graph-m-2p-lr` at equal decisions.],
) <tab:recipe-luck-select>
- *Held-out rows*, the final net's raw policy on `heldout-2p-fr`, 5,000 games each (#sym.plus.minus 1.4 pp):
#figure(
  btable(
    columns: (1fr, auto, auto),
    align: (left, right, right),
    header: ([Opponent (raw policy)], [Luck net's score], [Record]),
    [fr3], [55.11% #ci[53.73][56.48]], [`a5289db8`],
    [`graph-m-2p-lr/main` at epoch 12,000 (equal decisions)], [57.62% #ci[56.24][58.98]], [`9d765f4b`],
    [`2p-graph-m-1` (the earlier run's end, epoch 22,711)], [49.35% #ci[47.97][50.74]], [`a59fc2ae`],
    [`2p-graph-m-3` (best-2p)], [47.72% #ci[46.34][49.11]], [`95936fae`],
  ),
  caption: [The final luck-corrected net against the reference nets.],
) <tab:recipe-luck-final>
- *Reading.* `2p-graph-m-1` scored 56.5% against fr3 on this suite; the luck net scores 55.1% and is level with it head to head. It reached that from epoch 8,000 in 4,000 epochs (0.53 billion decisions, about 42 h at 37.5 s an epoch); the earlier run needed 14,711 epochs (1.94 billion decisions, about 87 h at 21.3 s). `2p-graph-m-3`, which added 1,800 iterations of search training, is still ahead by 4.6 pp head to head.
- *Health at the end.* No truncated game, value loss 0.50, entropy 0.08 to 0.10, 34 to 37% of the advantages' variance left, 3,700 decisions a second.
- *One seed, one start.* The control is the earlier run's own course, not a second run with the fresh optimizer and no correction.

*Next.* Faster luck rows and a faster update (branch `wt/luck-actions`), then the same run continued (@exp:recipe-luck-2).

#repro(```sh
# on branch wt/luck-baseline (worktree ../catanrl-v2-luck)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True catanrl run configs/experiments/graph-m-2p-luck-warm.yaml
```)

=== Faster luck rows and a sparse PPO update #chip("done") <exp:recipe-luck-speed>
#meta(
  dates: "2026-12-14 – 2026-12-15",
  owner: "Marco (\"are there any megakernel optimizations we could do to speed up training? think big, be bold\"); design advice from Gemini Neon, consulted on Marco's word",
  config: "merged into main 2026-12-15 (a27ea5a); all settings off by default",
  wandb: (),
  records: (),
)
#tldr[*The luck rows get 2.4 times faster on the search's half-precision kernels; the update gets only 1.06 to 1.09 times faster from sparse message passing, because float32 matrix products are most of it.* Together they bring an epoch of the luck-corrected run from 37.5 s to 25.8 s (1.45 times, the average over the 4,000 epochs of @exp:recipe-luck-2). A correction for the opponent's sampled moves was built too and removes no further variance; it stays off.]

#lead[Where an epoch goes] (`graph-m-2p-luck-warm`, RTX 2070 Super): 37.5 s = update 18.3 s + luck forwards 14.7 s (about 620,000 rows) + rollout forwards 3.5 s + engine 1 s.

#lead[Luck rows] (`train.luck_kernels: fused16`). The rows are valued by the search's fused kernels with the trunk in half precision and the policy head skipped; the weights are folded again before every rollout; a step whose half-precision values overflow is valued again in float32. Measured on 64 steps of real rollouts with the final net's weights:
#figure(
  btable(
    columns: (1fr, auto, auto, auto),
    align: (left, right, right, right),
    header: ([Evaluator], [Rows a second], [Largest value difference], [Advantage variance left]),
    [PyTorch module (as in the run)], [21,442], [—], [0.311],
    [Fused float32], [24,390], [1.6e-6], [0.311],
    [Fused float32, value only], [29,977], [1.6e-6], [0.311],
    [Fused float16, value only], [51,834], [4.3e-4], [0.311],
  ),
  caption: [Luck-row evaluators on the GPU. The benchmark's absolute rate is below the run's (42,000 rows a second) because its batches are smaller; the ratio is what carries over: 2.42 times, or 14.7 s to about 6 s an epoch.],
) <tab:recipe-luck-rows>
No duplicate rows occur within a step (0.0%), so nothing is deduplicated.

#lead[Update] (`model.args.message_passing: gather` or `kernel`). `gather` replaces the dense incidence matrices and their `bmm` by neighbour tables; the backward of each gather is a gather over the transposed table, so there is no scatter-add. `kernel` does the gathers, layer norms, residual step and their backward in hand-written CUDA kernels. One real update (129 micro-batches of 2,048 rows, two passes, Muon, compiled), under the profiler:
#figure(
  btable(
    columns: (1fr, auto, auto, auto),
    align: (left, right, right, right),
    header: ([Message passing], [Update], [Forward (GPU)], [Backward (GPU)]),
    [dense (as in the run)], [22.4 s], [6.7 s], [10.2 s],
    [gather], [21.2 s (1.06 times)], [6.0 s], [9.7 s],
    [kernel], [20.5 s (1.09 times)], [5.9 s], [9.3 s],
  ),
  caption: [One PPO update per message-passing setting. The profiler adds time to all three (18.3 s unprofiled for dense).],
) <tab:recipe-update-profile>
- *Why so little.* The Linear layers' float32 products (`aten::mm`) are 9.6 s of the 17.2 s of GPU time in the dense update; the dense `bmm` being replaced is 1.9 s; the optimizer is 0.15 s and the host syncs 0.04 s. This card has no fast float32 products, so the rest is only reachable in half precision (@exp:fp16, rejected on strength) or on another card.
- *Cost.* The first compile of `gather` and `kernel` takes about 5 minutes, once per run.
- *Checks.* Outputs and gradients against the dense network on CPU and CUDA (the dense network's own gradients differ by 0.6% between the two in the last layer's tile weights; `gather` is within 0.3% of the CPU reference). With the settings unset, training is bit for bit unchanged (golden tests). First run on CUDA found the backward kernels' transposed weights in the wrong order; fixed.

#lead[Rollout forwards] (`train.rollout_kernels: fused16`, 2026-12-16; Marco: "do the rollout policy forwards in half precision too"). The acting policy runs on the same half-precision kernels; the stored log-probabilities are those of the logits that were sampled, the update stays in float32, and a step that overflows is rerun in float32. 128 steps of 1,032 envs with the weights of `graph-m-2p-luck-warm2` at epoch 1,800:
#figure(
  btable(
    columns: (1fr, auto, auto, auto, auto),
    align: (left, right, right, right, right),
    header: ([Evaluator], [Step], [Forwards an epoch], [Mean KL to PyTorch], [Same best move]),
    [PyTorch module], [45.4 ms], [2.90 s], [—], [—],
    [Fused float32], [40.8 ms], [2.61 s], [2.7e-12], [100%],
    [Fused float16], [21.2 ms (2.15 times)], [1.35 s], [2.2e-6], [99.98%],
  ),
  caption: [Rollout policy forwards per evaluator. The largest KL of a single row in half precision is 0.008, the largest value difference 0.0012; no step overflowed.],
) <tab:recipe-rollout-kernels>
It saves 1.55 s of a 25.8 s epoch (6%). Not used in a run yet; off by default.

#lead[On an RTX 5070 Ti] (installed 2026-12-17; Marco asked for the cost of a 250 W cap and whether bf16 is the better format). `graph-m-2p-luck-warm3`'s training in a scratch folder, medians of 21 to 23 epochs after the first, no evals. The precision is that of the update's matrix products; the luck rows and the rollout run on the float16 kernels throughout:
#figure(
  btable(
    columns: (1fr, auto, auto, auto, auto, auto),
    align: (left, right, right, right, right, right),
    header: ([Update precision], [Cap], [Epoch], [Update], [Mean power], [Peak power]),
    [float32, RTX 2070 Super], [–], [24.0 s], [15.8 s], [–], [–],
    [TF32], [300 W], [9.26 s], [5.07 s], [179 W], [216 W],
    [TF32], [250 W], [9.24 s], [5.04 s], [179 W], [217 W],
    [float32], [250 W], [10.39 s], [6.07 s], [201 W], [246 W],
    [bfloat16], [250 W], [9.17 s], [4.92 s], [165 W], [200 W],
    [float16], [250 W], [9.14 s], [4.90 s], [166 W], [202 W],
  ),
  caption: [Epoch time by precision and power cap. TF32: float32 storage, matrix products on the tensor cores with 10-bit mantissas; PyTorch's default here, and a no-op on the 2070 Super.],
) <tab:recipe-5070ti>
- *The card* makes an epoch 2.6 times faster. The 250 W cap costs TF32 nothing; float32 reached 261 W before the cap, so it may lose a little (not measured).
- *bfloat16 and float16* save 1% here only because the benchmark converted to float32 around every product (`message_passing: kernel` fails under autocast). The products themselves run 2.4 times faster in bfloat16 (80 against 33 TFLOP/s), and a version built for it is below.

#lead[Closer to the hardware's limit] (2026-12-17, Marco: "i wanna try to get as close to roofline as possible"). The matrix products already ran at TF32's limit and the layer kernels at the memory's, so what was left was waiting and the number format. Medians after the first three epochs of `graph-m-2p-luck-warm3`'s training in a scratch folder, 250 W:
#figure(
  btable(
    columns: (1fr, auto, auto, auto, auto),
    align: (left, right, right, right, right),
    header: ([Training], [Epochs], [Epoch], [Rollout], [Update]),
    [No waits for logged numbers in the update], [7], [8.98 s], [4.20 s], [4.68 s],
    [+ luck rows in the background], [11], [7.49 s], [2.80 s], [4.69 s],
    [+ layer products in bfloat16], [9], [6.42 s], [2.84 s], [3.59 s],
    [+ micro-batches of 8,192 rows instead of 2,048 (dropped)], [9], [6.68 s], [3.25 s], [3.43 s],
    [Background luck rows, `fast16` rollout kernels, fused layer kernels], [9], [6.89 s], [2.51 s], [4.40 s],
    [+ layer products in bfloat16], [9], [5.79 s], [2.51 s], [3.30 s],
  ),
  caption: [Epoch time as each change is added.],
) <tab:recipe-roofline>
- *Luck rows in the background* (`runtime.luck_async`): the GPU values them on a stream of its own while the engine plays on. The luck matches the one valued in place to 2e-6. In `graph-m-2p-luck-warm3` from epoch 367. The update's changes are bit for bit neutral.
- *bfloat16 products* (`train.layer_products: bf16`, off by default): only each layer's stacked inputs, updates and their gradients are bfloat16; the weights, the embeddings between layers, the LayerNorms and the optimizer stay float32. On random loss weights a parameter's gradient is a median 3.3% away from float32's; the same code in float16 is 0.4% away, so this is rounding. *Strength test passed* (Marco approved, 2026-12-17 20:26 – 21:47 PST, W&B #link("https://wandb.ai/myang2-california-institute-of-technology-caltech/catanrl-v2/runs/graph-m-2p-luck-bf16-main-9d06e61a")[graph-m-2p-luck-bf16/main], `configs/experiments/graph-m-2p-luck-bf16.yaml`): `graph-m-2p-luck-warm3`'s first 700 epochs again with bf16 products, same start, schedule and seed, about 6.5 s an epoch by the wall clock. Raw policies on `heldout-2p-fr`, 5,000 games each: the bf16 net scores 50.50% #ci[49.11][51.89] against the float32 run's epoch-700 checkpoint (record `ad5c1723`); against `2p-graph-m-3` the bf16 net scores 51.00% (`a44becf7`) and the float32 one 49.70% (`9cbd1721`). The rule set before the run (pass if the interval against the float32 net reaches 50%) is met; a loss under about 2 pp would not show. Means of the last 200 epochs: value loss 0.4975 against 0.4983, entropy 0.073 against 0.068, no truncated games, no overflow rerun. One seed.
- *Fused layer kernels* (`runtime.fused_turns`): one kernel ends a layer and starts the next one's LayerNorm, in both directions, so the embeddings between layers are read once instead of three times. The same arithmetic up to float32 rounding. Off by default; not used in a run yet.
- *`fast16` rollout kernels* (`train.luck_kernels` and `train.rollout_kernels`): the layer's product first and the neighbours' messages gathered from its output, with half-precision embeddings between layers. 4.19 against `fused16`'s 5.96 #sym.mu;s a row for the value alone, 5.21 against 6.90 with the policy. On 2,048 positions: mean KL from the float32 policy 4e-6 (`fused16`: 3e-6), the same best move on all of them, mean value error 6e-5. For training rollouts only: the search keeps `fused16`. Not used in a run yet.
- *Larger micro-batches* gain nothing overall and change the advantage normalization: dropped.

#lead[The opponent's moves] (`train.luck_moves`, Marco: "yes lets do that"). Subtracts, for the seats not acting, the value of the move played minus the policy-weighted mean over all legal moves. Exact, 27 more rows a decision. On the CPU with the epoch-3,500 weights it left 28.7% of the advantages' variance against 28.9% without it: the opponent's top move has 96% of the probability on average, so there is little to remove. Left off (Marco, 2026-12-15).

#repro(```sh
python tools/ppo_update_profile.py --ckpt runs/graph-m-2p-luck-warm/main/checkpoints/e004000.pt --message-passing kernel --out profile.json
python tools/luck_rows_bench.py --ckpt runs/graph-m-2p-luck-warm/main/checkpoints/e004000.pt --out rows.json
python tools/rollout_kernels_bench.py --ckpt runs/graph-m-2p-luck-warm2/main/checkpoints/e001800.pt --out bench.json
```)

=== The luck-corrected run continued for another 4,000 epochs: `graph-m-2p-luck-warm2` #chip("done") <exp:recipe-luck-2>
#meta(
  dates: "2026-12-15 – 2026-12-16",
  owner: "Marco (\"lets continue training with our new speedy setup then\")",
  config: "configs/experiments/graph-m-2p-luck-warm2.yaml, main at 40b31ae (engine a8c236e); config hash 712811b3",
  wandb: (("graph-m-2p-luck-warm2-main-712811b3", "graph-m-2p-luck-warm2/main"),),
  records: (),
)
#tldr[*Done 2026-12-16 19:03 PST: the raw policy is now level with `2p-graph-m-3`'s raw policy (49.9%) and ahead of `2p-graph-m-1` (52.1%).* Plain PPO with the luck correction reached that in 28.6 h more. This compares policies without search; the net has not been played inside the search, where `2p-graph-m-3` is the best bot.]

#lead[The run.] From `graph-m-2p-luck-warm/main` at epoch 4,000, with a fresh optimizer state and a cosine learning rate from 0.00127 to 0.00070 (`graph-m-2p-lr`'s values at its epochs 12,000 and 16,000). Two settings are new: `luck_kernels: fused16` and `message_passing: kernel` (@exp:recipe-luck-speed). 4,000 epochs, 528 million decisions, 5,127 decisions a second (25.8 s an epoch).

#lead[Select rows] against `2p-graph-m-3`'s raw policy, 1,000 games every 200 epochs, averaged in blocks of five (5,000 games, #sym.plus.minus 1.4 pp):
#figure(
  btable(
    columns: (1fr, auto),
    align: (left, right),
    header: ([Epochs], [Score]),
    [0 (one row)], [45.0%],
    [200–1,000], [47.1%],
    [1,200–2,000], [47.9%],
    [2,200–3,000], [49.2%],
    [3,200–4,000], [50.1%],
  ),
  caption: [Select rows of the continued run. The best single row is 52.4% at epoch 3,600.],
) <tab:recipe-luck2-select>

#lead[Held-out rows], raw policies on `heldout-2p-fr`, 5,000 games each:
#figure(
  btable(
    columns: (1fr, auto, auto, auto),
    align: (left, right, right, right),
    header: ([Opponent (raw policy)], [At the start], [After 4,000 epochs], [Record]),
    [`2p-graph-m-3` (best-2p)], [47.72% #ci[46.34][49.11]], [49.88% #ci[48.49][51.27]], [`8e5e1296`],
    [`2p-graph-m-1`], [49.35% #ci[47.97][50.74]], [52.10% #ci[50.71][53.48]], [`becb3408`],
  ),
  caption: [The net before and after the continuation.],
) <tab:recipe-luck2-final>
- *Reading.* The gain is +2.2 pp against `2p-graph-m-3` (95% interval 0.2 to 4.1, rows taken as independent) and +2.8 pp against `2p-graph-m-1` (0.8 to 4.7). The select blocks rise throughout, so there is no sign of a plateau.
- *Health.* Truncated games in 2 of the 4,000 epochs (at most 0.3% of the epoch's games); in 200-epoch means, value loss 0.495 to 0.500, entropy from 0.085 to 0.077, 30 to 34% of the advantages' variance left, no step rerun for a half-precision overflow.
- *One seed*, no control without the correction over this stretch.

*Next.* Done: 6,711 more epochs are @exp:recipe-luck-3.

#repro(```sh
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PATH=/opt/cuda/bin:$PATH catanrl run configs/experiments/graph-m-2p-luck-warm2.yaml
```)

=== A third stretch to 3.0 billion decisions on the new card: `graph-m-2p-luck-warm3` #chip("done") <exp:recipe-luck-3>
#meta(
  dates: "2026-12-17 00:12 – 19:13 PST",
  owner: "Marco (\"ok lets train another 900m steps to match graph m 3 before the search harness check?\")",
  config: "configs/experiments/graph-m-2p-luck-warm3.yaml; started at main 241ecd8, from epoch 367 at main 13d2e2a (engine a8c236e); config hash af99ca1b",
  wandb: (("graph-m-2p-luck-warm3-main-af99ca1b", "graph-m-2p-luck-warm3/main"),),
  records: (),
)
#tldr[*Done 2026-12-17 19:13 PST: without search the net now scores 51.8% against `2p-graph-m-3` and 53.0% against `2p-graph-m-1`.* The lineage has the same 3.0 billion decisions as `2p-graph-m-3`'s. The gain over this stretch is +1.9 pp against `2p-graph-m-3`, at the edge of what 5,000 games resolve. *Inside the standard search it loses to `2p-graph-m-3`: 42.5% over 2,000 games.* `2p-graph-m-3` stays the best bot.]

#lead[The run.] From `graph-m-2p-luck-warm2/main` at epoch 4,000 with a fresh optimizer state, a cosine learning rate from 0.00070 to 0.00025, and the rollout forwards in half precision (`rollout_kernels: fused16`). 6,711 epochs, 886 million decisions. Three things changed mid-run, each at a clean stop and resume:
- *Epoch 159:* the RTX 2070 Super was replaced by an RTX 5070 Ti capped at 250 W (24.0 to 9.2 s an epoch).
- *Epoch 367:* `runtime.luck_async` and the update without per-micro-batch waits (@exp:recipe-luck-speed), 7.5 s an epoch. The update's result is bit-identical; the luck rows are valued by the same kernels in the background.
- *Nine pauses* in all, for the card and for timing the speed work. About 15.8 h of running in 19.0 h of wall-clock.

#lead[Select rows] against `2p-graph-m-3`'s raw policy, 1,000 games every 200 epochs, averaged in blocks of five (5,000 games, #sym.plus.minus 1.4 pp):
#figure(
  btable(
    columns: (1fr, auto),
    align: (left, right),
    header: ([Epochs], [Score]),
    [0 (one row)], [49.5%],
    [200–1,000], [49.6%],
    [1,200–2,000], [51.4%],
    [2,200–3,000], [51.2%],
    [3,200–4,000], [50.6%],
    [4,200–5,000], [51.8%],
    [5,200–6,000], [51.4%],
    [6,200–6,600 (three rows)], [54.3%],
  ),
  caption: [Select rows of the third stretch. Flat near 51% from epoch 1,200 to 6,000; the last three rows are 53.0, 54.5 and 55.4%, which the held-out row below does not repeat.],
) <tab:recipe-luck3-select>

#lead[Held-out rows], raw policies on `heldout-2p-fr`, 5,000 games each, the final checkpoint (epoch 6,711):
#figure(
  btable(
    columns: (1fr, auto, auto, auto),
    align: (left, right, right, right),
    header: ([Opponent (raw policy)], [At the start], [After 6,711 epochs], [Record]),
    [`2p-graph-m-3` (best-2p)], [49.88% #ci[48.49][51.27]], [51.80% #ci[50.41][53.18]], [`f6cd1fb7`],
    [`2p-graph-m-1`], [52.10% #ci[50.71][53.48]], [53.00% #ci[51.61][54.38]], [`707be310`],
  ),
  caption: [The net before and after the third stretch.],
) <tab:recipe-luck3-final>
- *Reading.* The net is ahead of `2p-graph-m-3` without search (the interval excludes 50%). The gain over the stretch is +1.9 pp against `2p-graph-m-3` (95% interval −0.0 to 3.9, rows taken as independent) and +0.9 pp against `2p-graph-m-1` (−1.1 to 2.9): 886 million decisions bought less than the 528 million before them (+2.2 and +2.8 pp).
- *Health.* Truncated games in 3 of the 6,711 epochs (at most 0.3% of the epoch's games); in 200-epoch means, value loss 0.495 to 0.501, entropy from 0.070 to 0.062, 27 to 30% of the advantages' variance left, no step rerun for a half-precision overflow. Entropy and value loss dip for two or three epochs after each resume.
- *One seed*, no control without the correction over this stretch.

#lead[Inside the search.] Both nets in the standard search (PUCT, 1,024 simulations, `dets=1`, `kernels=fused16`), head to head on 2,000 `heldout-2p-fr` games (first 1,000 boards, both seat orders), 2026-12-17 19:25 – 20:25 PST, W&B #link("https://wandb.ai/myang2-california-institute-of-technology-caltech/catanrl-v2/runs/luck-warm3-vs-best-main-c1db84bb")[luck-warm3-vs-best/main], record `e9c0f91a`:
- *The luck net scores 42.50% #ci[40.35][44.68].* Ahead by 1.8 pp without search, behind by 7.5 pp with it. The leg trained inside the search from `2p-graph-m-3` scored 52.98% in the same match (@exp:az-graph-m-audit).
- *Reading.* The search uses the value head and the policy's spread over several moves, not only the top move; `2p-graph-m-3` had 1,800 iterations of training on search results, this net none. Which of the two heads costs the points is not measured.
- *Cost.* 60.2 minutes at 33.2 games a minute (12.3 on the old card).

#lead[Why it searches worse] (Marco: compare the entropy, the value function and the top three actions). 40,000 positions from 4,000 held-out self-play games without search (half each net's, 10 a game, temperature 1), scored by all three nets with `tools/checkpoint_similarity.py`; the top-three numbers come from its score file.
#figure(
  btable(
    columns: (1fr, auto, auto, auto),
    align: (left, right, right, right),
    header: ([], [Luck net], [`2p-graph-m-3`], [`2p-graph-m-1`]),
    [Policy entropy, nats (mean)], [0.106], [0.405], [0.066],
    [Positions with over 0.99 on one move], [84%], [35%], [89%],
    [Mean probability of the second move], [0.026], [0.103], [0.019],
    [Value: Brier score against who won], [0.1164], [0.1167], [0.1198],
    [Value: log loss], [0.357], [0.358], [0.369],
  ),
  caption: [Policy sharpness and value quality on the same positions. The Brier intervals of the luck net and `2p-graph-m-3` overlap almost entirely (0.113 to 0.120 and 0.113 to 0.121).],
) <tab:recipe-luck3-diag>
- *The values are equally good.* Same Brier score and log loss, on either net's own games and in every quarter of the game; the two differ by 0.032 on average (correlation 0.96 early, 0.99 later) and by more than 0.1 in 6% of positions, where neither is better (0.212 and 0.219).
- *The policies mostly agree on the candidates.* Same top move in 78.8% of positions (luck net and `2p-graph-m-1`: 80.7%; `2p-graph-m-3` and `2p-graph-m-1`: 82.7%); the other net's top move is among a net's top three in 96%.
- *They differ in how sharp they are.* When the top moves differ (21% of positions), `2p-graph-m-3` still gives the luck net's move 0.17 (median 0.14), while the luck net gives `2p-graph-m-3`'s move 0.05 (median below 0.0001). `2p-graph-m-1`, also plain PPO, is as sharp as the luck net; the training on search results is what widened `2p-graph-m-3`.
- *Reading, not tested.* The search explores a move in proportion to its prior. With a prior that is nearly one move, 1,024 simulations go down that move and the alternatives are barely checked, so the search adds little to the luck net. The test would be the same match with the luck net's prior widened inside the search.

*Next.* Marco's call: the widened-prior match, search training from this net, or leave the search to `2p-graph-m-3`.

#repro(```sh
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PATH=/opt/cuda/bin:$PATH catanrl run configs/experiments/graph-m-2p-luck-warm3.yaml
catanrl run configs/experiments/luck-warm3-vs-best.yaml  # the search match, about 1 h
```)

== Mixed precision

=== float16 training at `graph-m-2p-lr`'s start: `fp16-2p` #chip("done") <exp:fp16>
#meta(
  dates: "2026-11-11 01:49 – 04:40",
  owner: "marco",
  config: "configs/experiments/fp16-2p.yaml",
  wandb: (("fp16-2p-fp32-4212901e", "fp16-2p/fp32"), ("fp16-2p-fp16-fab0f386", "fp16-2p/fp16")),
  records: ("ca1e7112", "5d7b41e3"),
)
#tldr[Claude's design, approved by Marco on 2026-11-09. `graph-m-2p-lr`'s first 300 epochs twice, in float32 and in float16 with loss scaling. float16 trains 1.95× as fast and is stable, but its epoch-300 net scores 16.1% against fr3 where float32's scores 18.3% on the same 5,000 games (−2.3 pp, p = 0.001). By the rule fixed before launch float16 is not adopted. One seed per arm.]

*Question.* Does float16 mixed precision train `graph-m` at least 15% faster without a weaker net?

#lead[Setup.]
- *Arms.* `fp32`, then `fp16`: `graph-m-2p-lr`'s run exactly (seed 42, `base-2p-fr`, `graph-m` with one shared trunk, Muon, the 3B-step cosine from 0.0025), stopped after epoch 300 (39.6M steps) by the new `train.stop_epoch`. The cosine still spans the whole budget, so both follow `graph-m-2p-lr`'s first 300 epochs (the learning rate is still 99.96% of its peak). Micro-batches stay 2,048 rows in both, so precision is the only difference.
- *float16.* The network's forwards (rollout and update) run under autocast to float16. A GradScaler scales each micro-batch's loss, the gradients are unscaled before the clip, and a step with a non-finite gradient is skipped. Weights, gradients, Muon and the losses stay float32. Logged per epoch: the scale, skipped steps, peak memory, and a probe of the rollout's log-probs against the update's forward on the same rows before any step.
- *Monitors.* Against fr3 every 100 epochs on `select-2p-fr`, 1,000 games each (±2.4 pp at 18%), as context. `graph-m-2p-lr` scored 5.1, 12.6 and 18.0% at epochs 100, 200 and 300.
- *Finals.* `heldout-2p-fr` against fr3, 5,000 games a row, the same games in every row: each arm's epoch 300, and `graph-m-2p-lr`'s own epoch 300. Two float32 runs of one seed differ on the GPU, so `fp32` against `graph-m-2p-lr` gives the run-to-run spread.

#lead[Decision rule.] Adopt float16 for new runs if all three hold:
+ the median steps/s over epochs 50–300 is at least 1.15× that of `fp32` (`graph-m-2p-lr` varied about 2% over those epochs);
+ no loss is ever non-finite, and skipped steps stay under 1% of optimizer steps after epoch 10 (at most 46 of 4,640);
+ the final of `fp16` against fr3 is not significantly below that of `fp32` (paired McNemar over the shared games, two-sided 0.05), read against the gap between `fp32` and `graph-m-2p-lr`.
At about 18% a row is ±1.1 pp. The paired SE of the difference is at most 0.77 pp (independent games), so 80% power for about 2.2 pp; a smaller deficit could go unseen.

#lead[Cost.] About 3.5 h of GPU with the card alone: 1.8 h for `fp32` (300 × 132,096 steps at about 6.1k steps/s), at most 1.6 h for `fp16` if it passes rule 1, about 1.5 minutes of monitors per arm and about 5 minutes of finals. A 15-minute GPU smoke (20 epochs per arm in a scratch directory, W&B off) came first. A CPU check of the whole path passed.

#lead[GPU smoke] (2026-11-11 01:30, 20 epochs per arm, W&B off). Passed, so the A/B launched.
#table(
  columns: 5,
  table.header([Arm], [Steps/s], [Peak memory], [Skipped steps], [Update KL, epoch 1]),
  [`fp32`], [6,150], [4.24 GiB], [–], [0.0053],
  [`fp16`], [11,780], [3.44 GiB], [1 of 320, in warm-up], [0.0044],
)
- float16 runs at 1.91× float32's steps per second, against the 1.15× of rule 1. 20 epochs include compile and warm-up; the run's median over epochs 50–300 decides.
- Losses are finite in both arms. The loss scale stayed at 32,768. The rollout's log-probs and the update's forward on the same rows agree before any step (KL at most 2.5e-7, largest log-prob gap 0.0034).
- A subagent's CPU tests (4 threads, niced) run beside the `fp32` arm's first hour; the run uses 12 of the 16 cores, and the rule reads a median, so a few slow epochs don't move it.

#lead[Result.]
#table(
  columns: 6,
  table.header([Arm], [Steps/s #sub[median, epochs 50–300]], [Wall time], [Peak memory], [vs fr3, monitors #sub[epochs 100, 200, 300; 1,000 games]], [vs fr3, final #sub[5,000 games]]),
  [`fp32`], [6,126], [1 h 49 min], [4.24 GiB], [5.1, 12.6, 18.0%], [18.3%],
  [`fp16`], [11,939], [57 min], [3.44 GiB], [4.4, 11.2, 16.8%], [16.1%],
)
+ *Speed: passes.* 1.95× float32's steps per second (each arm's epochs stay within ±3% of its median). The CPU tests beside `fp32`'s first hour cost it about 1% (6,075 against 6,140 steps/s after).
+ *Stability: passes.* No non-finite loss. Three skipped steps of 4,800, two of them after epoch 10 (0.04%). The loss scale moved between 16,384 and 65,536. The rollout's log-probs and the update's forward agree before any step (KL at most 2.7e-6).
+ *Strength: fails.* On the same 5,000 games `fp16` wins 803 and `fp32` 916: −2.3 pp, 542 games won only by `fp16` against 655 only by `fp32`, McNemar p = 0.0012. The monitors are lower at all three epochs.
- *No run-to-run spread to read it against.* `fp32` reproduced `graph-m-2p-lr` bit for bit: the weights at epochs 100, 200 and 300 have the same hashes, so their final rows are one record. A float32 run of this config is deterministic on this box, and the planned yardstick is zero.

#lead[Reading.]
- By the rule, new runs stay in float32.
- The test covers the games, not the training seed: with one seed per arm, a 2.3 pp gap at epoch 300 could be a seed's worth of difference or a real cost of float16 (not measured).
- At this stage a net gains about 5.4 pp per 100 epochs, so 2.3 pp is about 40 epochs, 13% of the steps, against 49% less time per step. Whether the gap closes, holds or grows over a full run is not measured.

#repro(```sh
env -u WANDB_API_KEY WANDB_MODE=disabled uv run python tools/fp16_smoke.py --runs /tmp/fp16-smoke   # GPU smoke
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True catanrl run configs/experiments/fp16-2p.yaml
uv run python tools/search_probe.py --pair <fp16's final record> <fp32's final record>
```)

== Rented GPUs

=== Training runs on Modal #chip("todo") <exp:recipe-modal>
#meta(
  dates: "2026-11-16",
  dates-label: "built",
  owner: "marco",
  config: "tools/modal_train.py (wt/modal, unmerged)",
  wandb: (),
  records: (),
)
#tldr[Marco (2026-11-16): launch experiments in parallel on Modal. A training harness is built and tested there for \$0.49. `ppo-mixed`'s training runs at 60,800 agent steps a second on an L40S, 2.5× this box: 1B steps in 4.6 h for about \$12. Marco's budget is the month's \$30 of free credit and \$25 more; the first run on it, `gen-base`, cost \$15.43 (@exp:gen-base-1); its second stage \$15.19 (@exp:gen-base-2). Marco then raised the budget to \$155 for November. A multi-process self-play benchmark cost \$2.70 (@exp:az-modal-scale): \$36.18 is spent, and two long-horizon bases are running (@exp:recipe-horizon-mixed, @exp:recipe-horizon-big; about \$42 together), for about \$78 at their end.]

#lead[The harness.]
- *Launch.* Any committed revision of any local branch, a config, a card, cores and a cap in hours; the job runs detached and prints its price per hour and worst-case cost.
- *Storage.* The run directory is copied to a Modal volume (`catanrl-runs`) at every checkpoint and every few minutes. A restarted container resumes the run from it; past Modal's 24 h limit per call the job starts its own next segment.
- *Cap.* The cap in hours becomes the trainer's time limit, so the run stops at a checkpoint. It counts training seconds, not the image build or the start-up.
- *W&B.* No key goes to Modal. `pull` copies the run into `runs/` and mirrors it from this box; `watch` does so every few minutes.
- *Guard* (Marco, 2026-11-17: "yeah build a guard"; after `gen-base-h512`, @exp:recipe-horizon-mixed). The supervisor on Modal reads the trainer's metrics at every sync (at most 5 minutes apart) and stops the run at its next epoch, checkpointed and resumable, once 90% of one scenario's games were cut at the turn limit in each of the last 20 epochs that ended one. `--guard-share`, `--guard-epochs` and `--no-guard` change it. `status` and `watch` now print that share with the entropy, the KL and the value loss of the newest epoch. Replayed over the metrics of the 46 local runs that log the share: it stops `gen-base-h512` at epoch 640 (167.8M steps, 1.6 h in, about \$4.20 of the \$17.76) and no other run. A stand-in trainer whose games are all cut is stopped by the real supervisor loop in the tests; the guard has not yet run in a Modal container.

#lead[Tested on Modal.]
- *Resume.* A tiny CPU run went through six launches to 136 epochs (two automatic next segments, a killed container, a hard stop, a resume, a graceful stop) with every checkpoint present. The kill lost one metrics row: the runner writes a checkpoint before its row.
- *Checkpoints of other runs.* A shipped checkpoint resolved in the container under the same pin as here.
- *Code identity.* The `catanrl` and `train` ids match this box's at the same commit. The engine's and PufferLib's differ, because they hash binaries built by another compiler.

#figure(
  btable(
    columns: (1fr, auto, auto, auto, auto),
    align: (left, right, right, right, right),
    header: ([`ppo-mixed`'s training, 8 cores], [\$ an hour], [Agent steps a second], [Epochs], [1B agent steps]),
    [L40S], [2.58], [60,786 (2.5×)], [45], [4.6 h, about \$12],
    [A10G], [1.74], [34,746 (1.4×)], [24], [8.0 h, about \$14],
    [This box (RTX 2070 Super)], [], [about 24,000], [3,800], [11.5 h],
  ),
  caption: [Six-minute stretches without evals, medians after five warm-up epochs, 8 threads where the config has 12. Peak GPU memory 5.3 GiB.],
) <tab:recipe-modal>

- *W&B mirror, live.* The first live mirror failed: wandb 0.30 reports a run it has not seen as another error than the mirror expected. Fixed in `wt/modal`; `gen-base` is mirrored every 10 minutes.
- *A full run.* `gen-base` (@exp:gen-base-1): 5.97 h in one container, the finals in the same container against shipped checkpoints, mirrored every 10 minutes; the app stopped itself.
- *Eval-only configs.* They file their records under the first agent's run, so the harness now returns the new eval records of shipped runs to the volume (`gen-base-slope`).
- *Not tested.* A real 24 h continuation, a real preemption, and an AlphaZero run. A build from another branch worked (@exp:gen-base's speed check from `wt/player-set`).
- *Spent.* \$1.53 on the benchmark (@exp:az-hardware) \$0.49 here and \$0.40 on the base's speed check and finals check: \$2.42 in all before `gen-base`, which cost \$15.43, and \$0.42 on its two slope checks (@exp:gen-base-1): \$18.27 of the month's \$30 of free credit (Marco's budget, 2026-11-16), by the harness's count of billed seconds; Modal's billing page is the authority. Marco then approved \$25 more ("you can go over the budget. im approving another 25 bucks total."): \$55 in all. `gen-base-2` cost \$15.19 (@exp:gen-base-2; \$15.21 with an assumed \$0.02 of image build): \$33.48 spent. Marco (2026-11-16): "i don't mind spending another 100": \$155 in all. The multi-process self-play benchmark cost \$2.70 (@exp:az-modal-scale): \$36.18 spent. `gen-base-h512-big` cost \$14.10 (@exp:recipe-horizon-big) and `gen-base-h512` \$17.76, stopped after its collapse (@exp:recipe-horizon-mixed): \$68.04 spent, \$86.96 left.

#repro(```sh
# from the wt/modal worktree
python tools/modal_train.py launch <config> --rev <branch> --gpu L40S --cpu 8 --memory 32 --max-hours 12 --set runtime.threads=8
python tools/modal_train.py watch <experiment>/<variant> --every 10    # pull and mirror to W&B from this box
python tools/modal_train.py status <experiment>/<variant>; python tools/modal_train.py stop <experiment>/<variant> --graceful
```)

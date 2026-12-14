#import "../macros.typ": *

= Goal and current best bots <sec:front>

The goal is a recipe for the best Catan bot, for any number of players on any map. v1 (#link("https://github.com/mcrco/catanrl")[catanrl]) reached about 90% against Catanatron's `ValueFunctionPlayer` (F) in 2p. v2 rebuilt the stack around a C++ engine and PufferLib; its raw policy, trained from scratch, wins over 95%.

So far: self-play PPO on a graph network gives a strong raw policy, and search on top wins 53.4–62.4% of games against that same policy. Two AlphaZero runs on top made the network worse (@sec:az). Most experiments are a config under `configs/experiments/`; a number without an eval record names its source (a training metric, or a JSON file under `report/data/`).

#callout[
  *Marco's recipe.* Implement the engine in C++, turn it into a PufferLib env, run for about 1B steps, and get a really good shared-trunk critic + policy that beats `ValueFunctionPlayer` about 90% of the time. Put the critic + policy inside an MCTS harness, with a simple probabilistic belief-sampling determinization, to get another few points head to head over the raw policy.

  *Measured.* The raw policy wins 95% against F (@sec:recipe). Search beats it 53.4–55.2% with our default PUCT search and 62.4% with Gumbel AlphaZero's root at 2048 sims (@sec:search).
]

== Latest results (11 November 2026)

- *Bigger 1v1 net* (Marco; @exp:arch-graph-m-2p-lr). `graph-m` (2.32M parameters, 4.3× `graph-s`), from scratch for 3B steps on OpenHex's 1v1 rules at half `graph-s`'s learning rate, beats fr3, the deployed 1v1 net, 56.5% over 5,000 held-out games (±1.4 pp, p = 3e-20) and F 99.4%. `graph-s` from scratch under the same recipe ended at 44.2% against fr3 on the same games (+12.3 pp paired, p = 2e-41). Both sides read every hand in these rows; the fair (`BELIEF`) and search rows are next. Now `2p-graph-m-1` and *best-2p*, the yardstick new 1v1 runs play (Marco). The first try at `graph-s`'s learning rate stalled, with policy updates about 5× larger (@exp:arch-graph-m-2p).
- *Transitivity* (Marco; @exp:recipe-transitivity). A round robin of eight checkpoints of one 1v1 run plus fr3, 1,000 games a pair with the fair raw bot: every later checkpoint beats or ties every earlier one, one Bradley–Terry rating fits all 36 pairs (deviance 26.0 on 28 df, p = 0.58) and there are no cycles. Gains shrink: 110 Elo from epoch 250 to 500, 13 from 3,000 to 3,786. The last stretch gained 8 points against fr3 but tied epoch 3,000 head to head.
- *AlphaZero gate* (approved by Marco; @exp:az-gate). fr3 fitted once to three shapes of 2048-sim search targets on 102,400 of its own positions, each judged inside a 512-sim search against fr3's own search on the same 2,000 games: −0.15, −0.25 and −0.65 pp (each ±2.3 pp). Null for all three, the control included, so at this dose the gate cannot see what broke the AlphaZero runs, and no full loop follows.
- *Deploy check* (Marco; @exp:deploy-graph-m-check). `graph-m` against fr3 as fair raw bots: 55.0% over 5,000 games (±1.4 pp). Inside the deployed search at equal time per move, 300 sims against fr3's 1,024 because `graph-m` can't use the fused kernels and costs 3.4× as much per simulation: 54.3% over 2,000 games (±2.2 pp, p = 1e-4). Both pass the rule fixed before launch, so `graph-m` is a deploy candidate; deploying waits for Marco's go.
- *AlphaZero at KataGo's visit counts* (Marco; @exp:az-kata). Done (2026-11-11 05:59 to 2026-11-12 15:27; 300 iterations, 55,143 games): the first AlphaZero run here that improves the search. On 2,000 held-out games against fr3's raw policy the 1,024-sim search scores 57.7% with the trained net and 53.85% with fr3's (paired +3.85 pp, p = 0.003); on the select games the gain was +4.4, +4.8 and +6.2 pp at e100, e200 and e300. Deeper search and a head-to-head are not measured. Continued from 2026-11-13 01:18 for 600 more iterations (Marco; @exp:az-kata-more); since e410 (2026-11-13 08:25) on a faster self-play (tree reuse, fp16 kernels, two search groups; @exp:az-speed) at 82 s an iteration instead of 197 s; on the select games e450 scores 58.55%, level with e300's 57.90% (paired p = 0.59), e600 60.85% (+2.95 pp over e300, p = 0.015) and e750 59.60% (+1.70 pp over e300, p = 0.18; +7.85 pp over the start); from e750 without selects (Marco: they were half of the wall-clock). Done 2026-11-14 05:39 (900 iterations, 165,348 games): on the held-out games e900 scores 60.30%, +2.60 pp over e300 (paired p = 0.041) and +6.45 pp over fr3's net (p = 2e-6), so more of the same self-play still helps, slowly; continued from e900 to e1800 (Marco; @exp:az-kata-1800; done 2026-11-15 11:12, 329,221 games): e1800 scores 62.95% on the held-out games, +2.65 pp over e900 (p = 0.031), +5.25 pp over e300 and +9.10 pp over fr3's net, still gaining at about half the rate per game; e300 played on OpenHex as `catanrl-1v1-search-v3` from 2026-11-13 (108 of 201 games; @exp:deploy-openhex-search-v3), and e1800 is released as `catanrl-1v1-search-v3.1` (2026-11-15; Marco registers it; @exp:deploy-openhex-search-v3-1). The new self-play plays 3,300 games an hour from fr3 (17× `az-2p-2048`). Trained on the root's plain visit counts, five learning steps took the net inside the search from 52.7% to 27.0% against fr3's raw policy: fr3's policy is saturated, and the visits Dirichlet noise forces are 10 nats of KL away. With those visits pruned from the target (Marco's choice) the same smoke holds at 55.1% (256 games a row, the same games), at the same learning rate. The long run is 300 iterations, about 54,000 games.
- *Next for the 1v1 bot* (Marco, 2026-11-15). On OpenHex's ladder our best bot is 11th of 42, about 80 Elo from the top, and a raw network leads (@exp:deploy-ladder). Measured: the deployed search is limited by the network, not by dice sampling. Two seeds pick the same move 93.7% of the time at 1,024 sims and 91.9% at 131,072, and the disagreements are near-ties (@exp:search-noise), so the dice-sampling ideas are parked (@exp:search-stratified, @exp:search-paired-root). Done on 2026-11-16: e1800 continued for 900 iterations with the balanced-dice state as an input (@exp:dice-input) and auxiliary targets (@exp:az-aux), bundled in one run (@exp:az-bundle). In the 1,024-sim search it scores 63.70% against fr3's fair raw bot, +0.75 pp over e1800 on the same 2,000 games (interval −1.6 to +3.1, p = 0.56): no measurable gain. As raw policies against raw fr3 (@exp:az-raw; 5,000 games a row) e300, e900 and e1800 score 47.6%, 49.1% and 49.6%, so the search's gains did not come with a better raw policy; the bundle's net scores 53.4%, +3.8 pp over e1800 (p = 1.5e-6), likely from the dice input, which a raw bot has no other way to use. Across the 111 checkpoints on one set of positions (@exp:az-similarity), the critic's accuracy was flat from e150 to e1800 and improved by about 1% in the bundle, while the policy drifted steadily throughout. `graph-m` in a 300-sim search, the equal-time budget, scores 58.10% against raw fr3 on those 2,000 games (Marco; @exp:arch-graph-m-search): 4.25 pp above fr3's net in its search (p = 0.002), level with e300 and 4.85 pp below e1800 (p = 0.0006), so the fr3 AlphaZero line stays the search bot. Being built: style statistics of the training games (@exp:recipe-style). Proposed: `graph-m` in the AlphaZero line (@exp:az-graph-m).
- *After the bundle* (Marco, 2026-11-16). A player-agnostic network, seats as a set with shared weights and joined to the board (@exp:gen-player-set; built as `graph-seat-s`, tested, 0.81× `graph-s`'s training speed), trained from scratch on 2p to 4p games as the base for AlphaZero specialists (@exp:gen-base). The first stage is done (@exp:gen-base-1; 996M agent steps, 5.97 h and \$15.43 on a Modal L40S): level with best-4p at 4p (25.45% against three copies), above `ppo-mixed` at 3p (36.2% against two copies, p = 0.001), and 36.2% against best-2p made fair, where fr3 took 45.0% with 12 times its 2p decisions. It was still gaining at the end: the halfway checkpoint is 6 to 13 pp lower on the same games, and the last 236M steps added 4 pp at 2p, 3 pp at 3p and 1.3 pp at 4p, on Modal beside the local queue (@exp:recipe-modal; harness built, `ppo-mixed`'s training 2.5× this box's speed on an L40S, about \$12 per 1B agent steps; budget the month's \$30 of free credit and \$25 more). The second stage is done too (@exp:gen-base-2; 996M more steps from e3800 at the floor learning rate, 5.88 h, \$15.19): +2.2 pp at 2p (not significant), +3.4 pp at 3p, +2.4 pp at 4p; now above best-4p at 4p and at 38.4% against best-2p made fair. Marco (2026-11-16): no AlphaZero specialist from this base; first the same base with a fuller horizon and no discount (see _Running_ below). To try later: search in a learned model that jumps one or two dice rolls (@exp:model-jump).
- *Hardware* (Marco; @exp:az-hardware). On rented cards, self-play on `graph-s` is no faster on an L40S than on this box's RTX 2070 Super: one thread limits it, and it spends 19% of the wall-clock freeing search trees. `graph-m` PPO would gain 2.7× from an L40S-speed card; half precision on the present card gives 1.9×. Several self-play processes do fill an L40S (Marco; @exp:az-modal-scale): six to eight make 198 to 207 iterations an hour against this box's 42.7, \$19 to \$20 per 1,000 iterations, so \$100 would buy about 5,000 iterations (0.9M games) in a day once a multi-process trainer exists. Not built, nothing queued. On today's `graph-m` nets (Marco, 2026-11-27; @exp:az-gpu-profile) self-play is limited by the card, busy 87–91% of the time, up to a CPU floor: a card twice as fast gives 1.62× an iteration, three times as fast 1.77×, any card at most 1.84×. The card's time in a forward is 40% our gather kernels, 35% half-precision matrix products and 19% small float32 products; peak memory is 4.6 GB.
- *Longer rollout segments with λ = 1* (Marco; @exp:recipe-horizon, @exp:recipe-horizon-mixed, @exp:recipe-horizon-big). Worse in all three runs. 1v1 from scratch with 256-step segments: 8.8% against fr3 at epoch 2,400, where the 64-step baseline scores 37.1% on the same 5,000 games (−28.3 pp); stopped there on 2026-11-17 to free the GPU. The mixed base on Modal with 512-step segments and no discount: at `gen-base`'s batch it collapsed near 160M steps into games that never end (stopped; \$17.76); with 8× the rows and the minibatch it finished (\$14.10) 9 to 12 pp below `gen-base` at 2p, 3p and 4p on the same games. Modal: \$68.04 of \$155 spent.
- *Six more KataGo pieces: no visible gain* (Marco, 2026-11-17; done 2026-11-18 03:37). Six more KataGo pieces in one run of 900 iterations continued from the bundle (@exp:az-tricks): a lower-noise value target, policy surprise weighting, a soft policy side head, smaller searches in decided games, forced playouts and a root temperature. All six are built and measured on the bundle's net: the soft head needed a loss weight of 0.125 instead of 8, decided games are about 40% of the moves, and the two root pieces barely move the training target. Result: `2p-graph-s-8` scores 64.65% in the 1,024-sim search against fr3's raw bot, +0.95 pp over the bundle on the same games (p = 0.47) and +1.70 pp over e1800 (p = 0.20); the 900 iterations took 15% less time than the bundle's (18.0 h against 21.2 h). The line is flattening: +6.45 pp over its first 900 iterations, +2.65 pp over the next 900, +1.70 pp over the last 1,800. Not deployed.
- *Search training on `graph-m`: the best 1v1 search bot so far* (Marco, 2026-11-18; done 2026-11-20; @exp:az-graph-m). The `graph-s` line had flattened, so the recipe moved to `2p-graph-m-1`, the strongest raw policy. After 900 iterations (32.3 h on the local GPU) the net, `2p-graph-m-2`, scores *67.00%* in the 1,024-sim search against fr3's fair raw bot on the lineage's 2,000 games: +2.35 pp over `2p-graph-s-8` (p = 0.086, short of significance), +4.05 pp over the deployed e1800 (p = 0.004) and +9.75 pp over its own start (57.25%; p = 1e-12). Its raw policy is level with its start (51.0% over 5,000 games), so the gain is in the search. Released for OpenHex as `catanrl-1v1-search-v4` on 2026-11-21 (@exp:deploy-openhex-search-v4); Marco registers it on yang. The first launch broke as soon as its learner started (raw policy 25% against its own start) and was stopped after 2 h; the cause was the surprise weighting, which on this peaked PPO net sent 27% of the replay draws to 1% of the positions, and the run that finished has it off.
- *`graph-m` continued: +3.0 pp, the best 1v1 search net* (Marco, 2026-11-23 and 2026-11-24; done 2026-11-25; @exp:az-graph-m-deeper). `2p-graph-m-2` continued with 1,600-sim searches on a tenth of the moves (were 600 on a quarter) and a quarter of the fast moves stored as value-only rows. Leg one, 300 iterations at learning rate 1.5e-5: no gain (65.45% against 67.00%, p = 0.17). Leg two, 600 iterations at the parent's 5e-5 (Marco: "lets do higher lr"): *69.40%* in the 1,024-sim search against 66.40% for `2p-graph-m-2` on the same 2,000 games of the new rules (p = 0.017). 31.6 h of self-play in all. Registered as `2p-graph-m-3`; not deployed. *Since:* without a search `2p-graph-m-3` and `2p-graph-m-2` both beat `2p-graph-m-1` 52% to 48% (5,000 games each, p = 0.003), so best-2p moved to `2p-graph-m-3` (Marco, 2026-11-25). Leg three, 600 more iterations on the same settings (19.3 h, done 2026-11-26): no further gain, 69.00% against `2p-graph-m-3`'s 70.10% on the same 2,000 games (p = 0.37); `2p-graph-m-3` stays best-2p. A wider leg (Marco; done 2026-11-28; @exp:az-graph-m-wide), 600 iterations from `2p-graph-m-3` again with 128 learning steps per iteration (64), moves sampled over a game's first 60 decisions (30) and 16,384 training boards (4,096): no gain either, 70.55% against 70.10% (p = 0.74) after 20.7 h; the net moved twice as much as in leg three and the row did not. The mean of that leg's 24 checkpoints (Marco, 2026-11-28; @exp:az-graph-m-average) fits unseen positions better and plays the same: 70.05% (p = 1.0). A leg of 300 iterations from `2p-graph-m-3` at learning rate 1.5e-5 with its 1,237 dead head and input units restarted (Marco; done 2026-11-29; @exp:az-graph-m-revive, @exp:az-revive): no gain either, 69.30% against 70.10% (p = 0.51) after 9.4 h; the units stayed alive (73 dead at the end). `2p-graph-m-3` stays best-2p. 450 iterations from `2p-graph-m-3` grown to twice the width (trunk 384, 13.7M weights against 3.5M), starting as exactly the same player (Marco; done 2026-12-01; @exp:az-graph-m-w384, @exp:az-widen): no gain either, 70.05% against 70.10% (p = 1.0) after 31.3 h, at 2.2 times the time per move; the wide net fits its search's targets better on unseen positions (KL 0.612 against 0.651) and plays the same. 600 iterations of leg three's recipe with the three audit fixes on (a target that keeps better-valued moves, weight decay 0.05 on weight matrices, searches past a collision; Marco; done 2026-12-09; @exp:az-graph-m-audit): no gain either, 69.90% against 70.10% (p = 0.90) after 18.2 h; the policy grew much softer (entropy 0.37 to 0.65 nats) and the row did not move. Head to head in the same 1,024-sim search that net beats `2p-graph-m-3` 52.98% over 2,000 games (p = 0.008, about 21 Elo; done 2026-12-10), the only one of the six legs given a direct match; not registered yet. *Running* since 2026-12-11: 1,000 more iterations of that leg on the same settings (Marco; @exp:az-graph-m-audit-2), with both rows at its end; it stopped for 11 minutes at iteration 2,528 on 2026-12-11 when other jobs filled the GPU's memory; due about 2026-12-13 03:45 PST.
- *Position cache: self-play 1.21× faster* (Marco, 2026-11-24; @exp:az-eval-cache). The search pool reuses the network's answer for positions it has already evaluated since the last learning step: 21% of `graph-m` self-play's positions, 258 → 312 decisions a second, the same games in strict mode. In main; on in the run above.
- *Two search groups in evals: slower* (Marco, 2026-11-24; @exp:search-eval-groups). Letting one half of an eval's games search while the other half's positions are on the GPU gave 0.94× the games a minute. Not merged. An eval spends 72% of its time waiting for the card and 16% hashing rows in Python.
- *Eval rows 2.1× faster* (Marco, 2026-11-25; @exp:search-eval-speed). The evals' search agent uses the engine's cache in place of Python hashing and the half-precision kernels: a 2,000-game row takes 1.8 h in place of 3.8 h. The cache plays identical games; half precision shows no difference in strength (70.10% against 69.40% on the same games, p = 0.42) but is paired only with itself. The standard row is `kernels=fused16` from now on, with `2p-graph-m-3`'s row as its baseline.
- *Eval rows 1.22× faster again* (Marco, 2026-11-26; @exp:search-eval-pipeline). The evals' search agent uses self-play's GPU pipeline (2–3% alone), and with `groups=2` at 256 games in flight a standard row runs at 22.3 games a minute against 18.2: about 90 minutes for 2,000 games. Identical games; the record id does not change. In main.
- *The most likely worlds instead of sampled ones* (2026-11-21; @exp:search-likely-worlds). Marco's idea, in main as `world_choice=likely`: a search with `dets=8` takes the 8 most likely opponent hands with their exact probabilities (97% of the probability on average) in place of 8 random draws. At 1,024 sims it does not help: 63.60%, level with 8 sampled worlds (64.75%, p = 0.22), and both below one sampled world (67.00%) on the same 2,000 games. Splitting the budget over several trees costs more than it returns; not measured at larger budgets.
- *Gumbel root on the search-trained net* (2026-11-21; @exp:search-gumbel-az). `2p-graph-m-2` with a Gumbel root in place of PUCT scores *71.80%* at 1,024 sims on the same 2,000 games: +4.80 pp on the PUCT row (p = 0.0001), level with PUCT at 4,096 sims (70.75%) in a quarter of the time. At 4,096 sims the gain is gone (70.85%, p = 0.97 against PUCT), so the deployed search keeps PUCT.
- *The engine's state in place* (Marco, 2026-12-12; @exp:az-flat-state). After a look at Elliot Arledge's C and CUDA environments: a GPU engine would not pay here, but his flat state does. The board and the game keep everything in fixed arrays, so a search copies a game without allocating. The same games bit for bit; the CPU's time in a `graph-s` self-play iteration on yang falls from 90 s to 32 s, and the iteration from 120.5 s to 104.8 s (1.15×) with the GTX 1080 now 95% busy. On a branch, not merged.
- *Bit masks in the engine: a game copy 6.5× cheaper, self-play 1.04× faster* (Marco, 2026-11-28; @exp:az-bitboard). The board's sets and maps became bit masks and slot arrays: 2 allocations a copy instead of 77, a CPU-only search 1.9× as fast, self-play on the GPU 1.63 → 1.57 s a step, identical games. In main since 2026-11-28.
- *Self-play 1.22× faster* (2026-11-21; @exp:az-free-trees). The search pool's worker threads now free finished trees instead of the main thread: 82.9 → 68.0 s an iteration on `graph-s`, the same games. In main since 2026-11-21.
- *float16 mixed precision* (Claude's design, approved by Marco; @exp:fp16). `graph-m-2p-lr`'s first 300 epochs in float32 and in float16: float16 trains 1.95× as fast (11,940 against 6,130 steps/s) with no instability, but its net scores 16.1% against fr3 where float32's scores 18.3% on the same 5,000 games (−2.3 pp, p = 0.001), so by the rule fixed before launch it is not adopted. One seed per arm; the float32 arm reproduced `graph-m-2p-lr` bit for bit, so there is no run-to-run spread to read the gap against.

- *Search depth sweep* (Marco; @exp:search-depth-2p). MCTS at 64 to 16,384 sims against the same checkpoint's raw policy, five checkpoints of one run, 1,000 games per cell. More search helps every checkpoint at every step, with no plateau by 16,384 sims: each 4× adds 3–7 points (final net: 53.9, 57.0, 60.5% at 1,024, 4,096, 16,384). Weaker nets gain more (82.0% for the epoch-50 net at 4,096; the epoch-150 net 76.4 → 80.7% from 4,096 to 16,384). Paused on 3 November with two 16,384-sim cells (e1500, e50) still to play.
- *Trading between equals* (Marco; @exp:trade-2v2). Two seats that trade with each other, against two copies of the same net that can't, take 61.7% (adjacent) and 62.9% (alternating) of 4p games, against exactly 50 without trading (+11.7 and +12.9 pp paired, 4,000 games a row). Both traders gain, so it isn't exploitation of a naive acceptor. Against F the pair goes from 93 to 96%.
- *Transformer over the whole history* (Marco; @exp:markov-transformer). Ties the LSTM at 4p: +1.1 points head to head (−0.9 to 3.0, 8,000 games). Like the LSTM it beats the no-memory net, by 5.8 points, and takes 65.7% against three F. It trains as fast as the LSTM (23.0k decisions/s, 2.6 h).
- *LLM eval* (@exp:llm-eval). Audited before any paid run: the prompts stated the wrong rules, named robber targets in coordinates the state never used and showed no game history, and nothing capped spending. All fixed; waiting on a model list and a budget.
- *OpenHex rules* (@sec:recipe). The deployed 1v1 net, continued for 1B steps on OpenHex's 1v1 rules (friendly robber, balanced dice), beats its start 63.2% and F 98.8%. A second 1B steps at the lowest learning rate gained little (51.0% head to head, 98.9% vs F): the net has roughly leveled off. Restarting the learning rate at its peak fell to \~41% against the start and was stopped.
- *Discount vs no discount* (@exp:recipe-discount), from scratch, two seeds per arm. The discount makes games end faster (without it, games against F run 4.6 and 2.6 turns longer on the two seeds, paired over 5,000 games, against half a turn between seeds of one arm) but does not change strength: 49.98% head to head over 10,000 games.
- *Critic refit*: null (@sec:critic).
- *Canopy*: its search lost to ours 33.0–67.0 over 1,000 games (@sec:canopy).
- *Deployment*: the OpenHex net is released for OpenHex (@exp:deploy-openhex-v2). It also beats the site's 1v1 bot on the site's rules, 55.8% (@exp:deploy-site-rules-2p), and the site's server now offers OpenHex's friendly robber and balanced dice (@exp:deploy-site-openhex-rules).

== Current best bots

#figure(
  btable(
    columns: (1fr, auto, auto, auto, auto),
    align: (left, left, right, right, left),
    header: ([Agent], [Opponent], [Games], [Score], [Record]),
    tgroup(5)[2 players, BASE rules, 15 VP (`heldout-2p`)],
    [Raw policy, `public` level: the fair raw bot (@sec:recipe) \ #sub[`puffer-graph2/public@e3600`]], [F], [5,000], [*94.96* #ci[94.3][95.5]], [`dc8a611a`],
    [`full` net, belief-averaged over 16 worlds: the deployed 1v1 bot \ #sub[`BELIEF`, `puffer-graph2/full@e3350`]], [F], [5,000], [*95.06* #ci[94.42][95.63]], [`67869e7a`],
    [`full` net, raw (unfair: sees F's dev cards)], [F], [5,000], [95.16 #ci[94.53][95.72]], [`ff8528a4`],
    [2048-sim Gumbel MCTS, one world (@sec:search) \ #sub[`puffer-graph2/public@e3600`]], [Its own raw policy], [1,000], [*62.4* #ci[59.4][65.3]], [`831eea84`],
    [Released Canopy's raw network (@sec:canopy)], [Our raw `public` policy], [1,000], [30.5 #ci[27.7][33.4]], [`1c916131`],
    [Released Canopy's 1600-sim search (@sec:canopy)], [Our 2048-sim Gumbel MCTS], [1,000], [33.0 #ci[30.2][36.0]], [`96d94fab`],
    tgroup(5)[2 players, OpenHex 1v1 rules: friendly robber, balanced dice (`heldout-2p-fr`)],
    [`graph-m` from scratch for 3B steps, raw `full` net (@exp:arch-graph-m-2p-lr) \ #sub[`2p-graph-m-1`, `graph-m-2p-lr/main@e22711`]], [F], [5,000], [*99.42* #ci[99.17][99.60]], [`d664995b`],
    [The same], [fr3, the deployed 1v1 net, raw], [5,000], [*56.5* #ci[55.1][57.9]], [`914fc0f0`],
    [`full` net continued for 1B steps, raw (@sec:recipe) \ #sub[`ppo-2p-fr/full@e7600`]], [F], [5,000], [98.84 #ci[98.50][99.10]], [`e435b80e`],
    [The same], [Its start, `puffer-graph2/full@e3350`], [5,000], [63.2 #ci[61.8][64.5]], [`36bd2384`],
    tgroup(5)[4 players, BASE rules, 10 VP (`heldout-4p`; score share, parity 25)],
    [Raw policy (@sec:recipe) \ #sub[`ppo-4p/main@e3650`]], [F, F, F], [4,000], [*78.55* #ci[77.25][79.79]], [`e5b302ee`],
    [MCTS, 1024 sims, one world (@sec:search) \ #sub[`ppo-4p-critic-fix/lambda-critic-g1@e100`]], [Three raw copies], [2,000], [26.9 #ci[25.0][28.9]], [`657b314d`],
    [Trade proposer (`TRADE`, @sec:trading); the no-trade control scores 25.0, paired +16.2 pp \ #sub[`ppo-4p/main` in every seat]], [Three accepting copies], [4,000], [*41.2* #ci[39.7][42.7]], [`c4900f87` \ `7164d396`],
    tgroup(5)[One model for 2–4 players and any map (@sec:generalist) #h(0.3em) #sub[`ppo-mixed/main@e3550`]],
    [2p, BASE], [F], [5,000], [92.3 #ci[91.6][93.0]], [`b2690265`],
    [4p, BASE (share)], [F, F, F], [4,000], [77.0 #ci[75.7][78.3]], [`0f448f68`],
    [4p, blob maps it never trained on (share)], [F, F, F], [4,000], [73.9 #ci[72.5][75.3]], [`7c17d0ae`],
    tgroup(5)[#aside[v1 reference: `graph-s`, DAgger + MARL PPO, 73.7M steps (@exp:v1-reference)]],
    [#aside[Raw policy, belief-averaged]], [#aside[F]], [#aside[2,000]], [#aside[89.65 #ci[88.24][90.91]]], [#aside[v1 report]],
    [#aside[MCTS 256, determinized]], [#aside[F]], [#aside[1,000]], [#aside[90.5 #ci[88.5][92.2]]], [#aside[v1 report]],
    [#aside[MCTS 1024 on the true game (unfair)]], [#aside[F]], [#aside[1,000]], [#aside[92.7 #ci[90.9][94.2]]], [#aside[v1 report]],
  ),
  caption: [The best agent per setting, on held-out boards. 2p scores are win rates; 4p scores are slot 0's score share. v2 trains from scratch (no DAgger) and lands 5 points above v1's warm-started reference in 2p. Hidden information is worth under a point in 2p: the fair `public` and belief-averaged nets are level with the raw `full` net. 4p is trained and played at the `private` level, the only fair level past two players.],
) <tab:best>

== Models <sec:models>

Every network we talk about gets a name of the form _players–network–number_, so the name always gives the player count and the size (Marco): `2p-graph-s-3` is the third 2p net of preset `graph-s`. The names and their pinned checkpoints live in `configs/registry.yaml`. Records and configs keep the full checkpoint refs.

#figure(
  btable(
    columns: (auto, auto, auto, auto, 1fr),
    align: (left, left, right, left, left),
    header: ([Name], [Rules], [Steps], [Checkpoint], [Notes]),
    tgroup(5)[`graph-s`: hidden 96, 3 layers, 541,540 parameters],
    [`2p-graph-s-1`], [`base-2p`], [0.44B], [`puffer-graph2/full@e3350`], [From scratch; the first deployed 1v1 net],
    [`2p-graph-s-2`], [`base-2p-fr`], [1.45B], [`ppo-2p-fr/full@e7600`], [`2p-graph-s-1` + 1.0B on OpenHex's rules],
    [`2p-graph-s-3`], [`base-2p-fr`], [2.02B], [`ppo-2p-fr3/full@e4350`], [fr3: `2p-graph-s-2` + 0.57B; deployed; *best-2p* until 10 November],
    [`2p-graph-s-4`], [`base-2p-fr`], [0.50B], [`discount-2p/g1-s42@e3786`], [g1: from scratch, γ = 1],
    [`2p-graph-s-5`], [`base-2p-fr`], [2.03B], [`az-2p-kata/main@e300`], [fr3 + 300 iterations of AlphaZero self-play (@exp:az-kata); OpenHex `1v1-search-v3`],
    [`2p-graph-s-6`], [`base-2p-fr`], [2.08B], [`az-2p-kata/main+1500@e1800`], [The same self-play at 1,800 iterations (@exp:az-kata-1800); OpenHex `1v1-search-v3.1`],
    [`4p-graph-s-1`], [`base-4p`], [0.96B], [`ppo-4p/main@e3650`], [From scratch; deployed; *best-4p*],
    [`4p-graph-s-2`], [`base-4p`], [0.16B], [`aux-hidden-4p/plain@e600`], [The calibrated critic that judges trades],
    [`mix-graph-s-1`], [2–4 players], [0.93B], [`ppo-mixed/main@e3550`], [One net for 2–4 players and any map; deployed],
    tgroup(5)[`graph-m`: hidden 192, 4 layers, 2,320,100 parameters],
    [`2p-graph-m-1`], [`base-2p-fr`], [3.0B], [`graph-m-2p-lr/main@e22711`], [From scratch (@exp:arch-graph-m-2p-lr); 56.5% against fr3; *best-2p* from 10 to 25 November],
    [`2p-graph-m-2`], [`base-2p-fr`], [3.03B], [`az-2p-graph-m-uniform/main@e900`], [`2p-graph-m-1` + 900 iterations of search training (@exp:az-graph-m); 67.0% in the 1,024-sim search against fr3's fair raw bot, the best row on the old rules; OpenHex `1v1-search-v4`],
    [`2p-graph-m-3`], [`base-2p-fr`], [3.06B], [`az-2p-graph-m-uniform/main+900@e1800`], [`2p-graph-m-2` + 900 iterations on deeper recorded searches (@exp:az-graph-m-deeper); 69.40% against `2p-graph-m-2`'s 66.40% in the 1,024-sim search on the rules of 2026-11-24 (p = 0.017); raw policy 52.1% against `2p-graph-m-1`'s; *best-2p* since 25 November (Marco)],
  ),
  caption: [Named models. Steps count every agent step behind the weights, parents included. *best-2p* and *best-4p* are roles that move to a better net; every new run plays best-2p (or best-4p) as its yardstick.],
) <tab:models>

== How to read this log

Sections are ideas, not dates. Each experiment is one block: a status chip (*done*, *running*, *queued*, *stopped* early, *todo* or *parked*); a metadata line (dates, whose idea, config, W&B runs, eval records); a summary; the question, setup, result and reading; and the command that reproduces it. Marco's ideas are credited to him; ideas from Claude (the assistant writing this log) that were never run are marked "(Claude's suggestion, not queued)".

/ Records: An 8-character hex id in backticks (`831eea84`) is the start of an eval record's id. Records live under `runs/<experiment>/<variant>/evals/<suite>/`, or `runs/_evals/<suite>/` for eval-only rows. `catanrl verify <id prefix or path>` replays a record's games and checks them; a record stored in several run directories needs the path (the critic fix's start row `60cd10b6` sits in all four arms).

/ Commands: From the repo root. `catanrl run <config>` runs an experiment's variants in dependency order, with their finals; `--only <glob>` picks variants. An eval-only row is one `catanrl eval` line, rebuilt from the record's agent specs.

/ W&B: Runs before 2026-10-17 were backfilled from `runs/*/metrics.jsonl` and the eval records; since then a live mirror (`catanrl.wandb_mirror`) logs every run whose config sets `meta.wandb.project`, and `tools/wandb_backfill.py` re-syncs a run directory. The record on disk is the source of truth. Runs log the usual PPO metrics, game length, seat win rates, throughput, the select curve and the critic's calibration (`critic/value_sum_*`, the seats' predicted win probabilities summed, which should match the share of games somebody wins). "Eval only" links are eval runs whose results are in the records; "no local mirror" links are computed from the config hash, with no local W&B directory confirming the sync.

== Setup

/ Engine: cppanatron, a C++20 port of Catanatron kept in lockstep parity with it: 2–6 players, maps of any shape. The encoder, action codec, threaded env, hand tracker and batched MCTS all live in C++, so training, search and deployment cannot drift apart. The network reads one float32 row per (game, seat), seat-relative and padded: `[global | players | tiles | nodes | edges | topology | action mask]`.

/ Observation levels: How much of the other seats' hidden state a row shows.
  - `private`: what the seat itself sees. The encoder zeroes the other seats' 15 hidden features (5 resource ratios, actual VPs, 5 dev-card counts, 4 playable flags). Those are exactly what a sampled world changes, so belief-averaging a `private` policy gives back its argmax.
  - `public`: in 2p both seats see every resource movement, so the opponent's exact hand is a card counter's knowledge: a `public` policy is fair in 2p without belief averaging.
  - `full`: adds the opponent's dev cards in hand. Played raw, it is unfair.

/ Agents: Each player is a spec string.
  - `POLICY:ckpt=<run>@<epoch>`: the raw network, argmax.
  - `BELIEF:ckpt=…:worlds=16`: the raw policy averaged over 16 worlds sampled from the hand tracker; the fair way to play a net that sees more than its seat.
  - `MCTS:ckpt=…:sims=N:dets=K`: a batched N-player PUCT search over K worlds sampled from the tracker at the root, with per-seat values backed up max#super[n] and exact chance nodes for dice, dev-card draws and steals. `oracle=true` searches the true game and is only a reference.
  - `F` is Catanatron's `ValueFunctionPlayer`; `R` plays uniformly random legal moves.
  - `<run>@eN` is the run's checkpoint at epoch N; `@best` is the one its select suite chose, `@latest` the last one saved.

/ The slot after an F: F (`enemies=next`) robs and blocks the seat after it. A 4p suite seats `lineup[(seat + r) mod 4]`, so slot 0 always moves right after the F in slot 3. A 4p table of the shape `[A, B, F, F]` needs both slot orders, or the two learner slots summed (diagnosis in @sec:hidden).

/ Rules:
  - `base-2p`: the BASE map, 15 VP, discard above 9 cards.
  - `base-2p-fr`: OpenHex's 1v1 rules, which are `base-2p` plus a friendly robber (tiles touching an opponent with at most 2 public VP are off limits) and balanced dice (a 36-card deck of dice pairs, with recent totals and 7 streaks damped). New 1v1 runs train on it.
  - `base-4p`: BASE under the standard rules, 10 VP, discard limit 7; also the engine's default.

/ Boards: Every number is on boards training never saw (`catanrl validate` checks).
  - `heldout-2p`: 2,500 boards (seed 67) in both seat orders, 5,000 games. `heldout-2p-fr` is the same seed and size on `base-2p-fr`.
  - `heldout-4p`: 1,000 boards (seed 68) in 4 rotations, 4,000 games.
  - `heldout-random-4p`: 1,000 blob-shaped boards of 15–30 tiles (seed 69) in 4 rotations. `heldout-mixed` mixes 2p and 3p BASE with 4p blobs.
  - The `hexagon` generator (training only) keeps the BASE shape with shuffled numbers and generated harbors.
  - Checkpoints are chosen every 50 epochs on separate `select-*` suites, so no held-out number picked its own checkpoint. `select-2p` is 200 boards (seed 123, 400 games); `select-2p-fr` is 500 boards on the same seed (1,000 games); `select-4p` is 800 games. `select-mixed` is 2, 3 and 4 players on BASE, 100 boards each in every seat rotation (900 games, seed 126).
  - The AlphaZero and critic-refit runs select on `select-2p`'s seed (123) in both seat orders: `select-2p-2k` is 2,000 boards (4,000 games), `select-2p-500` its first 500 boards (1,000 games).

/ Measurement: Intervals are Wilson 95%, printed small after the number: #box[94.96 #ci[94.3][95.5]]. pp means percentage points. In N-player games the number is slot 0's _score share_: a win counts 1 and a truncated game 1/N to every seat, so parity is 1/N. Agents that use information a player doesn't have (a raw `full` policy, an oracle search) are marked unfair.

/ Paired statistics: Rows played on the same game ids pair game by game: McNemar over the shared ids (`tools/search_probe.py --pair`), with Holm when a decision rests on two tests. 4p tables in both slot orders use a bootstrap over board × rotation pairs. Power figures are 80% power at a two-sided 5% level.

== v1, for reference

=== v1 reference rows #chip("done") <exp:v1-reference>
#meta(
  dates: "in v1 (catanrl), before v2",
  owner: "marco",
  wandb: (),
  records: (),
)
#tldr[v1's best 2p numbers, kept for history: its belief-averaged raw policy scored 89.65% against F, and its search beat that policy 51.1–58.1% depending on sims. v2 from scratch is 5 points higher against F.]

*Question.* What did v1's best 2p bot score, as a yardstick for v2?

*Setup.* v1's `graph-s`: DAgger from F, then MARL PPO, 73.7M steps. Numbers from the v1 report, never paired with v2's.

#lead[Result.]
#figure(
  btable(
    columns: (1fr, auto, auto, auto),
    align: (left, left, right, right),
    header: ([Agent], [Opponent], [Games], [Score]),
    [Raw policy, belief-averaged], [F], [2,000], [89.65 #ci[88.24][90.91]],
    [MCTS 256, determinized], [F], [1,000], [90.5 #ci[88.5][92.2]],
    [MCTS 1024 on the true game (unfair)], [F], [1,000], [92.7 #ci[90.9][94.2]],
    mid,
    [MCTS 256 / 1024 / 4096 sims], [Its belief-averaged raw policy], [1,000], [51.1 / 55.1 / 58.1],
  ),
  caption: [v1's reference rows, from the v1 report.],
)

*Reading.* Two more v1 results that later sections use:
- v1 never trained AlphaZero above 512 sims, and its frozen-teacher distillation of an 8 × 64-sim search (EX-1d) gave +1.3 vs F and 50.6% head to head, both null (@sec:az).
- v1 ran Canopy's PUCT recipe on a 55%-vs-F graph net and raised it to 70.5% raw vs F over 10 iterations, but never from a start above 90% (@sec:canopy).

#repro(```sh
# Not reproducible in this repo: numbers from the v1 report (github.com/mcrco/catanrl)
```)

#import "../macros.typ": *

= Search at play time <sec:search>

Marco's recipe puts the trained policy and critic inside a search, with hidden cards sampled from the hand tracker, for about another 5% head to head over the raw policy. Measured in 2p: 53–55% with PUCT and one sampled world, rising with sims up to 16,384, and 62.4% with 2,048-sim Gumbel search. In 4p the edge is about two points of share. Tree reuse and transpositions change nothing measurable.

*Agents* (@sec:front). Fair search rows use `dets=1`, one sampled world per search; `root=gumbel` uses Gumbel AlphaZero's root over `gumbel_m` candidate moves.

== Two players

=== MCTS on the true game vs F #chip("done") <exp:search-oracle-vs-F>
#meta(
  dates: "2026-10-14",
  config: "configs/experiments/puffer-graph2.yaml",
  wandb: (("puffer-graph2-full-2fdb6f44", "puffer-graph2/full"),),
  records: ("3fdae985", "609e0aa7"),
)
#tldr[An oracle search (it sees the hidden cards) scores 94.8% against F at 64 sims and 95.2% at 256, no better than the raw policy's 95.16%.]

*Question.* Does search raise the score against F?

*Setup.* `MCTS` with `oracle=true`, `dets=1` on `puffer-graph2/full@e3350`, against F on the first 250 boards of `heldout-2p` in both seat orders (500 games a row). Finals of the config's first version (`4a56469`), since dropped; the eval lines below replay them.

#lead[Result.]
#figure(
  btable(
    columns: (1fr, auto, auto, auto),
    align: (left, right, right, left),
    header: ([Agent], [Games], [Win % vs F], [Record]),
    [Raw `full` policy (reference, @sec:recipe)], [5,000], [95.16 #ci[94.53][95.72]], [`ff8528a4`],
    [MCTS, 64 sims, oracle], [500], [94.8 #ci[92.5][96.4]], [`3fdae985`],
    [MCTS, 256 sims, oracle], [500], [95.2 #ci[93.0][96.8]], [`609e0aa7`],
  ),
  caption: [Oracle search with `puffer-graph2/full@e3350` against F on `heldout-2p`.],
) <tab:search-oracle>

*Reading.* The rows overlap: against F this policy is at its ceiling, so later search rows play head to head against a raw policy.

#repro(```sh
# Finals dropped from puffer-graph2.yaml; the records' specs, defaults left out
catanrl eval "MCTS:ckpt=puffer-graph2/full@e3350:sims=64:dets=1:oracle=true" F \
  --suite heldout-2p --boards 250
catanrl eval "MCTS:ckpt=puffer-graph2/full@e3350:sims=256:dets=1:oracle=true" F \
  --suite heldout-2p --boards 250
```)

=== Search edge over the belief-averaged policy (`full` net) #chip("done") <exp:search-edge-2p-full>
#meta(
  dates: "2026-10-17 – 2026-10-18 01:31",
  owner: "marco",
  config: "configs/experiments/puffer-graph2.yaml",
  wandb: (("puffer-graph2-full-2fdb6f44", "puffer-graph2/full"),),
  records: ("04fd2c25", "2aaf2eb7"),
)
#tldr[Fair search beats the same network's belief-averaged policy 53.4% at 1,024 sims and 55.2% at 4,096: a point or two under v1's edge, over a stronger raw policy.]

*Question.* Does v2 get the \~5% head-to-head edge Marco's recipe claims?

*Setup.* `MCTS:sims=N:dets=1` against `BELIEF:worlds=16`, both `puffer-graph2/full@e3350`, on `heldout-2p`: 500 boards in both seat orders at 1,024 sims, 250 at 4,096. The run's last two finals, 128 games in flight.

#lead[Result.]
#figure(
  btable(
    columns: (auto, auto, auto, auto, auto),
    align: (right, right, right, right, left),
    header: ([Sims], [Games], [MCTS vs `BELIEF`], [v1, same pairing], [Record]),
    [256], [—], [—], [51.1], [—],
    [1,024], [1,000], [*53.4* #ci[50.3][56.5]], [55.1], [`04fd2c25`],
    [4,096], [500], [*55.2* #ci[50.8][59.5]], [58.1], [`2aaf2eb7`],
  ),
  caption: [MCTS against the same network's `BELIEF` policy on `heldout-2p`; v1 is its own network against its own belief-averaged policy (1,000 games each).],
) <tab:search-edge-full>

At 1,024 sims the searcher wins 55.0% from the first seat and 51.8% from the second.

*Reading.* The edge grows with sims. Its cost, 11.5 GPU hours for 1,500 games, is what parks AlphaZero at these sim counts (@sec:az).

#repro(```sh
# Trains (8 h), then plays every final
catanrl run configs/experiments/puffer-graph2.yaml --only full
# The two search finals alone:
catanrl eval "MCTS:ckpt=puffer-graph2/full@e3350:sims=1024:dets=1" \
  "BELIEF:ckpt=puffer-graph2/full@e3350:worlds=16" --suite heldout-2p --boards 500
catanrl eval "MCTS:ckpt=puffer-graph2/full@e3350:sims=4096:dets=1" \
  "BELIEF:ckpt=puffer-graph2/full@e3350:worlds=16" --suite heldout-2p --boards 250
```)

=== Search edge over the raw `public` policy #chip("done") <exp:search-edge-2p-public>
#meta(
  dates: "2026-10-19 02:07–07:10",
  config: "configs/experiments/puffer-graph2.yaml",
  wandb: (("puffer-graph2-public-3ec072be", "puffer-graph2/public"),),
  records: ("72819d1a", "0ef1b81e"),
)
#tldr[The same search over the fair `public` network beats its raw policy 54.9% at 1,024 sims and 55.2% at 4,096: the `full` network's edge, in under half the GPU time.]

*Question.* Does the edge hold for the network we would serve raw?

*Setup.* `puffer-graph2/public@e3600`, the `full` recipe and budget at the `public` level (@sec:recipe). `MCTS:sims=N:dets=1` against `POLICY` of the same checkpoint on the `full` rows' boards, 256 games in flight.

#lead[Result.]
#figure(
  btable(
    columns: (auto, auto, auto, auto, auto),
    align: (right, right, right, right, left),
    header: ([Sims], [Games], [MCTS vs raw policy], [Wall time], [Record]),
    [1,024], [1,000], [*54.9* #ci[51.8][58.0]], [1.5 h], [`72819d1a`],
    [4,096], [500], [*55.2* #ci[50.8][59.5]], [3.6 h], [`0ef1b81e`],
  ),
  caption: [MCTS with `puffer-graph2/public@e3600` against its own raw policy on `heldout-2p`.],
) <tab:search-edge-public>

At 1,024 sims the searcher wins 60.6% in seat 0 and 49.2% in seat 1, the raw policy 50.8% and 39.4%: seat 0 wins about 56% whoever sits there.

*Reading.* The 1,500 games took 5.0 h against the `full` rows' 11.5 h: the opponent is one forward pass instead of sixteen, with twice the games in flight.

#repro(```sh
# Trains (8 h), then plays every final
catanrl run configs/experiments/puffer-graph2.yaml --only public
# The two search finals alone:
catanrl eval "MCTS:ckpt=puffer-graph2/public@e3600:sims=1024:dets=1" \
  "POLICY:ckpt=puffer-graph2/public@e3600" --suite heldout-2p --boards 500
catanrl eval "MCTS:ckpt=puffer-graph2/public@e3600:sims=4096:dets=1" \
  "POLICY:ckpt=puffer-graph2/public@e3600" --suite heldout-2p --boards 250
```)

=== Gumbel search at 2,048 sims vs the raw policy #chip("done") <exp:search-gumbel-edge-2p>
#meta(
  dates: "2026-10-21 18:56–22:50",
  config: "configs/experiments/gumbel-edge-2p.yaml",
  wandb: (("gumbel-edge-2p-main-efda50ac", "gumbel-edge-2p, eval only"),),
  records: ("831eea84",),
)
#tldr[The `public` network in a 2,048-sim Gumbel search wins 62.4% of 1,000 games against its own raw policy, far above PUCT (54.9 and 55.2, @exp:search-edge-2p-public): the strongest 2p player we have, and the baseline for every later search-harness row.]

*Question.* AlphaZero's 2,048-sim targets made the raw policy worse (@exp:az-2p-2048); are the moves behind them good?

*Setup.* `MCTS:ckpt=puffer-graph2/public@e3600:sims=2048:dets=1:root=gumbel:gumbel_m=16`, the search AlphaZero trained on, against `POLICY` of the same checkpoint on the first 500 boards of `heldout-2p` in both seat orders.

*Result.* The search wins *62.4%* #ci[59.4][65.3] (`831eea84`).

*Reading.* Yes: the search had plenty to teach, yet the raw policy got worse learning it (@sec:az). These games became the search harness, Marco's rule for judging a new network: put it in the same search against the same raw start and pair it game by game with `831eea84` (McNemar, `tools/search_probe.py --pair`). AlphaZero (@sec:az), the critic refit (@sec:critic) and Canopy (@sec:canopy) are judged this way.

#repro(```sh
catanrl run configs/experiments/gumbel-edge-2p.yaml
```)

=== Gumbel root on the search-trained net #chip("done") <exp:search-gumbel-az>
#meta(
  dates: "2026-11-21 04:14–23:39",
  owner: "Marco (from a list of recommendations by another model, which Marco passed on)",
  wandb: (("az-2p-graph-m-uniform-main-a2ac6eca", "az-2p-graph-m-uniform (the net's training run)"),),
  records: ("0959d391", "0e14c16e", "af97f759", "0d49a45d"),
)
#tldr[`2p-graph-m-2` with a Gumbel root instead of PUCT, everything else as deployed: *71.80%* at 1,024 sims against fr3's fair raw bot, +4.80 pp on the PUCT row on the same 2,000 games (p = 0.0001). At 4,096 sims the gain is gone: *70.85%* against PUCT's 70.75% (p = 0.97). A Gumbel root helps a small budget and does nothing for the deployed one, so OpenHex keeps PUCT.]

*Question.* The Gumbel root beat PUCT by 7 pp on a PPO net in the plain search (@exp:search-gumbel-edge-2p). Does it still, on a net trained on PUCT searches and with tree reuse and transpositions?

*Setup.* `az-2p-graph-m-uniform/main@e900` in the deployed search with `root=gumbel:gumbel_m=16` (sequential halving over the 16 best moves by prior plus Gumbel noise; below the root the search is unchanged), at 1,024 and at 4,096 sims, against `BELIEF:ckpt=ppo-2p-fr3/full@e4350:worlds=16` on the lineage's 2,000 games (`heldout-2p-fr`, first 1,000 boards × 2 seats). Paired game by game with the PUCT rows of @exp:az-graph-m. With reuse the kept subtree does not count towards the budget, for either root. Power: a paired gap is detectable from about 2.7 pp.

#lead[Result.]
#figure(
  btable(
    columns: (auto, auto, auto, auto, auto, auto),
    align: (left, right, right, right, right, left),
    header: ([Root], [Sims], [Score], [Gumbel minus PUCT at these sims], [Wall time], [Record]),
    [Gumbel], [1,024], [*71.80* #ci[69.8][73.7]], [+4.80 pp (352 vs 256; p = 0.0001)], [3.9 h], [`0959d391`],
    [PUCT], [1,024], [67.00 #ci[64.9][69.0]], [], [3.8 h], [`af97f759`],
    [Gumbel], [4,096], [70.85 #ci[68.8][72.8]], [+0.10 pp (310 vs 308; p = 0.97)], [15.1 h], [`0e14c16e`],
    [PUCT], [4,096], [70.75 #ci[68.7][72.7]], [], [15.2 h], [`0d49a45d`],
  ),
  caption: [`2p-graph-m-2` in the deployed search against fr3's fair raw bot, 2,000 games a row. In brackets: games won only by the Gumbel row against games won only by the PUCT row. Exact McNemar.],
) <tab:search-gumbel-az>
- *At 1,024 sims the Gumbel root is worth about a 4× budget.* 1,436 wins (73.6% first seat, 70.0% second) in the same wall time as PUCT at 1,024, and level with PUCT at 4,096 (+1.05 pp; 293 vs 272; p = 0.40).
- *At 4,096 sims it is worth nothing.* Gumbel does not gain from the larger budget (70.85% against its own 71.80% at 1,024; 257 vs 276; p = 0.44), while PUCT gains 3.75 pp and catches up.
- *Reading.* Sequential halving gives every one of the 16 candidates a fair share, which rescues good moves a small PUCT budget starves. With more simulations PUCT reaches those moves on its own. OpenHex's search runs up to 131,072 sims a move, so its root stays PUCT.
- *Where it would pay:* a bot with a small budget (a weak machine, a tight clock), and evals at 1,024 sims.
- *Not tried:* other `gumbel_m`; Gumbel roots in self-play (the 2,048-sim Gumbel run made the raw policy worse, @exp:az-2p-2048).

#repro(```sh
catanrl eval --suite heldout-2p-fr --boards 1000 --device cuda --threads 12 --num-envs 256 --infer-rows 512 \
  "MCTS:ckpt=az-2p-graph-m-uniform/main@e900#73249d10e959:sims=1024:dets=1:root=gumbel:gumbel_m=16:pending=64:reuse=true:transpositions=true:kernels=fused" \
  "BELIEF:ckpt=ppo-2p-fr3/full@e4350#43eca7ffdd41:worlds=16"
E=runs/az-2p-graph-m-uniform/main/evals/heldout-2p-fr
python tools/search_probe.py --pair $E/0959d3913d7f095e.json $E/af97f7595f82b53d.json
python tools/search_probe.py --pair $E/0959d3913d7f095e.json $E/0d49a45d48520aaa.json
# 4,096 sims: sims=4096 in the spec, --num-envs 64 (256 does not fit in RAM)
python tools/search_probe.py --pair $E/0e14c16e0163c3c8.json $E/0d49a45d48520aaa.json
```)

=== Search depth vs strength across training #chip("parked") <exp:search-depth-2p>
#meta(
  dates: "2026-10-29 00:47 – 11-03 06:46; paused",
  owner: "marco",
  config: "configs/experiments/search-depth-2p.yaml",
  wandb: (("search-depth-2p-s64-b23bbbaf", "s64"), ("search-depth-2p-s128-1cd135fb", "s128"), ("search-depth-2p-s256-28bd5783", "s256"), ("search-depth-2p-s1024-2bb0e327", "s1024"), ("search-depth-2p-s4096-510e46c4", "s4096"), ("search-depth-2p-s16384-152f0cab", "s16384")),
  records: ("be98751d", "2672eaad", "101296e4", "13061034", "d7fc0e57", "9004b0ac", "19048e65", "ad2a43f4", "76c3fbed", "8269c07b", "032c4368", "83b507c8", "ec991f87", "1cee7f01", "49254c47", "ce9f6daf", "13ed5ff1", "25c4c060", "e26edabf", "c91e1186", "ce60e974", "f44b638f", "1055bdc2", "d653b342", "812040d1", "e07a8a98", "1f623400", "4fae3019"),
)
#tldr[More search helps every checkpoint and has not leveled off: each 4× in sims from 256 up adds 3–7 points, including 4,096 → 16,384 (final net 57.0 → 60.5%, e500 71.1 → 75.8%, e150 76.4 → 80.7%). The weaker the net, the more search adds: at 4,096 sims e50's search wins 82.0%, the final net's 57.0%. Paused on 3 November (Marco) for the 2v2 trading test and the transformer, with the e1500 and e50 cells at 16,384 sims still to play.]

*Question.* Does more search keep making a network stronger, and does that change as it trains (Marco)?

#lead[Setup.]
/ Network: `discount-2p/g1-s42`, puffer-graph2's recipe from scratch on `base-2p-fr`, $gamma = 1$, `full` level (@exp:recipe-discount). Five checkpoints about 3× apart in epochs.
/ Searcher: `MCTS:sims=N:dets=1:kernels=fused`, on the deployed bot's fused CUDA kernels: identical outputs, about 1.7× faster.
/ Raw policy: `BELIEF:worlds=16` of the same checkpoint.
/ Games: The first 500 boards of `heldout-2p-fr` in both seat orders, 1,000 games a cell (±3.1 points). Every cell plays the same games, so any two cells pair by game id.

#lead[Cost.]
- Before launch: about 82 searcher decisions a game, each a full search. A leaf costs about 16 µs of network on the fused kernels in 512-row batches (29 µs in plain PyTorch), 21 µs in 96-row batches, plus 4–9 µs of tree work.
- A 16,384-sim tree holds about 95~MB, so that cell keeps about 80 searches (160 games) in flight. Variants run by sims; each plays the last checkpoint first, then the middle one.
- The \~65 h launch estimate was 2× too low. Strict determinism pads every forward to the full batch, so a cell's tail of a few long games costs a full batch per move. And e50 plays very long games (112 turns on average at 1,024 sims, six of 1,000 cut at 500 turns), so its cells take 3–3.5× the others.
- Wall time per checkpoint: 1.1 h at 1,024 sims (e50: 3.8 h), 4.1–4.3 h at 4,096 (e50: 8.8 h), 16.3–16.5 h at 16,384 (e3786, e500) with 160 games in flight, 17.9 h for e150 with 96.

*Stopped, resumed, paused.* 15 minutes into the e150 cell at 16,384 sims, the OOM killer ended the eval at 16.6~GB with 160 games in flight (less free memory than at launch, swap full). The resume (2 November, 96 games in flight) finished e150 in 17.9 h, then was paused at the start of e1500 for the 2v2 trading test and the transformer (Marco). Still to play at 16,384: e1500 (about 18 h) and e50 (two days or more). Resuming skips finished cells, but must run on the same code: records from different code do not pair.

#lead[Result.]
#figure(
  btable(
    columns: (auto, auto, auto, auto, auto, auto, auto, auto),
    align: (left, right, right, right, right, right, right, right),
    header: ([Checkpoint], [vs F], [64], [128], [256], [1,024], [4,096], [16,384]),
    [e50], [47], [57.5], [61.3], [66.4], [75.7], [*82.0*], [—],
    [e150], [80], [55.6], [60.2], [62.7], [71.0], [76.4], [*80.7*],
    [e500], [92], [56.2], [57.4], [60.0], [64.4], [71.1], [*75.8*],
    [e1500], [95], [51.9], [53.1], [56.9], [60.7], [*65.0*], [—],
    [e3786], [98.5], [48.4], [49.0], [50.7], [53.9], [57.0], [*60.5*],
  ),
  caption: [MCTS win rate (%) by sims against the same checkpoint's raw policy on `heldout-2p-fr`, 1,000 games a cell. "vs F": the raw policy on the select suite in training. "—": not yet played (sweep paused).],
) <tab:search-depth>

#figure(
  image("../figures/search-depth.png", width: 92%),
  caption: [The same cells with 95% Wilson intervals; darker is later in training.],
) <fig:search-depth>

#figure(
  btable(
    columns: (auto, auto, auto, auto, auto),
    align: (left, right, right, right, right),
    header: ([Checkpoint], [64 → 1,024], [256 → 1,024], [1,024 → 4,096], [4,096 → 16,384]),
    [e50], [+18.1 #sub[(p = 8e-24)]], [+9.2 #sub[(p = 2e-7)]], [+6.4 #sub[(p = 7e-5)]], [—],
    [e150], [+15.4 #sub[(p = 3e-20)]], [+8.3 #sub[(p = 2e-7)]], [+5.4 #sub[(p = 7e-4)]], [+4.3 #sub[(p = 0.002)]],
    [e500], [+8.2 #sub[(p = 3e-6)]], [+4.4 #sub[(p = 0.003)]], [+6.7 #sub[(p = 3e-5)]], [+4.7 #sub[(p = 0.003)]],
    [e1500], [+8.8 #sub[(p = 3e-8)]], [+3.8 #sub[(p = 0.007)]], [+4.3 #sub[(p = 0.005)]], [—],
    [e3786], [+5.5 #sub[(p = 5e-5)]], [+3.2 #sub[(p = 0.007)]], [+3.1 #sub[(p = 0.02)]], [+3.5 #sub[(p = 0.01)]],
  ),
  caption: [Win-rate gain in points from more sims, paired on the same games (McNemar, `tools/search_probe.py --pair`). "—": not yet played.],
) <tab:search-depth-paired>

#lead[Reading.]
- Every 4× step from 256 sims up is significant paired for every checkpoint. The final net's steps are nearly constant, so its gain grows about linearly in log sims, with no ceiling in sight.
- The earlier rows, which barely moved from 1,024 to 4,096 sims (@exp:search-edge-2p-full, @exp:search-edge-2p-public), were not a ceiling: they moved about as much as these steps, within their own noise.
- The gain shrinks as the network trains, consistent with search fixing mistakes a weaker policy and critic make more often. Each checkpoint plays its own raw policy, so a column compares gains, not strength.
- One sampled world costs something at small budgets: at 64 sims the final net's search only matches its raw policy (48.4 #ci[45.3][51.5]).

#repro(```sh
catanrl run configs/experiments/search-depth-2p.yaml     # Six variants (s64 ... s16384), five finals each
# One cell alone:
catanrl eval "MCTS:ckpt=discount-2p/g1-s42@e3786#aa8868d9c6da:sims=1024:dets=1:kernels=fused" \
  "BELIEF:ckpt=discount-2p/g1-s42@e3786#aa8868d9c6da:worlds=16" --suite heldout-2p-fr --boards 500
```)

== Four players

=== 4p search vs three raw copies #chip("done") <exp:search-4p>
#meta(
  dates: "2026-10-18 16:33–17:45 (400 games); 2026-10-19 07:38–10:15 (2,000 games)",
  config: "configs/experiments/search-4p.yaml, configs/experiments/search-4p-2000.yaml",
  wandb: (("search-4p-main-19fbd48a", "search-4p, eval only"), ("search-4p-2000-main-ec69fe1d", "search-4p-2000, eval only")),
  records: ("90a1f06c", "657b314d"),
)
#tldr[MCTS at 1,024 sims with one world takes a 26.9% share against three copies of its own raw policy (parity 25) over 2,000 games: two points, 8% relative (7–10% in 2p). It leads at every seat, but the interval just touches parity (p = 0.053).]

*Question.* Does the search edge carry over to 4p?

*Setup.* `MCTS:sims=1024:dets=1` on the critic-fix net `ppo-4p-critic-fix/lambda-critic-g1@e100` (undiscounted per-seat values summing to one; raw policy level with `ppo-4p`, @sec:recipe), against three copies of its raw policy on `heldout-4p`: 100 boards × 4 rotations (71 min), then 500 × 4 (2.6 h at 512 in flight, 4.7 s a game).

#lead[Result.]
#figure(
  btable(
    columns: (auto, auto, auto, 1fr, auto),
    align: (left, right, right, left, left),
    header: ([Boards × rotations], [Games], [Searcher's share], [Raw copies' shares], [Record]),
    [100 × 4], [400], [27.0 #ci[22.9][31.6]], [24.3 (mean)], [`90a1f06c`],
    [500 × 4], [2,000], [*26.9* #ci[25.0][28.9]], [25.2 / 22.7 / 25.3 (24.4 pooled)], [`657b314d`],
  ),
  caption: [MCTS at 1,024 sims, one world, against three copies of its own raw policy on `heldout-4p`: share of wins, parity 25.],
) <tab:search-4p>

The searcher won 538 of 2,000 games (p = 0.053 against 25%, the record's test). The first 100 boards replay the 400-game record exactly; the other 1,600 games alone give 26.9. It beats the raw copies' mean at every seat: +3.4, +2.1, +3.3 and +1.3 in seats 0–3. Seat 0 wins 27.9% of all games against seat 2's 23.1%, a small first-seat advantage (no F at the table).

*Reading.* Real but small at 1,024 sims and one world, and far from paying for its cost: each searcher decision is 1,024 forwards.

#repro(```sh
catanrl run configs/experiments/search-4p.yaml
catanrl run configs/experiments/search-4p-2000.yaml
```)

== Search options

=== Tree reuse, transpositions and leaf dedup #chip("done") <exp:search-reuse-dedup>
#meta(
  dates: "2026-10-20 04:24–14:33",
  owner: "marco",
  config: "configs/experiments/mcts-reuse-2p.yaml, configs/experiments/mcts-reuse-4p-both.yaml, configs/experiments/mcts-reuse-4p.yaml",
  wandb: (("mcts-reuse-2p-main-b166466f", "mcts-reuse-2p, eval only"), ("mcts-reuse-4p-both-main-c3008253", "mcts-reuse-4p-both, eval only"), ("mcts-reuse-4p-main-c5f75bb4", "mcts-reuse-4p, eval only")),
  records: ("aca296e2", "6601df9a", "6010fedf", "72819d1a", "90a1f06c", "12f704f2", "1b01f4ac"),
)
#tldr[Marco asked for tree reuse and leaf dedup for the deployed bot. Both options are correct and neither helps nor hurts measurably at 1,024 sims and one world: every paired row leans one to four points negative, none significantly.]

*Question.* Do tree reuse or transpositions make the same search budget stronger?

#lead[Setup.]
/ `reuse=true`: Keeps a seat's search across its decisions, re-rooting when the game advanced by exactly its own action; retained visits get a fresh simulation budget on top. About half a seat's decisions re-root in 2p and a third in 4p.
/ `transpositions=true`: A transposition table per world, so positions reached by different build, buy or discard orders share a node. The discard chain after a 7 goes from a tree of 86 nodes to a lattice of at most 50; a search holds from a handful to over a hundred such links. Same sim count, deeper search.
/ Leaf dedup: Evaluates byte-identical rows once (bitwise neutral, so it has no key). Forwarded rows fall to 46–91% of the total.

Both options are keyed only when set, so stored records rebuild unchanged. Each row replays a stored search table's games and pairs with it by game id.

#lead[Result.]
#figure(
  btable(
    columns: (1fr, auto, auto, auto, auto, auto, auto),
    align: (left, right, right, right, right, right, right),
    header: ([Options], [Games], [With], [Stored], [Paired], [Won only], [p]),
    [2p, both \ #sub[`aca296e2` vs `72819d1a`]], [200], [58.5 #ci[51.6][65.1]], [59.5], [−1.0 pp], [7 / 9], [0.80],
    [4p, both \ #sub[`6601df9a` vs `90a1f06c`]], [200], [25.0 #ci[19.5][31.4]], [28.5], [−3.5 pp], [8 / 15], [0.21],
    [4p, reuse only \ #sub[`6010fedf` vs `90a1f06c`]], [400], [25.3 #ci[21.2][29.7]], [27.0], [−1.75 pp], [9 / 16], [0.23],
  ),
  caption: [MCTS at 1,024 sims, one world, with the options vs the stored row without, same games. 2p: win rate vs the raw `public` policy; 4p: share vs three raw critic-fix copies. "Won only": games won with / without the options only.],
) <tab:search-reuse>

Two engine bugs surfaced and are fixed. Re-rooting treated a steal with one possible card in the sampled world as deterministic, crashing both 4p rows (engine `b596130`, with a regression test). With both options on, the new root counted a child shared by several root actions once per action (`e9f12af`; a no-op without transpositions, so the reuse-only row is untouched). The two superseded records from before `e9f12af` read the same: `12f704f2` (2p) 58.5 against 59.5; `1b01f4ac` (4p, both options, after the crash fix) 25.0 against 28.5, −3.5 pp, 7 against 14, p = 0.19, with 6 of 200 games changed in the rerun.

*Reading.* The options change the shape of the search (a reused root starts with 2–3× the nodes; the discard chain is a lattice), not the decision at 1,024 sims. The open strength question is equal share at half the sims (not run). In self-play they save nothing either (@exp:az-cost): the tree survives 43% (2p) to 53% (4p) of moves, but `advance` resets the budget and transpositions restart the new root's shared children, so they fight reuse. The deployed bot can take them or leave them (@exp:deploy-reuse-bridge).

#repro(```sh
catanrl run configs/experiments/mcts-reuse-2p.yaml
catanrl run configs/experiments/mcts-reuse-4p-both.yaml
catanrl run configs/experiments/mcts-reuse-4p.yaml
# Pair a new row with its stored row on the shared games, e.g.
uv run python tools/search_probe.py --pair aca296e23ff93a67 72819d1a1a072278
```)

=== The most likely worlds instead of sampled ones #chip("done") <exp:search-likely-worlds>
#meta(
  dates: "2026-11-21 14:10 – 2026-11-22 07:12",
  owner: "marco",
  config: "src/catanrl/agents/spec.py, src/catanrl/search/pool.py, engine v2 at 2036ca2",
  wandb: (("az-2p-graph-m-uniform-main-a2ac6eca", "az-2p-graph-m-uniform (the net's training run)"),),
  records: ("dbbf084c", "af97f759", "cfba6927"),
)
#tldr[A search with `dets=N:world_choice=likely` takes the N most likely hands the opponent can hold, each with its exact probability, and spends its simulations on them in that proportion. Built, tested and in main. The top 8 hands cover 97% of the probability on average, where 8 sampled draws land on only 3.3 to 4.9 distinct hands. At 1,024 sims it does not help. Eight likely worlds score *63.60%*, level with eight sampled worlds (64.75%; −1.15 pp, p = 0.22), and both lose to one sampled world (67.00%; p = 0.0009 and p = 0.03) on the same 2,000 games: splitting the budget over several trees costs more than the better picture of the opponent's hand returns. Not measured at larger budgets.]

*Idea (Marco).* A search with `dets=N` draws N hidden worlds at random and pools their trees. With 8 or 16 draws that is a noisy picture of what the opponent holds. Take the N most likely worlds instead and weight each by its probability.

*What a world is.* In 1v1 the only hidden cards are the opponent's unplayed development cards. A world is one hand they could hold (and which of those cards they bought this turn). Its probability is the share of deals of the unseen cards that give that hand, among the deals that fit what is known of their victory point cards. The order of the deck is not part of a world: a development card bought inside the search is a chance node with that world's odds (as before).

*As built* (`world_choice=likely`; the default `sample` is unchanged, and so are all stored keys):
- *List.* `likely_worlds` lists every hand with its exact probability, most likely first, ties in a fixed order. It takes 1 to 3 µs.
- *Keep.* The first N, renormalised. With fewer than N hands the search covers all of them exactly. The worlds do not depend on the seed.
- *Weight.* Simulations go to the worlds in proportion to their probabilities, interleaved, so a search cut short by its deadline is still in proportion. Root visits are pooled as for sampled worlds. A Gumbel root averages the worlds' priors and values by the same weights.
- *Reuse.* A kept tree keeps its worlds and weights. Reuse only carries over the searcher's own moves with nothing drawn or revealed, and those leave the opponent's hand as it was.
- *Limits.* More than 65,536 possible deals (three or more players with unknown resource cards) is refused with an error. `oracle=true` with it is refused.

#lead[What the top 8 cover.]
#figure(
  btable(
    columns: (auto, auto, auto),
    align: (left, right, right),
    header: ([Opponent's hidden development cards], [Possible hands], [Probability in the top 8]),
    [0], [1], [100%],
    [1], [5], [100%],
    [2], [13–15], [88–94%],
    [3, or one bought this turn], [24–25], [74–80%],
    [4], [8–45], [57–100%],
    [5], [18–35], [51–80%],
  ),
  caption: [The hands `likely_worlds` lists on the engine tests' 2p positions. Fewer hands at 4 and 5 cards are positions where most kinds are already seen.],
) <tab:search-likely-worlds>
- *Coverage.* Over random 2p positions the top 8 hold 97% of the probability with at least one hidden card (6.7 hands on average) and 83% with at least three (17.1 hands, 45 at most).
- *Sampling wastes draws.* 8 sampled draws give 3.3 distinct hands on average on the first set and 4.9 on the second: the likely hands repeat, and which rare hand gets a tree is luck.
- *Checks.* On the engine's test positions the listed probabilities match 20,000 to 60,000 draws of the sampler per position, with the same support. Each world's share of the simulations follows its weight at a full and at a cut budget. Sampled searches are bit for bit as before. The engine's tests also pass under the thread and address sanitizers.
- *One cost seen.* A world with a tiny weight may never search the move that is played, and then the tree is not reused. With a toy evaluator on 60 positions at 1,024 sims, PUCT root: 5 of 35 reuses refused, against 1 of 35 with sampled worlds.

*Strength.* `2p-graph-m-2` in the deployed search with `dets=8:world_choice=likely` at 1,024 sims against fr3's fair raw bot, on the lineage's 2,000 games, paired with the `dets=1` row of @exp:az-graph-m. Power: a paired gap is detectable from about 2.7 pp.

#figure(
  btable(
    columns: (auto, auto, auto, auto, auto, auto),
    align: (left, right, right, left, right, left),
    header: ([Worlds], [Score], [First / second seat], [Minus the one-world row], [Wall time], [Record]),
    [8 most likely, by probability], [63.60 #ci[61.5][65.7]], [66.3 / 60.9], [−3.40 pp (170 vs 238; p = 0.0009)], [3.8 h], [`dbbf084c`],
    [1 sampled (`dets=1`)], [*67.00* #ci[64.9][69.0]], [70.2 / 63.8], [], [3.8 h], [`af97f759`],
    [8 sampled (`dets=8`)], [64.75 #ci[62.6][66.8]], [65.8 / 63.7], [−2.25 pp (173 vs 218; p = 0.03)], [3.7 h], [`cfba6927`],
  ),
  caption: [`2p-graph-m-2` at 1,024 sims against fr3's fair raw bot, 2,000 games a row. In brackets: games won only by this row against games won only by the one-world row. Exact McNemar.],
) <tab:search-likely-worlds-strength>
- *Likely against sampled, both at `dets=8`: no detectable difference.* −1.15 pp for the likely worlds (149 games won only by them, 172 only by the sampled ones; p = 0.22). The idea itself is not confirmed at this budget.
- *More than one world costs strength at 1,024 sims.* Eight sampled worlds lose 2.25 pp to one, eight likely worlds 3.40 pp, the likely ones from both seats.
- *Reading.* The 1,024 simulations are split over the worlds' trees, so each tree is shallower, and depth is worth a lot here (+3.75 pp from 1,024 to 4,096 sims, @exp:az-graph-m). Seeing the opponent's true hand was worth 0.5 pp to the raw policy (@exp:hidden-h2h-2p). Eight sampled draws land on 3 to 5 distinct hands and so keep deeper trees than eight likely ones, which fits their smaller loss.
- *Not known:* large budgets. At OpenHex's up to 131,072 sims a move an eighth of the budget is still a deep tree, so the trade may turn there. A 4,096-sim row takes about 15 h. The deployed search stays at one sampled world.

*Not done:* equal simulations per world with a weighted vote; `world_choice` in the trainers' configs.

#repro(```sh
pytest tests/test_likely_worlds.py tests/test_agent_spec.py -q
catanrl eval --suite heldout-2p-fr --boards 1000 --device cuda --threads 12 --num-envs 256 --infer-rows 512 \
  "MCTS:ckpt=az-2p-graph-m-uniform/main@e900#73249d10e959:sims=1024:dets=8:world_choice=likely:pending=64:reuse=true:transpositions=true:kernels=fused" \
  "BELIEF:ckpt=ppo-2p-fr3/full@e4350#43eca7ffdd41:worlds=16"
E=runs/az-2p-graph-m-uniform/main/evals/heldout-2p-fr
python tools/search_probe.py --pair $E/dbbf084c51cbbd06.json $E/af97f7595f82b53d.json
# the sampled control: the same spec without world_choice=likely
python tools/search_probe.py --pair $E/dbbf084c51cbbd06.json $E/cfba69278af79d33.json
python tools/search_probe.py --pair $E/cfba69278af79d33.json $E/af97f7595f82b53d.json
```)

=== Two search groups in the evals' search agent #chip("done") <exp:search-eval-groups>
#meta(
  dates: "2026-11-24",
  owner: "Marco (\"we should definitely speed up the mcts evals\")",
  config: "MCTS spec parameter groups (branch wt/eval-groups, not merged)",
  wandb: (),
  records: (),
)
#tldr[Marco asked whether the evals keep the GPU busy, for example by letting one set of games search while another set's positions are on the card. During the continued run's row the card was 62% busy. Built as `groups=2` for the search agent, as self-play already does: the same games, but *0.94× the games a minute* (7.40 against 7.91). Not merged. The measurement shows where an eval's time goes: 72% waiting for the card, 16% hashing rows in Python to skip repeats, 10% in the engine.]

*Question.* Does splitting an eval's searches into two groups that alternate on the GPU make the row faster?

*Setup.* The standard row's two agents (`2p-graph-m-2` in the 1,024-sim search against fr3's fair raw bot), 64 held-out games with all 64 in flight, strict determinism, 12 threads, `groups=1` then `groups=2` in separate processes on an otherwise idle GPU. With two groups the agent's Python-side skipping of repeated rows is off (it needs the whole batch at once).

#lead[Result.]
#figure(
  btable(
    columns: (1fr, auto, auto),
    align: (left, right, right),
    header: ([], [One group], [Two groups]),
    [Games a minute], [*7.91*], [7.40],
    [Positions searched a second], [12,181], [11,392],
    [Positions sent to the GPU a second], [10,600], [11,392],
    [Share sent to the GPU], [87.0%], [100%],
    [Waiting for the GPU], [352 s (72.5%)], [448 s (86.2%)],
    [Hashing rows to skip repeats], [77 s (15.8%)], [0 s],
    [Engine (collect, apply)], [49 s (10.0%)], [59 s (11.4%)],
    [The opponent's moves], [6 s (1.2%)], [6 s (1.1%)],
    [The search's score], [0.719], [0.719],
  ),
  caption: [64 games of the standard row with one and two search groups. Both arms played the same games (the same digest over every game's rows).],
) <tab:search-eval-groups>
- *Slower.* Two groups send 15% more positions to the card and wait 27% longer for it. The overlap buys nothing here: the wait for the card is the bottleneck, not the engine's share between forwards.
- *The Python hashing is expensive.* It skips 13% of the positions and costs 16% of the time. The engine's cache (@exp:az-eval-cache) does the same skipping in C++.
- *Evals forward far fewer positions a second than self-play:* 10,600 here on the full-precision kernels against 38,000 in self-play on the half-precision ones (different batch sizes, so not a clean comparison).

*Next.* The two levers this pointed to (Claude's suggestions, approved by Marco): the engine's cache in place of the Python hashing, and the half-precision kernels in evals. Built and measured in @exp:search-eval-speed: 2.1×. With both in, two groups do pay at 256 games in flight (1.22×; @exp:search-eval-pipeline).

#repro(```sh
# in the wt/eval-groups worktree
python tools/eval_groups_check.py --json OUT.json
```)

=== Faster eval rows: the engine's cache and half-precision kernels in the search agent #chip("done") <exp:search-eval-speed>
#meta(
  dates: "2026-11-24 – 2026-11-25",
  owner: "Marco (\"i want the speed levers\"; the two levers were Claude's suggestions in the block above)",
  config: "MCTS spec kernels=fused16; CATANRL_EVAL_CACHE_MB (256 by default, 0 for the old path); main at 850b408",
  wandb: (),
  records: ("00823d23", "e0d783da"),
)
#tldr[Two changes to the evals' search agent. It now skips repeated positions with the engine's cache (@exp:az-eval-cache) in place of hashing rows in Python, and it can run the half-precision kernels self-play uses (`kernels=fused16`). Together a standard row is *2.1× as fast*: 18.4 games a minute against 8.7, so 2,000 games take 1.8 h in place of 3.8 h. The cache plays identical games. Half precision is a slightly different agent with its own record ids: on `2p-graph-m-3` and the same 2,000 games it scores 70.10% against 69.40% in full precision (p = 0.42, no detectable difference). The standard row uses `kernels=fused16` from now on (Marco, 2026-11-25); its baseline is `2p-graph-m-3`'s row `00823d23`.]

*Question.* How much faster is an eval row with each lever, and does either change the play?

#lead[What changed.]
- *Engine cache in the agent.* One cache per agent model (256 MB, 207,124 `graph-m` positions), emptied when the model changes. It is not part of a spec or a record id: stored records keep theirs. `CATANRL_EVAL_CACHE_MB=0` gives the Python path back. The default applies to every search agent, the deployed bots' too (Marco: fine).
- *`kernels=fused16`* is a value of the search spec with its own ids; specs with `kernels=fused` or none keep theirs (tested on 80 stored records).
- *Why half precision was not allowed before.* A forward whose halves overflow was evaluated again in float32 as a whole chunk, so a position's answer depended on what shared its chunk. In strict mode the agent now halves a flagged chunk until each overflowing position is alone; only those take the float32 answer.
- *A check before the first search.* Half and float32 values are compared on up to 64 positions and the agent refuses a difference above 0.01 (measured: 0.0015 at most).

#lead[Timing] (2026-11-25, an idle GPU; `2p-graph-m-2` in the 1,024-sim search against fr3's fair raw bot, held-out games, strict determinism, 12 threads; each arm in its own process).
#figure(
  btable(
    columns: (1fr, auto, auto, auto, auto),
    align: (left, right, right, right, right),
    header: ([64 games, 64 in flight], [Today's path], [Cache], [Half precision], [Both]),
    [Games a minute], [7.10], [8.35], [11.09], [*14.12*],
    [Against today's path], [1.00×], [1.18×], [1.56×], [*1.99×*],
    [Positions searched a second], [11,664], [13,715], [17,949], [22,851],
    [Share sent to the GPU], [88.4%], [84.0%], [88.2%], [83.7%],
    [Waiting for the GPU], [393 s], [388 s], [204 s], [201 s],
    [Hashing rows in Python], [83 s], [0 s], [80 s], [0 s],
    [Engine (collect, apply, its cache)], [56 s], [62 s], [53 s], [61 s],
    [Peak GPU memory], [0.58 GB], [0.58 GB], [0.38 GB], [0.38 GB],
    [Peak host memory], [2.71 GB], [2.84 GB], [2.77 GB], [2.92 GB],
  ),
  caption: [The four arms. Today's path and the cache arm played the same games from the same search statistics; so did the two half-precision arms.],
) <tab:search-eval-speed>
- *At the real row's 256 games in flight:* 8.78 → 18.15 games a minute, *2.07×* (256 games; hashing was 23% of the old path's time there).
- *The cache is exact.* Identical games and identical search statistics with it on and off, on both kernels. It skips more positions than the Python hashing (16% against 12%) and costs 6 s of engine time for 83 s of hashing.
- *Half precision halves the wait for the card* (393 s → 204 s). No position needed the float32 answer in 25 million evaluated.

#lead[The first real row] (`2p-graph-m-3`, 2,000 held-out games, 2026-11-25 17:31 to 19:20).
#figure(
  btable(
    columns: (1fr, auto, auto, auto, auto),
    align: (left, right, right, right, right),
    header: ([`2p-graph-m-3` in the 1,024-sim search], [Score], [95% interval], [Wall time], [Record]),
    [Full precision, Python hashing], [69.40%], [#ci[67.3][71.4]], [3.8 h], [`e0d783da`],
    [Half precision, engine cache], [70.10%], [#ci[68.1][72.1]], [*1.8 h*], [`00823d23`],
  ),
  caption: [The same net on the same 2,000 games. 1,746 games end the same way; 134 are won only in half precision and 120 only in full, +0.7 pp, exact McNemar p = 0.42.],
) <tab:search-eval-speed-row>
- *2.1× on the real row* (18.4 against 8.7 games a minute), with the CPU test suite running beside its first 40 minutes.
- *No detectable difference in strength.* The two precisions search slightly different trees, so rows are paired only within one precision.
- *From now on* the standard row is `kernels=fused16`, and a new net is paired with `00823d23`. Full-precision rows stay valid among themselves (`b68edd64`, `e0d783da` on the rules of 2026-11-24).

#lead[Tests.] 14 new CPU tests and 2 on the GPU; the CPU suite passes (1,338, and 6 that failed only because another session edited the vendored server during the run pass when run again); the 49 GPU kernel tests pass. Not checked: the seat networks' half-precision kernels in strict mode, and a real overflow on a production net (the path is tested on a stub and a scaled `graph-s`).

#repro(```sh
python tools/eval_speed_check.py --json OUT.json                     # the four arms, 64 games
python tools/eval_speed_check.py --games 256 --envs 256 --arms python fused16+cache
catanrl eval --suite heldout-2p-fr --boards 1000 --device cuda --num-envs 256 --threads 12 --infer-rows 512 \
  "MCTS:ckpt=az-2p-graph-m-uniform/main+900@e1800#313282dc2c53:sims=1024:dets=1:pending=64:reuse=true:transpositions=true:kernels=fused16" \
  "BELIEF:ckpt=ppo-2p-fr3/full@e4350#43eca7ffdd41:worlds=16"
```)

=== Evals through self-play's GPU pipeline, and two groups again #chip("done") <exp:search-eval-pipeline>
#meta(
  dates: "2026-11-26 – 2026-11-27",
  owner: "Marco (approved from a list of speedups: \"down for 2 and 3\")",
  config: "MCTS spec parameter groups; CATANRL_EVAL_PIPELINE (0 for the old loop); main at 286e9de",
  wandb: (),
  records: (),
)
#tldr[The evals' search agent now sends its positions to the card the way self-play does: page-locked memory, a round's forwards queued, one wait a round. Alone that is worth 2–3%. With the games split into two groups that alternate on the card (`groups=2`, slower in @exp:search-eval-groups before the cache and half precision) a standard row runs *1.22× as fast* at 256 games in flight: 22.3 games a minute against 18.2, so 2,000 games take about 90 minutes in place of 110. Every arm plays identical games. Three and four groups are slower than two, and at 64 games in flight two groups do not help (0.98×).]

*Question.* Self-play forwards about 49,000 positions per second of card time and an eval row about 26,000. Does self-play's pipeline close the gap for evals?

#lead[Setup.]
- *Agents.* The standard row's two (`2p-graph-m-3` in the 1,024-sim half-precision search against fr3's fair raw bot), held-out games, strict determinism, 12 threads, the 256 MB position cache, each arm in its own process on an idle GPU.
- *Arms.* The loop before this change; the pipeline; the pipeline with two, three and four groups.
- *`groups` is not part of the agent's identity:* the same record id, so rows with and without it pair with stored rows.
- *Where it applies.* CUDA devices with the batched evaluator. CPU runs, recurrent nets and the game-review bridge keep the old loop.

#lead[Result.]
#figure(
  btable(
    columns: (1fr, auto, auto, auto, auto),
    align: (left, right, right, right, right),
    header: ([], [Games a minute], [Against the old loop], [Waiting for the GPU], [Engine]),
    tgroup(5)[256 games in flight (the standard row)],
    [Old loop], [18.17], [], [568 s], [230 s],
    [Pipeline], [18.74], [1.03×], [537 s], [226 s],
    [Pipeline, two groups], [*22.25*], [*1.22×*], [395 s], [243 s],
    [Pipeline, three groups (second session)], [20.59], [1.13×], [444 s], [250 s],
    [Pipeline, four groups (second session)], [18.69], [1.03×], [513 s], [263 s],
    tgroup(5)[64 games in flight],
    [Old loop], [14.14], [], [], [],
    [Pipeline], [14.45], [1.02×], [], [],
    [Pipeline, two groups], [13.88], [0.98×], [], [],
  ),
  caption: [The standard row's agents on 256 and on 64 held-out games. Two groups scored 22.29 games a minute in the second session, where three and four were measured. Within each size all arms played the same games from the same search statistics (one digest over every game's rows, one over every search).],
) <tab:search-eval-pipeline>
- *Two groups is the setting for a standard row.* One group's engine work overlaps the other's forward, which cuts the wait for the card by 30%. More groups make each forward smaller (424 positions with one group, 370 with two, 329 with three, 295 with four) and the wait grows again.
- *The pipeline alone is small.* My estimate before building was 1.3×; the measured gain without groups is 1.03×.
- *Self-play is not slower.* The change touches code self-play shares: 111.7 s an iteration on the branch against 111.6 s (@exp:az-gpu-profile).
- *Memory.* Host peak 7.5 GB with two groups against 7.2 GB; under 1 GB on the card.

#lead[Tests.] 25 new CPU tests and 5 on the GPU. The CPU suite passes except one release test that fails only when pytest's temp directory is under `/home` (it passes elsewhere); 159 GPU tests pass.

*Next.* New standard rows add `groups=2` to the search agent's spec.

#repro(```sh
python tools/eval_speed_check.py --games 256 --envs 256 --arms fused16+cache pipeline pipeline+groups --json OUT.json
python tools/eval_speed_check.py --games 256 --envs 256 --arms pipeline+groups pipeline+groups3 pipeline+groups4
python tools/eval_speed_check.py --arms fused16+cache pipeline pipeline+groups     # 64 games
# a standard row: the spec of the block above with :groups=2 appended
```)

=== A whole-turn search with play-outs on shared luck (Clairo's method on our engine) #chip("running") <exp:search-turn>
#meta(
  dates: "2026-12-11 –",
  owner: "Marco (\"can you try implementing the clairo search harness and come up with settings for both clairo search and our search such that they have equivalent computational efficiency?\")",
  config: "branch wt/turn-search at b7dfc47, engine branch wt/turn-search at 12dbda5 (worktree, not merged: a leg trains from main); agent name TURN",
  wandb: (),
  records: (),
)
#tldr[Built and tested on a branch; no strength measured yet. Clairo's search method (@exp:deploy-clairo), written afresh on our engine, runs with our net as the agent `TURN` beside `MCTS`. With each decision searched alone on 60 positions, Clairo's full preset sends the network 6,651 rows a decision, what our search sends at about 8,900 simulations; our standard 1,024 simulations (874 rows) cost what the new search's `light` preset (765) or a small play-out preset (932) costs. Inside a game the new search repeats much of its own work, so over a whole game the full preset cost 2.3 times our standard search in the one game played so far. The GPU run that settles the per-game pairs starts by itself when the leg ends.]

#lead[Question.] With our net and the same compute per game, does planning whole turns and comparing the best moves by play-outs on shared luck beat our tree over single moves?

#lead[What is built.] All four steps, each usable alone:
+ the searching seat's whole turn planned by a beam over move sequences, positions valued after the opponent's roll expanded over every outcome with its odds, then the opponent's turn planned by a smaller beam;
+ play-outs for the best first moves on the same dice, draws and thefts, over several deals of the opponent's hidden cards, with the luck correction, and the earlier choice kept unless a rival beats it by more than one standard error;
+ the check for a certain win near the end;
+ the plan of our following turn.
- *Engine.* `TurnSearchPool` runs many searches in lockstep and is pulled like `SearchPool` (collect rows, one network batch, apply). It uses the same evaluation cache, hand tracker with its deals, and worker threads.
- *Agent.* `TURN:ckpt=…:preset=…` plus any setting under Clairo's own name (`samples`, `finalists`, `worlds`, `reply_plans`, `ply2_plans`, `control`, …). Preset `v53` is Clairo's full preset, `v53-fast` its fast one, `light` is step 1 alone. Fair (no hidden card is read) unless `oracle=true`; two players only; the native and Catanatron harnesses.
- *Written afresh.* Of 1,448 new lines of code not already in our repo, 12 also occur in Clairo's files: ten generic C++ lines and one line of settings in its own search, and the two constants of a public hash mixer in a file ported from the unlicensed `colonizing-pig`. Nothing else is shared.

#lead[Where it differs from Clairo's own search.]
- *Left out*, all of it switched off in Clairo's full preset: the plan of a third turn, the check for the opponent's certain win, the temperature options, guessing hidden cards from the net's prediction. Clairo's separate opening search is not built either: `TURN` plans placements with the same search.
- *Hidden cards.* The plan runs in one deal from the tracker, the replies in up to 8 deals, the play-outs in `worlds` deals. Clairo redeals only the opponent's development cards.
- *The opponent's choice.* The opponent takes the line best for its own value output, not for one minus ours.
- *Threads.* One search steps its play-outs on one thread and the pool runs searches in parallel; Clairo runs one search on 4 threads.

#lead[Tests.]
- *Engine, 9 tests.* Legal choices over random positions with every stage on; batch size, threads and neighbouring searches change nothing; the cache changes nothing; the roll is expanded at the balanced deck's exact odds; candidates share their dice; the luck correction; no hidden card is read; the certain win at one and at three actions; refusals and cancel.
- *Python, 10 tests.* The presets and the spec's canonical form, harness games equal at 1 and 2 environments, the Catanatron player, the forward pipeline on a CPU.
- *Rerun on 2026-12-12.* The engine tests pass; 61 Python tests pass (the two new files with the spec, golden-eval and harness files). Four existing specs (the standard `MCTS` row, the deployed search, `BELIEF`, `POLICY`) resolve to the same canonical strings as on main, so no record changes its id.
- *Luck correction.* Over 3,840 play-outs with a synthetic value function the correction averages −0.0011 (standard deviation 0.057) and cuts the variance of a play-out's result from 0.0041 to 0.0031.
- *Not run.* The full suite, and any GPU path.

#lead[Cost of a decision searched alone.] 60 of the 1,138 decisions with more than one legal move in 6 raw-policy games of `2p-graph-m-3` on `heldout-2p-fr`; a seat makes 94.8 such decisions a game, 2.68 per own turn. Each is searched alone from an empty cache, on the CPU with 4 threads beside the training leg. Rows asked are what the search wanted from the network, rows sent what reached it after the cache. The `MCTS` rows use the standard spec's options (`dets=1:pending=64:reuse=true:transpositions=true:groups=2`).
#figure(
  btable(
    columns: (1fr, auto, auto, auto, auto),
    align: (left, right, right, right, right),
    header: ([Search], [Rows asked], [Rows sent], [`MCTS` sims of equal rows sent], [CPU s]),
    [`MCTS`, 256 sims], [251], [235], [], [0.55],
    [`MCTS`, 1,024 sims (our standard)], [994], [*874*], [], [1.96],
    [`MCTS`, 4,096 sims], [3,979], [3,215], [], [6.70],
    [`MCTS`, 8,192 sims], [7,975], [6,148], [], [12.13],
    [`MCTS`, 16,384 sims (24 positions)], [15,912], [11,635], [], [22.40],
    [`TURN`, `light`], [994], [*765*], [890], [1.60],
    [`TURN`, `pig:reply_plans=8:gap=0.15:` `samples=4:finalists=2:worlds=4`], [1,251], [*932*], [1,100], [1.95],
    [`TURN`, `v53:ply2_plans=0:samples=8:` `finalists=3:worlds=8`], [2,955], [2,155], [2,700], [4.49],
    [`TURN`, `v53:samples=8:finalists=3:worlds=8`], [5,689], [3,768], [4,850], [7.50],
    [`TURN`, `v53:control=false`], [6,149], [4,118], [5,350], [8.56],
    [`TURN`, `v53-fast` (Clairo's fast preset)], [8,057], [5,103], [6,700], [10.94],
    [`TURN`, `v53` (Clairo's full preset)], [11,047], [*6,651*], [*8,900*], [13.49],
  ),
  caption: [Mean cost of one decision searched alone, `2p-graph-m-3`, 60 positions, CPU. The fourth column is the number of our simulations that send as many rows, read off the `MCTS` rows.],
) <tab:search-turn-cost>
- *Rows are the unit.* Over 98% of the time is the network, and the engine's own time per row asked is alike: 13 to 34 µs for `TURN`, 25 to 35 µs for `MCTS`.
- *Uneven.* The median decision asks 118 rows under every `TURN` preset, because one plan settles it. The full preset's ninth decile is 18,890 rows sent and its largest decision 62,425 (107,602 asked, 118 s on the CPU). `MCTS` asks the same at every decision.
- *Where the full preset's rows go.* Luck correction 44%, values of the replies 24%, values of the second turn 22%, play-out policy 5%, the rest 5%.

#lead[Cost of a game as played.] The search plays one seat against the raw policy with its cache kept between decisions (and an `MCTS` seat its tree), as in an eval. One or two games each, so indicative only.
#figure(
  btable(
    columns: (1fr, auto, auto, auto, auto),
    align: (left, right, right, right, right),
    header: ([Search], [Games], [Decisions a game], [Rows sent a game], [Rows sent a decision]),
    [`MCTS`, 1,024 sims], [2], [127], [110,000], [866],
    [`TURN`, `light`], [2], [131], [73,500], [561],
    [`TURN`, the small play-out preset (932 rows alone)], [2], [103], [45,000], [437],
    [`TURN`, `v53`], [1], [93], [256,000], [2,755],
  ),
  caption: [Rows sent over a game as played, one seat against the raw policy, CPU.],
) <tab:search-turn-game>
A turn planned again after its first move asks mostly rows already in the cache, so in a game `TURN` costs well under its decisions searched alone (the full preset 2,755 rows a decision against 6,651). `MCTS` does not (866 against 874).

#lead[Settings of equal cost.]
+ *At our standard search* (1,024 sims, 874 rows a decision): `TURN:preset=light` (765 rows, 0.88 times) or, with play-outs, `TURN:preset=pig:reply_plans=8:gap=0.15:samples=4:finalists=2:worlds=4` (932 rows, 1.07 times). The CPU time agrees: 1.60 s and 1.95 s against 1.96 s.
+ *At Clairo's full preset* (`TURN:preset=v53`, 6,651 rows a decision): `MCTS` at about 8,900 simulations.
+ *Over a game as played* the pairs move, because only `TURN` repeats its own rows. `light` cost 0.67 times our standard search's game and the small play-out preset 0.41 times (two games each); the full preset cost 2.3 times (one game), which is `MCTS` at roughly 2,500 simulations. An eval pays the per-game cost, so these are the pairs to firm up before a row is played.

#lead[What to cut first.] To make the full preset cheaper: `samples`, then `finalists`, since the luck correction grows with the play-outs (`samples=8:finalists=3:worlds=8` takes 43% off). Then `ply2_plans=0` (43% of what is left), then the breadth of the replies. Not `control`: turning it off saves 38% and gives up the correction.

#lead[Against Clairo's own counters.] Clairo's player (full preset, its own net) on 28 of the first 30 positions; two placements are left out, one of which took 283 s. It asked 7,307 rows a decision on average (1,092 for the policy, 6,215 for values; 27.7 s on the CPU), ours on the same positions 13,232, which is 1.8 times. Where both ran play-outs (9 positions) ours asked 1.5 times as many, and several positions agree within 10% in every count. Ours played out more often (14 positions against 12) and planned more second turns. The nets differ and the cause is not isolated, so `v53` here is a somewhat dearer stand-in for Clairo's own search.

#lead[Limits.]
- CPU measurements. The GPU path of `TURN` (half-precision kernels, the forward pipeline at speed) has not run.
- The per-game figures rest on one or two games.
- No strength: no eval row has been played.
- The search asks values at positions whose only legal move is the roll after a forced end of turn, which training never shows the net: 727 of the full preset's 11,047 rows a decision.
- No cut-off. One decision in 60 asked 107,602 rows; a deadline on the site needs a limit, and memory with hundreds of games in lockstep is unmeasured.
- Every decision plans afresh; only the cache carries over.

*Next.* A script started on 2026-12-12 waits for the leg (@exp:az-graph-m-audit-2) to end and then measures on the GPU: the first table with half-precision kernels, the wall-clock of a decision with the pipeline on, and 20 games as played per search (`MCTS` at 1,024, 2,048 and 4,096 simulations, `TURN` at five presets). Then the merge into main. On Marco's word, one row of the two searches against each other with the same net at equal cost per game.

#repro(```sh
# on branch wt/turn-search; raw files of the tables in ~/.cache/catanrl-turn-search-2026-12-12/
M="MCTS:ckpt={ckpt}:dets=1:pending=64:reuse=true:transpositions=true:groups=2"
T="TURN:ckpt={ckpt}:preset"
.venv/bin/python tools/search_cost.py --out OUT/mcts --positions 60 --boards 6 --single 8 \
  "${M}:sims=256" "${M}:sims=1024" "${M}:sims=4096" "${M}:sims=8192"
.venv/bin/python tools/search_cost.py --out OUT/turn --positions 60 --boards 6 --single 8 \
  --mcts-from OUT/mcts/search_cost.json "${T}=light" "${T}=v53-fast" "${T}=v53" \
  "${T}=pig:reply_plans=8:gap=0.15:samples=4:finalists=2:worlds=4"
.venv/bin/python tools/search_cost.py --out OUT/play --positions 2 --single 0 --play 2 \
  "${M}:sims=1024" "${T}=light"
.venv/bin/python tools/clairo/search_stats.py --out OUT/clairo --positions 30 \
  --ours OUT/turn/search_cost.json --ours-spec ":preset=v53"
```)

== Sampling noise at chance nodes

=== What limits the search: seed agreement and depth in dice rolls #chip("done") <exp:search-noise>
#meta(
  dates: "2026-11-15",
  owner: "assistant",
  wandb: (),
  records: (),
)
#tldr[Claude's suggestion, approved by Marco on 2026-11-15. The network limits the search, not dice sampling. Two searches of one position with different seeds pick the same move in 93.7% of positions at 1,024 sims and 91.9% at 131,072: 128 times the simulations does not raise agreement. Where the two seeds see the same root priors they agree 97 to 99%; nearly all the variation is where the one sampled hidden world differs. Most disagreements are near-ties. The dice-sampling ideas (@exp:search-stratified, @exp:search-paired-root) are parked.]

*Question.* Is the deployed search limited by sampling noise or by the network's values?

#lead[Why.] A dice node draws its outcome at random from the exact odds (`sample_outcome`), and the search plays one sampled world. If noise decides the move, the search ideas pay (@exp:search-stratified, @exp:search-paired-root); if two seeds agree, the network is the limit (@exp:dice-input, @exp:az-aux, @exp:az-graph-m).

#lead[Setup.]
- *Positions.* Decisions with at least two legal moves from 2,016 new games of e1800 (`BELIEF`, 16 worlds) against fr3 on `base-2p-fr` (seed 20261115, not a suite's), at most two per game: 4,000 positions (196 opening placements, 3,804 main game).
- *Seed agreement.* Each position is searched twice (A and B) with different search seeds, in the deployed options (one world, 64 pending, transpositions, fused kernels) on a fresh tree: all 4,000 at 1,024 sims (the evals' depth) and 1,000 of them (60 opening, 940 main) at 131,072 (the bot's cap). Wilson 95% intervals.
- *Depth.* Over all simulations, the number of dice rolls and of decisions between the root and the leaf (three counters added to the engine's `SearchStats`; 144 searches bit for bit the same with and without them).
- No games are played and no win rate comes out. About 2.1 h of GPU.

#lead[Result.]
#figure(
  btable(
    columns: (1fr, auto, auto),
    align: (left, right, right),
    header: ([], [1,024 sims (n = 4,000)], [131,072 sims (n = 1,000)]),
    [A and B pick the same move], [93.7 #ci[92.9][94.4]], [91.9 #ci[90.0][93.4]],
    [... on the 1,000 shared positions], [94.6 #ci[93.0][95.8]], [91.9 #ci[90.0][93.4]],
    [A overrules the network's top move], [2.8 #ci[2.3][3.4]], [14.8 #ci[12.7][17.1]],
    [When A overrules: B plays A's move], [73.2 (82/112)], [77.0 (114/148)],
    [When A overrules: B plays the network's move], [19.6 (22/112)], [15.5 (23/148)],
    [When A overrules: B plays a third move], [7.1 (8/112)], [7.4 (11/148)],
    [Visit share of the chosen move, median], [0.978], [0.994],
    [Value gap of the two most visited moves, median], [0.0092], [0.0067],
    tgroup(3)[The 1,000 shared positions, by whether A and B see the same root priors],
    [Same priors (582): A and B agree], [99.1 #ci[98.0][99.6]], [97.4 #ci[95.8][98.4]],
    [Different priors (418): A and B agree], [88.3 #ci[84.8][91.0]], [84.2 #ci[80.4][87.4]],
    [Root-value noise, same / different priors], [0.0043 / 0.0508], [0.0035 / 0.0518],
    tgroup(3)[Between the root and the leaf, mean over all simulations],
    [Dice rolls], [2.11], [3.75],
    [Decisions], [7.53], [13.19],
    [Decisions with at least two moves], [5.23], [8.99],
    [Nodes per search], [1,800], [228,984],
  ),
  caption: [Two searches of one position with different seeds, e1800 in the deployed search options. Percent with Wilson 95% intervals; values are win probabilities.],
) <tab:search-noise>

*Reading.*
- *More simulations do not buy agreement.* With 128 times the budget the two seeds agree no more often, so the disagreement is not noise that averages out inside one tree.
- *The sampled world is where the seeds part.* A search plays one sampled hidden world (`dets=1`). Where both seeds see the same priors at the root they agree 97 to 99% and the root value moves by about 0.004; where the priors differ (42% of positions) they agree 84 to 88% and the value moves by 0.05, at either budget. "Different priors" stands in for "a different sampled world"; the worlds themselves were not compared.
- *Disagreements are mostly near-ties.* In its own tree each search rates its move a median 0.004 to 0.005 of win probability above the other's; about 80% of the gaps are under 0.01 and about 5% are over 0.05.
- *The deep search does much more.* At 1,024 sims it leaves the network's move in 2.8% of positions and looks 2 dice rolls and 7.5 decisions ahead; at 131,072 it leaves it in 14.8% and looks 3.75 rolls and 13 decisions ahead. Three overrules in four are repeated by the other seed at both budgets. The same seed's move at 1,024 is its move at 131,072 in 87% of positions.
- *What it does not say.* Agreement measures variance, not correctness: two seeds can agree on a wrong move. No win rate was measured.

*Decision.* The dice-sampling changes are parked; the network-side work goes first (@exp:az-bundle).

*Code.* `tools/search_noise.py` and the engine's depth counters are on `wt/search-diag` (engine branch `v2-search-diag`), unmerged while `az-2p-bundle` holds main's code.

#repro(```sh
# from the wt/search-diag worktree; results: search-noise-e1800.json
python tools/search_noise.py \
  --net 'az-2p-kata/main+1500@e1800#7c44ec80540a' \
  --opponent 'BELIEF:ckpt=ppo-2p-fr3/full@e4350#43eca7ffdd41:worlds=16' \
  --search 'dets=1:pending=64:transpositions=true:kernels=fused' --game base-2p-fr \
  --position-seed 20261115 --per-game 2 --spare-boards 16 \
  --budget 1024:4000 --budget 131072:1000 --seeds 1 2 --groups 2 --threads 12 \
  --in-flight 14 --device cuda --out search-noise-e1800.json
```)

=== Stratified dice nodes #chip("parked") <exp:search-stratified>
#meta(
  dates: "2026-11-15",
  dates-label: "proposed",
  owner: "assistant",
  wandb: (),
  records: (),
)
#tldr[Claude's suggestion, approved in outline by Marco on 2026-11-15; not built. At a dice node, visit the total furthest below its share of the visits instead of drawing one at random. Parked: @exp:search-noise finds that the seeds part over the sampled hidden world, not over dice draws, and that more simulations do not raise agreement.]

=== Paired candidates at the root #chip("parked") <exp:search-paired-root>
#meta(
  dates: "2026-11-15",
  dates-label: "proposed",
  owner: "assistant",
  wandb: (),
  records: (),
)
#tldr[Claude's suggestion (HexN's approach, @tab:deploy-ladder), approved in outline by Marco on 2026-11-15; not built. Judge the root's top moves on the same worlds and the same dice, so that the luck of the draw cancels in their difference. Parked with @exp:search-stratified: most seed disagreements are near-ties (@exp:search-noise).]

== The move a finished search plays

=== Playing the best-valued of the final candidates: `pick=value` #chip("done") <exp:search-pick-value>
#meta(
  dates: "2026-12-03 – 2026-12-05",
  owner: "Marco (2026-12-03: \"yes, set it up\" for the site's search; 2026-12-04: \"yeah run that row\" for 2p-graph-m-3)",
  config: "configs/experiments/site-pick-value.yaml, best-pick-value.yaml, best-gumbel-pick.yaml",
  wandb: (("best-pick-value-main-15387393", "best-pick-value/main"), ("best-gumbel-pick-main-c5686c85", "best-gumbel-pick/main")),
  records: ("6f2be7c6", "c16a0c22", "00823d23", "c1e6f8eb", "324db963", "c7f8910d", "cb56daa4"),
)
#tldr[`pick=value` plays the best-valued move among those with at least three quarters of the most visits, not the search's own choice. *On the site's Gumbel search it is worth 4.15 pp* (65.95% against 61.80% on the same 2,000 games, p = 0.002). *On the best bot's PUCT search it is worth nothing measurable* (70.60% against 70.10%, p = 0.63): a PUCT root rarely has a second move near the top in visits. *`2p-graph-m-3` with a Gumbel root scores 72.60%*, +2.50 pp on PUCT (p = 0.051), *and `pick=value` on top of it takes that back* (70.85%, p = 0.14 against the Gumbel row). Found on the way: a final that names another run's net was played at 1 leaf per forward whatever `pending` it asked for; fixed.]

*Question.* Does a search play better if its last step trusts its values over its visits and prior?

#lead[Why.] The site's 2,048-sim Gumbel bot played 8 moves its own search valued 1 to 8 points under the other finalist: the Gumbel choice adds the log prior to a scaled value, and a prior of 0.999 outweighs a few points. On PUCT self-play searches of `2p-graph-m-3` the most visited move is not the best valued in 26% (@exp:az-target-audit).

#lead[Results.] 2,000 `heldout-2p-fr` games a row, the same games within a pair.
#figure(
  btable(
    columns: (1fr, auto, auto, auto, auto),
    align: (left, right, right, right, right),
    header: ([Search, against], [Search's own choice], [`pick=value`], [Games only one won], [p]),
    [`2p-graph-m-1`, Gumbel root, 2,048 sims, 1 leaf a forward; its own no-search policy], [61.80% #ci[59.7][63.9]], [65.95% #ci[63.8][68.0]], [318 / 401], [0.002],
    [`2p-graph-m-3`, PUCT root, 1,024 sims, 64 leaves a forward (the standard row); fr3's fair raw bot], [70.10% #ci[68.1][72.1]], [70.60% #ci[68.6][72.6]], [171 / 181], [0.63],
    [`2p-graph-m-3`, Gumbel root (16 candidates), otherwise the standard row], [72.60% #ci[70.6][74.5]], [70.85% #ci[68.8][72.8]], [283 / 248], [0.14],
  ),
  caption: [Paired by game (exact McNemar). No game truncated or forfeited in any row.],
) <tab:search-pick-value>
- *Gumbel: a real gain.* The rule changed 19% of decisions in a 16-game check, since a Gumbel root ends with two finalists at near-equal visits.
- *PUCT: no gain.* Only 352 of 2,000 games ended differently. On 7,374 recorded self-play searches the rule would change 3.6% of moves, by a median of 0.007 in value.
- *Gumbel on `2p-graph-m-3`* (Marco, 2026-12-05: "why don't we try gumbel root + graph m 3 + best valued pick?"). The Gumbel root alone: 72.60% against PUCT's 70.10% on the same games (290 games only PUCT won, 340 only Gumbel; p = 0.051), short of the +4.80 pp it gave `2p-graph-m-2` at this budget (@exp:search-gumbel-az). With `pick=value` it falls back to 70.85%, level with PUCT (308 / 323, p = 0.58). The pick's gain on the site's net does not carry to this one.
- *The first PUCT row ran at 1 leaf a forward by the runner's fault* (`324db963`, 329 minutes): 71.65%, 245 / 276 against the baseline (p = 0.19), which was played at 64. Not a like-for-like pair; against the corrected row 212 / 233 (p = 0.34).

#lead[The runner dropped `pending` and `groups`.] A final that names another run's checkpoint is played from its spec's canonical form, which carries no execution settings, so such searches ran at one leaf per forward. Both site rows above and the `site-fast-search` rows ran that way; each pair is still like for like. A leg's own final was never affected. Fixed in `537f1c7`; the corrected row took 81.8 minutes at 24.4 games a minute.

#lead[Limits.] One net, one search size and one opponent per pair. The site pair is at 1 leaf a forward; the site bot's own setting was not checked here. A looser rule for PUCT (half the most visits would change 8% of moves) is untested.

*Next.* `pick=value` is on the site's `graph-m` 1v1 table since `b359068`. Nothing for `2p-graph-m-3`: the pick helps neither of its roots. Its Gumbel root at 1,024 sims is borderline (+2.50 pp, p = 0.051); the OpenHex bot searches 2#super[18] sims, where a Gumbel root gave nothing on `2p-graph-m-2` from 4,096 up.

#repro(```sh
catanrl run configs/experiments/site-pick-value.yaml   # both site rows
catanrl run configs/experiments/best-pick-value.yaml   # 2p-graph-m-3, paired with 00823d23
catanrl run configs/experiments/best-gumbel-pick.yaml  # 2p-graph-m-3 with a Gumbel root, both picks
```)

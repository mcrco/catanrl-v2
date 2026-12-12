#import "../macros.typ": *

= Search in a learned model <sec:model>

Marco's idea (2026-11-16): MuZero in place of AlphaZero, with a model that predicts the state one or two dice rolls ahead, so that the search looks deeper for less. Something we want to try; nothing is built or queued.

=== A learned model that jumps one or two dice rolls #chip("todo") <exp:model-jump>
#meta(
  dates: "2026-11-16",
  dates-label: "proposed",
  owner: "marco",
  wandb: (),
  records: (),
)
#tldr[Grow the search tree in a learned model instead of the engine, one step per dice roll instead of one per decision. Our numbers say depth is dear and the tree's cost is on the CPU, so there is room; the open risks are the other seats' moves folded into a jump, and legal moves without rules. Proposed first stage: measure offline whether a jump can be predicted at all.]

*Idea.* A tree node is a vector the network made, not a copy of the game. One model step goes from a decision of the searching seat to the position one or two dice rolls later, skipping what lies between. The engine still plays the real games; only the search uses the model.

#lead[What our numbers say.]
- *Depth is dear today.* 1,024 sims look 2.1 dice rolls and 7.5 decisions ahead; 131,072 sims look 3.75 rolls and 13 decisions (@exp:search-noise). A step of one roll would reach those horizons in two to four steps.
- *More search still pays.* Each 4× in sims adds 3–7 points up to 16,384 (@exp:search-depth-2p).
- *The tree's cost is on the CPU.* Every node holds a copy of the game; freeing finished trees is 19% of self-play's wall-clock, and an L40S sits idle 80% of the time (@exp:az-hardware). A tree of vectors lives on the GPU and copies no games. A simulation still costs a network pass, so the card's work per simulation does not fall.

#lead[What is hard.]
- *Chance.* Dice, card draws and steals need the stochastic form of MuZero (Antonoglou et al., 2022): the model learns a small set of chance outcomes and their odds. It matched AlphaZero, which searches the real rules, in backgammon and 2048; it did not beat it. A gain here has to come from speed or from the jump.
- *The other seats inside a jump.* A jump over an opponent's turn folds their moves into the model as what they usually do, not their best reply. The search then plans against an average opponent and finds no refutations. Catan is mostly one's own income and builds, so this may cost little; not measured. In 3p and 4p a jump skips up to three seats, where today's tree is widest (4p search gains 2 points, @exp:search-4p).
- *Legal moves.* The model has no rules: the legal set inside the tree is a prediction, and its errors compound with depth.
- *Balanced dice.* The odds of the next roll depend on the deck, so the model must read the dice input (@exp:dice-input).
- *Training cost.* MuZero from scratch needs more games than AlphaZero, because it learns the model too. Here it would start from the AlphaZero net and add the model, trained on the same self-play games.

#lead[Stages (Claude's proposal, not queued).]
+ *Can a jump be predicted?* No search. Record self-play games of the current net as sequences and train only the model on them. Measure, one and two rolls ahead and given what the dice and the other seats did, how well the predicted position gives the real net's value and move at the real later position. A recording tool, a model head and a few GPU hours. If two rolls ahead predicts poorly, stop here.
+ *Search in the model against search in the engine.* The same net, the same held-out games, equal time per move.
+ *Self-play with it.* Only if stage 2 wins.

*Cost.* Stage 1 is small and could run on Modal beside other work (@exp:recipe-modal). Stages 2 and 3 need a new search on the GPU, the larger part of the work.

=== A world model that reads every step #chip("queued") <exp:model-world>
#meta(
  dates: "2026-12-11",
  dates-label: "built",
  owner: "marco",
  config: "configs/world/2p-m.yaml, configs/world/4p-s.yaml (wt/world-model)",
  wandb: (),
  records: (),
)
#tldr[Marco's idea (2026-12-11): a JEPA-style network of today's size that keeps its own memory of the game and learns what happens next, with no card or dice knowledge handed over by the engine. Stages 0 and 1 are built on `wt/world-model`: games logged step by step, a network that reads every step, a predictor rolled forward on its own output, offline training on 10,000 self-play games of `2p-graph-m-3`. First numbers, from 1.0M training states of a full-size run that was then stopped: the other hand's five resource counts all right at 80% of states (R² 0.98, from the private row and the events alone), every piece a build places right and its cost mostly, 49% of next states exact one step ahead, and nothing of what a roll pays. A path added for that learns a roll's payout exactly when trained alone (4,412 held-out rolls, 100.0%); the full-size run with it has not been trained: it waits for a free GPU. The roll head has learned nothing of the balanced deck. My GPU runs for this slowed the AlphaZero leg and at 20:55 crashed it (out of card memory); it resumed at 21:03.]

*Idea.* Marco (2026-12-11): "use something like jepa, or cla 1 […] and teach it to play catan. i still want the model size to be similar to what it is now, but […] predict win probability and action like it does now, but also do world modelling by learning state transitions given an existing board and an action and predicting the next board, and also learning to predict n steps into the future […] it should learn to predict the cards the opponent gets or the opponent has without the engine solving it". This is @exp:model-jump's model with a step per action instead of a jump per dice roll, and the memory that sees every seat's move which @exp:markov-transformer left open.

#lead[What moves from the engine into the network.]
#figure(
  btable(
    columns: (auto, 1fr, 1fr),
    align: (left, left, left),
    header: ([Job], [Today (`2p-graph-m-3`)], [World model]),
    [The other seats' cards], [Written into the row (`full` level); a fair search is dealt a world by the tracker], [A memory per seat, updated from events; the true hands are training labels only],
    [The next roll's odds], [The dice input: 51 global numbers and 4 per tile], [A head on the table's memory, trained on the rolls that happened],
    [What an action does], [The engine steps the game], [A predictor: state, row and next event to the next state and the next row],
    [Looking ahead], [A search tree of engine states], [The predictor on its own output],
  ),
  caption: [The engine stays the referee: it plays the real games, gives the legal moves of a real position and the labels.],
) <tab:model-world-jobs>

#lead[Built (branch `wt/world-model`, package `catanrl.world`, DESIGN 2.2; 52 tests and one in the train tier).]
- *Events.* A step as one seat sees it: who acted, which of the action space's actions (the robber's victim in the observer's frame), the roll's total, the stolen card for thief and victim, the bought card for its buyer. No gains per seat, no costs, no legal moves. A test holds the visibility to `HandTracker.events`. As feature columns an event also flags what it touches: the node, edge or tile of an action, and the tiles a roll's total is on.
- *Game logs.* VecEnv gives a row only where a seat decides, so games are played by driving `cpp.Game` directly and stored as seeds and steps, with the recording policy's top actions and values. A log replays to the identical game; rows, labels and tracker beliefs are recomputed on demand (10 ms a 2p game from both seats). 10,000 games of `2p-graph-m-3` (2.9M steps, 69% of them decisions) are 77 MB and took 8 minutes to play; 3,000 games of `4p-graph-s-1` are 27 MB.
- *The network.* The seat-set network's pieces (@exp:gen-player-set). An encoder: the trunk on the private row with the event as feature columns (two layers), a memory (a GRU cell per seat and one for the table, stepped after every event), one more layer. A predictor: the state, its row and the next event to the next state, two layers, a change of any sign on every token. A row readout: the next row as a change of the row before. Heads on either: today's policy, value and outcome heads; another seat's move; every other seat's cards as a count and a precision; the next roll; the stolen and the bought card.
- *Counts.* A seat receives the sum, not the mean, of its buildings' and tiles' messages. What an event does to a seat through what it owns (a message per tile and node from its features and the event, summed over the seat's holdings) is handed as a count to the memory, the predictor and the readout.
- *Size.* 2,447,700 parameters at play (encoder, policy head, value head) against `graph-m`'s 2,331,908. The predictor (1,464,864) and the other heads (1,214,180) are training targets until a search runs in the model.
- *Training.* Offline on the logs. Streams of episodes in batches of 32 consecutive states, each stream's memory carried on without gradient. At every state the policy to the recorder's distribution, the value to the result (half the recorder's value), the belief to the true cards, the chance heads to what chance did. From a quarter of the states the predictor is rolled 5 steps through the events that followed, held at each step to a slow copy of the encoder on the real step (the JEPA part), to the real row, and to that step's cards, value and policy.
- *In a seat.* `WorldPlayer` plays real games from its seat's private rows and the events; a test checks that what it reads in play is its seat's episode of the finished game and that its policy is the trained network's on it. No trained model has played yet.

#lead[Result so far: a full-size run stopped at 1.0M states.]
Two runs at full size on the GPU, stopped after 2,000 and 2,900 steps of 512 states (the second with a roll's tiles flagged and the readout's inputs widened; neither with the path for what a roll pays). The second run's held-out evaluation at step 2,000 (20 batches, 10,240 states of the 500 held-out games; the first run's heads are within 2 points of these):

#figure(
  btable(
    columns: (1fr, auto),
    align: (left, right),
    header: ([On the real state (private row, events, memory)], [`2p-m`, 1.0M states]),
    [Policy: top move is the recorder's], [68.4%],
    [Value: Brier score against the result], [0.122],
    [Another seat's move: the move it played], [67.6%],
    [Belief: the other hand's five resource counts all right], [79.6%],
    [Belief: a resource count right; R² of the count], [95.4%; 0.979],
    [Belief: a development card count right], [83.0%],
    [Next roll: KL from the engine's odds (two fair dice: 0.179)], [0.178],
  ),
  caption: [The heads on the encoder's state. The Markov head of @exp:hidden-aux-2p read the same resource counts at R² 0.90 to 0.99 after 100M steps of PPO; a counter has them exactly (the bank and the own hand, subtracted).],
) <tab:model-world-heads>

#figure(
  btable(
    columns: (1fr, auto, auto, auto, auto),
    align: (left, right, right, right, right),
    header: ([One step ahead, by the step], [State exact], [Own cards], [Bank], [Hand sizes]),
    [All steps], [49.0 #sub[0.0]], [69.8 #sub[62.9]], [68.0 #sub[52.5]], [71.2],
    [End turn], [94.8], [—], [—], [—],
    [Buy a card], [69.9], [—], [—], [—],
    [Road], [58.7], [—], [—], [—],
    [Settlement], [38.9], [—], [—], [—],
    [Roll], [18.2], [39.4 #sub[39.4]], [22.9 #sub[22.9]], [34.2],
    [Move the robber], [15.8], [—], [—], [—],
    [Bank trade, discard], [0.0], [—], [—], [—],
  ),
  caption: [Rows the predictor has exactly right one step ahead, %, with the share of rows that needed no change in small print. State: every feature of the game's state proper (cards, pieces, points, whose move); buildings, roads and the robber's tile are exact at every horizon to 5 steps. After a roll the model predicts the average payout whatever the board.],
) <tab:model-world-steps>

- *Five steps ahead* the state is exact in 0.9% of rollouts; the other hand read from the predicted state is all right at 53.7% one step ahead and 9.2% five ahead; the policy's top move on the predicted state agrees with the recorder 67.2% five ahead (68.4% on the real state).
- *What a roll pays.* The path added after these runs (the owned effect: a message per tile from its features and the roll's flag, summed over a seat's buildings), trained alone on the rolls of 150 of the games, has the observer's cards, both hand sizes and the bank right on 100.0%, 100.0% and 99.9% of the 4,412 rolls of 50 other games after 2,000 steps (86.5%, 100.0% and 81.7% after 1,000, all three 100.0% after 3,000; 85 s to step 2,000 on two CPU threads). Nothing in it knows a rule: which tiles a roll's total is on is read off the row, the rest is learned. A train-tier test repeats it on 50 games of F.
- *The dice.* The roll head sits at the fair odds: of the 0.18 nats the balanced deck gives away, it has none.

#lead[Against the hand tracker at 4p (not trained yet).] On the 150 held-out games of the 4p log the engine's exact tracker has another seat's five counts all right at 79.0% of states (a count right 93.6%, R² 0.974), the pool tracker at 64.3% (90.1%, 0.959); the Markov head of @exp:hidden-aux-4p read them at R² 0.48 to 0.59. That is the bar for `4p-s`.

#lead[Cost, and a crash that was mine.]
- I ran these on the GPU beside the AlphaZero leg (`az-2p-graph-m-uniform/main+2500-audit`) without asking. Its iterations took 150 to 220 s instead of 108 s while a run of mine was on the card: 37 slowed iterations, 50 minutes lost (2,994 s over the 110 s an iteration takes since).
- At 20:55 the leg crashed with CUDA out of memory (its log's error names my five processes): my trainer (capped at 3.0 GB), a pytest run of mine I believed stopped (1.3 GB) and three 102 MB contexts of CPU jobs filled the card around the leg's 3.2 GB peak. The session running the leg resumed it at 21:03 from the state saved at 20:40 (iteration 2,525): three finished iterations and 493 self-play games were redone, 23 minutes more. About 1.2 hours in all, of a leg of 30.
- Since 21:01 nothing of mine trains on the GPU. A 4-thread CPU run of the full-size model (79 states a second) cost the leg about 2% (109 to 110 s per iteration); Marco had it stopped at 22:08, at step 400 of 5,000 and before its first checkpoint: the leg's self-play is on the CPU too. Nothing of this entry runs on the box while the leg does.

#lead[Open for Marco.]
+ Where to train. The full-size run with the owned effect (2.6M states, `configs/world/2p-m.yaml`) is 45 minutes on a free GPU, and a run ten times as long an evening. After the leg, or on Modal?
+ Stage 2 (the model as the acting net) needs VecEnv to hand out a row per event; today's games are driven from Python at a few thousand steps a second, enough for matches, not for PPO.

#repro(```sh
# from the wt/world-model worktree
P=.venv/bin/python
$P -m catanrl.world record --game base-2p-fr --name 2p-m3 --games 10000 --in-flight 512 --device cuda \
    --teacher "az-2p-graph-m-uniform/main+900@e1800#313282dc2c53"
$P -m catanrl.world record --game base-4p --name 4p-s1 --games 3000 --in-flight 512 --device cuda \
    --teacher "ppo-4p/main@e3650#813b2c61338f"
# the full-size run with the owned effect, not run yet (GPU free, nothing else training on the box):
$P -m catanrl.world train configs/world/2p-m.yaml --device cuda
$P -m catanrl.world eval 2p-m --device cuda
$P -m catanrl.world tracker 4p-s1                     # the hand tracker on the held-out games
CUDA_VISIBLE_DEVICES= $P -m pytest tests/test_world_model.py -m train -k owned_effect   # what a roll pays
```)

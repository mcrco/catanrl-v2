"""The world model: a network that reads every step of a game and learns what happens next.

Today's networks are functions of one row. The engine does the remembering (it writes every
seat's cards and the dice odds into the row) and the predicting (search runs in the real
game). This package moves both into a network (report, "Search in a learned model"):

* :mod:`~catanrl.world.events`: a step of a game as one seat sees it (who acted, which
  action, the roll), and the feature columns a network reads it as;
* :mod:`~catanrl.world.gamelog`: games recorded step by step (every seat's moves, the forced
  ones, the chance outcomes), replayed through the engine into per-seat episodes of private
  rows, events and labels;
* :mod:`~catanrl.world.model`: the network. An encoder reads the private row and the event
  and keeps a belief in a small memory; a predictor takes its state and the next event to the
  next state with no row, and is rolled forward on its own output; heads read either;
* :mod:`~catanrl.world.train`: offline training on recorded games (no self-play);
* :mod:`~catanrl.world.evaluate`: what the trained model knows, against the engine;
* :mod:`~catanrl.world.play`: the trained model in a seat of a real game.

``python -m catanrl.world`` records, trains, evaluates and plays. Nothing here is outcome code
of the experiment system (``catanrl.provenance.OUTCOME``): no eval record or run depends on it.
"""

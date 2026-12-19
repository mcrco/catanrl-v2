"""Game review: an archived site game analyzed by a search from each mover's seat."""

import json

import pytest

from catanatron.models.player import Color
from catanatron.players import register_builtins
from catanatron.serialization import state_to_json
from catanatron.server.config import GameConfig, new_game

from catanrl.bridge.agent import action_key
from catanrl.bridge.analysis import (
    GRADES,
    NOISE,
    Analyst,
    _curve,
    accuracy,
    engine_options,
    grade,
    load_engines,
    stakes,
)

from tests.bridge.bridge_games import tiny_agent

DIMS = {"max_players": 3, "max_tiles": 19, "max_nodes": 54, "max_edges": 72}


def _record(num_players=3):
    """An archive record as catanatron-server writes one: the room and the final document."""
    register_builtins()
    config = GameConfig.from_json({"num_players": num_players, "vps_to_win": 6})
    game = new_game(config, b"\x07" * 32, "g-1")
    from catanatron.players.weighted_random import WeightedRandomPlayer

    bots = {c: WeightedRandomPlayer(c) for c in game.state.colors}
    while game.winning_color() is None and game.state.num_turns < 400:
        color = game.state.current_color()
        game.execute(bots[color].decide(game, game.playable_actions))
    seats = [{"seat": i, "color": c.value, "kind": "remote", "name": f"p{i}"} for i, c in enumerate(Color) if i < num_players]
    return {"room": {"id": "r1", "name": "test", "config": config.to_json(), "seats": seats, "game_id": "g-1"},
            "final_state": json.loads(json.dumps(state_to_json(game)))}, None


def test_grades_and_accuracy_follow_the_loss():
    assert grade(0.0) == "good" and grade(1.4) == "good"
    assert grade(1.5) == "bad" and grade(4.9) == "bad" and grade(5.0) == "blunder"
    assert [name for name, _ in GRADES] == ["good", "bad"]
    assert accuracy([0.0, 0.0]) == 100 and accuracy([]) is None
    assert accuracy([0.0, 5.0]) < accuracy([0.0, 1.0]) < 100
    # Weighted by stakes: a blunder where nothing was at stake costs nothing.
    assert accuracy([0.0, 20.0], [1.0, 0.0]) == 100 and accuracy([0.0, 20.0], [0.0, 1.0]) == 0
    assert accuracy([0.0, 20.0], [0.0, 0.0]) == accuracy([0.0, 20.0])


def test_great_and_brilliant_are_the_best_move_where_a_shallower_player_goes_wrong():
    doc = {"action_records": [], "colors": ["RED", "BLUE"]}
    a, b, c = ["RED", "BUILD_ROAD", [0, 1]], ["RED", "BUILD_ROAD", [1, 2]], ["RED", "END_TURN", None]

    def root(values, visits=(900, 100, 24), priors=None):
        stats = {action_key(x): (x, q, n) for x, q, n in zip((a, b, c), values, visits)}
        last = {"seat": 0, "colors": ["RED", "BLUE"], "value": [0.55, 0.45], "actions": stats}
        if priors is not None:
            last["priors"] = {action_key(x): p for x, p in zip((a, b, c), priors)}
        return last

    full = (0.60, 0.56, 0.40)  # the search: a is best, b gives up 4 points, c 20
    instinct_b = root(full, priors=(0.2, 0.7, 0.1))  # the network's first choice is b
    # The best move where the network's first choice is the best move too: good, no more.
    assert Analyst._grade(doc, a, root(full, priors=(0.7, 0.2, 0.1)))[1]["g"] == "good"
    assert Analyst._grade(doc, a, root(full))[1]["g"] == "good"  # (a root without priors)
    # Where the first choice would have been bad: great. Playing that choice is bad.
    move = Analyst._grade(doc, a, instinct_b)[1]
    assert move["g"] == "great" and move["z"] == [b, 560]
    assert Analyst._grade(doc, b, instinct_b)[1]["g"] == "bad"
    assert Analyst._grade(doc, c, instinct_b)[1]["g"] == "blunder"
    # A first choice within the good band of the best move makes nothing great.
    assert Analyst._grade(doc, a, root((0.60, 0.59, 0.40), priors=(0.2, 0.7, 0.1)))[1]["g"] == "good"
    # A shallow search that finds the move leaves it great; one that goes for b makes it brilliant.
    found = dict(move)
    Analyst._deepen(found, a, instinct_b, root((0.58, 0.50, 0.40), visits=(40, 20, 4)), 2)
    assert found["g"] == "great" and found["y"] == [a, 600]
    Analyst._deepen(move, a, instinct_b, root((0.50, 0.58, 0.40), visits=(20, 40, 4)), 2)
    assert move["g"] == "brilliant" and move["y"] == [b, 560]


def test_stakes_are_the_best_value_over_the_mean():
    alike = {"a": (None, 0.50, 10), "b": (None, 0.50, 10)}
    split = {"a": (None, 0.60, 10), "b": (None, 0.40, 10), "c": (None, 0.20, 0)}
    assert stakes(alike, 2) == 0.0 and abs(stakes(split, 2) - 10.0) < 1e-9
    assert stakes({"a": (None, 0.9, 5)}, 2) == 0.0  # one searched option: no choice to weigh


def test_the_curve_shows_the_movers_best_move():
    # The mover's chance is its best move's value; the others share the rest as the root values them.
    assert _curve([0.40, 0.60], 0, 0.45, 2) == [450, 550]
    assert _curve([0.30, 0.20, 0.40], 2, 0.50, 3) == [300, 200, 500]
    assert _curve([0.50, 0.0, 0.0], 0, 0.70, 3) == [700, 150, 150]  # nothing to share by: evenly
    assert _curve([0.40, 0.60], 0, float("-inf"), 2) == [400, 600]  # no searched move: the root's values


def test_an_engine_entry_sets_the_analysts_options(tmp_path):
    path = tmp_path / "analyst.yaml"
    path.write_text("""
server: wss://example.test
engines:
  - {label: deep, spec: "MCTS:x", onnx: {threads: 2, quantize: int8}, recheck: null, shallow: 64, chunk: 32}
  - {label: old, spec: "MCTS:x", onnx_threads: 4}
  - {label: plain, spec: "MCTS:x"}
""")
    _, engines = load_engines(str(path))
    assert engine_options(engines[0]) == {"onnx": {"threads": 2, "quantize": "int8"}, "recheck": None, "shallow": 64,
                                          "chunk": 32}
    assert engine_options(engines[1]) == {"onnx": 4} and engine_options(engines[2]) == {"onnx": "auto"}
    path.write_text("engines:\n  - {label: bad, spec: 'MCTS:x', onnx: {quantize: fp8}}\n")
    with pytest.raises(ValueError, match="quantize"):
        load_engines(str(path))
    _, live = load_engines("deploy/analyst.yaml")
    assert all(engine_options(e)["recheck"] is None and ":sims=2048:" in e["spec"] for e in live)
    assert all(engine_options(e)["shallow"] == 256 for e in live)


def test_an_archived_game_is_analyzed_move_by_move():
    record, _ = _record()
    analyst = Analyst(tiny_agent("MCTS", "full", DIMS, sims=16, dets=1, root="gumbel", gumbel_m=32), label="tiny",
                      recheck=64, shallow=8)
    result = analyst.analyze(record)
    json.dumps(result)  # integers and strings only: the lobby takes no floats
    log = record["final_state"]["action_records"]
    colors = record["final_state"]["colors"]
    assert result["version"] == 3 and result["engine"]["shallow"] == 8
    assert result["summary"]["decisions"] == len(result["moves"]) > 20
    assert analyst.agent.stats.get("decisions", 0) >= len(result["moves"])
    assert not [k for k in analyst.agent.stats if k.startswith("fallback")]
    for index, values in result["evals"]:
        assert len(values) == len(colors) and abs(sum(values) - 1000) <= len(colors)
    for move in result["moves"]:
        assert move["c"] == log[move["i"]][0][0]
        assert move["b"] >= move["p"]
        assert move["g"] in {"brilliant", "great", "good", "bad", "blunder"}
        loss = (move["b"] - move["p"]) / 10
        if move["g"] in ("great", "brilliant"):
            # Within the noise of the best move, where the network's first choice was another, bad one.
            assert loss < NOISE + 0.1 and move["z"][0] != log[move["i"]][0]
            assert grade((move["b"] - move["z"][1]) / 10 + 0.1) != "good"
        else:  # (to the per-mille rounding of the two values)
            assert move["g"] in {grade(max(0.0, loss - 0.1)), grade(loss + 0.1)}
        if "z" in move:  # (a small search's first choice can be valued over its most visited)
            assert isinstance(move["z"][1], int) and len(move["z"][0]) == 3
        assert all(isinstance(v, int) for v in (move["p"], move["b"], move["n"]))
    assert set(result["summary"]["accuracy"]) <= set(colors)
    # Every move graded bad or worse was searched again, deeper, and kept that grade.
    rechecked = [m for m in result["moves"] if "d" in m]
    assert result["summary"]["rechecked"] == len(rechecked) > 0 and all(m["d"] == 64 for m in rechecked)
    assert all(isinstance(m["s"], int) and m["s"] >= 0 for m in result["moves"])
    assert [e[0] for e in result["evals"]] == sorted(e[0] for e in result["evals"])


def test_searching_decisions_together_reviews_the_game_as_one_at_a_time():
    record, _ = _record()
    spec = dict(sims=16, dets=1, root="gumbel", gumbel_m=32)
    one = Analyst(tiny_agent("MCTS", "full", DIMS, **spec), label="tiny", onnx=None, chunk=1, recheck=None).analyze(record)
    many = Analyst(tiny_agent("MCTS", "full", DIMS, **spec), label="tiny", onnx=None, chunk=64, recheck=None).analyze(record)
    assert [m["i"] for m in one["moves"]] == [m["i"] for m in many["moves"]]
    same = sum(a["a"] == b["a"] and a["g"] == b["g"] for a, b in zip(one["moves"], many["moves"]))
    assert same >= 0.95 * len(one["moves"])


def test_onnx_runtime_reviews_as_torch_does():
    import pytest

    pytest.importorskip("onnxruntime")
    record, _ = _record()
    spec = dict(sims=16, dets=1, root="gumbel", gumbel_m=32)
    plain = Analyst(tiny_agent("MCTS", "full", DIMS, **spec), label="tiny", onnx=None, recheck=None).analyze(record)
    analyst = Analyst(tiny_agent("MCTS", "full", DIMS, **spec), label="tiny", onnx=1, recheck=None)
    fast = analyst.analyze(record)
    inner = getattr(analyst.agent.native.evaluator, "evaluator", analyst.agent.native.evaluator)
    assert type(inner).__name__ == "OnnxEvaluator" and inner.checked and inner.rows > 0
    same = sum(a["a"] == b["a"] for a, b in zip(plain["moves"], fast["moves"]))
    assert len(fast["moves"]) == len(plain["moves"]) and same >= 0.9 * len(plain["moves"])



def test_int8_onnx_runtime_stays_close_to_torch():
    import pytest

    pytest.importorskip("onnxruntime")
    import numpy as np

    from catanrl.bridge.analysis import OnnxEvaluator

    record, _ = _record()
    analyst = Analyst(tiny_agent("MCTS", "full", DIMS, sims=16, dets=1), label="tiny", onnx=None, recheck=None)
    analyst.analyze(record)
    torch_eval = getattr(analyst.agent.native.evaluator, "evaluator", analyst.agent.native.evaluator)
    rows = np.random.default_rng(0).random((32, torch_eval.obs_size), dtype=np.float32)
    int8 = OnnxEvaluator(torch_eval, threads=1, quantize="int8")
    logits, values = int8(rows)
    expected_logits, expected_values = torch_eval(rows)
    assert int8.checked and np.array_equal(np.isfinite(logits), np.isfinite(expected_logits))
    assert float(np.abs(values - expected_values).max()) < 0.15
    with pytest.raises(ValueError, match="quantize"):
        OnnxEvaluator(torch_eval, quantize="fp8")


class _Refusing:
    """A pool whose first ``n`` adds refuse the position as likely worlds do."""

    def __init__(self, pool, n):
        self.pool, self.n = pool, n

    def add(self, *args, **kwargs):
        if self.n > 0:
            self.n -= 1
            raise ValueError("likely worlds need a position whose hidden cards have at most 65536 possible deals")
        return self.pool.add(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self.pool, name)


def test_likely_worlds_and_the_sampling_fallback():
    record, _ = _record()
    spec = dict(sims=16, dets=2, root="gumbel", gumbel_m=32)
    analyst = Analyst(tiny_agent("MCTS", "full", DIMS, world_choice="likely", **spec), label="tiny", onnx=None,
                      recheck=None)
    analyst.agent.likely = True
    analyst._fallback_args = (tiny_agent("MCTS", "full", DIMS, **spec), "cpu", 64, None)
    plain = analyst.analyze(record)
    assert analyst.fallback is None  # (a 3-player position of this game always lists)
    analyst.agent.native.pool = _Refusing(analyst.agent.native.pool, 5)
    mixed = analyst.analyze(record)
    # The refused positions went to the sampling searcher: every decision is still searched.
    assert analyst.fallback is not None
    assert [e[0] for e in mixed["evals"]] == [e[0] for e in plain["evals"]]
    assert not [k for k in analyst.agent.stats if k.startswith("fallback")]

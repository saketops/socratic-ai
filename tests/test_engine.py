import os
import engine


def test_strategy_baseline():
    name, _ = engine.strategy(None, None, hint_level=0)
    assert name == "Diagnostic questioning"
    name, _ = engine.strategy({"correctness": 80, "reasoning": 80, "completeness": 40}, {"items": []}, hint_level=0)
    assert name == "Gap probing"


def test_db_turn_and_policy_roundtrip(tmp_path, monkeypatch):
    # isolate DB
    monkeypatch.setattr(engine, "DB", tmp_path / "test.sqlite3")
    learner = "L1"
    engine.save_turn(learner, "Math", "Q", "A", {"correctness": 50, "reasoning": 50, "completeness": 50}, {"items": []}, "Probe_Why", 0,
                     action="Probe_Why", reward=0.1, reward_detail={"total": 0.1}, belief_state="{}", policy_scores={"Probe_Why": 1.0})
    rows = engine.history(learner)
    assert len(rows) == 1
    assert rows[0]["action"] == "Probe_Why"
    assert rows[0]["reward"] == 0.1
    last = engine.last_assessed_turn(learner, "Math")
    assert last["id"] == rows[0]["id"]

    engine.save_policy(learner, '{"ok":true}')
    assert engine.load_policy(learner) == '{"ok":true}'

    tid = engine.save_trial(learner, "Math", "Q", "direct", "ans")
    engine.rate_trial(learner, tid, 80, 70, "good")
    trs = engine.trials(learner)
    assert trs[0]["completeness"] == 80

    engine.delete_learner(learner)
    assert engine.history(learner) == []
    assert engine.load_policy(learner) is None

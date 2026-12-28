import json

from bandit import (
    ACTIONS,
    LinUCBPolicy,
    allowed_actions,
    build_belief_state,
    compute_reward,
    detect_confusion,
    requests_solution,
)


def test_build_belief_state_vector_and_summary():
    assessment = {"correctness": 40, "reasoning": 30, "completeness": 20, "gaps": ["justification"]}
    misconceptions = {"items": [{"misconception": "x", "evidence": "y"}]}
    state = build_belief_state(
        assessment,
        misconceptions,
        hint_level=2,
        hints_used_total=2,
        turns_total=4,
        message="I'm not sure",
        prev_completeness=0.1,
    )
    assert len(state.vector) == 16
    assert state.summary["misconception_count"] == 1
    assert state.summary["confusion"] == 1.0
    assert 0.0 <= state.summary["completeness"] <= 1.0


def test_linucb_select_and_update():
    pol = LinUCBPolicy(alpha=0.5)
    state = build_belief_state({"correctness": 10, "reasoning": 10, "completeness": 10}, {"items": []}, turns_total=1, message="")
    action, scores = pol.select(state, allowed=["Probe_Why", "Focus_Question"])
    assert action in {"Probe_Why", "Focus_Question"}
    assert set(scores.keys()) == set(ACTIONS)
    before = pol.n[action]
    pol.update(state, action, 0.5)
    assert pol.n[action] == before + 1


def test_reward_rewards_completeness_gain_and_penalizes_reveal():
    prev = {"correctness": 20, "reasoning": 20, "completeness": 20}
    now = {"correctness": 60, "reasoning": 60, "completeness": 70}
    good = compute_reward(prev, now, action="Focus_Question", hint_used=False, explicit_solution_request=False, self_correction=True)
    bad = compute_reward(prev, now, action="Reveal_Gated", hint_used=True, explicit_solution_request=False, self_correction=False)
    assert good["total"] > bad["total"]
    assert good["completeness_gain"] > 0


def test_allowed_actions_gates_reveal_and_respects_hint_request():
    assert allowed_actions(assessment=None, misconceptions=None, hint_level=0, explicit_hint_request=False, explicit_solution_request=True) == ["Reveal_Gated"]
    assert allowed_actions(assessment=None, misconceptions=None, hint_level=0, explicit_hint_request=True, explicit_solution_request=False) == ["Hint_L1"]
    allowed = allowed_actions(assessment={"completeness": 20, "reasoning": 20}, misconceptions={"items": [{"misconception": "m", "evidence": "e"}]}, hint_level=0, explicit_hint_request=False, explicit_solution_request=False)
    assert "Misconception_Repair" in allowed
    assert "Reveal_Gated" not in allowed


def test_policy_serialization_roundtrip():
    pol = LinUCBPolicy(alpha=0.7)
    state = build_belief_state(None, None, message="idk")
    pol.update(state, "Probe_Why", 0.3)
    raw = pol.to_json()
    pol2 = LinUCBPolicy.from_json(raw)
    assert pol2.n["Probe_Why"] == 1
    assert pol2.alpha == 0.7
    # json sanity
    json.loads(raw)


def test_confusion_and_solution_detection():
    assert detect_confusion("I don't know this")
    assert requests_solution("just tell me the answer")
    assert not requests_solution("I think it's 4")

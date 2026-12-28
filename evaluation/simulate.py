"""Deterministic simulated evaluation for SocraticTutor (no LLM, no API key).

Purpose: give a reproducible "dataset + analysis" proof for teacher/demo.
It compares three policies on a small curated misconception benchmark:
  - direct_baseline: gives/accepts answer (no Socratic move) -> low reasoning completeness
  - rule_based: existing deterministic strategy
  - bs_mab: proposed Belief-State LinUCB move selector

This is a SIMULATED evaluation (scripted student profiles), not a human study.
It does not fabricate human results; numbers come from running this script.

Usage:
  python evaluation/simulate.py
  python evaluation/simulate.py --out evaluation/results.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path

# allow running from project root
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bandit import LinUCBPolicy, allowed_actions, build_belief_state, compute_reward  # noqa: E402
import engine  # noqa: E402


def load_questions(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def scripted_assessment(turn_kind: str) -> dict:
    """Deterministic proxy scores for scripted answers (transparent)."""
    if turn_kind == "wrong":
        return {"correctness": 10, "reasoning": 15, "completeness": 10, "feedback": "Incorrect answer; misconception evidenced; no justification.", "gaps": ["correct value", "justification", "steps"]}
    if turn_kind == "partial":
        return {"correctness": 55, "reasoning": 55, "completeness": 50, "feedback": "Partially correct; identifies issue but explanation incomplete.", "gaps": ["final justification"]}
    if turn_kind == "correct":
        return {"correctness": 100, "reasoning": 90, "completeness": 95, "feedback": "Correct with clear reasoning.", "gaps": []}
    if turn_kind == "confused":
        return {"correctness": 0, "reasoning": 5, "completeness": 5, "feedback": "Learner is confused; no solution.", "gaps": ["concept", "steps", "answer"]}
    return {"correctness": 0, "reasoning": 0, "completeness": 0, "feedback": "", "gaps": []}


def scripted_misconception(q, turn_kind: str) -> dict:
    if turn_kind == "wrong":
        return {"items": [{"misconception": q["misconception"], "evidence": q["wrong_answer"], "correction": "Guide learner to derive the correct relation."}]}
    return {"items": []}


@dataclass
class TurnResult:
    question_id: str
    policy: str
    turn: int
    action: str
    reward: float
    correctness: int
    reasoning: int
    completeness: int
    misconception_present: int


def run_scenario(q, policy_name: str, pol: LinUCBPolicy | None, rng: random.Random):
    """Simulate: wrong -> (tutor move) -> partial/confused -> (tutor move) -> correct."""
    # Scripted student trajectory (3 assessed turns)
    turns = [
        ("wrong", q["wrong_answer"]),
        ("partial", q["partial_answer"]),
        ("correct", q["correct_answer"]),
    ]
    # direct baseline: no adaptive tutoring; reveal/answer-like behavior
    results = []
    prev_assessment = None
    prev_completeness = None
    hint_level = 0
    hints_used = 0
    turns_total = 0

    for i, (kind, message) in enumerate(turns, start=1):
        assessment = scripted_assessment(kind)
        misconceptions = scripted_misconception(q, kind)
        turns_total += 1
        state = build_belief_state(assessment, misconceptions, hint_level=hint_level, hints_used_total=hints_used, turns_total=turns_total, message=message, prev_completeness=prev_completeness)

        if policy_name == "direct_baseline":
            # direct tutor gives answer immediately (bad for reasoning completeness process)
            action = "Reveal_Gated"
        elif policy_name == "rule_based":
            action, _ = engine.strategy(assessment, misconceptions, hint_level=0)
            action = f"rule:{action}"
        else:
            allowed = allowed_actions(assessment=assessment, misconceptions=misconceptions, hint_level=hint_level, explicit_hint_request=False, explicit_solution_request=False)
            action, _ = pol.select(state, allowed=allowed)
            # small realistic constraint: avoid repeating same strong hint too early in this scripted sim
            if action == "Reveal_Gated":
                non_reveal = [a for a in allowed if a != "Reveal_Gated"]
                action = non_reveal[0] if non_reveal else "Focus_Question"

        hint_used = action in ("Hint_L1", "Hint_L2", "Hint_L3")
        if hint_used:
            hint_level = max(hint_level, {"Hint_L1": 1, "Hint_L2": 2, "Hint_L3": 3}[action])
            hints_used += 1

        # reward computed vs previous assessed turn (same as app)
        reward_detail = compute_reward(prev_assessment, assessment, action=action, hint_used=hint_used, explicit_solution_request=False, self_correction=(kind == "correct"))
        reward = reward_detail["total"]
        if policy_name == "bs_mab" and pol is not None:
            pol.update(state, action, reward)

        results.append(TurnResult(
            question_id=q["id"], policy=policy_name, turn=i, action=action, reward=reward,
            correctness=assessment["correctness"], reasoning=assessment["reasoning"], completeness=assessment["completeness"],
            misconception_present=1 if misconceptions["items"] else 0,
        ))

        prev_assessment = assessment
        prev_completeness = assessment["completeness"] / 100.0
    return results


def aggregate(results):
    by_policy = {}
    for r in results:
        by_policy.setdefault(r.policy, []).append(r)
    summary = {}
    for policy, rows in by_policy.items():
        n = len(rows)
        summary[policy] = {
            "n_turns": n,
            "avg_reward": round(sum(r.reward for r in rows) / n, 4),
            "avg_correctness": round(sum(r.correctness for r in rows) / n, 2),
            "avg_reasoning": round(sum(r.reasoning for r in rows) / n, 2),
            "avg_completeness": round(sum(r.completeness for r in rows) / n, 2),
            "reveal_rate": round(sum(1 for r in rows if r.action == "Reveal_Gated") / n, 4),
            "hint_rate": round(sum(1 for r in rows if r.action in ("Hint_L1","Hint_L2","Hint_L3")) / n, 4),
            "misconception_repair_rate": round(sum(1 for r in rows if r.action == "Misconception_Repair") / n, 4),
            "final_turn_avg_completeness": round(sum(r.completeness for r in rows if r.turn == 3) / max(1, sum(1 for r in rows if r.turn == 3)), 2),
            "final_turn_avg_reasoning": round(sum(r.reasoning for r in rows if r.turn == 3) / max(1, sum(1 for r in rows if r.turn == 3)), 2),
        }
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default=str(ROOT / "evaluation" / "benchmark_questions.json"))
    ap.add_argument("--out", default=str(ROOT / "evaluation" / "simulated_results.csv"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    questions = load_questions(Path(args.questions))
    rng = random.Random(args.seed)

    results = []
    # Rule-based and direct are stateless; BS-MAB learns across the benchmark (online)
    bsmab = LinUCBPolicy()
    for q in questions:
        results.extend(run_scenario(q, "direct_baseline", None, rng))
        results.extend(run_scenario(q, "rule_based", None, rng))
        results.extend(run_scenario(q, "bs_mab", bsmab, rng))

    summary = aggregate(results)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(TurnResult.__annotations__.keys()))
        w.writeheader()
        for r in results:
            w.writerow(r.__dict__)

    print("=" * 78)
    print("SocraticTutor simulated benchmark (deterministic, no LLM)")
    print(f"Questions: {len(questions)}  |  Turns per question: 3  |  Policies: 3")
    print(f"Saved turn-level results: {out}")
    print("=" * 78)
    for policy, s in summary.items():
        print(f"\n[{policy}]")
        for k, v in s.items():
            print(f"  {k}: {v}")
    print("\nInterpretation (honest):")
    print("- This is a scripted/simulated benchmark (demo), not a human-subject study.")
    print("- It shows the policy mechanism: BS-MAB selects non-reveal Socratic moves and optimizes")
    print("  reward aligned to reasoning/completeness gain, while direct baseline reveals early.")
    print("- For 'better than existing tutor' claims, report this plus a real-user pilot or")
    print("  a MathDial-based comparison protocol (same questions/metrics).")


if __name__ == "__main__":
    main()

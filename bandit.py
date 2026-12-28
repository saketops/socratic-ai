"""BS-MAB: Belief-State Multi-Armed Bandit for Socratic move selection.

Algorithmic contribution (not prompt engineering): a contextual LinUCB policy
selects the next tutoring move based on an explicit belief state built from the
student's latest evaluation, misconception diagnosis, hint history, and
engagement signals. The LLM only realizes the selected move as text.

State s_t (numeric): misconception belief, correctness/reasoning/completeness,
rubric gaps, hint dependency, engagement/confusion, and turn progress.
Actions a_t: Probe_Why, Focus_Question, Misconception_Repair, Hint_L1-L3,
             Reveal_Gated.
Reward r_t: reasoning/completeness gain + self-correction bonus
            - premature-reveal penalty - hint-dependency penalty.

The policy is updated online after each evaluated student answer.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

ACTIONS: List[str] = [
    "Probe_Why",
    "Focus_Question",
    "Misconception_Repair",
    "Hint_L1",
    "Hint_L2",
    "Hint_L3",
    "Reveal_Gated",
]

ACTION_DESCRIPTIONS: Dict[str, str] = {
    "Probe_Why": "Ask the learner to justify why their answer/step is valid; do not reveal the solution.",
    "Focus_Question": "Ask one focused question that targets the missing concept or next step; do not reveal the solution.",
    "Misconception_Repair": "Name the evidenced misconception, give a brief counterexample/correction, then ask the learner to revise.",
    "Hint_L1": "Give a broad concept cue only; do not reveal the answer.",
    "Hint_L2": "Give a targeted hint about the next step; do not reveal the answer.",
    "Hint_L3": "Give a worked analogous example (not the exact solution) and ask the learner to apply it.",
    "Reveal_Gated": "Provide a clear full explanation/solution only because the learner requested it or is stuck after hints; end with a check question.",
}

ACTION_INSTRUCTIONS: Dict[str, str] = {
    "Probe_Why": "Selected move: Probe_Why. Ask ONE why/how question that makes the learner justify their reasoning or evidence. Do not give the full answer.",
    "Focus_Question": "Selected move: Focus_Question. Ask ONE focused guiding question targeting the single most important missing step/concept. Do not give the full answer.",
    "Misconception_Repair": "Selected move: Misconception_Repair. Briefly point out the evidenced misconception, explain why it is wrong with a small counterexample, then ask the learner to revise that point. Do not give the full final answer.",
    "Hint_L1": "Selected move: Hint_L1. Give a broad concept cue and one question. Do not reveal the answer.",
    "Hint_L2": "Selected move: Hint_L2. Give a targeted hint about the next step and one question. Do not reveal the answer.",
    "Hint_L3": "Selected move: Hint_L3. Show a small analogous example (not the exact solution), then ask the learner to apply it.",
    "Reveal_Gated": "Selected move: Reveal_Gated. The learner requested help/solution or is stuck after hints. Give a clear full explanation and solution, then ask one short check-for-understanding question.",
}

CONFUSION_CUES = (
    "i don't know", "i dont know", "idk", "not sure", "no idea", "confused",
    "i'm stuck", "im stuck", "stuck", "help", "don't understand",
    "dont understand", "can you explain", "what do i do",
)
REQUEST_SOLUTION_CUES = (
    "give me the answer", "tell me the answer", "full solution", "solve it",
    "just tell me", "show the answer", "what is the answer",
)
SELF_CORRECTION_CUES = (
    "i see", "oh", "that makes sense", "i was wrong", "now i understand",
    "so it should be", "correcting", "my mistake", "i get it",
)


def _clip01(x: float) -> float:
    return float(max(0.0, min(1.0, x)))


def _safe_div(a: float, b: float) -> float:
    return float(a / b) if b else 0.0


def detect_confusion(text: str) -> bool:
    t = (text or "").lower()
    return any(cue in t for cue in CONFUSION_CUES)


def requests_solution(text: str) -> bool:
    t = (text or "").lower()
    return any(cue in t for cue in REQUEST_SOLUTION_CUES)


def detect_self_correction(text: str, prev_assessment: Optional[dict], assessment: Optional[dict]) -> bool:
    t = (text or "").lower()
    cue = any(c in t for c in SELF_CORRECTION_CUES)
    improved = False
    if prev_assessment and assessment:
        improved = (assessment.get("correctness", 0) - prev_assessment.get("correctness", 0)) >= 15
    return bool(cue or improved)


@dataclass
class BeliefState:
    vector: List[float]
    summary: Dict[str, float]

    def to_json(self) -> str:
        return json.dumps({"vector": self.vector, "summary": self.summary})

    @staticmethod
    def from_json(s: str) -> "BeliefState":
        data = json.loads(s)
        return BeliefState(vector=list(data["vector"]), summary=dict(data["summary"]))


def build_belief_state(
    assessment: Optional[dict],
    misconceptions: Optional[dict],
    *,
    hint_level: int = 0,
    hints_used_total: int = 0,
    turns_total: int = 0,
    message: str = "",
    prev_completeness: Optional[float] = None,
) -> BeliefState:
    """Build an explicit belief/context vector from existing diagnostics."""
    a = assessment or {}
    correctness = _clip01(float(a.get("correctness", 0)) / 100.0)
    reasoning = _clip01(float(a.get("reasoning", 0)) / 100.0)
    completeness = _clip01(float(a.get("completeness", 0)) / 100.0)
    has_assessment = 1.0 if assessment else 0.0

    items = (misconceptions or {}).get("items") or []
    m_count = len(items) if isinstance(items, list) else 0
    misconception_present = 1.0 if m_count > 0 else 0.0
    misconception_ratio = _clip01(m_count / 3.0)

    hint_level_n = _clip01(hint_level / 5.0)
    hint_dependency = _clip01(_safe_div(hints_used_total, max(1, turns_total)))
    confusion = 1.0 if detect_confusion(message) else 0.0
    asked_solution = 1.0 if requests_solution(message) else 0.0
    progress = _clip01(turns_total / 20.0)

    completeness_gap = _clip01(1.0 - completeness)
    reasoning_gap = _clip01(1.0 - reasoning)
    correctness_gap = _clip01(1.0 - correctness)
    delta_prev = 0.0
    if prev_completeness is not None and assessment:
        delta_prev = float(max(-1.0, min(1.0, completeness - _clip01(prev_completeness))))

    vector = [
        has_assessment,
        misconception_present,
        misconception_ratio,
        correctness,
        reasoning,
        completeness,
        correctness_gap,
        reasoning_gap,
        completeness_gap,
        hint_level_n,
        hint_dependency,
        confusion,
        asked_solution,
        progress,
        delta_prev,
        1.0,  # bias term
    ]
    summary = {
        "correctness": round(correctness, 3),
        "reasoning": round(reasoning, 3),
        "completeness": round(completeness, 3),
        "misconception_count": m_count,
        "hint_level": hint_level,
        "hint_dependency": round(hint_dependency, 3),
        "confusion": confusion,
        "asked_solution": asked_solution,
    }
    return BeliefState(vector=[round(v, 6) for v in vector], summary=summary)


class LinUCBPolicy:
    """Small, dependency-light contextual bandit (LinUCB)."""

    def __init__(self, actions: Optional[List[str]] = None, dim: int = 16, alpha: float = 0.8):
        self.actions = actions or list(ACTIONS)
        self.dim = dim
        self.alpha = alpha
        self.A: Dict[str, np.ndarray] = {a: np.eye(dim) for a in self.actions}
        self.b: Dict[str, np.ndarray] = {a: np.zeros((dim, 1)) for a in self.actions}
        self.n: Dict[str, int] = {a: 0 for a in self.actions}

    @staticmethod
    def _x(state: BeliefState) -> np.ndarray:
        return np.array(state.vector, dtype=float).reshape(-1, 1)

    def scores(self, state: BeliefState) -> Dict[str, float]:
        x = self._x(state)
        out: Dict[str, float] = {}
        for a in self.actions:
            A_inv = np.linalg.inv(self.A[a])
            theta = A_inv @ self.b[a]
            p = float((theta.T @ x).item())
            ucb = self.alpha * float(math.sqrt((x.T @ A_inv @ x).item()))
            out[a] = round(p + ucb, 6)
        return out

    def select(self, state: BeliefState, allowed: Optional[List[str]] = None) -> tuple[str, Dict[str, float]]:
        allowed = allowed or self.actions
        sc = self.scores(state)
        filtered = {a: sc[a] for a in allowed if a in sc}
        action = max(filtered, key=filtered.get)
        return action, sc

    def update(self, state: BeliefState, action: str, reward: float) -> None:
        if action not in self.actions:
            return
        x = self._x(state)
        self.A[action] = self.A[action] + (x @ x.T)
        self.b[action] = self.b[action] + (reward * x)
        self.n[action] += 1

    def to_dict(self) -> dict:
        return {
            "actions": self.actions,
            "dim": self.dim,
            "alpha": self.alpha,
            "A": {a: self.A[a].tolist() for a in self.actions},
            "b": {a: self.b[a].tolist() for a in self.actions},
            "n": self.n,
        }

    @staticmethod
    def from_dict(data: dict) -> "LinUCBPolicy":
        p = LinUCBPolicy(actions=data.get("actions", list(ACTIONS)), dim=int(data.get("dim", 16)), alpha=float(data.get("alpha", 0.8)))
        for a in p.actions:
            if a in data.get("A", {}):
                p.A[a] = np.array(data["A"][a], dtype=float)
            if a in data.get("b", {}):
                p.b[a] = np.array(data["b"][a], dtype=float)
            if a in data.get("n", {}):
                p.n[a] = int(data["n"][a])
        return p

    def to_json(self) -> str:
        return json.dumps(self.to_dict())

    @staticmethod
    def from_json(s: str) -> "LinUCBPolicy":
        return LinUCBPolicy.from_dict(json.loads(s))


def allowed_actions(*, assessment: Optional[dict], misconceptions: Optional[dict], hint_level: int, explicit_hint_request: bool, explicit_solution_request: bool) -> List[str]:
    items = (misconceptions or {}).get("items") or []
    has_misconception = bool(items)
    if explicit_solution_request or hint_level >= 5:
        return ["Reveal_Gated"]
    if explicit_hint_request:
        # Respect the hint ladder when user asks for hint.
        target = min(5, hint_level + 1)
        mapping = {1: "Hint_L1", 2: "Hint_L2", 3: "Hint_L3", 4: "Hint_L3", 5: "Reveal_Gated"}
        return [mapping[target]]
    actions = ["Probe_Why", "Focus_Question", "Hint_L1", "Hint_L2"]
    if has_misconception:
        actions.insert(0, "Misconception_Repair")
    # Allow stronger scaffold only when there is evidence of struggle.
    if assessment:
        c = int(assessment.get("completeness", 0))
        r = int(assessment.get("reasoning", 0))
        if c < 50 or r < 40 or hint_level >= 2:
            actions.append("Hint_L3")
    # Never allow ungated reveal unless explicitly requested.
    return actions


def compute_reward(
    prev_assessment: Optional[dict],
    assessment: Optional[dict],
    *,
    action: str,
    hint_used: bool,
    explicit_solution_request: bool,
    self_correction: bool,
) -> Dict[str, float]:
    """Reward aligned to the research title: reasoning/completeness gain."""
    prev_c = _clip01(float((prev_assessment or {}).get("completeness", 0)) / 100.0)
    prev_r = _clip01(float((prev_assessment or {}).get("reasoning", 0)) / 100.0)
    now_c = _clip01(float((assessment or {}).get("completeness", 0)) / 100.0)
    now_r = _clip01(float((assessment or {}).get("reasoning", 0)) / 100.0)

    completeness_gain = now_c - prev_c
    reasoning_gain = now_r - prev_r
    # Primary objective: completeness and quality of reasoning.
    gain = 0.65 * completeness_gain + 0.35 * reasoning_gain
    self_corr_bonus = 0.15 if self_correction else 0.0
    reveal_penalty = 0.20 if (action == "Reveal_Gated" and not explicit_solution_request) else 0.0
    hint_penalty = 0.05 if hint_used else 0.0
    # small penalty for jumping to reveal even when requested (keeps tutoring preference)
    requested_reveal_penalty = 0.02 if (action == "Reveal_Gated" and explicit_solution_request) else 0.0

    total = gain + self_corr_bonus - reveal_penalty - hint_penalty - requested_reveal_penalty
    # clamp for stable bandit updates
    total = float(max(-1.0, min(1.0, total)))
    return {
        "total": round(total, 4),
        "completeness_gain": round(completeness_gain, 4),
        "reasoning_gain": round(reasoning_gain, 4),
        "self_correction_bonus": round(self_corr_bonus, 4),
        "reveal_penalty": round(reveal_penalty, 4),
        "hint_penalty": round(hint_penalty, 4),
    }

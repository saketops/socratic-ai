# SocraticTutor – Novelty, Dataset, and Analysis (Teacher-Ready)

## 1) Project title (from your proposal)
**Evaluating the Impact of Socratic AI Tutoring on the Completeness and Quality of Student Reasoning.**

## 2) What the system does (current implementation)
SocraticTutor is a Streamlit + Groq tutoring system that:
- conducts Socratic tutoring (one focused question at a time),
- evaluates learner answers (correctness, reasoning, completeness, feedback) using an LLM-as-judge,
- detects misconceptions from the learner answer,
- applies a progressive 5-level hint ladder with reveal gating,
- logs turns locally in SQLite (`tutor_data.sqlite3`) and shows a learner dashboard,
- supports paired comparison: **Direct answer vs Socratic+BS-MAB**.

Core files: `app.py` (orchestration/UI), `bandit.py` (BS-MAB policy), `engine.py` (storage/baseline rules), `evaluator.py` (evaluation/misconception detection).

---

## 3) Best existing baseline (for comparison)
**MathDial (Macina et al., EMNLP Findings 2023)** – “MathDial: A Dialogue Tutoring Dataset with Rich Pedagogical Properties Grounded in Math Reasoning Problems.”
- Paper: https://arxiv.org/abs/2305.14536
- Code/data: https://github.com/eth-nlped/mathdial

### Why MathDial is the right baseline
- Real Socratic math tutoring (not just answer generation).
- Grounded in math problems and student confusions; includes teacher/tutor moves (Focus/Probing/Telling/Generic).
- Evaluates the key trade-off: **student problem-solving success vs. telling the answer too early**.

### Advantages of MathDial
- Pedagogically grounded Socratic dialogue data and move taxonomy.
- Measures tutoring quality (correctness/coherence/equitable tutoring) and simulated tutoring outcomes.
- Shows smaller/fine-tuned tutors can be more faithful than prompted large LLMs.

### Limitations (gap our work addresses)
1. **No move-selection optimization:** imitates/generates next tutor move, but does not optimize which move maximizes learning/reasoning gain.
2. **Myopic turn-level generation:** no explicit long-horizon objective for reasoning completeness.
3. **No explicit belief-state decision layer:** does not maintain an explicit decision state over misconception/ reasoning-gap / hint dependency.
4. **No reward aligned to reasoning-completeness gain:** objective is response quality/likelihood, not measured completeness improvement.
5. **Static after training:** not an online adaptive policy over pedagogical moves.

> Note (honesty): You mentioned “LeanTutor AAAI”. Verify the exact paper/title before claiming a direct comparison. MathDial is a fully verifiable baseline; use it as the primary baseline unless your teacher provides the exact LeanTutor reference.

---

## 4) Proposed novelty (algorithmic contribution)

## BS-MAB: Belief-State Multi-Armed Bandit for Socratic Move Selection

**One-line novelty claim:**  
Unlike MathDial-style tutors that *imitate* tutor moves, SocraticTutor uses a **belief-state contextual bandit** to *optimize* the next Socratic move to maximize **student reasoning-completeness gain** while penalizing premature reveals and hint dependency.

### What is new
- **Decision layer (algorithm), not prompt engineering:** the LLM only *realizes* the selected move; the bandit chooses the move.
- **Explicit belief state `s_t`:** built from evaluator + misconception detector:
  - misconception present/count,
  - correctness / reasoning / completeness,
  - correctness/reasoning/completeness gaps,
  - hint level & hint dependency,
  - confusion / explicit-solution request signals,
  - turn progress, previous-completeness delta.
- **Action space `a_t`:** `Probe_Why`, `Focus_Question`, `Misconception_Repair`, `Hint_L1`, `Hint_L2`, `Hint_L3`, `Reveal_Gated`.
- **Policy:** LinUCB contextual bandit (online update per learner).
- **Reward `r_t` (aligned to title):**
  - `r_t = 0.65 * Δcompleteness + 0.35 * Δreasoning + self_correction_bonus - premature_reveal_penalty - hint_dependency_penalty` (clamped to [-1, 1]).
- **Safety constraints:** `Reveal_Gated` only when the learner explicitly asks for the solution or hint ladder is exhausted; hint ladder preserved.

### Why this is NOT the rejected ideas
- **Not BKT:** BKT models latent binary skill mastery (HMM). BS-MAB models a misconception+reasoning-gap belief state and selects pedagogical *actions* to maximize reasoning-completeness gain.
- **Not just hint dependency:** hint dependency is only a penalty term in the reward.
- **Not graph/root-cause misconception diagnosis:** misconception detection is an input signal; BS-MAB is the decision policy over tutoring moves.
- **Not “another LLM API feature”:** the contribution is the state/action/reward/policy update.

---

## 5) Working mechanism (step-by-step)
For each learner message:
1. **Evaluate** answer (correctness, reasoning, completeness, feedback) – `evaluate_response`.
2. **Detect misconceptions** – `detect_misconceptions`.
3. **Build belief state** `s_t` – `build_belief_state(...)`.
4. **Select action** `a_t` with LinUCB (or rule-based baseline mode) – `LinUCBPolicy.select(...)`.
5. **Apply safety gates** (reveal/hint constraints).
6. **Compute reward** from previous assessed turn to current assessed turn – `compute_reward(...)`.
7. **Update policy online** – `LinUCBPolicy.update(s_t, a_t, r_t)` and persist to SQLite.
8. **Realize move via LLM** (Groq) using the selected action instruction.
9. **Log** turn (assessment, action, reward, belief state, policy scores) to dashboard/DB.

### Simple example (bat-and-ball)
- Student: “Ball costs 10 cents.” (misconception)  
  State: high misconception belief, low completeness. Action selected: `Misconception_Repair` / `Probe_Why`.
- Tutor asks: “If ball is 10 cents, bat would be $1.10; what is the total?” (no reveal)
- Student self-corrects: “Ball 5 cents, bat $1.05.”  
  Reward: positive (Δcompleteness/Δreasoning + self-correction bonus, no reveal penalty).
- Policy updates to favor actions that improved reasoning completeness for similar states.

---

## 6) Dataset / data used (what to say honestly)

### A. No external training dataset for the policy (important)
- The BS-MAB policy is **not trained on a labeled dataset**. It is an **online contextual bandit** that learns from interaction rewards during tutoring sessions.

### B. Reference dataset/baseline (literature)
- **MathDial** (Macina et al., 2023, grounded in GSM8k student confusions): used as the **baseline/reference** to frame the limitation and comparison (move imitation vs. move optimization). We did not claim to retrain MathDial.

### C. System-generated interaction data (your project data)
The project stores local interaction logs in `tutor_data.sqlite3`:
- `turns`: learner id, subject, question, answer, assessment JSON (correctness/reasoning/completeness/feedback), misconceptions JSON, selected strategy/action, hint level, reward, reward_detail, belief_state, policy_scores, timestamp.
- `policies`: serialized LinUCB policy per learner (A/b matrices, action counts `n`).
- `trials`: paired comparison responses (direct vs socratic_bsmab) and manual ratings.

This is the **evaluation/demo dataset** produced by the system. (If asked: “small-scale logged interaction/demo dataset; not a human-subject study.”)

### D. What to say if teacher asks “which dataset did you use?”
> “The decision policy is an online contextual bandit, so it does not require supervised training on an external dataset. For grounding and baseline comparison we reference MathDial (EMNLP 2023, GSM8k-based Socratic tutoring dialogues). For evaluation, we use system-generated interaction logs (turn-level assessments, misconception detections, selected actions, rewards, and belief states) stored in SQLite, plus paired direct-vs-Socratic comparison ratings. This is reported as a demo/simulated evaluation, not a human-subject study.”

---

## 7) Analysis performed (and how to show it)

### Quantitative (from logs)
Run:
```powershell
python analyze_results.py
```
This reports:
- number of assessed turns / learners / trials,
- average correctness, reasoning, completeness,
- average reward and reward components (completeness gain, reasoning gain, penalties),
- action distribution (how often Probe/Focus/Repair/Hint/Reveal selected),
- misconception detection rate,
- hint/reveal rates,
- per-turn table (action, reward, c/r/comp).

### Qualitative
- Case studies showing misconception -> repair/probe -> self-correction -> completeness gain.
- Example where direct answer gives solution but low reasoning elicitation; Socratic+BS-MAB elicits justification.

### Recommended comparison to prove impact (for report)
Compare 3 modes on same questions:
1. **Direct** (baseline)
2. **Socratic rule-based** (static policy, existing baseline in app)
3. **Socratic + BS-MAB (proposed)**

Metrics (align to title): **reasoning completeness (primary)**, reasoning quality, correctness, misconception correction rate, hint dependency, premature reveal rate, turns-to-correction.

### Ablations (strong proof)
- BS-MAB without misconception features
- BS-MAB without reward penalties
- context-free/random action selection
- rule-based vs BS-MAB

---

## 8) How to prove novelty to the teacher (practical)
1. **Show the gap:** MathDial imitates moves; no optimization for reasoning-completeness gain.
2. **Show the algorithm:** open `bandit.py` (state, actions, LinUCB, reward, update).
3. **Show it running:** dashboard “Latest BS-MAB decision” (action + reward + belief state) and policy action-count chart.
4. **Show logs/evidence:** run `python analyze_results.py` on `tutor_data.sqlite3`.
5. **Show comparison mode:** Direct vs Socratic+BS-MAB in sidebar; rate completeness/reasoning.
6. **State the claim carefully:** “algorithmic decision-policy contribution (belief-state contextual bandit) for Socratic move selection; evaluated in demo/simulated setting; not prompt engineering / not BKT / not graph diagnosis.”

## 9) Limitations (be transparent)
- LLM-as-judge scores are noisy (reward signal is proxy, not human-graded).
- Small/demo interaction log; not a statistically powered human-subject study.
- No external supervised training dataset for policy; online learning is sample-limited.
- Topic anchoring can affect evaluation when user switches problems mid-thread (should be handled in UI flow).

## 10) Future scope
- Run controlled user study (pre/post) with human-rated reasoning completeness.
- Add scripted simulated-student evaluation set across math misconception types.
- Compare against MathDial-style fixed policy and ablations.
- Calibrate reward/model with human annotations. 

## 11) References (cite)
- Macina, J. et al. (2023). *MathDial: A Dialogue Tutoring Dataset with Rich Pedagogical Properties Grounded in Math Reasoning Problems*. EMNLP Findings. https://arxiv.org/abs/2305.14536
- Li, L. et al. (2010). *A Contextual-Bandit Approach to Personalized News Article Recommendation* (LinUCB). WWW. (algorithmic basis for LinUCB)
- Corbett, A. T., & Anderson, J. R. (1994). *Knowledge Tracing: Modeling the Acquisition of Procedural Knowledge* (BKT) — used only to contrast why this is not BKT.
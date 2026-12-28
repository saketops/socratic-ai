# SocraticTutor AI (Phases 1-6 + BS-MAB Novelty)

SocraticTutor is a research-oriented adaptive math/science tutor built with **Streamlit + Groq**. It uses Socratic questioning, misconception detection, progressive hints, a learner dashboard, and an evaluation mode comparing direct answers vs. Socratic tutoring.

## Novel algorithmic contribution (M.Tech)

**BS-MAB (Belief-State Multi-Armed Bandit) for Socratic move selection.**

This addresses a concrete limitation of MathDial-style Socratic tutors (Macina et al., EMNLP Findings 2023, https://arxiv.org/abs/2305.14536): they *imitate/generate* tutor moves but do not *optimize* which move to take for long-term reasoning-completeness gains.

### How it works
- **State `s_t` (explicit belief state):** misconception belief/count, correctness, reasoning, completeness, rubric gaps, hint dependency, confusion/solution-request signals, turn progress (built from existing evaluator + misconception detector).
- **Actions `a_t`:** `Probe_Why`, `Focus_Question`, `Misconception_Repair`, `Hint_L1`, `Hint_L2`, `Hint_L3`, `Reveal_Gated`.
- **Policy:** contextual **LinUCB** bandit selects the action (algorithmic decision layer).
- **Realization:** the LLM (Groq) generates the tutor message *conditioned on the selected action* (the LLM is not the decision-maker).
- **Reward `r_t`:** `0.65*(Δ completeness) + 0.35*(Δ reasoning) + self_correction_bonus - premature_reveal_penalty - hint_dependency_penalty`.
- **Online update:** policy is updated after each evaluated learner answer and persisted per learner in SQLite.

### Why this is defensible (and not the rejected ideas)
- **Not prompt engineering:** the move is selected by a bandit over an explicit state and reward; the prompt only renders the selected move.
- **Not BKT:** BKT models latent binary skill mastery. BS-MAB models a misconception+reasoning-gap belief state and optimizes *action selection* for reasoning-completeness gain.
- **Not hint-dependency only:** hint dependency is a penalty term; the contribution is the belief-state decision policy.
- **Not graph root-cause diagnosis:** diagnosis/misconception detection is an input signal; BS-MAB is the *decision layer* that chooses what to do next.

### Safety gates
- `Reveal_Gated` is allowed only when the learner explicitly requests a solution or has exhausted the hint ladder.
- Hint ladder is preserved and reflected in the selected action.

## What is included
- **Phase 1:** Streamlit chat tutor (Groq `openai/gpt-oss-120b` by default).
- **Phase 2:** LLM-as-judge evaluation (correctness/reasoning/completeness + feedback).
- **Phase 3:** Deterministic rule-based strategy + **BS-MAB adaptive move selection**.
- **Phase 4:** Misconception detection and targeted repair move.
- **Phase 5:** Progressive hint ladder (5 levels) + reveal gating.
- **Phase 6:** Local SQLite dashboard (turns, actions, rewards, belief state, comparison ratings) and delete-my-data.

## Project structure
```text
SocraticTutor/
  app.py            # Streamlit UI + orchestration
  bandit.py         # BS-MAB (LinUCB) state/action/reward/policy
  engine.py         # rule baseline, hint ladder, SQLite storage
  evaluator.py      # response evaluation + misconception detection (Groq)
  tests/            # unit tests for bandit/engine
  requirements.txt
  .env.example
  README.md
```

## Setup (Windows / PowerShell)
1. Install Python 3.10+.
2. Create venv and install deps:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
3. Add your key:
   ```powershell
   Copy-Item .env.example .env
   # edit .env and set GROQ_API_KEY=gsk_...
   ```
4. Run:
   ```powershell
   streamlit run app.py
   ```

## Environment variables (`.env`)
```env
GROQ_API_KEY=gsk_your_real_key_here
GROQ_MODEL=openai/gpt-oss-120b
```

## Evaluation (for your report)
Use the sidebar **Evaluation mode** to generate paired responses (Direct vs Socratic+BS-MAB) for the same question, then rate completeness/reasoning. The dashboard shows aggregate local ratings and per-turn BS-MAB rewards.

Suggested research metrics (matches your title): reasoning completeness, reasoning quality, misconception correction rate, hint dependency / premature reveals, and turns-to-correction. Report this as a **local/demo evaluation** unless you run a real human study.

## Tests
```powershell
python -m pytest -q
```

## Notes / ethics
- No API keys are hardcoded; `.env` is gitignored.
- Data is stored locally in `tutor_data.sqlite3` (anonymous session id). "Delete my data" removes it.
- LLM outputs can be wrong; this is an educational/research demo, not a high-stakes assessor.
- The BS-MAB policy learns online from interaction signals; for a paper, compare against the rule-based baseline and report ablations (no-belief, no-reward-penalty, no-misconception features).

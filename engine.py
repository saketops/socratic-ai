"""Deterministic teaching policy, hint ladder, local SQLite storage, and BS-MAB policy persistence."""
import json
import sqlite3
from pathlib import Path

DB = Path(__file__).with_name('tutor_data.sqlite3')
HINTS = ['Concept cue', 'Targeted hint', 'Worked analogous example', 'Step-by-step scaffold', 'Full explanation']


def strategy(assessment, misconceptions, hint_level=0):
    """Legacy deterministic rule-based policy (kept as baseline/fallback)."""
    if hint_level:
        return 'Progressive hint', f'Use hint level {hint_level}: {HINTS[hint_level-1]}.'
    if misconceptions and misconceptions.get('items'):
        return 'Misconception repair', 'Address the evidenced incorrect belief; use a counterexample and ask the learner to revise.'
    if not assessment:
        return 'Diagnostic questioning', 'Ask a focused question to assess prior understanding.'
    if assessment['correctness'] < 50:
        return 'Foundational scaffolding', 'Explain the prerequisite in simple terms, then ask one small question.'
    if assessment['completeness'] < 70:
        return 'Gap probing', 'Ask about one missing part of the answer without supplying the entire solution.'
    if assessment['reasoning'] < 70:
        return 'Reasoning probe', "Ask why the answer works or request evidence."
    return 'Transfer challenge', 'Acknowledge the answer and ask a new application or harder question.'


def hint_instruction(level):
    return [
        'Give only a broad concept cue and one question; do not reveal the answer.',
        'Give a targeted hint about the next step and one question.',
        'Show a small analogous example, not the exact solution, then ask the learner to apply it.',
        'Break the task into steps, fill in the first step, and ask the learner to do the next.',
        'Give a clear full explanation and solution, with a short check for understanding.'
    ][level-1]


def connect():
    c = sqlite3.connect(DB)
    c.row_factory = sqlite3.Row
    c.executescript('''CREATE TABLE IF NOT EXISTS turns (
      id INTEGER PRIMARY KEY, learner TEXT NOT NULL, subject TEXT, question TEXT,
      answer TEXT, assessment TEXT, misconceptions TEXT, strategy TEXT, hint INTEGER,
      action TEXT, reward REAL, reward_detail TEXT, belief_state TEXT, policy_scores TEXT,
      created TEXT DEFAULT CURRENT_TIMESTAMP);
      CREATE TABLE IF NOT EXISTS trials (
      id INTEGER PRIMARY KEY, learner TEXT, subject TEXT, question TEXT, condition TEXT,
      response TEXT, completeness INTEGER, reasoning INTEGER, notes TEXT,
      created TEXT DEFAULT CURRENT_TIMESTAMP);
      CREATE TABLE IF NOT EXISTS policies (
      learner TEXT PRIMARY KEY, policy_json TEXT, updated TEXT DEFAULT CURRENT_TIMESTAMP);''')
    # lightweight migration for existing DBs
    cols = {r['name'] for r in c.execute("PRAGMA table_info(turns)")}
    for col, ddl in {
        'action': "ALTER TABLE turns ADD COLUMN action TEXT",
        'reward': "ALTER TABLE turns ADD COLUMN reward REAL",
        'reward_detail': "ALTER TABLE turns ADD COLUMN reward_detail TEXT",
        'belief_state': "ALTER TABLE turns ADD COLUMN belief_state TEXT",
        'policy_scores': "ALTER TABLE turns ADD COLUMN policy_scores TEXT",
    }.items():
        if col not in cols:
            c.execute(ddl)
    return c


def save_turn(learner, subject, question, answer, assessment, misconceptions, selected, hint,
              action=None, reward=None, reward_detail=None, belief_state=None, policy_scores=None):
    with connect() as c:
        c.execute('''INSERT INTO turns
            (learner,subject,question,answer,assessment,misconceptions,strategy,hint,action,reward,reward_detail,belief_state,policy_scores)
            VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)''',
                  (learner, subject, question, answer, json.dumps(assessment), json.dumps(misconceptions),
                   selected, hint, action, reward,
                   json.dumps(reward_detail) if reward_detail is not None else None,
                   belief_state, json.dumps(policy_scores) if policy_scores is not None else None))


def history(learner):
    with connect() as c:
        rows = c.execute('SELECT * FROM turns WHERE learner=? ORDER BY id', (learner,)).fetchall()
    return [dict(r) for r in rows]


def last_assessed_turn(learner, subject=None):
    """Return the most recent turn that has an assessment (used for reward)."""
    with connect() as c:
        if subject:
            row = c.execute('''SELECT * FROM turns WHERE learner=? AND subject=? AND assessment IS NOT NULL
                               ORDER BY id DESC LIMIT 1''', (learner, subject)).fetchone()
        else:
            row = c.execute('''SELECT * FROM turns WHERE learner=? AND assessment IS NOT NULL
                               ORDER BY id DESC LIMIT 1''', (learner,)).fetchone()
    return dict(row) if row else None


def save_policy(learner, policy_json):
    with connect() as c:
        c.execute('''INSERT INTO policies(learner,policy_json,updated) VALUES(?,?,CURRENT_TIMESTAMP)
                     ON CONFLICT(learner) DO UPDATE SET policy_json=excluded.policy_json, updated=CURRENT_TIMESTAMP''',
                  (learner, policy_json))


def load_policy(learner):
    with connect() as c:
        row = c.execute('SELECT policy_json FROM policies WHERE learner=?', (learner,)).fetchone()
    return row['policy_json'] if row else None


def save_trial(learner, subject, question, condition, response):
    with connect() as c:
        return c.execute('INSERT INTO trials(learner,subject,question,condition,response) VALUES(?,?,?,?,?)',
                         (learner, subject, question, condition, response)).lastrowid


def trials(learner):
    with connect() as c:
        return [dict(r) for r in c.execute('SELECT * FROM trials WHERE learner=? ORDER BY id', (learner,))]


def rate_trial(learner, trial_id, completeness, reasoning, notes):
    with connect() as c:
        c.execute('UPDATE trials SET completeness=?,reasoning=?,notes=? WHERE id=? AND learner=?',
                  (completeness, reasoning, notes, trial_id, learner))


def delete_learner(learner):
    with connect() as c:
        c.execute('DELETE FROM turns WHERE learner=?', (learner,))
        c.execute('DELETE FROM trials WHERE learner=?', (learner,))
        c.execute('DELETE FROM policies WHERE learner=?', (learner,))

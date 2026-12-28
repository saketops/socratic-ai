"""Analyze SocraticTutor SQLite logs for teacher/demo reporting.

Usage:
    python analyze_results.py
    python analyze_results.py --db tutor_data.sqlite3 --csv analysis_turns.csv

This prints a small, honest summary you can show as "analysis performed".
It uses only local logs from tutor_data.sqlite3 (no fabricated results).
"""
from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

import pandas as pd


def _j(x, default):
    try:
        return json.loads(x) if isinstance(x, str) and x else default
    except Exception:
        return default


def load_tables(db_path: Path):
    con = sqlite3.connect(db_path)
    try:
        tables = pd.read_sql_query("SELECT name FROM sqlite_master WHERE type='table'", con)
        turns = pd.read_sql_query("SELECT * FROM turns ORDER BY id", con) if "turns" in set(tables["name"]) else pd.DataFrame()
        trials = pd.read_sql_query("SELECT * FROM trials ORDER BY id", con) if "trials" in set(tables["name"]) else pd.DataFrame()
        policies = pd.read_sql_query("SELECT * FROM policies", con) if "policies" in set(tables["name"]) else pd.DataFrame()
    finally:
        con.close()
    return turns, trials, policies


def summarize(turns: pd.DataFrame, trials: pd.DataFrame, policies: pd.DataFrame):
    out = {}
    out["total_turn_rows"] = int(len(turns))
    out["learners"] = int(turns["learner"].nunique()) if len(turns) else 0

    assessed = turns[turns["assessment"].notna() & (turns["assessment"] != "")].copy() if len(turns) else pd.DataFrame()
    if len(assessed):
        assessed["a"] = assessed["assessment"].apply(lambda x: _j(x, {}) or {})
        assessed["correctness"] = assessed["a"].apply(lambda x: (x or {}).get("correctness"))
        assessed["reasoning"] = assessed["a"].apply(lambda x: (x or {}).get("reasoning"))
        assessed["completeness"] = assessed["a"].apply(lambda x: (x or {}).get("completeness"))
        assessed["mis_items"] = assessed["misconceptions"].apply(lambda x: len(((_j(x, {}) or {}).get("items", []) or [])))
        assessed["has_misconception"] = assessed["mis_items"] > 0
        assessed["is_hint"] = assessed["answer"].fillna("") == "__HINT__"
        assessed["is_reveal"] = assessed["action"].fillna("") == "Reveal_Gated"

    out["assessed_turns"] = int(len(assessed))
    for col in ["correctness", "reasoning", "completeness", "reward"]:
        if len(assessed) and col in assessed.columns:
            vals = pd.to_numeric(assessed[col], errors="coerce").dropna()
            out[f"avg_{col}"] = round(float(vals.mean()), 3) if len(vals) else None
        else:
            out[f"avg_{col}"] = None

    if len(assessed):
        out["misconception_detected_rate"] = round(float(assessed["has_misconception"].mean()), 3)
        out["hint_turn_rate"] = round(float(assessed["is_hint"].mean()), 3)
        out["reveal_action_rate"] = round(float(assessed["is_reveal"].mean()), 3)
        # reward components
        rd = assessed["reward_detail"].apply(lambda x: _j(x, {}))
        for k in ["completeness_gain", "reasoning_gain", "self_correction_bonus", "reveal_penalty", "hint_penalty"]:
            vals = pd.to_numeric(rd.apply(lambda x: (x or {}).get(k)), errors="coerce").dropna()
            out[f"avg_{k}"] = round(float(vals.mean()), 4) if len(vals) else None
        out["action_counts"] = assessed["action"].fillna("(none)").value_counts().to_dict()
    else:
        out["misconception_detected_rate"] = None
        out["hint_turn_rate"] = None
        out["reveal_action_rate"] = None
        out["action_counts"] = {}

    # policy counts
    policy_counts = {}
    for _, row in policies.iterrows():
        p = _j(row.get("policy_json"), {})
        policy_counts[row.get("learner")] = p.get("n", {})
    out["policy_action_counts_by_learner"] = policy_counts

    # trials
    out["trial_rows"] = int(len(trials))
    if len(trials):
        rated = trials[trials["completeness"].notna() & trials["reasoning"].notna()].copy()
        out["rated_trials"] = int(len(rated))
        for cond in ["direct", "socratic_bsmab", "socratic", "socratic_baseline"]:
            sub = rated[rated["condition"] == cond]
            if len(sub):
                out[f"{cond}_avg_completeness"] = round(float(pd.to_numeric(sub["completeness"], errors="coerce").mean()), 3)
                out[f"{cond}_avg_reasoning"] = round(float(pd.to_numeric(sub["reasoning"], errors="coerce").mean()), 3)
    else:
        out["rated_trials"] = 0
    return out, assessed


def print_report(summary: dict, assessed: pd.DataFrame):
    print("=" * 72)
    print("SocraticTutor - Local Log Analysis (demo evidence)")
    print("=" * 72)
    keys = [
        "total_turn_rows", "learners", "assessed_turns",
        "avg_correctness", "avg_reasoning", "avg_completeness", "avg_reward",
        "avg_completeness_gain", "avg_reasoning_gain", "avg_self_correction_bonus",
        "avg_reveal_penalty", "avg_hint_penalty",
        "misconception_detected_rate", "hint_turn_rate", "reveal_action_rate",
        "trial_rows", "rated_trials",
    ]
    for k in keys:
        if k in summary:
            print(f"{k}: {summary[k]}")

    print("\naction_counts:")
    for k, v in (summary.get("action_counts") or {}).items():
        print(f"  - {k}: {v}")

    print("\npolicy_action_counts_by_learner:")
    for learner, counts in (summary.get("policy_action_counts_by_learner") or {}).items():
        print(f"  - {learner}: {counts}")

    if len(assessed):
        cols = [c for c in ["id", "learner", "subject", "action", "reward", "correctness", "reasoning", "completeness", "hint", "created"] if c in assessed.columns]
        print("\nRecent assessed turns:")
        # show compact table
        view = assessed[cols].tail(15).copy()
        with pd.option_context('display.max_columns', None, 'display.width', 140):
            print(view.to_string(index=False))

    print("\nNOTE: This is local/demo log analysis, not a human-subject study.")
    print("Use it as evidence that the BS-MAB policy logs actions/rewards and updates.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="tutor_data.sqlite3", help="Path to SQLite DB")
    ap.add_argument("--csv", default="", help="Optional path to export assessed turns CSV")
    args = ap.parse_args()

    db_path = Path(args.db)
    if not db_path.exists():
        print(f"DB not found: {db_path}")
        raise SystemExit(1)

    turns, trials, policies = load_tables(db_path)
    summary, assessed = summarize(turns, trials, policies)
    print_report(summary, assessed)

    if args.csv and len(assessed):
        out = assessed.copy()
        # flatten assessment/misconception for CSV convenience
        out["assessment_json"] = out["assessment"]
        out["misconceptions_json"] = out["misconceptions"]
        out.to_csv(args.csv, index=False)
        print(f"\nExported assessed turns CSV: {args.csv}")


if __name__ == "__main__":
    main()

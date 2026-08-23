---
name: rl-data-post-rollout-quality
description: "Post-rollout data quality: from your model's rollout results, compute per-task reward stats + cross-model zero-pass criteria, then RCA-classify each zero-pass criterion (genuine model gap vs rubric/data/grader defect). Local HTML report. Triggers on: post rollout quality, eval sweep rca, zero-pass rca, reward stats."
---

# Post-Rollout Data Quality (RCA)

After you run your model(s) on the tasks, this tells you which failures are the **model's fault** vs
**the data's fault** (broken rubric / missing data / grader error). Everything runs locally.

## ▶ FILL THIS IN

ROLLOUTS   = <path to your rollout results JSONL>   # schema below DATA_DIR   = <absolute path to the tasks>           # same tasks you rolled out (for the RCA to read rubric+data) OUTPUT_DIR = <absolute path for outputs>            # created if absent SKILL_DIR  = <absolute path to this skill folder>   # holds dq_post.py + eval_guide.md


Requirements: Claude Code (its model does the RCA — **no API keys**), `python3` (stdlib only).
Use **≥ 2 distinct models** in your rollouts if you can — a criterion that *every* model fails is far
more likely to be a data defect than one only a weak model fails.

### Rollout results schema (one JSON object per line in ROLLOUTS)

{"task_id": "<stable id, matching a task in DATA_DIR>", "model": "<model label, e.g. gpt-x / your-policy>", "reward": 0.73, "per_criterion": {"1": 1, "2": 0, "3": 1}}

`reward` is the task-level score for that sample (0..1). `per_criterion` maps each rubric `number` to pass(1)/fail(0). Emit one row per (task, sample). If your
grader outputs a different shape, first convert it to this schema with a small script.

## Step 1 — Reward stats + zero-pass detection

python3 <SKILL_DIR>/dq_post.py stats --rollouts <ROLLOUTS> --output-dir <OUTPUT_DIR>

Writes `post_summary.jsonl` (per-task avg/min/max reward, models, cross-model zero-pass criteria) and
one `rca_input_NNN.json` per task that has ≥1 cross-model zero-pass criterion. Read the printed
distribution — it tells you how many tasks are broken (avg≈0), saturated (avg==1), or in the useful
middle.

## Step 2 — RCA the zero-pass criteria
Dispatch one subagent per `rca_input_NNN.json` (waves of 15; use `claude -p` workers if there are many).
Each subagent:

Read <OUTPUT_DIR>/rca_input_NNN.json — it has task_id, zero_pass_criteria (rubric numbers that NO model passed), avg_reward, min_reward. Locate this task under DATA_DIR (its rubric + input files).

For EACH zero-pass criterion: read the rubric criterion text and the task's input data, and decide the PRIMARY root cause of why no model passed it — one of: GENUINE_FAILURE      (task is solvable & rubric correct; models just failed — a real capability gap) RUBRIC_INACCURATE    (rubric's expected value/ID/count contradicts the actual data) RUBRIC_DESIGN        (rubric is unevaluable, overly specific, or wrong-signed) DATA_ISSUE           (data the rubric needs is missing / wrong / contradictory in the inputs) GRADER_FALSE_POSITIVE(a correct answer would be marked wrong by the grader) GRADER_TRUNCATION    (output/answer was cut off before grading) Verify against the real files — don't guess.

Write <OUTPUT_DIR>/rca_verdict_NNN.json = {"task_id": "<id>", "criteria_rca": [{"criterion_key": "<rubric number>", "primary_issue": "<enum>", "evidence": "<what you checked and found>"}], "task_level_assessment": "<one line>"}.


Actionable data defects = everything except `GENUINE_FAILURE` — those are the rows the data team fixes.

## Step 3 — Report

python3 <SKILL_DIR>/dq_post.py report --output-dir <OUTPUT_DIR> --output <OUTPUT_DIR>/post_report.html

Folds any `rca_verdict_*.json` into a local HTML report: reward distribution, cross-model zero-pass
counts, root-cause breakdown, and the per-task zero-pass table. Open it in a browser.

## Combining pre + post rollout
A task is a strong keep when it passes the **pre-rollout** audit (`num_flags == 0`) AND is neither
broken nor saturated post-rollout (`0 < avg_reward < 1`) AND has a low **actionable** zero-pass ratio
(most zero-pass criteria are `GENUINE_FAILURE`, not rubric/data/grader defects). Join `results.jsonl`
(pre) with `post_summary.jsonl` + the RCA verdicts (post) on `task_id` and filter accordingly.

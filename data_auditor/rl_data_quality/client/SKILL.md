---
name: rl-data-quality-audit
description: "Audit RL/eval task data quality with Claude Code subagents. Evaluates each task on 5 dimensions (prompt, rubric, tests, coverage, task adequacy) and produces a local HTML report + JSONL. Triggers on: data quality audit, rl data quality, eval data quality, audit tasks."
---

# RL Data Quality Audit (pre-rollout, static)

Audit a set of agentic tasks for data-quality defects **before** you spend rollouts on them.
One Claude Code subagent evaluates each task with full file access, scoring 5 dimensions and
flagging problematic rubrics/tests. Everything runs locally — no external services.

## ▶ FILL THIS IN (the only vendor-specific settings)

DATA_DIR   = <absolute path to your tasks>         # e.g. /home/you/mydata/tasks OUTPUT_DIR = <absolute path for audit outputs>     # e.g. /tmp/dq_audit_run1   (created if absent) SKILL_DIR  = <absolute path to this skill folder>  # the folder holding SKILL.md, dq_audit.py, eval_guide.md


Where each task's pieces live (tell the assistant, or it will infer by inspecting DATA_DIR):

PROMPT   = <where the task prompt text is>          # e.g. <task>/instruction.md, or a "prompt" field in a JSONL row
RUBRIC   = <where the rubric is + its field names>  # e.g. <task>/rubric.json; weight field = "weight"|"points"|"score"
TESTS    = <where mechanical tests live, if any>    # e.g. <task>/tests/test_*.py  (leave blank if rubric-only)
INPUTS   = <where the agent's input files live>     # e.g. <task>/environment/  (used to verify rubric answer-keys)
IGNORE   = <reference-answer / solution dirs to NOT read>   # e.g. <task>/solution/  (answer leakage)


Requirements: Claude Code (this runs its own model as the evaluator — **no API keys needed**),
`python3` (standard library only), a browser to open the HTML report. That's it.

---

## Step 1 — Build one batch file per task

Inspect DATA_DIR and, for **each task**, write `OUTPUT_DIR/batch_NNN.json` — a JSON array with a
single object (NNN = zero-padded index over tasks sorted by id: 000, 001, …). This is the contract
the merge step consumes:

[{ "task_id":   "<stable id, e.g. the task folder name>", "task_name": "<same as task_id or a human label>", "source":    "<a grouping label, e.g. dataset name / deliverable type / occupation>", "task_dir":  "<ABSOLUTE path the subagent will ls -R to explore>", "prompt_text": "<the full prompt string>", "rubrics": [ {"number": 1, "points": 10, "criterion": "<rubric text incl. any answer-key sub-checks>"}, ... ], "test_code": "<contents of the test file, or "" if none>", "test_sh":   "<contents of a test shell script, or "">", "test_weights": { } }]


Rules for `rubrics`: normalize whatever schema you have into `{number, points, criterion}`.
`number` is a 1-based index; `points` is the weight (map from your `weight`/`points`/`score` field);
`criterion` is the full criterion text — **include any embedded answer-key values** (exact counts,
ID lists, dates, totals) so the subagent can verify them. If a rubric has sub-criteria, join them
into `criterion`.

Also write:
- `OUTPUT_DIR/manifest.json` = `{"data_dir": "<DATA_DIR>", "total_tasks": <N>, "num_tasks": <N>}`
- Copy `SKILL_DIR/eval_guide.md` → `OUTPUT_DIR/eval_guide.md`
- Write `OUTPUT_DIR/subagent_prompt_template.txt` = the **Subagent prompt** block below, with
  `<OUTPUT_DIR>` filled in and the literal token `NNN` left as-is.

If the task has **no mechanical tests** (rubric-only / LLM-judge grading), set `test_code=""`,
`test_sh=""`, `test_weights={}` — this is normal, not broken data.

### Validate before dispatch
Spot-check a few batch files: each must have non-empty `prompt_text` and a non-empty `rubrics` list.
If prompts or rubrics are empty, fix the loader before spending compute.

---

## Step 2 — Evaluate with subagents

Dispatch **one subagent per task**.
- **N ≤ ~30:** launch in waves of 10–15 parallel subagents (Task tool) from this session; wait for
  each wave, then start the next.
- **N > ~30:** launch several headless workers instead — `claude -p --dangerously-skip-permissions
  "<driver prompt>"` as background processes, each owning a slice of indices and dispatching its own
  waves of 15. (This is plain Claude Code; it just gives you more parallelism.)

Each subagent's prompt = the contents of `OUTPUT_DIR/subagent_prompt_template.txt` with every `NNN`
replaced by that task's zero-padded index. Each writes `OUTPUT_DIR/verdict_NNN.json`.

After all waves, confirm every `verdict_NNN.json` exists; retry any missing.

### Subagent prompt (write this to subagent_prompt_template.txt)

Read the evaluation guide at <OUTPUT_DIR>/eval_guide.md — it defines all 5 dimensions and the exact JSON output format.

Read <OUTPUT_DIR>/batch_NNN.json (a JSON array with one task). Fields: task_id, task_name, source, task_dir, prompt_text, rubrics (list of {number, points, criterion}), test_code, test_sh, test_weights.

Step 1 — Explore: run ls -R {task_dir}. Read the prompt and the task's INPUT files. Use them as ground truth to verify rubric answer-key claims (read CSV/JSON with python; for xlsx/docx use unzip -p <file> word/document.xml or xl/sharedStrings.xml and grep; for PDF use pdftotext). Do NOT read any reference-answer / solution directory — that is answer leakage, not a task input.

Step 2 — Evaluate all 5 dimensions per the guide. Examine EVERY rubric and EVERY test. Verify specific values against the data — don't guess. If the task has no mechanical tests, set problematic_tests="[]" and test_quality_rationale="No tests in this task."

Step 3 — Write your verdict (a one-element JSON array, exact schema in the guide) to <OUTPUT_DIR>/verdict_NNN.json. problematic_rubrics/problematic_tests must be JSON-encoded strings; rubric_number matches the rubric's number; task_name is required. Write ONLY that file.


---

## Step 3 — Merge into a report

python3 <SKILL_DIR>/dq_audit.py merge  --batch-dir <OUTPUT_DIR>  --output <OUTPUT_DIR>/results.jsonl  --html <OUTPUT_DIR>/report.html


This computes weight aggregates + flags and writes `results.jsonl` + a self-contained `report.html`
(open it in a browser — summary tiles, a filterable task table, click any row for per-dimension
detail). A task is **flagged** when any of: `prompt_clarity ≤ 3`, `criteria_completeness ≤ 3`,
`input_adequacy ≤ 3`, `environment_adequacy ≤ 3`, `is_self_contained == no`,
`score_distribution_reasonable == no`, or problematic rubric/test weight ≥ 10% of total weight.

---

## Step 4 — (Recommended) False-positive verification

The first pass over-flags. To cut false positives, run a second subagent for each flagged task:

1. For every task in `results.jsonl` with `num_flags > 0`, write `OUTPUT_DIR/fp/fp_input_NNN.json`
   = that JSONL row (add `"line_idx": <row index>`).
2. Dispatch one subagent per flagged task (waves of 15): "Read the eval guide and
   `<OUTPUT_DIR>/fp/fp_input_NNN.json`. Independently RE-EVALUATE each flagged dimension from scratch
   against the actual task data (in `task_dir`). If the evidence is ambiguous, keep the flag (verdict
   TRUE). Write `<OUTPUT_DIR>/fp/fp_check_NNN.json` = `{\"line_idx\": N, \"task_name\": \"...\",
   \"corrections\": {<only fields to change; e.g. prompt_clarity: 4, or problematic_rubrics: \"<filtered
   JSON string>\">}, \"fp_summary\": [{\"dimension\": \"...\", \"verdict\": \"TRUE|FALSE_POSITIVE\",
   \"reason\": \"...\"}]}`."
3. Apply corrections to a v2 JSONL: for each `fp_check`, overwrite the named fields on `results[line_idx]`,
   write `results_v2.jsonl`, then `python3 <SKILL_DIR>/dq_audit.py recompute --input <OUTPUT_DIR>/results_v2.jsonl`
   and `python3 <SKILL_DIR>/dq_audit.py report --input <OUTPUT_DIR>/results_v2.jsonl --output <OUTPUT_DIR>/report_v2.html`.

---

## Output
- `report.html` (and `report_v2.html` if you ran Step 4) — open in a browser.
- `results.jsonl` (v2 if verified) — one row per task with all scores, flags, and rationales; feed
  it into your own filtering (e.g. keep tasks with `num_flags == 0`).

Nothing here contacts a network service; all artifacts are local files under OUTPUT_DIR.

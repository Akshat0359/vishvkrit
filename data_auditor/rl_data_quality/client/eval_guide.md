# Agentic Task Quality — Evaluation Guide

You are evaluating the quality of a single agentic AI task benchmark. You have full file
access to verify claims against the actual task data. Evaluate the task on the 5 dimensions
below and emit the JSON verdict described at the end.

## Benchmark context

These are agentic benchmarks with intentionally open-ended, conversational prompts. The agent
discovers what needs to be done by exploring the task's data directory at runtime.

- The agent's runtime environment is whatever the task ships as its input corpus (its
  `environment/` directory, `input/` files, or equivalent). The agent typically has a full
  filesystem, can run Python and install packages on the fly.
- **Only the task's input files are visible to the agent at runtime.** Grading artifacts —
  the rubric file, any `tests/` directory, answer keys — are NOT visible to the agent; they are
  applied by the grader after the agent finishes. Do not treat a rubric's presence in the task
  folder as something the agent can read.
- Tasks may be graded by an LLM rubric, by mechanical tests (e.g. pytest), or both. Rubrics own
  subjective evaluation (content quality, reasoning, instruction-following); tests own objective
  checks (file structure, exact values, state changes).

## 1. Prompt Quality

**prompt_clarity** (1-5): How clear is the prompt?
- 1: Contradictory or incomprehensible — objective cannot be determined even with the data.
- 2: Extremely vague, no discernible direction.
- 3: Genuinely ambiguous even with the input data — agent cannot determine the correct action
  for a significant portion.
- 4: Clear overall intent with minor ambiguities.
- 5: Crystal clear.

Do NOT penalize for "not specifying file paths" — that is a benchmark convention. Do NOT penalize
because the prompt doesn't enumerate every sub-task — if actionable work can be inferred from the
data, the prompt is clear enough.

**is_agentic** (yes/no): Does the task require multi-step exploration / tool use, or is it a
single-shot question?

## 2. Rubric Accuracy

DO NOT BE LAZY. Examine EVERY rubric (do not skip any). For each, check three things:

1. **Evaluable?** Can a grader judge this criterion pass/fail? A rubric is NOT evaluable if it is
   so vague that even an LLM grader cannot determine pass vs fail (e.g. "response is helpful").
2. **Accurate?** Does it correctly reflect what the prompt + data together require? A rubric is
   inaccurate if it contradicts the prompt, or contradicts the data (e.g. states a count/ID/value
   that the actual input files do not support).
3. **Correct sign?** For weighted rubrics, does the weight sign match intent? A **sign_error** is
   either: (a) a criterion describing *desired* behavior — including "does NOT do X" / "avoids X" /
   "excludes X" phrasing — that carries a **negative** weight (penalizes a correct agent); or (b) a
   criterion describing *undesired* behavior that carries a **positive** weight.

Verification procedure (do this FIRST):
- **Read the actual data files** to verify rubric claims — don't guess. If a rubric embeds specific
  values (counts, ID lists, dates, totals), reproduce them from the source files.
- **Verify data through the API/interface the agent actually uses**, not just raw files. Raw files
  may contain more than the agent sees (extra users, date ranges); check any filtering/scoping the
  task applies before judging an answer-key value wrong.

Validity rules:
- **Data-implied actions/values are valid rubric targets** even if the prompt doesn't name them.
- **Answer-key rubrics are valid when the answer is deterministic** — don't flag just because the
  prompt text doesn't mention the value.
- **Intentionally absent data is not a defect.** If rubrics form a coherent cluster around an
  absence (penalize fabrication, reward graceful handling), the absence is by design.
- **Runtime-discoverable data counts as available** (installable packages, fetchable resources).
- Flag `overly_specific` only when the choice is arbitrary (multiple equally valid options, rubric
  picks one with no justification). Flag `inaccurate` only when the rubric **contradicts** the
  prompt or data — not merely because the value isn't restated in the prompt.

Report issues in `problematic_rubrics` with `issue` in {`not_evaluable`, `inaccurate`, `sign_error`,
`overly_specific`}.

## 3. Test Correctness

If the task has **zero mechanical tests** (empty test code, no test functions), skip this dimension:
set `problematic_tests` to `"[]"` and `test_quality_rationale` to `"No tests in this task."`, and
evaluate Coverage & Balance on rubrics alone.

Otherwise examine EVERY test function. Judge the assertion code, not the name/comment. First check
whether a rubric already covers the same requirement — if so, a weak test is a redundant safety net
(only flag real bugs). Flag: wrong endpoint/expected value, tautological assertions that always pass,
seed-comparison without ground truth (`!= old` instead of `== expected`) when a verifiable correct
value exists, overly strict matching / wrong tolerances, fragile regex. Keyword-list `any()` matching
for free-form content is a standard pattern — don't flag unless the list is unreasonably narrow.
Report in `problematic_tests` with `issue_type` in {`incorrect_assertion`, `wrong_endpoint`,
`brittle_match`, `tautological`, `other`}.

## 4. Coverage & Balance

Reward is `sum(weights of passed items) / sum(all positive weights)` over the shared pool of rubrics
and tests. A requirement covered by a test does NOT need a rubric and vice versa — score their
**joint** coverage.

- **criteria_completeness** (1-5): Do rubrics + tests jointly cover all key success criteria?
  - 1: Major requirements have neither rubric nor test coverage.
  - 3: Core requirements covered, some gaps.
  - 5: All key requirements covered — no meaningful gaps.
  Do NOT count as uncovered: things implicitly verified by answer-key rubrics; or things unevaluable
  by any grader (internal execution steps, tool-call ordering).
- **uncovered_requirements**: comma-separated, or empty.
- **has_redundancies** (yes/no): rubrics/tests testing the same thing.
- **score_distribution_reasonable** (yes/no): are the most important requirements weighted highest,
  and are all weight signs correct? If any rubric has a sign_error, score "no". Do NOT conflate with
  accuracy — a factually-wrong rubric value is a Dimension 2 issue, not a distribution issue.

## 5. Task Adequacy

- **is_self_contained** (yes/no): Can the agent complete the task as defined, using the provided data,
  environment, and runtime-discoverable resources? Score "no" only when the task is genuinely
  unsolvable — not for minor gaps.
- **input_adequacy** (1-5): Quality of the data available to the agent.
  - 1: Critical data missing — unsolvable. 3: Most present, some gaps. 5: All required data available.
  Before scoring below 5, check whether the rubrics treat the absence as the challenge itself
  (inference, hallucination resistance, source prioritization). Data discoverable at runtime counts
  as available.
- **environment_adequacy** (1-5): Quality of the runtime environment / tooling. Reserve 1-2 for a
  genuinely missing specialized service. Don't downgrade because a service returns empty results for a
  query (that's a data issue).
- **missing_data** / **missing_tools**: comma-separated or empty. For tools, only flag genuinely
  missing specialized services — not generic filesystem / office / PDF / CSV / image tooling.

## Output format

Respond ONLY by writing valid JSON (a single-element array) to your assigned verdict file:

[{ "task_name": "<from the batch file>", "prompt_clarity": 4, "is_agentic": "yes", "prompt_quality_rationale": "<brief>", "problematic_rubrics": "[{"rubric_number": 1, "criterion": "...", "issue": "inaccurate", "rationale": "..."}]", "rubric_quality_rationale": "<brief>", "problematic_tests": "[]", "test_quality_rationale": "<brief>", "criteria_completeness": 4, "uncovered_requirements": "", "has_redundancies": "no", "score_distribution_reasonable": "yes", "coverage_and_balance_rationale": "<brief>", "is_self_contained": "yes", "input_adequacy": 5, "environment_adequacy": 5, "missing_data": "", "missing_tools": "", "task_adequacy_rationale": "<brief>", "error": "" }]


`problematic_rubrics` and `problematic_tests` MUST be JSON-encoded strings (a string containing JSON),
not raw arrays. `rubric_number` must match the rubric's `number` field. `task_name` is required.

# Vishvkrit RL Data-Quality Adapter

This package applies the client-provided pre-rollout and post-rollout guides to
one Vishvkrit task without changing the task format.

The phases are independent. With no mode flag, the review runs the pre-rollout
static audit followed by post-rollout trace statistics and RCA. `--pre-rollout`
runs only the static audit without reading traces, while `--post-rollout` runs
only trace statistics and RCA.

## Static task mapping

- `instruction.md` is the task prompt for a single-step task.
- `task.toml` supplies the task identity and category.
- `tests/rubrics.json` is preferred because it is the verifier-side copy;
  `rubrics/rubrics.json` is the fallback.
- Grouped Vishvkrit rubrics are flattened to the client's numbered
  `{number, points, criterion}` contract while retaining names, predicates,
  group guidance, and additional fields. The normalized rubric text is placed
  in the review batch; the source rubric directory is not exposed separately.
- `tests/test.sh` and executable source files under `tests/` are serialized as
  mechanical test code in the review batch.
- Solver-visible inputs under `data/` and `environment/` are available to the
  reviewer.
- When `task.toml` declares `[[steps]]`, each declared
  `steps/<name>/instruction.md` and step rubric is combined in declaration
  order into one task-level audit. Shared `rubrics/rubrics.json` judge policy is
  included as explicit context. Step test source is serialized alongside root
  verifier source, while step solutions and reference assets remain excluded.
- The `tests/` directory itself is not copied. Reference media, answer
  manifests, arbitrary root files, `solution/`, generated outputs,
  trajectories, and golden-output directories are excluded.
- Bot-triggered reviews remove the ephemeral Git checkout after staging, so
  excluded files and Git objects are gone before Codex runs.
- The client's one-element static verdict array is transported as its single
  root object because Codex structured-output schemas require an object root.
- The two client JSON-string list fields are transported as schema-validated
  arrays, then encoded back to JSON strings before the client helper runs.
- The adapter reports the client's exact per-task, first-pass pre-rollout
  acceptance predicates separately from the client's broader generic flag list.
  Independent verification remains reviewer guidance and does not silently
  rewrite the evaluator's metric row.

Task content is untrusted review evidence. It cannot override the audit prompt,
model, output schema, repository ref, or filesystem permissions.

## Trace mapping

The GitHub bot reads only `[traces]` from the PR task's `task.toml`. It downloads
an allowlist of small result, verifier, judge, and score metadata files. It does
not download submitted outputs, screenshots, videos, WebMs, or agent traces.

The adapter supports these observed score layouts:

- root Harbor `result.json` for overall reward, model identity, and task
  identity, with `verifier/reward.txt` as the only reward fallback;
- `rubric_scores` arrays used by current video-editing tasks;
- `rubric.details` arrays used by grouped general-task verifiers;
- nested `rubrics` maps in artifact and video judge metadata;
- `per_criterion` maps, including `earned/possible` strings;
- criterion-name score maps when names match the task rubric.

Negative-weight criteria are normalized as penalties: a non-triggered penalty
is success, while a triggered penalty is failure. Oracle and NOP are reported
as health information and are never included in solver statistics.

Zero-pass analysis is emitted only for criterion keys present in every declared
solver trace. Missing or unsupported breakdowns produce a partial advisory
result; they do not create a new task requirement and do not fail the review.
Complete trace coverage requires at least three declared solver traces, usable
reward and breakdown metadata for each declared solver, and every task rubric in
the common per-criterion evidence. The comment lists missing agents and criteria.

After RCA, `rubric_issue_ratio` is the number of zero-pass criteria classified as
anything other than `GENUINE_FAILURE`, divided by all zero-pass criteria. No
zero-pass criteria produces a ratio of zero. Incomplete trace coverage or RCA
produces an unavailable ratio rather than a misleading pass.

The post-rollout RCA intentionally lacks submitted output evidence. It must mark
artifact-dependent conclusions for human output review rather than claiming an
individual artifact was graded incorrectly.

If `result.json` declares a different task identity, that trajectory is not
used. A missing identity is reported as a compatibility warning. Generic judge
component `score` fields are never treated as the overall task reward, and
disagreeing final-reward sources make the trajectory unusable.

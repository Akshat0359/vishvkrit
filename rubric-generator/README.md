# Video-Editing Rubrics Generator 4

Generator 4 keeps generator 3's instruction-grounded visual fairness contract,
but makes training discrimination a hard requirement. It is designed for cases
where fair RG3 rubrics became broad presence checks and nearly every solver
received a score near 1.0.

Generator 3 and all historical runs remain unchanged.

## Core contract

RG4 produces a rubric only when it can satisfy all of these rules:

- 15–18 positive items overall, rather than exactly five per group;
- 3–8 positives in each of `visual_source_content`,
  `edit_structure_quality`, and `audio_edit_integration`;
- at least one demonstrated training discriminator in every group;
- no more than seven easy/non-discriminative positives overall, so at least
  eight of the minimum 15 positives must discriminate;
- at least three visual outcome/craft items judged across multiple moments or
  the whole edit;
- no more than two instruction-explicit visual details;
- weighted training positive average no higher than `0.75` by default;
- oracle-vs-training positive gap of at least `0.20` by default;
- universally passed positives carrying no more than 30% of positive weight.

If the initial pool cannot meet the contract, RG4 generates targeted
contrastive candidates and validates them on the oracle and training solvers.
After three failed regeneration rounds by default, it returns
`INSUFFICIENT_DISCRIMINATION`. It does not fill the rubric with easy criteria.

These gates test the available training videos. They do not prove that an
unseen solver must score poorly; a genuinely strong holdout may still pass.

## Visual fairness

The visible task instruction remains the binding grading contract. The oracle
is one safe implementation, not a source of extra requirements.

Every visual candidate records:

- a contract type: `instruction_outcome`, `general_visual_craft`, or
  `instruction_explicit_detail`;
- an exact instruction anchor;
- two materially different valid approaches;
- an evidence scope: `multi_moment`, `whole_edit`, or, only for an explicitly
  required binary ingredient, `single_moment_explicit_requirement`.

One-shot ingredient presence is rejected unless the instruction explicitly
requires that ingredient. Even then, the item is non-discriminative and weight
1. The preferred visual criteria measure clarity, continuity, progression,
framing, repetition, readability, relevance, and integration over time.

## Positive and negative weights

Fair, oracle-safe positive items receive dynamic weights from 1 to 5:

- weight 1 for criteria every training solver passes and for allowed one-shot
  explicit requirements;
- weights 2–3 for criteria missed by part of the training set;
- weights 4–5 for stable failures across all training solvers.

Negative defects are mined only from training solvers and must trigger 3/3 on
at least one training solver and 0/3 on every oracle. Their weights are frozen
before holdout evaluation:

```text
-min(max_negative_penalty,
     max(1, ceil(max_negative_penalty * training_trigger_rate * severity/5)))
```

The default individual range is `-1` to `-5`, with no more than three selected
penalties and a default combined cap of `-10` percentage points. This permits a
severe, well-supported defect to matter without allowing penalties to erase the
positive rubric.

## Clean holdout

Every manifest must explicitly identify:

- at least one `oracle`;
- at least two `training_solver` videos;
- exactly one `holdout_solver` video.

The holdout is excluded from candidate generation, validation, selection, and
weighting. RG4 also defers holdout probing/transcoding. Rubric text and all
weights are written to `final_selection.json` before holdout media is prepared
or judged. The holdout is then evaluated once with the frozen rubric.

A high holdout score never causes tuning:

- `PASS`: oracle protection and final separation thresholds pass;
- `REVIEW_STRONG_SOLVERS`: holdout average is at least `0.90` by default;
- `HOLDOUT_GENERALIZATION_FAILURE`: the holdout exceeds the normal threshold
  or the oracle/holdout gap is too small;
- `ORACLE_PROTECTION_FAILURE`: the frozen rubric does not protect the oracle;
- `INSUFFICIENT_DISCRIMINATION`: no rubric was frozen and the holdout was not
  evaluated.

## Run

From this directory:

```bash
PYTHONPATH=src python3 -m rubrics_generator validate-manifest \
  --manifest /path/to/manifest.json

PYTHONPATH=src python3 -m rubrics_generator run \
  --manifest /path/to/manifest.json \
  --config config.default.json \
  --output-dir runs/my-task \
  --credentials-yaml ../.credentials.yaml
```

Use a new output directory for RG4. Checkpoints are tied to the generator,
manifest, configuration, videos, candidates, and model. Add `--require-pass`
when any non-`PASS` status should return exit code 2.

For S3 inputs, materialize the explicitly classified manifest first:

```bash
PYTHONPATH=src python3 -m rubrics_generator materialize-s3 \
  --manifest example.s3-manifest.json \
  --output-dir manifests/my-task \
  --credentials-yaml ../.credentials.yaml
```

## Outputs

A successful frozen-rubric run writes:

- `rubrics.json`: final three-group rubric with 15–18 positives;
- `final_selection.json`: selected IDs and training-frozen positive/negative
  weights, including `rubric_frozen_before_holdout: true`;
- `rubric_pipeline_report.json`: roles, regeneration, validation, weights,
  votes, scores, usage, and status;
- `summary.json`: training gates, oracle protection, clean holdout metrics, and
  `holdout_is_untouched: true`;
- `candidate_analysis.json`: initial and regenerated oracle/training decisions;
- resumable initial, regeneration, and final-evaluation checkpoints;
- `media/media_report.json` and `pipeline.log`.

An `INSUFFICIENT_DISCRIMINATION` run writes its analysis and summary but does
not create a final rubric or call the holdout judge.

## Local tests

Tests do not call OpenRouter:

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

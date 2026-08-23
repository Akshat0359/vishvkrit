# OpenRouter Rubric Pipeline

## How To Run

From the `Vishvkrit` repo root:

```sh
python3 scripts/rubric_pipeline_openrouter.py \
  --config scripts/rubric_pipeline_openrouter.example_config.json \
  --openrouter-key "xxxxx"
```

The example config uses absolute paths to the `3dac1a-respawn-and-rejoin-journey`
videos in the adjacent `vishvkrit` checkout. You can also pass
`--openrouter-key-file <path>` instead of putting the key on the command line.

## What It Does

The pipeline splits 3 solver attempts into training and holdout sets.

![Rubric pipeline flow](rubric_pipeline_openrouter.assets/rubric_pipeline_flow.png)

Negative rubrics:

1. Watches only the holdout solver attempt and creates 20 negative rubrics.
2. Re-runs those rubrics in batches against the 2 training videos, 3 times per
   video, and filters out rubrics that do not pass consistently.
3. Runs the surviving negative rubrics against the oracle and filters out any
   that pass the oracle.
4. Runs the final negative rubrics against the holdout and assigns weights; the
   more often a rubric passes on the holdout, the higher its weight.

Positive rubrics:

1. Watches only the oracle and creates 45 positive rubrics.
2. Re-runs those rubrics against the oracle and filters out rubrics that do not
   pass consistently.
3. Re-runs the survivors against the training solver attempts. Rubrics that pass
   either training solver are weighted low, and rubrics that consistently fail
   both training solvers are weighted high.

Finally, it runs the filtered negative and positive rubrics against the oracle
and holdout solver, writes `rubrics.json`, and writes a detailed
`rubric_pipeline_report.json`.

## Example Output

The included example run is under:

```text
scripts/rubric_pipeline_openrouter.example_output/20260728T041424Z/
```

It contains:

```text
pipeline.log
rubric_pipeline_report.json
rubrics.json
```

The final console summary for that run was:

```text
[11:19:02] FINAL ORACLE SCORE oracle_2662a5e5304ebb2c468b3783: 0.977 (97.7%) (130/133)
[11:19:02] holdout solver_b6d97dc9886c676895eb9af4: raw_score=23 max_score=133 normalized_score=0.173 (17.3%)
[11:19:02] complete
Output directory: /Users/dhamma/code/vishvkrit/cruft/configs/rubric_pipeline_runs/20260728T041424Z
Report: /Users/dhamma/code/vishvkrit/cruft/configs/rubric_pipeline_runs/20260728T041424Z/rubric_pipeline_report.json
Rubrics: /Users/dhamma/code/vishvkrit/cruft/configs/rubric_pipeline_runs/20260728T041424Z/rubrics.json
```

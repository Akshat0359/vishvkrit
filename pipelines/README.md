# Pipelines

Available pipelines:

- `inkscape-vector-construction-rubric`: general (non-logo) Inkscape vector
  reconstruction with equal deterministic and VLM scoring.
- `audio-synthesis-eval`: exact-candidate EarSketch audio-mixing tasks
  with a fixed verifier, offline oracle renderer, and one-trial canary flow.

Add each new Vishvkrit pipeline as a self-contained folder:

```text
pipelines/<pipeline-name>/
  config.yaml
  instructions.txt
  ideas.yaml or an immutable candidate provider
  example-task/
```

Each pipeline should own its own task template, builder prompt, and seed ideas.
Use relative paths in `config.yaml` so the folder can be copied or reviewed
without depending on another pipeline.

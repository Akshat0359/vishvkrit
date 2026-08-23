# OVO Sound Pipeline

This pipeline builds music-production tasks from human-authored final mixes and
their separated source stems.

The first example uses a ccMixter project with author labels of `chill` and
`soft`. The solver sees only the source stems, while the hidden reference mix is
used for review. The oracle script renders from the supplied stems and writes
the required usage manifest.

The pipeline inherits the Pharrell pipeline's builder limits, fairness checks,
rubric contract, and trace validation flow.

## Audio-only distractor pool

The source server keeps a pool of unrelated audio files without using the
source bundles' metadata. Build or refresh one with:

```sh
python3 scripts/build_audio_distractor_pool.py \
  /home/ubuntu/asset-workspace \
  /home/ubuntu/asset-workspace/ovo-distractor-pool-50 \
  --count 50
```

Build candidates with seven different files sampled per target:

```sh
python3 scripts/build_ccmixter_candidates.py \
  /path/to/ccmixter/examples /path/to/candidates \
  --distractor-pool /home/ubuntu/asset-workspace/ovo-distractor-pool-50 \
  --distractor-count 7
```

The selected files are fixed in each immutable candidate bundle. The solver
still sees only normalized `audio-*` aliases, and the hidden manifest records
which seven files were unused for that candidate.

The authoritative asset-workspace packager uses the same rule. It requires the
pool argument and defaults to seven files for every song:

```sh
python3 package_authoritative_candidates.py --raw-only \
  --distractor-pool /home/ubuntu/asset-workspace/ovo-distractor-pool-50 \
  /home/ubuntu/asset-workspace /home/ubuntu/candidates <song-id>
```

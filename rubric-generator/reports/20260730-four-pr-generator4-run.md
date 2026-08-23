# Rubrics Generator 4: PRs 1470, 1471, 1473, and 1475

Generated from the saved RG4 artifacts on 2026-07-30. Model: `google/gemini-3.6-flash`.

## Executive summary

| PR | Task | Result | Regeneration rounds | Oracle final | Holdout final | Oracle/holdout gap | Cost |
|---|---|---:|---:|---:|---:|---:|---:|
| 1470 | `002-5e4008` — filmmaking-production showreel | **PASS** | 0 | 1.000000 | 0.028889 | 0.971111 | $2.876586 |
| 1471 | `003-c41e2c` — number-15 stock-car promo | **PASS** | 1 | 0.956522 | 0.521739 | 0.434783 | $3.218816 |
| 1473 | `012-919305` — competitive-swimming motivation edit | **INSUFFICIENT_DISCRIMINATION** | 3/3 | Not evaluated | Untouched | Not available | $5.200405 |
| 1475 | `016-5fe442` — world-travel and culture montage | **INSUFFICIENT_DISCRIMINATION** | 3/3 | Not evaluated | Untouched | Not available | $5.072347 |

Two of four runs produced frozen rubrics and passed clean-holdout evaluation. PRs 1473 and 1475 correctly stopped before rubric freezing and final evaluation: after all allowed regeneration rounds, their training pools still failed RG4's discrimination contract. Their holdouts were never used.

Across all four runs:

- 712 successful model calls
- 3,278,616 prompt tokens, 1,563,113 completion tokens, 4,841,729 total tokens
- 2,221,075 reported video tokens
- $16.368153 reported cost
- 318 designed candidates, 182 eligible positive candidates, and 15 eligible negative candidates
- 69m 12.8s summed per-run elapsed time; runs overlapped, so this is not wall-clock batch duration

## How to read the scores

- Training solver scores are selection-time positive-rubric calibration scores. They are not final holdout scores.
- The holdout is suppressed during design, validation, weighting, and regeneration. It is evaluated once only after the rubric is frozen.
- A positive item passes on a majority of three final votes. Negative items are applied on a majority of three votes.
- In PR 1470, learned negative penalties are percentage-point deductions from the normalized positive score: `0.088889 - 0.06 = 0.028889`.
- Failed runs have draft-selection metrics but no frozen `rubrics.json`, no final oracle score, and no holdout score. Treating their draft candidates as final rubrics would violate the clean-holdout protocol.

Shared gates used by these runs:

| Gate | Threshold |
|---|---:|
| Oracle final score | at least 0.85 |
| Oracle score in every group | at least 0.60 |
| Oracle/holdout score gap | at least 0.20 |
| Training positive average | at most 0.75 |
| Oracle/training positive gap | at least 0.20 |
| Universal-pass weight fraction | at most 0.30 |
| Easy positive items in selected draft | at most 3 |
| Eligible discriminator supply | at least 12 total |
| Selected discriminators | at least 1 per group |
| Final positive rubric | at least 15 items and at least 3 per group |

## PR 1470 — `002-5e4008`

Task: a 39–48 second client-ready filmmaking-production showreel progressing from capture and crew activity into editing, monitoring, or polished final imagery.

Roles:

- Oracle: `oracle`
- Training solvers: `agent_1`, `agent_2`
- Clean holdout: `agent_3`

Run facts:

| Metric | Value |
|---|---:|
| Status | **PASS** |
| Started / completed | 16:48:55.433 / 16:58:27.340 UTC |
| Elapsed | 571.907s |
| Designed candidates | 48: 36 positive, 12 negative |
| Eligible candidates | 32 positive, 7 negative |
| Frozen rubric | 15 positive items, 3 penalties |
| Successful calls | 123 |
| Prompt / completion / total tokens | 596,747 / 276,955 / 873,702 |
| Video tokens | 392,722 |
| Reported cost | $2.87658555 |

### Selection-time calibration

| Metric | Value |
|---|---:|
| Positive weight | 45 |
| `agent_1` positive score | 0.111111 |
| `agent_2` positive score | 0.466667 |
| Training average | 0.288889 |
| Oracle positive score | 1.000000 |
| Oracle/training gap | 0.711111 |
| Discriminators, visual / structure / audio | 3 / 5 / 5 |
| Easy positives | 2 |
| Universal-pass weight | 2/45 = 0.044444 |
| Estimated score after learned penalties, `agent_1` / `agent_2` | 0.071111 / 0.446667 |

Penalty weights were learned from training only:

| ID | Severity | Training support | Final penalty |
|---|---:|---|---:|
| N02 | 4/5 | `agent_1`, 3/6 true votes | -2 |
| N04 | 3/5 | `agent_1`, 3/6 true votes | -2 |
| N09 | 4/5 | `agent_2`, 3/6 true votes | -2 |

### Final scores

| Video | Role | Positive points | Penalties | Visual | Structure | Audio | Final |
|---|---|---:|---:|---:|---:|---:|---:|
| `oracle` | oracle | 45/45 = 1.000000 | 0 | 1.000000 | 1.000000 | 1.000000 | **1.000000** |
| `agent_3` | holdout | 4/45 = 0.088889 | -6 points | 0.181818 | 0.153846 | 0.000000 | **0.028889** |

Oracle/holdout gap: **0.971111**, above the required 0.20.

### Frozen rubric and item-level final results

The predicate text below is the exact frozen rubric text. Result cells show `true votes / 3`; positive items require at least 2 true votes to pass, while negative items trigger at least 2 true votes.

| ID | Weight | Frozen predicate | Oracle | Holdout `agent_3` |
|---|---:|---|---:|---:|
| V01 | +3 | Does the showreel construct a clear visual progression that transitions from on-set capture or crew activity into editing, monitoring, or final polished imagery? | 3/3 pass | 0/3 fail |
| V07 | +1 | Does the edit maintain visual visual consistency by showcasing professional filmmaking activities rather than unrelated event footage? | 3/3 pass | 3/3 pass |
| V08 | +1 | If text titles or captions are present, are they legibly framed and formatted without obscuring primary scene subjects? | 3/3 pass | 3/3 pass |
| V10 | +3 | Does the sequence of shots demonstrate a structured visual organization rather than a disjointed random clip dump? | 3/3 pass | 0/3 fail |
| V11 | +3 | Does the reel end on a deliberate, polished final visual image rather than an abrupt or mid-action cut off? | 3/3 pass | 0/3 fail |
| S03 | +3 | Does the visual pacing dynamically match the underlying rhythm across shot transitions? | 3/3 pass | 0/3 fail |
| S04 | +3 | Does the edit avoid repetitive looping or recurring cuts back to the exact same visual setup? | 3/3 pass | 0/3 fail |
| S07 | +2 | Does the middle section maintain steady forward momentum without lingering excessively on static shots? | 3/3 pass | 2/3 pass |
| S08 | +2 | Does the video integrate monitor views or post-production work to logically resolve the production flow? | 3/3 pass | 1/3 fail |
| S11 | +3 | Does the edit build toward a clear climax or natural thematic peak before concluding? | 3/3 pass | 0/3 fail |
| A01 | +4 | Does the video feature a continuous background music track across the primary montage sequence? | 3/3 pass | 0/3 fail |
| A02 | +4 | Are audio transitions between visual cuts smooth and free of harsh clicks or pops? | 3/3 pass | 0/3 fail |
| A03 | +4 | Is the background audio volume level consistent without unintended gain spikes? | 3/3 pass | 0/3 fail |
| A05 | +5 | Is background dialogue from raw source footage cleanly mixed or muted to prevent audio clutter? | 3/3 pass | 0/3 fail |
| A08 | +4 | Does the soundtrack conclude with a smooth fade or clean musical ending? | 3/3 pass | 0/3 fail |
| N02 | -2 | Does the video repeat exact visual shots in multiple sections of the edit? | 0/3 not applied | 3/3 applied |
| N04 | -2 | Does the audio track feature sudden silence during clip transitions? | 0/3 not applied | 2/3 applied |
| N09 | -2 | Are stray production shouts and screams superimposed over static shots without smooth audio levelling or crossfading? | 0/3 not applied | 3/3 applied |

Artifacts: [run report](../runs/20260730-pr1470/rubric_pipeline_report.json), [frozen rubric](../runs/20260730-pr1470/rubrics.json), [candidate analysis](../runs/20260730-pr1470/candidate_analysis.json), [final selection](../runs/20260730-pr1470/final_selection.json), and [raw final-vote checkpoint](../runs/20260730-pr1470/final_evaluation.checkpoint.json).

## PR 1471 — `003-c41e2c`

Task: a 27–34 second cinematic stock-car promo that keeps the number-15 car recognizable as the hero and builds from track or pit context into speed and competitive tension.

Roles:

- Oracle: `oracle`
- Training solvers: `agent_1`, `agent_2`
- Clean holdout: `agent_3`

Run facts:

| Metric | Value |
|---|---:|
| Status | **PASS** |
| Started / completed | 19:38:26.064 / 19:51:33.000 UTC |
| Elapsed | 786.936s |
| Regeneration | 1 round |
| Designed candidates | 66: 54 positive, 12 negative |
| Eligible candidates | 33 positive, 3 negative |
| Frozen rubric | 15 positive items, no penalties |
| Successful calls | 156 |
| Prompt / completion / total tokens | 581,930 / 313,109 / 895,039 |
| Video tokens | 402,155 |
| Reported cost | $3.21881625 |

### Regeneration and selection-time calibration

| Stage | Eligible positive | Pool discriminators | Draft discriminators V/S/A | Easy | `agent_1` | `agent_2` | Avg. | Oracle/train gap | Universal |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Initial | 26 | 10 | 1 / 4 / 5 | 5 | 0.540541 | 0.189189 | 0.364865 | 0.635135 | 5/37 = 0.135135 |
| After round 1 | 33 | 13 | 1 / 4 / 8 | 2 | 0.425532 | 0.085106 | 0.255319 | 0.744681 | 2/47 = 0.042553 |
| Frozen semantic selection | 33 | 13 | 1 / 3 / 8 | 3 | 0.413043 | 0.108696 | 0.260870 | 0.739130 | 3/46 = 0.065217 |

The initial pool failed total discriminator supply and the training gate. Round 1 satisfied pool requirements. The later semantic-selection pass removed S11 as similar and produced the final 46-weight rubric shown below.

### Final scores

| Video | Role | Positive points | Penalties | Visual | Structure | Audio | Final |
|---|---|---:|---:|---:|---:|---:|---:|
| `oracle` | oracle | 44/46 | 0 | 1.000000 | 0.750000 | 1.000000 | **0.956522** |
| `agent_3` | holdout | 24/46 | 0 | 1.000000 | 0.750000 | 0.393939 | **0.521739** |

Oracle/holdout gap: **0.434783**, above the required 0.20. The oracle missed only S02; the holdout missed S02 plus A15, A06, A03, and A01.

### Frozen rubric and item-level final results

| ID | Weight | Frozen predicate | Oracle | Holdout `agent_3` |
|---|---:|---|---:|---:|
| V11 | +3 | Does the video conclude with a deliberate visual ending, such as a fade-to-black or final hold frame, rather than cutting off abruptly mid-shot? | 3/3 pass | 3/3 pass |
| V01 | +1 | Does the number-15 stock car remain clearly identifiable as the primary hero subject across multiple racing scenes? | 3/3 pass | 3/3 pass |
| V06 | +1 | Do the selected racing clips visually emphasize high speed and vehicle dynamics through motion framing? | 3/3 pass | 3/3 pass |
| S09 | +3 | Are shot cuts synchronized intentionally with audio or rhythmic cues? | 3/3 pass | 3/3 pass |
| S12 | +2 | Does the edit refrain from cutting off mid-motion unexpectedly at the final frame? | 3/3 pass | 3/3 pass |
| S02 | +2 | Does the editing pace progressively accelerate momentum throughout the video? | 0/3 fail | 1/3 fail |
| S08 | +1 | Does the video avoid repeating identical footage segments in succession? | 3/3 pass | 3/3 pass |
| A17 | +5 | Are intentional silent holds or quiet pauses in the mix completely clean and free from stray clip noise fragments or background clicks? | 3/3 pass | 3/3 pass |
| A15 | +5 | When voiceover lines finish speaking, does the vocal track preserve natural decay or room tone rather than trimming off before the speaker's vocal resonance ends? | 3/3 pass | 1/3 fail |
| A06 | +5 | Are graphic reveals or visual transitions accompanied by timed sound design impacts or audio swells? | 2/3 pass | 1/3 fail |
| A03 | +5 | Are audio transitions between different media clips smoothed to prevent harsh pops or jarring volume snaps? | 3/3 pass | 1/3 fail |
| A01 | +5 | Does the voiceover audio deliver complete spoken statements without cutting off mid-sentence or mid-word? | 3/3 pass | 0/3 fail |
| A13 | +3 | Is background audio sustained across visual cuts to form a continuous sound bed rather than stopping and starting abruptly on shot boundaries? | 3/3 pass | 2/3 pass |
| A08 | +3 | Does the final soundtrack fade out or resolve cleanly into silence without an abrupt audio clip truncation? | 3/3 pass | 3/3 pass |
| A02 | +2 | Does the speech audio maintain natural phrasing without overlapping separate voiceover lines onto one another? | 3/3 pass | 3/3 pass |

Artifacts: [run report](../runs/20260730-pr1471/rubric_pipeline_report.json), [frozen rubric](../runs/20260730-pr1471/rubrics.json), [candidate analysis](../runs/20260730-pr1471/candidate_analysis.json), [final selection](../runs/20260730-pr1471/final_selection.json), and [raw final-vote checkpoint](../runs/20260730-pr1471/final_evaluation.checkpoint.json).

## PR 1473 — `012-919305`

Task: a 36–45 second competitive-swimming motivation edit centered on breath, repetition, lane work, preparation, sustained action, recovery, and a deliberate final beat.

Roles:

- Oracle: `oracle`
- Training solvers: `agent_2`, `agent_3`
- Suppressed and untouched holdout: `agent_1`

Run facts:

| Metric | Value |
|---|---:|
| Status | **INSUFFICIENT_DISCRIMINATION** |
| Started / completed | 16:48:55.460 / 17:12:07.857 UTC |
| Elapsed | 1,392.398s |
| Regeneration | all 3 rounds exhausted |
| Designed candidates | 102 |
| Terminal eligible candidates | 57 positive, 2 negative |
| Successful calls | 215 |
| Prompt / completion / total tokens | 1,075,131 / 495,946 / 1,571,077 |
| Video tokens | 699,074 |
| Reported cost | $5.20040460 |

### Regeneration trajectory

`Pool disc.` is the eligible discriminator supply. `Draft V/S/A` is the discriminator composition of the best 15-item draft at that stage.

| Stage | Eligible positive | Pool disc. | Draft V/S/A | Easy | `agent_2` | `agent_3` | Avg. | Oracle/train gap | Universal | Temporal visual |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Initial | 19 | 4 | 0 / 2 / 2 | 11 | 0.500000 | 0.392857 | 0.446429 | 0.553571 | 11/28 = 0.392857 | 6 |
| After round 1 | 32 | 5 | 0 / 3 / 2 | 10 | 0.533333 | 0.333333 | 0.433333 | 0.566667 | 10/30 = 0.333333 | 11 |
| After round 2 | 43 | 8 | 1 / 3 / 4 | 7 | 0.416667 | 0.250000 | 0.333333 | 0.666667 | 7/36 = 0.194444 | 17 |
| After round 3 | 57 | 8 | 1 / 3 / 4 | 7 | 0.416667 | 0.250000 | 0.333333 | 0.666667 | 7/36 = 0.194444 | 22 |

Terminal blockers:

- Only 8 eligible discriminators versus 12 required.
- The best draft still had 7 easy positive items versus the maximum of 3.
- Although the final draft met the per-group discriminator minimum, oracle/training gap, average-training-score, and universal-pass-weight gates, it did not meet the complete contract.

No frozen rubric or final score exists for this run. The terminal draft's oracle-positive score of `1.000000` is a selection metric, not a final evaluation. `agent_1` remained untouched and was not scored.

Artifacts: [run report](../runs/20260730-pr1473/rubric_pipeline_report.json), [candidate analysis](../runs/20260730-pr1473/candidate_analysis.json), [initial candidates](../runs/20260730-pr1473/candidates_designed.json), and regeneration candidates for [round 1](../runs/20260730-pr1473/candidate_regeneration_round_1.json), [round 2](../runs/20260730-pr1473/candidate_regeneration_round_2.json), and [round 3](../runs/20260730-pr1473/candidate_regeneration_round_3.json).

## PR 1475 — `016-5fe442`

Task: a 34–42 second source-anchored 4K world-travel and culture montage progressing from departure and geographic scale into culture, tradition, craft, gathering, and shared celebration.

Roles:

- Oracle: `oracle`
- Training solvers: `agent_1`, `agent_3`
- Suppressed and untouched holdout: `agent_2`

Run facts:

| Metric | Value |
|---|---:|
| Status | **INSUFFICIENT_DISCRIMINATION** |
| Started / completed | 19:39:07.974 / 20:02:29.529 UTC |
| Elapsed | 1,401.555s |
| Regeneration | all 3 rounds exhausted |
| Designed candidates | 102 |
| Terminal eligible candidates | 60 positive, 3 negative |
| Successful calls | 218 |
| Prompt / completion / total tokens | 1,024,808 / 477,103 / 1,501,911 |
| Video tokens | 727,124 |
| Reported cost | $5.07234660 |

### Regeneration trajectory

| Stage | Eligible positive | Pool disc. | Draft V/S/A | Easy | `agent_1` | `agent_3` | Avg. | Oracle/train gap | Universal | Temporal visual |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Initial | 34 | 6 | 0 / 1 / 5 | 9 | 0.250000 | 0.305556 | 0.277778 | 0.722222 | 9/36 = 0.250000 | 11 |
| After round 1 | 42 | 12 | 0 / 1 / 8 | 6 | 0.125000 | 0.166667 | 0.145833 | 0.854167 | 6/48 = 0.125000 | 11 |
| After round 2 | 55 | 19 | 1 / 1 / 8 | 5 | 0.100000 | 0.200000 | 0.150000 | 0.850000 | 5/50 = 0.100000 | 17 |
| After round 3 | 60 | 20 | 1 / 1 / 8 | 5 | 0.100000 | 0.200000 | 0.150000 | 0.850000 | 5/50 = 0.100000 | 18 |

Terminal blocker:

- Discriminator supply recovered strongly—20 eligible versus 12 required, with at least one selected discriminator in every group—but the best draft still had 5 easy positive items versus the maximum of 3. The training discrimination gate therefore remained unsatisfied.

No frozen rubric or final score exists for this run. The terminal draft's oracle-positive score of `1.000000` is a selection metric, not a final evaluation. `agent_2` remained untouched and was not scored.

Artifacts: [run report](../runs/20260730-pr1475/rubric_pipeline_report.json), [candidate analysis](../runs/20260730-pr1475/candidate_analysis.json), [initial candidates](../runs/20260730-pr1475/candidates_designed.json), and regeneration candidates for [round 1](../runs/20260730-pr1475/candidate_regeneration_round_1.json), [round 2](../runs/20260730-pr1475/candidate_regeneration_round_2.json), and [round 3](../runs/20260730-pr1475/candidate_regeneration_round_3.json).

## Operational incident and resolution

PRs 1471 and 1475 encountered unusually long OpenRouter response waits during multi-video design calls. This was not account exhaustion: the key probe reported a $5,000 limit and about $4,727 remaining, and text-only, one-video, two-video, and three-small-video probes returned normally. The failure correlated with three full-size inline videos, about 43 MB raw and 57 MB after base64 expansion.

RG4 was updated to use bounded 480p, approximately 4 MB design proxies only for multi-video design and regeneration requests, while preserving the ordinary 720p judge proxies for rubric voting. A true wall-clock response-body deadline and clearer response diagnostics were also added. Both interrupted runs then completed; 33 tests passed after the change.

## Source of truth

This report rounds displayed values to six decimals. The linked JSON artifacts retain full floating-point precision, every candidate, all three-vote evidence with timestamps, model response metadata, and exact usage accounting. Full task instructions and role identities are in each run's `run_identity.json`:

- [PR 1470 identity](../runs/20260730-pr1470/run_identity.json)
- [PR 1471 identity](../runs/20260730-pr1471/run_identity.json)
- [PR 1473 identity](../runs/20260730-pr1473/run_identity.json)
- [PR 1475 identity](../runs/20260730-pr1475/run_identity.json)

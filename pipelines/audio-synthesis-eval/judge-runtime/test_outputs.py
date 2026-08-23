#!/usr/bin/env python3
"""Harbor verifier for the sample-based music task."""
from __future__ import annotations

import base64
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from semantic_audit import audit_selected_failures
OUTPUT = Path("/app/output/final_mix.wav")
USAGE = Path("/app/output/usage.json")
SOURCE_DIR = Path("/app/data/source_pack")
SUPPORTED_AUDIO_SUFFIXES = {".aif", ".aiff", ".flac", ".m4a", ".mp3", ".ogg", ".wav"}
REFERENCE = Path("/tests/reference.wav")
RUBRIC_PATH = Path("/tests/rubrics.json")
LOG_DIR = Path("/logs/verifier")
MODEL = "google/gemini-3.6-flash"
JUDGE_SAMPLES = 3
JUDGE_MAX_ATTEMPTS = 5
JUDGE_SEEDS = (104729, 130363, 155921)
JUDGE_RETRY_SEED_OFFSET = 1009
SOURCE_JUDGE_BATCH_SIZE = 4
SOURCE_EXCERPT_SECONDS = 8.0
SOURCE_EXCERPT_INTERVAL_LIMIT = 3
SOURCE_EXCERPT_GAP_SECONDS = 0.5
SOURCE_BREADTH_RUBRIC = "source_breadth_and_arrangement_richness"
SYNC_RUBRIC = "required_roles_rhythmically_aligned"
EXPECTED_TOTAL_WEIGHT = 70
MIN_DECLARED_INTERVAL_RMS_DBFS = -50.0
_TRUSTED_SONG_CONTRACT_BEGIN = None
SONG_CONTRACT_B64 = "eyJleHBlY3RlZF9zb3VyY2VzIjpbIkFLX1VORE9HX0xFQURfVk9DQUxTX0NIT1JVUy5mbGFjIiwiQUtfVU5ET0dfVk9DQUxfQktVUF8xLmZsYWMiLCJBS19VTkRPR19WT0NBTF9CS1VQXzQuZmxhYyIsIkFLX1VORE9HX1ZPQ0FMX0JLVVBfNS5mbGFjIiwiREtCRUFSX0ZSRUVfVEFMS19ET0lOR19USElTLmZsYWMiLCJES0JFQVJfRlJFRV9UQUxLX01VU1RfRE8uZmxhYyIsIkRLQkVBUl9GUkVFX1ZPWF9WRVJTRV8xQS5mbGFjIiwiREtCRUFSX0ZSRUVfVk9YX1ZFUlNFXzJBLmZsYWMiLCJKV09MRl9DT1RHX1BFUkNfU0hVVERPV04uZmxhYyIsIkxFWFVTQkxBQ0tfTEJNQUlOMi5mbGFjIiwiTUlMS05TSVpaX0JBU0hfVk9YLmZsYWMiLCJNSUxLTlNJWlpfQk9TU0FfQ0xVQkFfRElTVE9SVEVEX1BFUkNVU1NJT04uZmxhYyIsIlJEX1JOQl9PVEhFUlBFUkNVU1NJT05CRUFUXzE1LmZsYWMiLCJSRF9STkJfT1RIRVJQRVJDVVNTSU9OQkVBVF8xNi5mbGFjIiwiUkRfV09STERfUEVSQ1VTU0lPTl9EUlVNUEFSVF8xNi5mbGFjIiwiWTEwX0tFWVMuZmxhYyIsIlkxM19QRVJDVVNTSU9OXzMuZmxhYyIsIlkxM19TSE9VVF8yLmZsYWMiLCJZMTZfUEVSQ1VTU0lPTl8xLmZsYWMiLCJZNTVfQ0xBUF8xLmZsYWMiLCJZR19STkJfRlVOS19QRVJDXzEuZmxhYyIsIllHX1JOQl9LSUNLXzEuZmxhYyJdLCJmZWF0dXJlZF9lbGVtZW50Ijp7ImV4cGVjdGF0aW9uIjoiTGVhZCByYXAgYW5kIHN1bmcgdm9jYWxzIGNhcnJ5IHRoZSBtZXNzYWdlLiIsInNvdXJjZXMiOlsiTEVYVVNCTEFDS19MQk1BSU4yIiwiREtCRUFSX0ZSRUVfVk9YX1ZFUlNFXzFBIiwiREtCRUFSX0ZSRUVfVk9YX1ZFUlNFXzJBIiwiQUtfVU5ET0dfTEVBRF9WT0NBTFNfQ0hPUlVTIl0sInR5cGUiOiJ2b2NhbHMifSwib3V0cHV0X2R1cmF0aW9uIjp7Im1heGltdW1fc2Vjb25kcyI6MTgwLjAsIm1pbmltdW1fc2Vjb25kcyI6MTIwLjAsInRhcmdldF9zZWNvbmRzIjoxNTIuMDA3MTQzLCJ2ZXJpZmllcl9tdXN0X3VzZV9tZXRhZGF0YSI6dHJ1ZX0sInJoeXRobWljX2FsaWdubWVudCI6eyJhbGxvd2VkX2ludGVudGlvbmFsX2NvbXBsZXhpdHkiOlsiZGVsaWJlcmF0ZSByYXAgc3luY29wYXRpb24iLCJwaWNrdXAgdm9jYWxzIl0sImRpc2FsbG93ZWRfZmFpbHVyZV9wYXR0ZXJucyI6WyJzaW11bHRhbmVvdXMgY29tcGV0aW5nIGxlYWQgcGhyYXNlcyIsIm9mZi1ncmlkIHNwb2tlbiBlbnRyYW5jZXMiXSwicm9sZXNfdGhhdF9tdXN0X2FsaWduIjpbImxlYWQgdm9jYWxzIiwic3Bva2VuIHBocmFzZXMiLCJraWNrIGFuZCBjbGFwIHB1bHNlIiwicmVjdXJyaW5nIHBlcmN1c3Npb24gbG9vcHMiXX0sInNvbmdfaWQiOiJsZXh1cy1ibGFjay1yaXNlLXVwIiwidm9jYWxfZXhwZWN0YXRpb25zIjp7ImRpc2FibGVfdm9jYWxfc3BlY2lmaWNfcnVicmljcyI6ZmFsc2UsImludGVsbGlnaWJpbGl0eV9leHBlY3RlZCI6dHJ1ZSwicm9sZXMiOnsiYmFja2luZyI6WyJBS19VTkRPR19WT0NBTF9CS1VQXzEiLCJBS19VTkRPR19WT0NBTF9CS1VQXzQiLCJBS19VTkRPR19WT0NBTF9CS1VQXzUiXSwibGVhZCI6WyJES0JFQVJfRlJFRV9WT1hfVkVSU0VfMUEiLCJES0JFQVJfRlJFRV9WT1hfVkVSU0VfMkEiLCJBS19VTkRPR19MRUFEX1ZPQ0FMU19DSE9SVVMiLCJMRVhVU0JMQUNLX0xCTUFJTjIiXSwic3Bva2VuX2FuZF9hZGxpYnMiOlsiREtCRUFSX0ZSRUVfVEFMS19ET0lOR19USElTIiwiREtCRUFSX0ZSRUVfVEFMS19NVVNUX0RPIiwiTUlMS05TSVpaX0JBU0hfVk9YIiwiWTEzX1NIT1VUXzIiXX0sInZvY2Fsc19leGlzdCI6dHJ1ZX19"
_TRUSTED_SONG_CONTRACT_END = None
SONG_CONTRACT = json.loads(base64.b64decode(SONG_CONTRACT_B64))
EXPECTED_SOURCES = sorted(SONG_CONTRACT["expected_sources"])
MINIMUM_DURATION_SECONDS = float(
    SONG_CONTRACT["output_duration"]["minimum_seconds"]
)
MAXIMUM_DURATION_SECONDS = float(
    SONG_CONTRACT["output_duration"]["maximum_seconds"]
)
EXPECTED_GROUPS = {
    "mix_integrity_and_source_coverage": 7,
    "genre_and_composition_quality": 6,
    "track_editing_and_transformation_quality": 5,
}
EXPECTED_RUBRIC_WEIGHTS = {
    "source_breadth_and_arrangement_richness": 5,
    "unintended_overlaps_absent": 5,
    "intentional_audio_character_respected": 2,
    "loudness_balance_coherent": 5,
    "featured_element_presented_correctly": 5,
    "mix_priorities_followed": 5,
    "section_transitions_match_intent": 5,
    "target_genre_style_clear": 2,
    "rhythmic_foundation_stable": 5,
    "required_roles_rhythmically_aligned": 5,
    "tonality_and_harmony_match_intent": 5,
    "song_structure_matches_intent": 3,
    "repetition_and_variation_match_intent": 1,
    "tempo_and_pacing_edits_natural": 1,
    "pitch_and_key_edits_natural": 5,
    "chops_and_loops_match_intent": 5,
    "effects_processing_matches_intent": 5,
    "transformations_preserve_audio_quality": 1,
}


def run(command: list[str], timeout: int = 300) -> str:
    completed = subprocess.run(command, text=True, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, check=True, timeout=timeout)
    return completed.stdout


def probe(path: Path) -> dict[str, Any]:
    fields = "format=duration,size:stream=index,codec_type,codec_name,sample_rate,channels"
    return json.loads(run(["ffprobe", "-v", "error", "-show_entries", fields,
                           "-of", "json", str(path)]))


def validation(errors: list[str], **fields: Any) -> dict[str, Any]:
    return {"passed": not errors, "errors": errors, **fields}


def validate_rubric_scaffold() -> dict[str, Any]:
    groups = json.loads(RUBRIC_PATH.read_text())
    counts = {group["group"]: len(group.get("items", [])) for group in groups}
    items = [item for group in groups for item in group.get("items", [])]
    names = [str(item.get("name", "")) for item in items]
    errors: list[str] = []
    if counts != EXPECTED_GROUPS:
        errors.append(f"expected groups {EXPECTED_GROUPS}, got {counts}")
    if len(items) != 18:
        errors.append(f"expected 18 rubric items, got {len(items)}")
    total_weight = sum(int(item.get("weight", 0)) for item in items)
    if total_weight != EXPECTED_TOTAL_WEIGHT:
        errors.append(f"expected total rubric weight {EXPECTED_TOTAL_WEIGHT}, got {total_weight}")
    if len(set(names)) != len(names):
        errors.append("rubric names are not unique")
    actual_weights = {str(item.get("name", "")): item.get("weight") for item in items}
    if actual_weights != EXPECTED_RUBRIC_WEIGHTS:
        errors.append("rubric IDs or weights differ from the trusted 49/21 contract")
    for item in items:
        predicate = str(item.get("predicate", "")).strip()
        weight = item.get("weight")
        if not predicate.endswith("?"):
            errors.append(f"{item.get('name')}: predicate is not a question")
        if len(predicate) >= 400:
            errors.append(f"{item.get('name')}: predicate exceeds 400 characters")
        if not isinstance(weight, int) or not 1 <= weight <= 6:
            errors.append(f"{item.get('name')}: invalid weight {weight!r}")
    return validation(errors, groups=counts, item_count=len(items),
                      total_weight=total_weight)


def validate_output() -> dict[str, Any]:
    errors: list[str] = []
    if not OUTPUT.is_file():
        return validation(["missing /app/output/final_mix.wav"])
    if OUTPUT.stat().st_size < 1_000_000:
        errors.append("output is implausibly small")
    try:
        info = probe(OUTPUT)
    except Exception as exc:
        return validation([f"ffprobe failed: {exc}"])
    audio_streams = [s for s in info.get("streams", []) if s.get("codec_type") == "audio"]
    if len(audio_streams) != 1:
        errors.append(f"expected one audio stream, got {len(audio_streams)}")
    else:
        stream = audio_streams[0]
        if int(stream.get("channels") or 0) != 2:
            errors.append("final mix must be stereo")
        if not str(stream.get("codec_name", "")).startswith("pcm_"):
            errors.append("final WAV must contain uncompressed PCM audio")
    duration = float((info.get("format") or {}).get("duration") or 0)
    if not MINIMUM_DURATION_SECONDS <= duration <= MAXIMUM_DURATION_SECONDS:
        errors.append(f"duration {duration:.3f}s is outside the metadata-driven "
                      f"{MINIMUM_DURATION_SECONDS:.3f}–{MAXIMUM_DURATION_SECONDS:.3f}s contract")
    try:
        run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(OUTPUT),
             "-map", "0:a:0", "-f", "null", "-"], timeout=600)
    except Exception as exc:
        errors.append(f"full decode failed: {exc}")
    return validation(errors, duration_seconds=round(duration, 3), probe=info)


def validate_usage(duration: float) -> dict[str, Any]:
    errors: list[str] = []
    expected = EXPECTED_SOURCES
    packaged = sorted(p.name for p in SOURCE_DIR.iterdir()
                      if p.is_file() and p.suffix.casefold() in SUPPORTED_AUDIO_SUFFIXES)
    if packaged != expected:
        errors.append("packaged audio files do not match the hidden source manifest")
    if not USAGE.is_file():
        return validation(["missing /app/output/usage.json"], expected_sources=expected)
    try:
        payload = json.loads(USAGE.read_text())
    except Exception as exc:
        return validation([f"usage.json is invalid: {exc}"], expected_sources=expected)
    rows = payload.get("sources") if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        return validation(["usage.json must contain a sources array"], expected_sources=expected)
    submitted: list[Any] = []
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            errors.append(f"sources[{index}] must be an object")
            continue
        source = row.get("source")
        submitted.append(source)
        if not isinstance(source, str):
            errors.append(f"sources[{index}].source must be a string")
        elif not source:
            errors.append(f"sources[{index}].source must not be empty")
        transformations = row.get("principal_transformations")
        if "principal_transformations" not in row:
            errors.append(f"{source}: principal_transformations is required")
        elif not isinstance(transformations, list) or any(
            not isinstance(value, str) for value in transformations
        ):
            errors.append(f"{source}: principal_transformations must be an array of strings")
    if all(isinstance(source, str) for source in submitted) and sorted(submitted) != expected:
        errors.append("usage.json source names do not exactly match the supplied audio files")
    valid_intervals = 0
    activity: list[dict[str, Any]] = []
    mix: np.ndarray | None = None
    sample_rate = 0
    if OUTPUT.is_file():
        try:
            mix, sample_rate = sf.read(OUTPUT, dtype="float32", always_2d=True)
        except Exception as exc:
            errors.append(f"could not inspect declared interval audio: {exc}")
    for row in rows:
        if not isinstance(row, dict):
            errors.append("usage.json contains a non-object source row")
            continue
        source = row.get("source")
        intervals = row.get("intervals")
        square_sum = 0.0
        sample_count = 0
        if not isinstance(intervals, list):
            errors.append(f"{source}: intervals must be an array")
            continue
        if not intervals:
            continue
        for interval in intervals:
            if not isinstance(interval, dict):
                errors.append(f"{source}: interval must be an object")
                continue
            try:
                start = float(interval["start_seconds"])
                end = float(interval["end_seconds"])
            except (KeyError, TypeError, ValueError):
                errors.append(f"{source}: invalid interval times")
                continue
            if not (math.isfinite(start) and math.isfinite(end)):
                errors.append(f"{source}: interval times must be finite")
            elif start < 0 or end <= start or end > duration + 0.1:
                errors.append(f"{source}: interval {start}–{end} is outside the mix")
            else:
                valid_intervals += 1
                if mix is not None and sample_rate:
                    first, last = max(0, round(start * sample_rate)), min(len(mix), round(end * sample_rate))
                    if last > first:
                        chunk = mix[first:last].astype(np.float64, copy=False)
                        square_sum += float(np.sum(np.square(chunk)))
                        sample_count += int(chunk.size)
        if sample_count:
            rms = math.sqrt(square_sum / sample_count)
            rms_dbfs = 20.0 * math.log10(max(rms, 1e-12))
            active = rms_dbfs >= MIN_DECLARED_INTERVAL_RMS_DBFS
            activity.append({"source": source, "rms_dbfs": round(rms_dbfs, 3),
                             "passed": active})
            if not active:
                errors.append(f"{source}: declared intervals are effectively silent "
                              f"({rms_dbfs:.1f} dBFS)")
    return validation(errors, expected_sources=expected, packaged_sources=packaged,
                      submitted_sources=submitted, valid_interval_count=valid_intervals,
                      declared_interval_audio_activity=activity,
                      source_identity_matching="evaluated by declared intervals and whole-mix audio judging")


def extract_mp3(source: Path, output: Path, bitrate: str = "128k") -> None:
    run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(source),
         "-vn", "-ar", "44100", "-ac", "2", "-b:a", bitrate, str(output)],
        timeout=600)


def select_excerpt_intervals(
    intervals: list[tuple[float, float]],
) -> list[tuple[float, float]]:
    if len(intervals) <= SOURCE_EXCERPT_INTERVAL_LIMIT:
        return intervals
    indexes = np.linspace(
        0,
        len(intervals) - 1,
        SOURCE_EXCERPT_INTERVAL_LIMIT,
        dtype=int,
    )
    return [intervals[int(index)] for index in indexes]


def build_candidate_excerpt(workspace: Path, candidate_audio: np.ndarray,
                            sample_rate: int, intervals: list[tuple[float, float]],
                            label: str) -> Path:
    chunks: list[np.ndarray] = []
    gap_shape = (round(SOURCE_EXCERPT_GAP_SECONDS * sample_rate), candidate_audio.shape[1])
    gap = np.zeros(gap_shape, dtype=np.float32)
    for start, end in select_excerpt_intervals(intervals):
        excerpt_end = min(end, start + SOURCE_EXCERPT_SECONDS)
        first = max(0, round(start * sample_rate))
        last = min(len(candidate_audio), round(excerpt_end * sample_rate))
        if last > first:
            if chunks:
                chunks.append(gap)
            chunks.append(candidate_audio[first:last])
    if not chunks:
        raise ValueError(f"no candidate excerpt audio for {label}")
    wav = workspace / f"candidate-excerpt-{label}.wav"
    mp3 = workspace / f"candidate-excerpt-{label}.mp3"
    sf.write(wav, np.concatenate(chunks), sample_rate, subtype="PCM_16")
    extract_mp3(wav, mp3, "96k")
    return mp3


def contract_source_filename(name: str) -> str | None:
    matches = [source for source in EXPECTED_SOURCES if Path(source).stem == name]
    return matches[0] if len(matches) == 1 else None


def build_vocal_activity_timeline(declared_intervals: dict[str, list[tuple[float, float]]]
                                  ) -> dict[str, Any]:
    roles: dict[str, list[str]] = {}
    for role, names in SONG_CONTRACT["vocal_expectations"]["roles"].items():
        sources = [contract_source_filename(name) for name in names]
        roles[role] = [source for source in sources if source is not None]
    boundaries = sorted({round(point, 3) for sources in roles.values()
                         for source in sources for interval in declared_intervals.get(source, [])
                         for point in interval})
    activity: list[dict[str, Any]] = []
    for start, end in zip(boundaries, boundaries[1:], strict=False):
        active = {role: sorted(source for source in sources
                              if any(first < end and last > start
                                     for first, last in declared_intervals.get(source, [])))
                  for role, sources in roles.items()}
        active = {role: sources for role, sources in active.items() if sources}
        if not active:
            continue
        row = {"start_seconds": start, "end_seconds": end, "active_roles": active}
        if activity and activity[-1]["active_roles"] == active:
            activity[-1]["end_seconds"] = end
        else:
            activity.append(row)
    return {
        "basis": "validated solver-declared usage windows; locate and verify against audio",
        "role_sources": roles,
        "activity": activity,
        "multi_role_activity": [row for row in activity if len(row["active_roles"]) > 1],
    }


def validate_failure_grounding(row: dict[str, Any], vocal_timeline: dict[str, Any]) -> str | None:
    passed, basis = row.get("passed"), row.get("failure_basis")
    roles = row.get("conflicting_vocal_roles")
    timestamps = row.get("vocal_overlap_timestamps_seconds")
    if passed is True:
        if basis != "none" or roles != [] or timestamps != []:
            return "passing vote contains contradictory failure evidence"
        return None
    if basis not in {"vocal_overlap", "other"}:
        return "failing vote has no valid failure_basis"
    if basis == "other":
        if roles != [] or timestamps != []:
            return "non-overlap failure contains contradictory vocal-overlap fields"
        return None
    known_roles = set(vocal_timeline["role_sources"])
    if (not isinstance(roles, list) or len(roles) != 2 or len(set(roles)) != 2
            or not set(roles) <= known_roles):
        return "vocal-overlap failure does not name two exact role labels"
    if not isinstance(timestamps, list) or not timestamps:
        return "vocal-overlap failure has no timestamps"
    for timestamp in timestamps:
        if not isinstance(timestamp, (int, float)) or isinstance(timestamp, bool):
            return "vocal-overlap timestamp is not numeric"
        active_roles = next((set(segment["active_roles"])
                             for segment in vocal_timeline["activity"]
                             if segment["start_seconds"] <= float(timestamp)
                             < segment["end_seconds"]), set())
        if not set(roles) <= active_roles:
            return "claimed vocal overlap contradicts the declared role activity timeline"
    return None

def apply_failure_guardrail(row: dict[str, Any], timeline: dict[str, Any]) -> dict[str, Any] | None:
    reason = validate_failure_grounding(row, timeline)
    if reason is None:
        return None
    correction = {"name": row.get("name"), "reason": reason, "original_row": dict(row)}
    row.update({"passed": True, "failure_basis": "none", "vocal_overlap_timestamps_seconds": [],
                "conflicting_vocal_roles": [], "evidence": "No conflicting vocal overlap is present at the cited timestamps." if "vocal" in reason else "No confirmed issue is present for this criterion."})
    if "problem_timestamps_seconds" in row:
        row["problem_timestamps_seconds"] = []
    return correction


def audio_part(path: Path) -> dict[str, Any]:
    data = base64.b64encode(path.read_bytes()).decode()
    return {"type": "input_audio", "input_audio": {"data": data, "format": "mp3"}}


def judge_seed(valid_samples: int, errors: int, lane_offset: int = 0) -> int:
    return JUDGE_SEEDS[valid_samples] + errors * JUDGE_RETRY_SEED_OFFSET + lane_offset


def retry_prompt(prompt: str, feedback: list[str]) -> str:
    if not feedback:
        return prompt
    return (
        f"{prompt}\n\nRetry feedback from the last invalid response:\n- {feedback[-1]}\n"
        "Correct these validation problems. Reinspect the supplied audio and return "
        "the complete requested JSON. The feedback identifies inconsistencies only "
        "and does not prescribe pass or fail decisions."
    )


def select_lowest_scoring_sample(samples: list[dict[str, Any]],
                                 weights: dict[str, int]) -> dict[str, Any]:
    if not samples:
        raise ValueError("cannot select without a valid judge response")
    for sample in samples:
        sample["passed_weight"] = sum(weights[name] for name, passed in sample["checks"].items() if passed)
    return min(samples, key=lambda sample: (sample["passed_weight"], sample["seed"]))


def majority_decision(votes: list[bool]) -> bool:
    if not votes:
        raise ValueError("cannot decide without a valid judge response")
    return sum(votes) > len(votes) / 2


def ask_json(prompt: str, attachments: list[dict[str, Any]], seed: int,
             *, model: str = MODEL, max_tokens: int = 5000
             ) -> tuple[dict[str, Any], dict[str, Any]]:
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise RuntimeError("OPENROUTER_API_KEY is missing")
    payload = {
        "model": model,
        "seed": seed,
        "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
        "messages": [{"role": "user",
                      "content": [{"type": "text", "text": prompt}, *attachments]}],
    }
    last_error: Exception | None = None
    for attempt in range(3):
        try:
            headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json",
                       "X-Title": "Harbor sample music rubric evaluator"}
            response = httpx.post("https://openrouter.ai/api/v1/chat/completions",
                                  headers=headers, json=payload, timeout=300)
            response.raise_for_status()
            envelope = response.json()
            raw = envelope["choices"][0]["message"]["content"].strip()
            if raw.startswith("```"):
                raw = raw.split("\n", 1)[1].rsplit("```", 1)[0]
            return json.loads(raw), envelope.get("usage") or {}
        except Exception as exc:
            last_error = exc
            if attempt == 2:
                break
    raise RuntimeError(f"judge request failed: {last_error}")


def parse_binary_review(review: dict[str, Any], names: list[str]
                        ) -> tuple[dict[str, bool], list[dict[str, Any]]]:
    rows = review.get("items")
    if not isinstance(rows, list):
        raise ValueError("judge response has no items array")
    submitted = {row.get("name"): row for row in rows
                 if isinstance(row, dict) and isinstance(row.get("name"), str)}
    if set(submitted) != set(names):
        missing = sorted(set(names) - set(submitted))
        unexpected = sorted(set(submitted) - set(names))
        raise ValueError(f"rubric names differ; missing={missing}, unexpected={unexpected}")
    if len(rows) != len(submitted):
        raise ValueError("judge response contains duplicate or malformed rubric rows")
    checks: dict[str, bool] = {}
    details: list[dict[str, Any]] = []
    for name in names:
        row = submitted[name]
        if type(row.get("passed")) is not bool:
            raise ValueError(f"{name} does not contain a JSON boolean")
        checks[name] = row["passed"]
        details.append({"name": name, "passed": row["passed"],
                        "evidence": str(row.get("evidence") or "")})
    return checks, details


def parse_source_coverage(
    review: dict[str, Any],
    expected_sources: list[str],
    declared_intervals: dict[str, list[tuple[float, float]]],
    duration: float,
) -> tuple[dict[str, bool], list[dict[str, Any]]]:
    rows = review.get("source_coverage")
    if not isinstance(rows, list):
        raise ValueError("judge response has no source_coverage array")
    row_names = [row.get("source") for row in rows
                 if isinstance(row, dict) and isinstance(row.get("source"), str)]
    if len(row_names) != len(rows):
        raise ValueError("judge source_coverage contains a malformed row")
    if len(set(row_names)) != len(row_names):
        raise ValueError("judge source_coverage contains a duplicate source")
    unexpected = set(row_names) - set(expected_sources)
    if unexpected:
        raise ValueError(f"judge source_coverage contains unexpected sources: {unexpected}")
    submitted = {row.get("source"): row for row in rows
                 if isinstance(row, dict) and isinstance(row.get("source"), str)}
    checks: dict[str, bool] = {}
    details: list[dict[str, Any]] = []
    for source in expected_sources:
        if source not in submitted:
            checks[source] = False
            details.append({"source": source, "present": False,
                            "evidence": "Judge omitted this source from its response",
                            "candidate_timestamp_seconds": None,
                            "timestamp_matches_declared_interval": False})
            continue
        row = submitted[source]
        evidence = str(row.get("evidence") or "").strip()
        timestamp = row.get("candidate_timestamp_seconds")
        timestamp_matches = False
        present = type(row.get("present")) is bool and row["present"]
        if present and isinstance(timestamp, (int, float)) and not isinstance(timestamp, bool):
            timestamp = float(timestamp)
            if math.isfinite(timestamp) and 0 <= timestamp <= duration:
                timestamp_matches = any(start - 5 <= timestamp <= end + 5
                                        for start, end in declared_intervals.get(source, []))
        evidence_specific = len(evidence) >= 12
        checks[source] = present and evidence_specific and timestamp_matches
        details.append({"source": source, "present": checks[source],
                        "evidence": evidence, "evidence_specific": evidence_specific,
                        "candidate_timestamp_seconds": timestamp,
                        "timestamp_matches_declared_interval": timestamp_matches})
    return checks, details


def judge_audio(groups: list[dict[str, Any]], workspace: Path) -> dict[str, Any]:
    reference_mp3 = workspace / "reference.mp3"
    candidate_mp3 = workspace / "candidate.mp3"
    extract_mp3(REFERENCE, reference_mp3)
    extract_mp3(OUTPUT, candidate_mp3)
    usage_payload = json.loads(USAGE.read_text())
    declared_intervals = {row["source"]: [(float(i["start_seconds"]),
                                           float(i["end_seconds"]))
                                          for i in row["intervals"]]
                          for row in usage_payload["sources"]}
    candidate_info = sf.info(OUTPUT)
    candidate_duration = candidate_info.frames / candidate_info.samplerate
    vocal_timeline = build_vocal_activity_timeline(declared_intervals)
    vocal_timeline_text = json.dumps(vocal_timeline, separators=(",", ":"))
    items = [item for group in groups for item in group["items"]]
    quality_items = [item for item in items if item["name"] != SYNC_RUBRIC]
    quality_names = [item["name"] for item in quality_items]
    quality_weights = {item["name"]: int(item["weight"]) for item in quality_items}
    rubric_text = "\n".join(f"- {i['name']}: {i['predicate']}" for i in quality_items)
    group_guidance = "\n".join(f"- {g['group']}: {g.get('guidance', '')}" for g in groups)
    sync_item = next(item for item in items if item["name"] == SYNC_RUBRIC)
    alignment = SONG_CONTRACT["rhythmic_alignment"]
    featured = SONG_CONTRACT["featured_element"]
    vocals = SONG_CONTRACT["vocal_expectations"]
    sync_inspection_count = max(3, min(5, int(candidate_duration // 15)))
    sync_required_span = min(40.0, max(10.0, candidate_duration * 0.6))
    role_text = ", ".join(alignment["roles_that_must_align"])
    allowed_text = ", ".join(alignment["allowed_intentional_complexity"]) or "none declared"
    failure_text = ", ".join(alignment["disallowed_failure_patterns"]) or "unintended timing conflict"
    vocal_note = (
        "Vocals are present; judge their declared roles without assuming every vocal "
        "must land rigidly on the beat."
        if vocals["vocals_exist"]
        else "This song is instrumental. Do not require or grade vocals."
    )
    example_timestamps = [round(candidate_duration *
                                (0.05 + 0.90 * i / (sync_inspection_count - 1)), 1)
                          for i in range(sync_inspection_count)]
    quality_prompt = f"""You are the binary audio-quality judge for a sample-based music production task.
Audio A is the hidden human reference mix. Audio B is the submitted candidate mix.
The reference is a professional quality anchor and one valid arrangement. Do not require B to copy A exactly.
Judge B across its complete duration. Use A only to calibrate mix quality and musical intent.
For timing and groove and transitions and intelligibility inspect several sections across B. Cite concrete candidate timestamps when timing affects a decision. Do not infer overall quality from a stable drum loop or genre identity alone.

Source-aware vocal activity timeline:
{vocal_timeline_text}
This timeline comes from the validated submitted usage windows and locates where each declared vocal role should be checked. Confirm it against Audio B. Before claiming competing lead singers, identify the two different role labels and cite a timestamp where both are audibly active. Do not mistake backing music, ambience, a vocal effect, or a boundary handoff for two competing lead singers.

Rubric group guidance:
{group_guidance}

Answer every exact rubric question below only yes or no:
{rubric_text}
Before marking any rubric as failed, verify the proposed failure twice. First inspect the exact audio and timestamps that support it. Then perform a separate adversarial check that actively tries to disprove the finding or identify an alternative explanation. Only return false when both checks independently support the same failure. If either check cannot confirm it, do not raise that failure. Keep this reasoning internal and output only the required JSON.
Apply the same discipline before marking a rubric as passed. A pass is a positive claim that every material part of the predicate is clearly satisfied. First identify direct audible evidence for each material clause across the candidate. Then independently challenge the weakest or most questionable section and actively try to disprove the pass. Do not award a pass merely because the candidate is plausible, belongs to the target genre, or has no obvious defect. If any material clause is uncertain or supported only by inference from metadata, filenames, declared usage, or the reference, return false. Keep the bar consistent across all rubrics.

Return JSON only in this schema:
{{"items":[{{"name":"exact rubric name","passed":true,"failure_basis":"none","vocal_overlap_timestamps_seconds":[],"conflicting_vocal_roles":[],"evidence":"specific audible evidence from B with candidate timestamps where relevant"}}]}}
For every passing item use failure_basis "none" and empty vocal-overlap arrays. For a failed item caused by two competing vocal roles use failure_basis "vocal_overlap" plus at least one timestamp and exactly two role labels from the timeline. For any other failed item use failure_basis "other" and empty vocal-overlap arrays. Use JSON booleans. Return every listed rubric exactly once. Do not return points or confidence or partial credit."""
    quality_attachments = [
        {"type": "text", "text": "Audio A human reference follows."},
        audio_part(reference_mp3),
        {"type": "text", "text": "Audio B candidate follows."},
        audio_part(candidate_mp3),
    ]
    sync_prompt = f"""You are judging one specific audio-quality criterion.
Audio A is a hidden human quality reference. Audio B is the submitted candidate.
Judge only the declared rhythmic-alignment roles in B: {role_text}.
The featured element is {featured['type']}: {featured['expectation']}
Allowed intentional complexity: {allowed_text}.
Disallowed failure patterns: {failure_text}.
{vocal_note}
Search the complete candidate for counterexamples. Inspect at least {sync_inspection_count} distinct moments spread across the song, including transitions and dense passages. Intentional syncopation, swing, rubato, or cross-rhythm is valid when allowed by the declared intent. Do not pass by citing only stable backing when a required featured role clearly conflicts.

Source-aware vocal activity timeline:
{vocal_timeline_text}
Use it to locate checks and confirm it against Audio B. If you claim competing vocal leads, name the two different role labels and cite where both are audibly active. Backing music, vocal effects, and boundary handoffs are not competing lead singers.

Exact rubric:
- {SYNC_RUBRIC}: {sync_item['predicate']}
Before marking this rubric as failed, verify the proposed failure twice. First inspect the exact audio and timestamps that support it. Then perform a separate adversarial check that actively tries to disprove the finding or identify an alternative explanation. Only return false when both checks independently support the same failure. If either check cannot confirm it, do not raise that failure. Keep this reasoning internal and output only the required JSON.
Before marking this rubric as passed, verify the proposed pass twice. First identify direct audible evidence for every material part of the predicate across the inspected moments. Then independently challenge the weakest or most questionable moment and actively try to disprove the pass. Do not pass because the candidate is plausible or has no obvious defect. If a material requirement remains uncertain, return false.

Return JSON only in this schema:
{{"items":[{{"name":"{SYNC_RUBRIC}","passed":false,"failure_basis":"vocal_overlap","inspection_timestamps_seconds":{json.dumps(example_timestamps)},"problem_timestamps_seconds":[{example_timestamps[-1]}],"vocal_overlap_timestamps_seconds":[{example_timestamps[-1]}],"conflicting_vocal_roles":["exact role one","exact role two"],"evidence":"specific rhythmic evidence from all inspected moments and any counterexample"}}]}}
For a passing decision use failure_basis "none" and empty problem and vocal-overlap arrays. For a non-vocal timing failure use failure_basis "other" and empty vocal-overlap arrays. For a competing-vocal failure use failure_basis "vocal_overlap" plus exactly two role labels and grounded overlap timestamps. Use a JSON boolean. Return exactly one item. Supply at least {sync_inspection_count} distinct numeric inspection timestamps spanning at least {sync_required_span:.1f} seconds. If passed is false then supply at least one problem timestamp. Do not return points or confidence or partial credit."""
    sync_attachments = quality_attachments
    quality_samples: list[dict[str, Any]] = []
    quality_errors: list[str] = []
    quality_feedback: list[str] = []
    for _ in range(JUDGE_MAX_ATTEMPTS):
        if len(quality_samples) == JUDGE_SAMPLES:
            break
        try:
            seed = judge_seed(len(quality_samples), len(quality_errors))
            review, usage = ask_json(
                retry_prompt(quality_prompt, quality_feedback),
                quality_attachments,
                seed,
            )
            parse_binary_review(review, quality_names)
            corrections = [value for row in review["items"] if (value := apply_failure_guardrail(row, vocal_timeline))]
            checks, details = parse_binary_review(review, quality_names)
            quality_samples.append({"seed": seed, "checks": checks, "details": details,
                                    "row_guardrail_corrections": corrections,
                                    "raw_review": review, "usage": usage})
        except Exception as exc:
            quality_errors.append(str(exc))
            if isinstance(exc, ValueError):
                quality_feedback.append(str(exc))
    if not quality_samples:
        raise RuntimeError(
            f"quality judge produced no valid response after {JUDGE_MAX_ATTEMPTS} "
            f"attempts: errors={quality_errors}"
        )

    sync_samples: list[dict[str, Any]] = []
    sync_errors: list[str] = []
    sync_feedback: list[str] = []
    for _ in range(JUDGE_MAX_ATTEMPTS):
        if len(sync_samples) == JUDGE_SAMPLES:
            break
        try:
            seed = judge_seed(len(sync_samples), len(sync_errors), 1_000_003)
            review, usage = ask_json(
                retry_prompt(sync_prompt, sync_feedback),
                sync_attachments,
                seed,
            )
            parse_binary_review(review, [SYNC_RUBRIC])
            row = review["items"][0]
            correction = apply_failure_guardrail(row, vocal_timeline)
            checks, details = parse_binary_review(review, [SYNC_RUBRIC])
            evidence = str(row.get("evidence") or "").strip()
            if len(evidence) < 40:
                raise ValueError("sync judge evidence is not specific enough")
            timestamps = row.get("inspection_timestamps_seconds")
            if not isinstance(timestamps, list) or len(timestamps) < sync_inspection_count:
                raise ValueError(
                    f"sync judge must cite at least {sync_inspection_count} inspection timestamps"
                )
            inspection_timestamps = []
            for timestamp in timestamps:
                if not isinstance(timestamp, (int, float)) or isinstance(timestamp, bool):
                    raise ValueError("sync judge timestamp is not numeric")
                timestamp = float(timestamp)
                if not math.isfinite(timestamp) or not 0 <= timestamp <= candidate_duration:
                    raise ValueError("sync judge timestamp is outside the candidate")
                inspection_timestamps.append(timestamp)
            if len({round(timestamp, 1) for timestamp in inspection_timestamps}) < sync_inspection_count:
                raise ValueError("sync judge timestamps are not distinct")
            if max(inspection_timestamps) - min(inspection_timestamps) < sync_required_span:
                raise ValueError("sync judge timestamps do not span enough of the candidate")
            problem_timestamps = row.get("problem_timestamps_seconds")
            if not isinstance(problem_timestamps, list):
                raise ValueError("sync judge has no problem timestamp array")
            normalized_problems = []
            for timestamp in problem_timestamps:
                if not isinstance(timestamp, (int, float)) or isinstance(timestamp, bool):
                    raise ValueError("sync problem timestamp is not numeric")
                timestamp = float(timestamp)
                if not math.isfinite(timestamp) or not 0 <= timestamp <= candidate_duration:
                    raise ValueError("sync problem timestamp is outside the candidate")
                normalized_problems.append(timestamp)
            if checks[SYNC_RUBRIC] and normalized_problems:
                raise ValueError("passing sync vote contains a problem timestamp")
            if not checks[SYNC_RUBRIC] and not normalized_problems:
                raise ValueError("failing sync vote has no problem timestamp")
            sync_samples.append({"seed": seed, "checks": checks, "details": details,
                                 "row_guardrail_corrections": [correction] if correction else [],
                                 "inspection_timestamps_seconds": inspection_timestamps,
                                 "problem_timestamps_seconds": normalized_problems,
                                 "raw_review": review, "usage": usage})
        except Exception as exc:
            sync_errors.append(str(exc))
            if isinstance(exc, ValueError):
                sync_feedback.append(str(exc))
    if not sync_samples:
        raise RuntimeError(
            f"sync judge produced no valid response after {JUDGE_MAX_ATTEMPTS} "
            f"attempts: errors={sync_errors}"
        )

    checks: dict[str, bool] = {}
    decisions: list[dict[str, Any]] = []
    source_samples: list[dict[str, Any]] = []
    source_errors: dict[str, list[str]] = {}
    selected_sync = select_lowest_scoring_sample(sync_samples, {SYNC_RUBRIC: int(sync_item["weight"])})
    selected_quality = select_lowest_scoring_sample(quality_samples, quality_weights)
    semantic_audit = audit_selected_failures(
        selected_quality,
        selected_sync,
        {item["name"]: item["predicate"] for item in items},
        vocal_timeline,
        ask_json,
        parse_binary_review,
    )
    selected_quality["passed_weight"] = sum(quality_weights[name] for name, passed in selected_quality["checks"].items() if passed)
    selected_sync["passed_weight"] = int(sync_item["weight"]) if selected_sync["checks"][SYNC_RUBRIC] else 0
    sync_votes = [sample["checks"][SYNC_RUBRIC] for sample in sync_samples]
    sync_passed = selected_sync["checks"][SYNC_RUBRIC]
    checks[SYNC_RUBRIC] = sync_passed
    decisions.append(
        {
            "name": SYNC_RUBRIC,
            "passed": sync_passed,
            "yes_votes": sum(sync_votes),
            "no_votes": len(sync_votes) - sum(sync_votes),
            "valid_votes": len(sync_votes),
            "degraded_quorum": len(sync_votes) < JUDGE_SAMPLES,
            "selected_seed": selected_sync["seed"],
            "evidence": next(detail["evidence"] for detail in selected_sync["details"]
                             if detail["name"] == SYNC_RUBRIC),
            "inspection_timestamps_seconds": selected_sync["inspection_timestamps_seconds"],
            "problem_timestamps_seconds": selected_sync["problem_timestamps_seconds"],
        }
    )

    for name in quality_names:
        votes = [sample["checks"][name] for sample in quality_samples]
        passed = selected_quality["checks"][name]
        checks[name] = passed
        decisions.append(
            {
                "name": name,
                "passed": passed,
                "yes_votes": sum(votes),
                "no_votes": len(votes) - sum(votes),
                "valid_votes": len(votes),
                "degraded_quorum": len(votes) < JUDGE_SAMPLES,
                "selected_seed": selected_quality["seed"],
                "evidence": next(detail["evidence"] for detail in selected_quality["details"]
                                 if detail["name"] == name),
            }
        )
    return {
        "checks": checks,
        "decisions": decisions,
        "source_coverage": [],
        "samples": quality_samples,
        "quality_valid_samples": len(quality_samples),
        "quality_degraded_quorum": len(quality_samples) < JUDGE_SAMPLES,
        "quality_selected_seed": selected_quality["seed"],
        "sync_samples": sync_samples,
        "sync_valid_samples": len(sync_samples),
        "sync_degraded_quorum": len(sync_samples) < JUDGE_SAMPLES,
        "sync_selected_seed": selected_sync["seed"],
        "source_samples": source_samples,
        "vocal_activity_timeline": vocal_timeline,
        "semantic_audit": semantic_audit,
        "errors": {
            "quality": quality_errors,
            "sync": sync_errors,
            "source": source_errors,
        },
    }


def write_report(score: float, report: dict[str, Any]) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    (LOG_DIR / "evaluation.json").write_text(json.dumps(report, indent=2) + "\n")
    (LOG_DIR / "reward.txt").write_text(f"{score:.6f}\n")


def main() -> None:
    rubric = validate_rubric_scaffold()
    output = validate_output()
    duration = float(output.get("duration_seconds") or 0)
    usage = validate_usage(duration)
    report = {
        "status": "evaluated",
        "scored": True,
        "model": MODEL,
        "rubric_scaffold": rubric,
        "output_validation": output,
        "usage_manifest_validation": usage,
    }
    if not (rubric["passed"] and output["passed"] and usage["passed"]):
        report.update({"score": 0.0, "failure": "deterministic_validation"})
        write_report(0.0, report)
        return
    groups = json.loads(RUBRIC_PATH.read_text())
    with tempfile.TemporaryDirectory(prefix="audio-smoke-judge-") as raw:
        judge = judge_audio(groups, Path(raw))
    weights = {
        item["name"]: int(item["weight"])
        for group in groups
        for item in group["items"]
    }
    passed_weight = sum(
        weights[name]
        for name, passed in judge["checks"].items()
        if passed
    )
    total_weight = sum(weights.values())
    score = passed_weight / total_weight
    report.update(
        {
            "score": score,
            "passed_weight": passed_weight,
            "total_weight": total_weight,
            "judge": judge,
        }
    )
    write_report(score, report)


if __name__ == "__main__":
    main()

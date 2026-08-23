#!/usr/bin/env python3
"""Harbor verifier for the speech denoising task (v2 multi-segment)."""
from __future__ import annotations

import base64
import json
import math
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import soundfile as sf

OUTPUT = Path("/app/output/denoised.wav")
INPUT_A = Path("/app/data/audio_a.wav")
INPUT_B = Path("/app/data/audio_b.wav")
INPUT_C = Path("/app/data/audio_c.wav")
REFERENCE = Path("/tests/reference.wav")
RUBRIC_PATH = Path("/tests/rubrics.json")
LOG_DIR = Path("/logs/verifier")
MODEL = "google/gemini-3.7-flash"
JUDGE_SAMPLES = 3
JUDGE_MAX_ATTEMPTS = 5
JUDGE_SEEDS = (104729, 130363, 155921)
JUDGE_RETRY_SEED_OFFSET = 1009
EXPECTED_TOTAL_WEIGHT = 50
EXPECTED_GROUPS = {
    "denoising_quality": 7,
    "signal_processing_approach": 6,
    "perceptual_naturalness": 5,
}
EXPECTED_RUBRIC_WEIGHTS = {
    "speech_audibility_preserved": 5,
    "musical_noise_absent": 5,
    "residual_noise_failure": -23,
    "clipping_failure": -12,
    "comb_filter_failure": -14,
    "noise_floor_consistent": 5,
    "output_format_valid": 3,
    "frequency_balance_degraded": -10,
    "spectral_detail_retained": 5,
    "gain_floor_failure": -10,
    "noise_gate_pumping_failure": 4,
    "temporal_continuity": 4,
    "loudness_appropriate": 4,
    "speech_naturalness": 5,
    "intelligibility_improved": -8,
    "over_suppression_absent": 5,
    "segment_order_correct": 5,
    "segment_boundaries_seamless": -4,
}
DURATION_TOLERANCE_SECONDS = 3.0

_TRUSTED_SONG_CONTRACT_BEGIN = None
_TRUSTED_SONG_CONTRACT_END = None


def run(command: list[str], timeout: int = 300) -> str:
    """Run a subprocess and return stdout, raising on non-zero exit."""
    completed = subprocess.run(
        command, text=True, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, check=True, timeout=timeout,
    )
    return completed.stdout


def probe(path: Path) -> dict[str, Any]:
    """Return ffprobe JSON for the given file."""
    fields = "format=duration,size:stream=index,codec_type,codec_name,sample_rate,channels"
    return json.loads(run(["ffprobe", "-v", "error", "-show_entries", fields,
                           "-of", "json", str(path)]))


def validation(errors: list[str], **fields: Any) -> dict[str, Any]:
    """Build a validation result dict."""
    return {"passed": not errors, "errors": errors, **fields}


def weighted_rubric_points(checks: dict[str, bool], weights: dict[str, int]) -> int:
    """Sum rubric points: positive weights count when passed, negative when failed."""
    return sum(
        weight
        for name, weight in weights.items()
        if (weight > 0 and checks[name]) or (weight < 0 and not checks[name])
    )


def validate_rubric_scaffold() -> dict[str, Any]:
    """Verify rubric structure matches the trusted contract."""
    groups = json.loads(RUBRIC_PATH.read_text())
    counts = {group["group"]: len(group.get("items", [])) for group in groups}
    items = [item for group in groups for item in group.get("items", [])]
    names = [str(item.get("name", "")) for item in items]
    errors: list[str] = []
    if counts != EXPECTED_GROUPS:
        errors.append(f"expected groups {EXPECTED_GROUPS}, got {counts}")
    if len(items) != 18:
        errors.append(f"expected 18 rubric items, got {len(items)}")
    total_weight = sum(max(0, int(item.get("weight", 0))) for item in items)
    if total_weight != EXPECTED_TOTAL_WEIGHT:
        errors.append(f"expected positive rubric weight {EXPECTED_TOTAL_WEIGHT}, got {total_weight}")
    if len(set(names)) != len(names):
        errors.append("rubric names are not unique")
    actual_weights = {str(item.get("name", "")): item.get("weight") for item in items}
    if actual_weights != EXPECTED_RUBRIC_WEIGHTS:
        errors.append("rubric IDs or weights differ from the trusted denoising contract")
    for item in items:
        predicate = str(item.get("predicate", "")).strip()
        weight = item.get("weight")
        if not predicate.endswith("?"):
            errors.append(f"{item.get('name')}: predicate is not a question")
        if len(predicate) >= 400:
            errors.append(f"{item.get('name')}: predicate exceeds 400 characters")
        if not isinstance(weight, int) or not -25 <= weight <= 5 or weight == 0:
            errors.append(f"{item.get('name')}: invalid weight {weight!r}")
    return validation(errors, groups=counts, item_count=len(items), total_weight=total_weight)


def validate_output() -> dict[str, Any]:
    """Check output file exists, is a valid WAV, and matches combined input duration."""
    errors: list[str] = []
    if not OUTPUT.is_file():
        return validation(["missing /app/output/denoised.wav"])
    if OUTPUT.stat().st_size < 10_000:
        errors.append("output is implausibly small")
    try:
        info = probe(OUTPUT)
    except Exception as exc:
        return validation([f"ffprobe failed: {exc}"])
    audio_streams = [s for s in info.get("streams", []) if s.get("codec_type") == "audio"]
    if not audio_streams:
        errors.append("no audio stream found in output")
    else:
        stream = audio_streams[0]
        if not str(stream.get("codec_name", "")).startswith("pcm_"):
            errors.append("output WAV must contain uncompressed PCM audio")
    output_duration = float((info.get("format") or {}).get("duration") or 0)
    # For v2: compare against sum of all three input segment durations
    input_duration = 0.0
    for input_path in (INPUT_A, INPUT_B, INPUT_C):
        try:
            if input_path.is_file():
                input_info = probe(input_path)
                input_duration += float((input_info.get("format") or {}).get("duration") or 0)
        except Exception:
            pass
    if input_duration > 0:
        delta = abs(output_duration - input_duration)
        if delta > DURATION_TOLERANCE_SECONDS:
            errors.append(
                f"output duration {output_duration:.2f}s differs from combined input "
                f"{input_duration:.2f}s by {delta:.2f}s (limit {DURATION_TOLERANCE_SECONDS}s)"
            )
    try:
        run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(OUTPUT),
             "-map", "0:a:0", "-f", "null", "-"], timeout=120)
    except Exception as exc:
        errors.append(f"full decode failed: {exc}")
    return validation(errors, duration_seconds=round(output_duration, 3), probe=info)


def extract_mp3(source: Path, output: Path, bitrate: str = "96k") -> None:
    """Encode audio to MP3 for LLM consumption."""
    run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(source),
         "-vn", "-ar", "16000", "-ac", "1", "-b:a", bitrate, str(output)], timeout=120)


def audio_part(path: Path) -> dict[str, Any]:
    """Return an input_audio content part for the OpenRouter messages API."""
    data = base64.b64encode(path.read_bytes()).decode()
    return {"type": "input_audio", "input_audio": {"data": data, "format": "mp3"}}


def judge_seed(valid_samples: int, errors: int, lane_offset: int = 0) -> int:
    """Derive a deterministic seed for a judge call."""
    return JUDGE_SEEDS[valid_samples] + errors * JUDGE_RETRY_SEED_OFFSET + lane_offset


def retry_prompt(prompt: str, feedback: list[str]) -> str:
    """Append retry feedback to a prompt if prior attempts failed validation."""
    if not feedback:
        return prompt
    return (
        f"{prompt}\n\nRetry feedback from the last invalid response:\n- {feedback[-1]}\n"
        "Correct these validation problems and return the complete requested JSON."
    )


def majority_decision(votes: list[bool]) -> bool:
    """Return True if more than half of votes are True."""
    if not votes:
        raise ValueError("cannot decide without votes")
    return sum(votes) > len(votes) / 2


def select_majority_sample(samples: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate multiple judge samples by majority vote per rubric item."""
    if not samples:
        raise ValueError("cannot select without a valid judge response")
    names = list(samples[0]["checks"])
    checks: dict[str, bool] = {}
    details: list[dict[str, Any]] = []
    raw_items: list[dict[str, Any]] = []
    selected_seeds: dict[str, int] = {}
    selected_samples: dict[str, dict[str, Any]] = {}
    for name in names:
        votes = [sample["checks"][name] for sample in samples]
        passed = majority_decision(votes)
        representative = next(s for s in samples if s["checks"][name] is passed)
        checks[name] = passed
        selected_seeds[name] = representative["seed"]
        selected_samples[name] = representative
        raw_items.append(next(dict(row) for row in representative["raw_review"]["items"]
                              if row["name"] == name))
        details.append(next(dict(d) for d in representative["details"] if d["name"] == name))
    return {
        "seed": min(selected_seeds.values()),
        "selected_seeds": selected_seeds,
        "selected_samples": selected_samples,
        "checks": checks,
        "details": details,
        "raw_review": {"items": raw_items},
        "usage": {},
    }


def ask_json(
    prompt: str,
    attachments: list[dict[str, Any]],
    seed: int,
    *,
    model: str = MODEL,
    max_tokens: int = 4000,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Send a multimodal request to OpenRouter and parse JSON from the response."""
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
            headers = {
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
                "X-Title": "Harbor speech denoising rubric evaluator",
            }
            response = httpx.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers=headers, json=payload, timeout=300,
            )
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


def parse_binary_review(
    review: dict[str, Any], names: list[str]
) -> tuple[dict[str, bool], list[dict[str, Any]]]:
    """Validate and extract per-rubric pass/fail decisions from a judge response."""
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


def judge_audio(groups: list[dict[str, Any]], workspace: Path) -> dict[str, Any]:
    """Run the LLM judge comparing the denoised output against the clean reference."""
    input_a_mp3 = workspace / "input_a.mp3"
    input_b_mp3 = workspace / "input_b.mp3"
    input_c_mp3 = workspace / "input_c.mp3"
    output_mp3 = workspace / "output.mp3"
    reference_mp3 = workspace / "reference.mp3"
    extract_mp3(INPUT_A, input_a_mp3)
    extract_mp3(INPUT_B, input_b_mp3)
    extract_mp3(INPUT_C, input_c_mp3)
    extract_mp3(OUTPUT, output_mp3)
    extract_mp3(REFERENCE, reference_mp3)

    items = [item for group in groups for item in group["items"]]
    names = [item["name"] for item in items]
    weights = {item["name"]: int(item["weight"]) for item in items}
    rubric_text = "\n".join(f"- {i['name']}: {i['predicate']}" for i in items)
    group_guidance = "\n".join(f"- {g['group']}: {g.get('guidance', '')}" for g in groups)

    output_info = sf.info(OUTPUT)
    candidate_duration = output_info.frames / output_info.samplerate
    inspection_count = max(3, min(6, int(candidate_duration // 8)))
    example_timestamps = [
        round(candidate_duration * (0.05 + 0.90 * i / (inspection_count - 1)), 1)
        for i in range(inspection_count)
    ]

    prompt = f"""You are the binary audio-quality judge for a speech denoising and segment-ordering task.
Audio A1, A2, A3 are the three shuffled noisy input segments given to the solver. Audio B is the solver's denoised output (all segments joined). Audio C is the hidden clean reference (correctly ordered, denoised).
Judge B on: (1) how well it suppresses the background noise heard in A1/A2/A3, (2) whether the speech segments are joined in a coherent sequential order matching C, and (3) whether segment boundaries are natural.
Do not require B to match C exactly in timbre. Judge denoising quality, ordering correctness, and perceptual naturalness of B.
Inspect the complete duration of B before deciding. Cite concrete timestamps when a decision depends on a specific moment.

Some rubric names end in _failure. For these rubrics the predicate asks whether a specific defect is present in the output. Return passed=true only if that defect is genuinely absent. Return passed=false if you can detect any trace of that defect anywhere in B, even mildly. Do not pass a failure rubric on the basis that the problem is subtle or intermittent.

When you are uncertain whether a rubric passes or fails, return false. A pass is a positive claim that every part of the predicate is clearly satisfied across the entire recording. Do not pass because the output sounds plausible or because no single moment is dramatically wrong. If any part of the predicate leaves you with doubt, return false.

When judging any noise-related rubric, you must specifically listen during pauses and gaps between words where only background noise would be audible. If you can hear any hiss, babble, or ambient sound in those gaps, then noise has not been removed regardless of how clean the speech itself sounds.

Rubric group guidance:
{group_guidance}

Answer every exact rubric question below only yes or no:
{rubric_text}

Return JSON only in this schema:
{{"items":[{{"name":"exact rubric name","passed":true,"evidence":"specific audible evidence from B with timestamps where relevant"}}]}}
Use JSON booleans. Return every listed rubric exactly once. Do not return points or confidence."""

    attachments = [
        {"type": "text", "text": "Audio A1 — noisy input segment 1 given to the solver (shuffled position 1)."},
        audio_part(input_a_mp3),
        {"type": "text", "text": "Audio A2 — noisy input segment 2 given to the solver (shuffled position 2)."},
        audio_part(input_b_mp3),
        {"type": "text", "text": "Audio A3 — noisy input segment 3 given to the solver (shuffled position 3)."},
        audio_part(input_c_mp3),
        {"type": "text", "text": "Audio B — solver denoised output to judge (all segments joined)."},
        audio_part(output_mp3),
        {"type": "text", "text": "Audio C — hidden clean reference for calibration (correct order)."},
        audio_part(reference_mp3),
    ]

    samples: list[dict[str, Any]] = []
    errors: list[str] = []
    feedback: list[str] = []

    for _ in range(JUDGE_MAX_ATTEMPTS):
        if len(samples) == JUDGE_SAMPLES:
            break
        try:
            seed = judge_seed(len(samples), len(errors))
            review, usage = ask_json(retry_prompt(prompt, feedback), attachments, seed)
            checks, details = parse_binary_review(review, names)
            samples.append({"seed": seed, "checks": checks, "details": details,
                             "raw_review": review, "usage": usage})
        except Exception as exc:
            errors.append(str(exc))
            if isinstance(exc, ValueError):
                feedback.append(str(exc))

    if not samples:
        raise RuntimeError(
            f"judge produced no valid response after {JUDGE_MAX_ATTEMPTS} attempts: {errors}"
        )

    selected = select_majority_sample(samples)
    decisions: list[dict[str, Any]] = []
    for name in names:
        votes = [s["checks"][name] for s in samples]
        decisions.append({
            "name": name,
            "passed": selected["checks"][name],
            "yes_votes": sum(votes),
            "no_votes": len(votes) - sum(votes),
            "valid_votes": len(votes),
            "degraded_quorum": len(votes) < JUDGE_SAMPLES,
            "selected_seed": selected["selected_seeds"][name],
            "evidence": next(d["evidence"] for d in selected["details"] if d["name"] == name),
        })

    return {
        "checks": selected["checks"],
        "decisions": decisions,
        "samples": samples,
        "valid_samples": len(samples),
        "degraded_quorum": len(samples) < JUDGE_SAMPLES,
        "selected_seed": selected["seed"],
        "errors": errors,
    }


def write_report(score: float, report: dict[str, Any]) -> None:
    """Persist the evaluation report and reward to the log directory."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    (LOG_DIR / "evaluation.json").write_text(json.dumps(report, indent=2) + "\n")
    (LOG_DIR / "reward.txt").write_text(f"{score:.6f}\n")


def main() -> None:
    """Entry point: run all validation and scoring then write the report."""
    rubric = validate_rubric_scaffold()
    output = validate_output()
    report = {
        "status": "evaluated",
        "scored": True,
        "model": MODEL,
        "rubric_scaffold": rubric,
        "output_validation": output,
    }
    if not (rubric["passed"] and output["passed"]):
        report.update({"score": 0.0, "failure": "deterministic_validation"})
        write_report(0.0, report)
        return
    groups = json.loads(RUBRIC_PATH.read_text())
    with tempfile.TemporaryDirectory(prefix="speech-denoise-judge-") as raw:
        judge = judge_audio(groups, Path(raw))
    weights = {
        item["name"]: int(item["weight"])
        for group in groups
        for item in group["items"]
    }
    passed_weight = weighted_rubric_points(judge["checks"], weights)
    positive_total = sum(max(0, w) for w in weights.values())
    llm_score = max(0.0, min(1.0, passed_weight / positive_total))
    deterministic_score = 1.0 if output["passed"] else 0.0
    score = 0.7 * llm_score + 0.3 * deterministic_score
    report.update({
        "score": score,
        "passed_weight": passed_weight,
        "total_weight": positive_total,
        "positive_total": positive_total,
        "llm_score": llm_score,
        "deterministic_score": deterministic_score,
        "judge": judge,
    })
    write_report(score, report)


if __name__ == "__main__":
    main()

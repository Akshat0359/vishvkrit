#!/usr/bin/env python3
"""Combine deterministic SVG similarity and grouped VLM rubrics.

The deterministic validator compares the solver-visible reference PNG with the
submitted SVG rendered at the same dimensions. Its continuous score contributes
exactly half of the reward. A VLM compares those exact two raster images against
task-specific binary rubrics for the other half.

Malformed, unsafe, unreadable, blank, or non-vector output is hard-gated to zero
before a judge request is made.
"""

from __future__ import annotations

import json
import math
import shutil
import sys
from pathlib import Path
from typing import Any, Callable

import artifact_judge


TESTS_ROOT = Path(__file__).resolve().parents[1]
VALIDATOR_LOG = Path("/logs/verifier/validator.log")
LOG_VERIFIER = Path("/logs/verifier")
JUDGE_ARTIFACTS = Path("/logs/artifacts/judge")
OUTPUT_SVG = Path("/workspace/output.svg")
OUTPUT_ARTIFACT_DIR = Path("/logs/artifacts/output")
JUDGE_VIEWS = {
    "reference_image": JUDGE_ARTIFACTS / "reference.png",
    "candidate_image": JUDGE_ARTIFACTS / "candidate.png",
}

REQUIRED_VALIDITY_CHECKS = (
    "reference_exists",
    "output_exists",
    "output_valid_svg",
    "output_within_size_limit",
    "output_safe_svg",
    "output_has_vector_content",
    "output_svg_readable",
    "renders_at_reference_size",
    "reference_has_visible_content",
    "rendered_has_visible_content",
    "metrics_computed",
)


class VerificationError(RuntimeError):
    pass


def publish_output_artifact() -> Path:
    """Always leave a durable trace payload for a solver submission.

    S3 does not preserve an empty ``artifacts/output`` directory. When a solver
    never creates output.svg, publish an honest missing-delivery marker so the
    zero-score trace remains structurally complete without fabricating an SVG.
    """
    OUTPUT_ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    output_artifact = OUTPUT_ARTIFACT_DIR / "output.svg"
    missing_artifact = OUTPUT_ARTIFACT_DIR / "missing_output.json"
    if OUTPUT_SVG.is_file() and not OUTPUT_SVG.is_symlink():
        missing_artifact.unlink(missing_ok=True)
        shutil.copy2(OUTPUT_SVG, output_artifact)
        return output_artifact

    output_artifact.unlink(missing_ok=True)
    missing_artifact.write_text(
        json.dumps(
            {
                "status": "missing_submission",
                "expected_path": "/workspace/output.svg",
                "score": 0.0,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    return missing_artifact


def clamp01(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(number):
        return 0.0
    return max(0.0, min(1.0, number))


def load_config() -> dict[str, Any]:
    config = json.loads((TESTS_ROOT / "verifier_config.json").read_text())
    config["rubric_groups"] = json.loads(
        (TESTS_ROOT / "rubrics.json").read_text()
    )
    deterministic_weight = float(config.get("deterministic_weight", 0.5))
    vlm_weight = float(config.get("vlm_weight", 0.5))
    if deterministic_weight < 0 or vlm_weight < 0:
        raise VerificationError("scoring weights must be non-negative")
    if abs(deterministic_weight + vlm_weight - 1.0) > 1e-9:
        raise VerificationError("deterministic and VLM weights must sum to 1")
    if deterministic_weight != 0.5 or vlm_weight != 0.5:
        raise VerificationError("this pipeline requires an exact 50/50 scoring split")
    return config


def deliverable_gate(
    validator_result: dict[str, Any], *, validator_exit: int
) -> tuple[bool, list[str]]:
    checks = validator_result.get("checks")
    if not isinstance(checks, dict):
        checks = {}
    failed = [name for name in REQUIRED_VALIDITY_CHECKS if checks.get(name) is not True]
    if validator_exit != 0:
        failed.insert(0, f"validator_exit_{validator_exit}")
    return not failed, failed


def evaluate(
    validator_result: dict[str, Any],
    *,
    validator_exit: int,
    view_paths: dict[str, Path],
    config: dict[str, Any],
    judge_fn: Callable[
        [dict[str, Path], dict[str, Any]], dict[str, Any]
    ] = artifact_judge.judge,
) -> dict[str, Any]:
    """Evaluate one submission, skipping VLM work when the hard gate fails."""
    gate_passed, failed_checks = deliverable_gate(
        validator_result, validator_exit=validator_exit
    )
    scores = validator_result.get("scores")
    if not isinstance(scores, dict):
        scores = {}
    deterministic_score = (
        clamp01(scores.get("weighted_score")) if gate_passed else 0.0
    )
    deterministic_weight = float(config["deterministic_weight"])
    vlm_weight = float(config["vlm_weight"])

    base: dict[str, Any] = {
        "score": 0.0,
        "weights": {
            "deterministic": deterministic_weight,
            "vlm": vlm_weight,
        },
        "zero_reward_gate_passed": gate_passed,
        "failed_validity_checks": failed_checks,
        "deterministic": {
            "score": deterministic_score,
            "metric": "weighted_visual_similarity",
            "validator": validator_result,
        },
        "vlm_score": 0.0,
        "artifact_judge": None,
    }
    if not gate_passed:
        return base

    missing_views = [
        name for name, path in view_paths.items() if not Path(path).is_file()
    ]
    if missing_views:
        raise VerificationError(
            "validator did not publish judge evidence: " + ", ".join(missing_views)
        )

    judgment = judge_fn(view_paths, config)
    vlm_score = clamp01(judgment.get("score"))
    base.update(
        {
            "score": round(
                deterministic_weight * deterministic_score
                + vlm_weight * vlm_score,
                6,
            ),
            "vlm_score": vlm_score,
            "artifact_judge": judgment,
        }
    )
    return base


def write_result(metrics: dict[str, Any]) -> None:
    LOG_VERIFIER.mkdir(parents=True, exist_ok=True)
    score = clamp01(metrics.get("score"))
    (LOG_VERIFIER / "metrics.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True) + "\n"
    )
    (LOG_VERIFIER / "reward.txt").write_text(f"{score:.6f}\n")
    (LOG_VERIFIER / "reward.json").write_text(
        json.dumps({"reward": score}) + "\n"
    )
    if isinstance(metrics.get("artifact_judge"), dict):
        (LOG_VERIFIER / "artifact_judge.json").write_text(
            json.dumps(metrics["artifact_judge"], indent=2, sort_keys=True)
            + "\n"
        )
    print(f"Score: {score:.6f}")


def fail(message: str, *, validator_result: Any = None) -> int:
    print(f"FAIL: {message}")
    write_result(
        {
            "score": 0.0,
            "reason": message,
            "validator": validator_result,
        }
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    try:
        publish_output_artifact()
    except Exception as exc:
        return fail(
            f"could not publish output trace evidence: {type(exc).__name__}: {exc}"
        )
    try:
        validator_exit = int(argv[0]) if argv else 0
    except ValueError:
        return fail("validator exit status must be an integer")

    try:
        validator_result = json.loads(VALIDATOR_LOG.read_text())
    except Exception as exc:
        return fail(f"could not read validator result: {type(exc).__name__}: {exc}")
    if not isinstance(validator_result, dict):
        return fail("validator result must be a JSON object")

    try:
        metrics = evaluate(
            validator_result,
            validator_exit=validator_exit,
            view_paths=JUDGE_VIEWS,
            config=load_config(),
        )
    except Exception as exc:
        return fail(
            f"hybrid grading failed: {type(exc).__name__}: {exc}",
            validator_result=validator_result,
        )
    write_result(metrics)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

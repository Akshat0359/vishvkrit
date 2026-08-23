"""Trusted template, builder-boundary, leakage, and package checks."""

from __future__ import annotations

import fnmatch
import base64
import json
import re
import subprocess
import tomllib
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Mapping

from denoising_contract import (
    VerifiedBundle,
    sha256_file,
)


FIXED_PATHS = (
    "environment/Dockerfile",
    "tests/test.sh",
    "tests/test_outputs.py",
)
STATIC_FIXED_PATHS = tuple(
    relative
    for relative in FIXED_PATHS
    if relative not in {"tests/test_outputs.py"}
)
BUILDER_EDITABLE_PATHS = {"instruction.md", "task.toml", "rubrics/rubrics.json"}
VERIFIER_CONTRACT_BEGIN = "_TRUSTED_SONG_CONTRACT_BEGIN = None"
VERIFIER_CONTRACT_END = "_TRUSTED_SONG_CONTRACT_END = None"
RUBRIC_GROUP_WEIGHTS = (
    (
        "denoising_quality",
        (
            ("speech_audibility_preserved", 5),
            ("musical_noise_absent", 5),
            ("residual_noise_failure", -23),
            ("clipping_failure", -12),
            ("comb_filter_failure", -14),
            ("noise_floor_consistent", 4),
            ("output_format_valid", 3),
        ),
    ),
    (
        "signal_processing_approach",
        (
            ("noise_profile_estimated", -10),
            ("spectral_detail_retained", 5),
            ("gain_floor_failure", -10),
            ("phase_coherence_maintained", 4),
            ("temporal_continuity", 4),
            ("loudness_appropriate", 4),
        ),
    ),
    (
        "perceptual_naturalness",
        (
            ("speech_naturalness", 5),
            ("intelligibility_improved", -8),
            ("over_suppression_absent", 5),
            ("silence_naturalness", 3),
            ("output_better_than_input", 3),
        ),
    ),
)
RUBRIC_GROUP_WEIGHTS_V2 = (
    (
        "denoising_quality",
        (
            ("speech_audibility_preserved", 5),
            ("musical_noise_absent", 5),
            ("residual_noise_failure", -23),
            ("clipping_failure", -12),
            ("comb_filter_failure", -14),
            ("noise_floor_consistent", 5),
            ("output_format_valid", 3),
        ),
    ),
    (
        "signal_processing_approach",
        (
            ("frequency_balance_degraded", -10),
            ("spectral_detail_retained", 5),
            ("gain_floor_failure", -10),
            ("noise_gate_pumping_failure", 4),
            ("temporal_continuity", 4),
            ("loudness_appropriate", 4),
        ),
    ),
    (
        "perceptual_naturalness",
        (
            ("speech_naturalness", 5),
            ("intelligibility_improved", -8),
            ("over_suppression_absent", 5),
            ("segment_order_correct", 5),
            ("segment_boundaries_seamless", -4),
        ),
    ),
)
SENSITIVE_FILENAMES = {
    ".credentials.yaml",
    ".env",
    "auth.json",
    "credentials",
    "credentials.json",
    "credentials.yaml",
}
FORBIDDEN_VISIBLE_TEXT = (
    "/tests/reference.wav",
    "/solution/reference_clean.wav",
    "/solution/solve.sh",
)
SHA256_TEXT_RE = re.compile(r"\b[a-f0-9]{64}\b")
RUBRIC_PROSE_COMMA_LIMIT = 2
RUBRIC_PROSE_CONJUNCTION_LIMIT = 3
RUBRIC_PROSE_CONJUNCTION_RE = re.compile(r"(?<![-\w])(?:and|or)(?![-\w])", re.I)


class RuntimeGuardError(ValueError):
    """Raised when builder output violates the trusted task contract."""


def validate_rubric_prose(value: str, label: str) -> None:
    if value.count(",") > RUBRIC_PROSE_COMMA_LIMIT:
        raise RuntimeGuardError(f"rubric prose uses too many commas: {label}")
    if len(RUBRIC_PROSE_CONJUNCTION_RE.findall(value)) > RUBRIC_PROSE_CONJUNCTION_LIMIT:
        raise RuntimeGuardError(f"rubric prose chains too many conjunctions: {label}")


def validated_builder_rubric_groups(
    task_dir: Path, bundle: VerifiedBundle
) -> list[dict[str, Any]]:
    raw = _validate_canonical_rubrics(task_dir, bundle)
    return json.loads(raw)


def load_template_lock(pipeline_dir: Path) -> dict[str, Any]:
    path = Path(pipeline_dir) / "verifier-template.json"
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeGuardError(f"verifier-template.json is unreadable: {exc}") from exc
    if not isinstance(value, dict) or not isinstance(value.get("files"), dict):
        raise RuntimeGuardError("verifier-template.json has an invalid shape")
    return value


def verify_pipeline_template(pipeline_dir: Path) -> dict[str, Any]:
    pipeline_dir = Path(pipeline_dir)
    template = pipeline_dir / "speech-denoising-v2-example-task"
    lock = load_template_lock(pipeline_dir)
    errors: list[str] = []
    for relative, expected in lock["files"].items():
        path = template / relative
        if not path.is_file() or path.is_symlink():
            errors.append(f"fixed template file is missing: {relative}")
        elif sha256_file(path) != expected:
            errors.append(f"fixed template hash changed: {relative}")
    rubric = template / "rubrics/rubrics.json"
    mirror = template / "tests/rubrics.json"
    if rubric.is_file() and mirror.is_file() and rubric.read_bytes() != mirror.read_bytes():
        errors.append("template rubric mirrors differ")
    if rubric.is_file():
        try:
            groups = json.loads(rubric.read_text(encoding="utf-8"))
            items = [item for group in groups for item in group["items"]]
            if len(items) != lock.get("rubric_items"):
                errors.append("template rubric item count differs from lock")
            if sum(max(0, item["weight"]) for item in items) != lock.get("rubric_total_weight"):
                errors.append("template rubric weight differs from lock")
        except (KeyError, TypeError, json.JSONDecodeError) as exc:
            errors.append(f"template rubric is invalid: {exc}")
    if errors:
        raise RuntimeGuardError("; ".join(errors))
    return lock


def protected_task_paths(bundle: VerifiedBundle) -> tuple[str, ...]:
    schema_version = bundle.manifest.get("schema_version", 1)
    if schema_version == 2:
        audio_paths = (
            "environment/resources/audio_a.wav",
            "environment/resources/audio_b.wav",
            "environment/resources/audio_c.wav",
        )
    else:
        audio_paths = ("environment/resources/noisy_speech.wav",)
    return tuple(FIXED_PATHS) + audio_paths + (
        "solution/solve.sh",
        "solution/reference_clean.wav",
        "tests/reference.wav",
        "tests/rubrics.json",
    )


def snapshot_protected(task_dir: Path, bundle: VerifiedBundle) -> dict[str, str]:
    task_dir = Path(task_dir)
    snapshot: dict[str, str] = {}
    for relative in protected_task_paths(bundle):
        path = task_dir / relative
        if not path.is_file() or path.is_symlink():
            raise RuntimeGuardError(f"protected task file is missing: {relative}")
        snapshot[relative] = sha256_file(path)
    return snapshot


def verify_builder_preserved(task_dir: Path, expected: Mapping[str, str]) -> None:
    changed: list[str] = []
    for relative, digest in expected.items():
        path = Path(task_dir) / relative
        if not path.is_file() or path.is_symlink() or sha256_file(path) != digest:
            changed.append(relative)
    if changed:
        raise RuntimeGuardError(f"builder changed protected files: {sorted(changed)}")


def _task_files(task_dir: Path) -> set[str]:
    files: set[str] = set()
    for path in Path(task_dir).rglob("*"):
        relative = path.relative_to(task_dir)
        if path.is_symlink():
            raise RuntimeGuardError(f"task symlink is forbidden: {relative.as_posix()}")
        if path.is_file():
            files.add(relative.as_posix())
    return files


def expected_package_files(
    bundle: VerifiedBundle, *, include_librarian: bool = False
) -> set[str]:
    schema_version = bundle.manifest.get("schema_version", 1)
    if schema_version == 2:
        audio_files = {
            "environment/resources/audio_a.wav",
            "environment/resources/audio_b.wav",
            "environment/resources/audio_c.wav",
        }
    else:
        audio_files = {"environment/resources/noisy_speech.wav"}
    files = {
        "instruction.md",
        "task.toml",
        "environment/Dockerfile",
        "solution/solve.sh",
        "solution/reference_clean.wav",
        "tests/reference.wav",
        "tests/test.sh",
        "tests/test_outputs.py",
        "rubrics/rubrics.json",
        "tests/rubrics.json",
    } | audio_files
    if include_librarian:
        files.add("library-stamp.txt")
    return files


def verifier_contract(bundle: VerifiedBundle) -> dict[str, Any]:
    """Return the per-candidate contract injected into the verifier template."""
    return {
        "candidate_id": bundle.candidate_id,
        "duration_seconds": float(
            (bundle.manifest.get("clean") or {}).get("duration_seconds") or 0
        ),
    }


def render_trusted_verifier(template: bytes, bundle: VerifiedBundle) -> bytes:
    try:
        text = template.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise RuntimeGuardError("verifier template is not UTF-8") from exc
    if VERIFIER_CONTRACT_BEGIN not in text:
        return template
    if text.count(VERIFIER_CONTRACT_BEGIN) != 1 or text.count(VERIFIER_CONTRACT_END) != 1:
        raise RuntimeGuardError("verifier template song-contract markers differ")
    before, remainder = text.split(VERIFIER_CONTRACT_BEGIN, 1)
    _old_contract, after = remainder.split(VERIFIER_CONTRACT_END, 1)
    encoded = base64.b64encode(
        json.dumps(
            verifier_contract(bundle),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).decode("ascii")
    rendered = (
        before
        + VERIFIER_CONTRACT_BEGIN
        + "\n"
        + f'SONG_CONTRACT_B64 = "{encoded}"\n'
        + VERIFIER_CONTRACT_END
        + after
    )
    return rendered.encode("utf-8")


def write_trusted_verifier(task_dir: Path, pipeline_dir: Path, bundle: VerifiedBundle) -> None:
    schema_version = bundle.manifest.get("schema_version", 1)
    if schema_version == 2:
        template_root = Path(pipeline_dir) / "speech-denoising-v2-example-task/tests"
    else:
        template_root = Path(pipeline_dir) / "speech-denoising-example-task/tests"
    template_path = template_root / "test_outputs.py"
    destination = Path(task_dir) / "tests/test_outputs.py"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(render_trusted_verifier(template_path.read_bytes(), bundle))
    destination.chmod(0o755)


def write_trusted_schema(task_dir: Path, pipeline_dir: Path, bundle: VerifiedBundle) -> None:
    pass  # speech denoising tasks do not use a schema.json


def verify_fixed_runtime(
    task_dir: Path, pipeline_dir: Path, bundle: VerifiedBundle
) -> dict[str, str]:
    verify_pipeline_template(pipeline_dir)
    schema_version = bundle.manifest.get("schema_version", 1)
    if schema_version == 2:
        template = Path(pipeline_dir) / "speech-denoising-v2-example-task"
    else:
        template = Path(pipeline_dir) / "speech-denoising-example-task"
    errors: list[str] = []
    hashes: dict[str, str] = {}
    for relative in STATIC_FIXED_PATHS:
        expected = template / relative
        actual = Path(task_dir) / relative
        if not actual.is_file() or actual.read_bytes() != expected.read_bytes():
            errors.append(f"fixed runtime differs from template: {relative}")
        else:
            hashes[relative] = sha256_file(actual)
    verifier = Path(task_dir) / "tests/test_outputs.py"
    expected_verifier = render_trusted_verifier(
        (template / "tests/test_outputs.py").read_bytes(), bundle
    )
    if not verifier.is_file() or verifier.read_bytes() != expected_verifier:
        errors.append("trusted verifier differs from rendered candidate contract")
    else:
        hashes["tests/test_outputs.py"] = sha256_file(verifier)
    if errors:
        raise RuntimeGuardError("; ".join(errors))
    return hashes


def _validate_canonical_rubrics(task_dir: Path, bundle: VerifiedBundle) -> bytes:
    schema_version = bundle.manifest.get("schema_version", 1)
    weights = RUBRIC_GROUP_WEIGHTS_V2 if schema_version == 2 else RUBRIC_GROUP_WEIGHTS
    path = Path(task_dir) / "rubrics/rubrics.json"
    try:
        raw = path.read_bytes()
        groups = json.loads(raw)
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeGuardError(f"canonical rubrics are unreadable: {exc}") from exc
    if not isinstance(groups, list) or len(groups) != len(weights):
        raise RuntimeGuardError("rubrics must contain exactly the three trusted groups")
    names: list[str] = []
    total = 0
    for group, (expected_group, expected_items) in zip(
        groups, weights, strict=True
    ):
        if not isinstance(group, dict) or set(group) != {"group", "guidance", "items"}:
            raise RuntimeGuardError("each rubric group must contain group, guidance, and items")
        if group.get("group") != expected_group:
            raise RuntimeGuardError(f"rubric group order/name differs: {expected_group}")
        guidance = group.get("guidance")
        if not isinstance(guidance, str) or not guidance.strip() or len(guidance) >= 1000:
            raise RuntimeGuardError(f"rubric group guidance is invalid: {expected_group}")
        validate_rubric_prose(guidance, expected_group)
        items = group.get("items")
        if not isinstance(items, list) or len(items) != len(expected_items):
            raise RuntimeGuardError(f"rubric item count differs: {expected_group}")
        for item, (expected_name, expected_weight) in zip(items, expected_items, strict=True):
            if not isinstance(item, dict) or set(item) != {"name", "predicate", "weight"}:
                raise RuntimeGuardError("each rubric item must contain name, predicate, and weight")
            if item.get("name") != expected_name or item.get("weight") != expected_weight:
                raise RuntimeGuardError(f"rubric ID or weight differs: {expected_name}")
            predicate = item.get("predicate")
            if (
                not isinstance(predicate, str)
                or not predicate.strip().endswith("?")
                or len(predicate) >= 400
            ):
                raise RuntimeGuardError(f"rubric predicate is invalid: {expected_name}")
            validate_rubric_prose(predicate, expected_name)
            names.append(expected_name)
            total += max(0, expected_weight)
    if len(names) != 18 or len(set(names)) != 18 or total != 50:
        raise RuntimeGuardError("rubrics must contain 18 unique items with 50 positive points")
    encoded = raw.decode("utf-8", errors="ignore").casefold()
    for forbidden in FORBIDDEN_VISIBLE_TEXT:
        if forbidden.casefold() in encoded:
            raise RuntimeGuardError(f"rubric exposes hidden candidate material: {forbidden}")
    return raw


def finalize_builder_rubrics(task_dir: Path, bundle: VerifiedBundle) -> dict[str, Any]:
    raw = _validate_canonical_rubrics(task_dir, bundle)
    mirror = Path(task_dir) / "tests/rubrics.json"
    mirror.write_bytes(raw)
    return {"sha256": sha256_file(mirror), "items": 18, "weight": 50}


def validate_task_rubrics(task_dir: Path, bundle: VerifiedBundle) -> dict[str, Any]:
    raw = _validate_canonical_rubrics(task_dir, bundle)
    mirror = Path(task_dir) / "tests/rubrics.json"
    if not mirror.is_file() or mirror.read_bytes() != raw:
        raise RuntimeGuardError("task rubric mirrors are not byte-identical")
    return {"sha256": sha256_file(mirror), "items": 18, "weight": 50}


def validate_task_toml(
    task_dir: Path,
    task_id: str,
    bundle: VerifiedBundle,
    *,
    librarian: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    path = Path(task_dir) / "task.toml"
    try:
        with path.open("rb") as handle:
            data = tomllib.load(handle)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise RuntimeGuardError(f"task.toml is invalid: {exc}") from exc

    errors: list[str] = []
    exact_top = {
        "schema_version": "1.2",
        "group": "audio-editing",
        "client_category": 8,
        "artifacts": ["/app/output"],
    }
    for key, expected in exact_top.items():
        if data.get(key) != expected:
            errors.append(f"task.toml {key} must remain {expected!r}")
    if "traces" in data:
        errors.append("builder must not write a traces table")

    task = data.get("task")
    if not isinstance(task, dict) or task.get("name") != f"harbor/{task_id}":
        errors.append(f"[task].name must equal harbor/{task_id}")
    elif not isinstance(task.get("description"), str) or not task["description"].strip():
        errors.append("[task].description must be non-empty")

    sources = data.get("sources")
    if not isinstance(sources, list) or len(sources) != 1 or not isinstance(sources[0], dict):
        errors.append("task.toml must contain exactly one source row")
    else:
        source = sources[0]
        expected_revision = f"candidate:{bundle.candidate_id}"
        if source.get("source_revision") != expected_revision:
            errors.append(f"source_revision must equal {expected_revision}")
        if source.get("derived_files") != []:
            errors.append("derived_files must remain empty")

    metadata = data.get("metadata")
    required_metadata = {
        "difficulty": "hard",
        "category": "audio-&-video-technicians",
        "subcategory": "speech-enhancement",
        "modalities": ["text", "audio"],
        "action_kinds": ["terminal"],
        "coding_actions": True,
        "grading": "hybrid-deterministic-audio-rubric-judge",
    }
    if not isinstance(metadata, dict):
        errors.append("[metadata] is missing")
    else:
        for key, expected in required_metadata.items():
            if metadata.get(key) != expected:
                errors.append(f"metadata.{key} must remain {expected!r}")
        if librarian is None:
            if "librarian" in metadata:
                errors.append("metadata.librarian is unexpected")
        elif metadata.get("librarian") != dict(librarian):
            errors.append("metadata.librarian differs from the active loan")

    verifier = data.get("verifier")
    if verifier != {"timeout_sec": 1800.0, "env": {"OPENROUTER_API_KEY": "${OPENROUTER_API_KEY}"}}:
        errors.append("verifier settings must remain fixed")
    if data.get("agent") != {"timeout_sec": 3600.0}:
        errors.append("agent timeout must remain fixed")
    expected_environment = {
        "build_timeout_sec": 2400.0,
        "cpus": 8,
        "memory_mb": 16384,
        "storage_mb": 10240,
        "gpus": 0,
        "allow_internet": True,
        "workdir": "/app",
        "mcp_servers": [],
        "env": {},
    }
    if data.get("environment") != expected_environment:
        errors.append("environment settings must remain fixed")
    if data.get("solution") != {"env": {}}:
        errors.append("solution settings must remain fixed")
    if errors:
        raise RuntimeGuardError("; ".join(errors))
    return data


def validate_instruction(task_dir: Path, bundle: VerifiedBundle) -> dict[str, Any]:
    path = Path(task_dir) / "instruction.md"
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise RuntimeGuardError(f"instruction.md is unreadable: {exc}") from exc
    schema_version = bundle.manifest.get("schema_version", 1)
    if schema_version == 2:
        required = (
            "/app/data/audio_a.wav",
            "/app/output/denoised.wav",
        )
        word_limit = 120
    else:
        required = (
            "/app/data/noisy_speech.wav",
            "/app/output/denoised.wav",
        )
        word_limit = 100
    missing = [value for value in required if value not in text]
    lowered = text.casefold()
    leaked = [value for value in FORBIDDEN_VISIBLE_TEXT if value.casefold() in lowered]
    if missing or leaked:
        raise RuntimeGuardError(
            f"instruction contract failed: missing={missing}, hidden_mentions={leaked}"
        )
    if len(text.split()) > word_limit:
        raise RuntimeGuardError(f"instruction.md exceeds {word_limit} words")
    return {"words": len(text.split()), "bytes": len(text.encode("utf-8"))}


def scan_solver_visible_leaks(task_dir: Path, bundle: VerifiedBundle) -> None:
    """Check that clean.wav hash didn't leak into any solver-visible file."""
    task_dir = Path(task_dir)
    hidden_paths = {"clean.wav", "solve.sh"}
    hidden_hashes = {
        bundle.files[path]["sha256"]
        for path in hidden_paths
        if path in bundle.files
    }
    visible_files = [task_dir / "instruction.md", task_dir / "task.toml"]
    visible_files.extend((task_dir / "environment").rglob("*"))
    for path in visible_files:
        if not path.is_file():
            continue
        if sha256_file(path) in hidden_hashes:
            raise RuntimeGuardError(f"hidden candidate payload leaked solver-visible: {path}")


def verify_candidate_materialization(task_dir: Path, bundle: VerifiedBundle) -> None:
    task_dir = Path(task_dir)
    errors: list[str] = []
    schema_version = bundle.manifest.get("schema_version", 1)
    if schema_version == 2:
        candidate_owned = {
            "environment/resources/audio_a.wav": "audio_a.wav",
            "environment/resources/audio_b.wav": "audio_b.wav",
            "environment/resources/audio_c.wav": "audio_c.wav",
            "solution/solve.sh": "solve.sh",
            "solution/reference_clean.wav": "clean.wav",
            "tests/reference.wav": "clean.wav",
        }
    else:
        candidate_owned = {
            "environment/resources/noisy_speech.wav": "noisy.wav",
            "solution/solve.sh": "solve.sh",
            "solution/reference_clean.wav": "clean.wav",
            "tests/reference.wav": "clean.wav",
        }
    for task_relative, bundle_relative in candidate_owned.items():
        path = task_dir / task_relative
        if bundle_relative not in bundle.files:
            continue
        expected = bundle.files[bundle_relative]["sha256"]
        if not path.is_file() or path.is_symlink() or sha256_file(path) != expected:
            errors.append(f"trusted task payload differs from candidate: {task_relative}")
    if errors:
        raise RuntimeGuardError("; ".join(errors))


def audit_task(
    task_dir: Path,
    pipeline_dir: Path,
    task_id: str,
    bundle: VerifiedBundle,
    *,
    librarian: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    task_dir = Path(task_dir)
    actual = _task_files(task_dir)
    expected = expected_package_files(bundle, include_librarian=librarian is not None)
    if actual != expected:
        raise RuntimeGuardError(
            f"package file set differs: missing={sorted(expected - actual)}, "
            f"unexpected={sorted(actual - expected)}"
        )
    for path in task_dir.rglob("*"):
        if path.is_file() and path.name.casefold() in SENSITIVE_FILENAMES:
            raise RuntimeGuardError(f"credential-shaped task file is forbidden: {path.name}")
    runtime = verify_fixed_runtime(task_dir, pipeline_dir, bundle)
    rubrics = validate_task_rubrics(task_dir, bundle)
    verify_candidate_materialization(task_dir, bundle)
    task = validate_task_toml(
        task_dir, task_id, bundle, librarian=librarian
    )
    if librarian is not None:
        stamp = task_dir / "library-stamp.txt"
        if (
            not stamp.is_file()
            or stamp.is_symlink()
            or sha256_file(stamp) != librarian.get("stamp_sha256")
        ):
            raise RuntimeGuardError("library-stamp.txt differs from the active loan")
    instruction = validate_instruction(task_dir, bundle)
    scan_solver_visible_leaks(task_dir, bundle)
    return {
        "files": sorted(actual),
        "runtime_sha256": runtime,
        "rubrics": rubrics,
        "task_name": task["task"]["name"],
        "instruction": instruction,
    }

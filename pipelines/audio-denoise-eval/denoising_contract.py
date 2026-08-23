"""Candidate bundle contract for the speech denoising pipeline."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
import re


CANDIDATE_ID_RE = re.compile(r"^[a-f0-9]{64}$")
REQUIRED_FILES = {"noisy.wav", "clean.wav", "solve.sh"}
REQUIRED_FILES_V2 = {"clean.wav", "audio_a.wav", "audio_b.wav", "audio_c.wav", "solve.sh"}


class CandidateContractError(ValueError):
    """Raised when a denoising candidate bundle is invalid."""


@dataclass(frozen=True)
class VerifiedBundle:
    root: Path
    manifest: dict[str, Any]
    candidate_id: str
    files: dict[str, dict[str, Any]]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_candidate_prefix(value: str, *, env_name: str = "candidate prefix") -> tuple[str, str, str]:
    if not value or value.strip() != value or not value.endswith("/"):
        raise CandidateContractError(
            f"{env_name} must be one exact S3 directory prefix ending in /"
        )
    parsed = urlparse(value)
    if parsed.scheme != "s3" or not parsed.netloc:
        raise CandidateContractError(f"{env_name} must be an s3:// URI")
    from pathlib import PurePosixPath
    prefix = parsed.path.lstrip("/")
    parts = PurePosixPath(prefix.rstrip("/")).parts
    if len(parts) < 2 or parts[-2] != "candidate":
        raise CandidateContractError(f"{env_name} must end with candidate/<candidate_id>/")
    candidate_id = parts[-1]
    if CANDIDATE_ID_RE.fullmatch(candidate_id) is None:
        raise CandidateContractError(f"{env_name} candidate ID must be 64 lowercase hex characters")
    return parsed.netloc, prefix, candidate_id


def _verify_bundle_v1(
    root: Path,
    manifest: dict[str, Any],
    *,
    expected_candidate_id: str | None = None,
) -> VerifiedBundle:
    """Verify a schema_version=1 single-segment bundle (internal helper)."""
    if manifest.get("schema_version") != 1:
        raise CandidateContractError("manifest schema_version must equal 1")
    if manifest.get("pipeline") != "denoise-pipeline":
        raise CandidateContractError("manifest pipeline must equal denoise-pipeline")

    candidate_id = str(manifest.get("candidate_id") or "")
    if CANDIDATE_ID_RE.fullmatch(candidate_id) is None:
        raise CandidateContractError("candidate_id must be 64 lowercase hex characters")
    if expected_candidate_id is not None and candidate_id != expected_candidate_id:
        raise CandidateContractError("candidate_id does not match the S3 prefix")

    files_list = manifest.get("files")
    if not isinstance(files_list, list):
        raise CandidateContractError("manifest files must be an array")
    files: dict[str, dict[str, Any]] = {
        row["path"]: row for row in files_list if isinstance(row, dict) and "path" in row
    }
    missing = sorted(REQUIRED_FILES - set(files))
    if missing:
        raise CandidateContractError(f"required bundle files are missing: {missing}")

    for relative, row in files.items():
        path = root / relative
        if not path.is_file():
            raise CandidateContractError(f"bundle file is missing: {relative}")
        if sha256_file(path) != row.get("sha256"):
            raise CandidateContractError(f"bundle file hash changed: {relative}")

    for key in ("noisy", "clean"):
        entry = manifest.get(key)
        if not isinstance(entry, dict):
            raise CandidateContractError(f"manifest.{key} must be an object")
        if entry.get("sample_rate") != 16000 or entry.get("channels") != 1:
            raise CandidateContractError(f"manifest.{key} must be 16kHz mono")
        duration = entry.get("duration_seconds")
        if not isinstance(duration, (int, float)) or duration <= 0:
            raise CandidateContractError(f"manifest.{key}.duration_seconds must be positive")

    return VerifiedBundle(root=root, manifest=manifest, candidate_id=candidate_id, files=files)


def verify_bundle_v2(
    root: Path, *, expected_candidate_id: str | None = None
) -> VerifiedBundle:
    """Verify a schema_version=2 multi-segment bundle."""
    root = Path(root)
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise CandidateContractError("bundle manifest.json is missing")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CandidateContractError(f"manifest.json is unreadable: {exc}") from exc

    if manifest.get("schema_version") != 2:
        raise CandidateContractError("manifest schema_version must equal 2")
    if manifest.get("pipeline") != "denoise-pipeline":
        raise CandidateContractError("manifest pipeline must equal denoise-pipeline")

    candidate_id = str(manifest.get("candidate_id") or "")
    if CANDIDATE_ID_RE.fullmatch(candidate_id) is None:
        raise CandidateContractError("candidate_id must be 64 lowercase hex characters")
    if expected_candidate_id is not None and candidate_id != expected_candidate_id:
        raise CandidateContractError("candidate_id does not match the S3 prefix")

    files_list = manifest.get("files")
    if not isinstance(files_list, list):
        raise CandidateContractError("manifest files must be an array")
    files: dict[str, dict[str, Any]] = {
        row["path"]: row for row in files_list if isinstance(row, dict) and "path" in row
    }
    missing = sorted(REQUIRED_FILES_V2 - set(files))
    if missing:
        raise CandidateContractError(f"required bundle files are missing: {missing}")

    for relative, row in files.items():
        path = root / relative
        if not path.is_file():
            raise CandidateContractError(f"bundle file is missing: {relative}")
        if sha256_file(path) != row.get("sha256"):
            raise CandidateContractError(f"bundle file hash changed: {relative}")

    clean = manifest.get("clean")
    if not isinstance(clean, dict):
        raise CandidateContractError("manifest.clean must be an object")
    if clean.get("sample_rate") != 16000 or clean.get("channels") != 1:
        raise CandidateContractError("manifest.clean must be 16kHz mono")

    return VerifiedBundle(root=root, manifest=manifest, candidate_id=candidate_id, files=files)


def verify_bundle(root: Path, *, expected_candidate_id: str | None = None) -> VerifiedBundle:
    root = Path(root)
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise CandidateContractError("bundle manifest.json is missing")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CandidateContractError(f"manifest.json is unreadable: {exc}") from exc

    schema_version = manifest.get("schema_version", 1)
    if schema_version == 2:
        return verify_bundle_v2(root, expected_candidate_id=expected_candidate_id)

    # schema_version == 1 (existing logic)
    return _verify_bundle_v1(root, manifest, expected_candidate_id=expected_candidate_id)


def safe_builder_context(bundle: VerifiedBundle) -> dict[str, Any]:
    """Return the subset of candidate metadata exposed to the builder (v1)."""
    noisy = bundle.manifest.get("noisy", {})
    return {
        "candidate_id": bundle.candidate_id,
        "speaker": bundle.manifest.get("speaker", ""),
        "duration_seconds": float(noisy.get("duration_seconds") or 0),
        "sample_rate": int(noisy.get("sample_rate") or 16000),
        "pipeline": "denoise-pipeline",
    }


def safe_builder_context_v2(bundle: VerifiedBundle) -> dict[str, Any]:
    """Return builder context for schema_version=2 bundle."""
    return {
        "candidate_id": bundle.candidate_id,
        "speaker": bundle.manifest.get("speaker", ""),
        "chapter": bundle.manifest.get("chapter", ""),
        "noise_type": bundle.manifest.get("noise_type", ""),
        "total_duration_seconds": float(
            (bundle.manifest.get("clean") or {}).get("duration_seconds") or 0
        ),
        "segment_count": 3,
        "pipeline": "denoise-pipeline",
        "schema_version": 2,
    }

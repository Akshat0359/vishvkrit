from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any

from .io_utils import atomic_write_json, read_flat_yaml_scalar, read_json
from .models import ALLOWED_ROLES


def aws_environment(credentials_yaml: Path | None) -> dict[str, str]:
    environment = dict(os.environ)
    if credentials_yaml is None:
        return environment
    credentials_yaml = credentials_yaml.expanduser().resolve()
    environment["AWS_ACCESS_KEY_ID"] = read_flat_yaml_scalar(
        credentials_yaml,
        "AWS_ACCESS_KEY_ID",
    )
    environment["AWS_SECRET_ACCESS_KEY"] = read_flat_yaml_scalar(
        credentials_yaml,
        "AWS_SECRET_ACCESS_KEY",
    )
    try:
        environment["AWS_DEFAULT_REGION"] = read_flat_yaml_scalar(
            credentials_yaml,
            "AWS_REGION",
        )
    except KeyError:
        pass
    return environment


def materialize_explicit_s3_manifest(
    source_manifest: Path,
    output_dir: Path,
    *,
    credentials_yaml: Path | None,
) -> Path:
    """Download only explicitly classified video URIs.

    This intentionally does not infer oracle/solver roles from S3 paths,
    filenames, ordering, or remote metadata.
    """

    source_manifest = source_manifest.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    payload = read_json(source_manifest)
    if not isinstance(payload, dict):
        raise ValueError("S3 manifest must be a JSON object")
    raw_videos = payload.get("videos")
    if not isinstance(raw_videos, list):
        raise ValueError("S3 manifest videos must be a list")

    media_dir = output_dir / "downloads"
    media_dir.mkdir(parents=True, exist_ok=True)
    environment = aws_environment(credentials_yaml)
    local_videos: list[dict[str, Any]] = []

    for index, item in enumerate(raw_videos, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"Video entry {index} must be an object")
        video_id = str(item.get("id", "")).strip()
        role = str(item.get("role", "")).strip()
        s3_uri = str(item.get("s3_uri", item.get("source_uri", ""))).strip()
        if not video_id or not re.fullmatch(r"[A-Za-z0-9_.-]+", video_id):
            raise ValueError(f"Video entry {index} has an invalid id")
        if role not in ALLOWED_ROLES:
            raise ValueError(
                f"Video {video_id} must have an explicit role in {sorted(ALLOWED_ROLES)}"
            )
        if not s3_uri.startswith("s3://"):
            raise ValueError(f"Video {video_id} requires an explicit s3:// URI")
        suffix = Path(s3_uri).suffix.lower()
        if suffix not in {".mp4", ".mov", ".mpeg", ".mpg", ".webm"}:
            suffix = ".mp4"
        destination = media_dir / f"{video_id}{suffix}"
        if not destination.is_file():
            process = subprocess.run(
                ["aws", "s3", "cp", s3_uri, str(destination), "--only-show-errors"],
                check=False,
                capture_output=True,
                text=True,
                env=environment,
            )
            if process.returncode:
                destination.unlink(missing_ok=True)
                raise RuntimeError(
                    f"Failed to download {s3_uri}: {process.stderr.strip()[:1000]}"
                )
        local_videos.append(
            {
                "id": video_id,
                "role": role,
                "path": str(destination),
                "source_uri": s3_uri,
            }
        )

    materialized = {
        "task_id": payload.get("task_id"),
        "instruction": payload.get("instruction"),
        "instruction_path": payload.get("instruction_path"),
        "videos": local_videos,
    }
    if materialized.get("instruction_path"):
        instruction_path = Path(str(materialized["instruction_path"])).expanduser()
        if not instruction_path.is_absolute():
            instruction_path = source_manifest.parent / instruction_path
        materialized["instruction"] = instruction_path.resolve().read_text(
            encoding="utf-8"
        )
        materialized["instruction_path"] = None
    materialized_path = output_dir / "manifest.materialized.json"
    atomic_write_json(materialized_path, materialized)
    return materialized_path

from __future__ import annotations

import json
import os
import shlex
import tempfile
from pathlib import Path
from typing import Any


def read_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def read_flat_yaml_scalar(path: Path, key: str) -> str:
    """Read one scalar from the flat credentials file without logging its value."""

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        stripped = raw_line.lstrip()
        if not stripped or stripped.startswith("#") or ":" not in stripped:
            continue
        candidate_key, raw_value = stripped.split(":", 1)
        if candidate_key.strip() != key:
            continue
        parsed = shlex.split(raw_value, comments=True, posix=True)
        if not parsed:
            raise ValueError(f"Credential {key!r} is empty in {path}")
        return parsed[0]
    raise KeyError(f"Credential {key!r} was not found in {path}")


def resolve_path(value: str, base: Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = base / path
    return path.resolve()

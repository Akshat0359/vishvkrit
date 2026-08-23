from __future__ import annotations

from .scanner import TaskScan


VALID_GROUPS = {
    "general",
    "video-editing",
    "project-milestone",
    "skills",
    "audio-editing",
    "tutorial",
    "twitter-vibe",
    "web-game",
}


def detect_task_type(scan: TaskScan) -> str:
    return _explicit_group(scan) or "unknown"


def _explicit_group(scan: TaskScan) -> str | None:
    value = scan.toml.get("group") if isinstance(scan.toml, dict) else None
    return _parse_group_value(value)


def _parse_group_value(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    group = value.strip()
    if group in VALID_GROUPS:
        return group
    return None

from __future__ import annotations

import hashlib
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any


TEXT_EXTENSIONS = {
    ".bash",
    ".cfg",
    ".csv",
    ".dockerfile",
    ".html",
    ".ini",
    ".js",
    ".json",
    ".lean",
    ".md",
    ".py",
    ".rst",
    ".sh",
    ".toml",
    ".txt",
    ".xml",
    ".yaml",
    ".yml",
}

MULTIMODAL_EXTENSIONS = {
    ".aac",
    ".csv",
    ".doc",
    ".docx",
    ".gif",
    ".jpeg",
    ".jpg",
    ".json",
    ".m4a",
    ".mov",
    ".mp3",
    ".mp4",
    ".pdf",
    ".png",
    ".ppt",
    ".pptx",
    ".svg",
    ".tsv",
    ".wav",
    ".webm",
    ".webp",
    ".xls",
    ".xlsx",
    ".xml",
}


@dataclass
class TaskScan:
    root: Path
    files: list[Path]
    dirs: set[Path]
    symlinks: list[Path]
    toml: dict[str, Any]
    toml_error: str | None

    def exists(self, rel: str) -> bool:
        return (self.root / rel).exists()

    def is_dir(self, rel: str) -> bool:
        return (self.root / rel).is_dir()

    def rel(self, path: Path) -> str:
        return path.relative_to(self.root).as_posix()

    def text(self, rel: str, limit: int = 1_000_000) -> str:
        path = self.root / rel
        if path_has_symlink_component(self.root, path):
            return ""
        try:
            data = path.read_bytes()
        except OSError:
            return ""
        if len(data) > limit:
            data = data[:limit]
        return data.decode("utf-8", errors="ignore")

    def line_count(self, rel: str) -> int:
        text = self.text(rel)
        return 0 if not text else text.count("\n") + (0 if text.endswith("\n") else 1)

    def file_size(self, rel: str) -> int:
        try:
            return (self.root / rel).stat().st_size
        except OSError:
            return 0

    def sha256(self, path: Path) -> str:
        h = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()

    def instruction_files(self, *, agent_only: bool = False) -> list[Path]:
        milestone_instructions = []
        steps = self.root / "steps"
        if steps.is_dir() and not path_has_symlink_component(self.root, steps):
            for path in sorted(steps.glob("milestone_*/instruction.md")):
                if path.is_file() and not path_has_symlink_component(self.root, path):
                    milestone_instructions.append(path)
        if agent_only and milestone_instructions:
            return milestone_instructions
        instruction = self.root / "instruction.md"
        instructions = [instruction] if instruction.is_file() and not path_has_symlink_component(self.root, instruction) else []
        instructions.extend(milestone_instructions)
        return instructions

    def all_text_files(self) -> list[Path]:
        return [p for p in self.files if p.suffix.lower() in TEXT_EXTENSIONS]


def scan_task(task_dir: str | Path) -> TaskScan:
    root = Path(task_dir).expanduser()
    if not root.is_absolute():
        root = Path.cwd() / root
    root = root.absolute()
    if root.is_symlink():
        return TaskScan(
            root=root,
            files=[],
            dirs=set(),
            symlinks=[root],
            toml={},
            toml_error="task_dir must not be a symlink",
        )
    all_paths = list(root.rglob("*"))
    symlinks = [p for p in all_paths if p.is_symlink()]
    files = [p for p in all_paths if p.is_file() and not path_has_symlink_component(root, p)]
    dirs = {p for p in all_paths if p.is_dir() and not path_has_symlink_component(root, p)}
    toml: dict[str, Any] = {}
    toml_error = None
    try:
        toml_path = root / "task.toml"
        if toml_path.is_symlink():
            raise OSError("task.toml must not be a symlink")
        toml = tomllib.loads(toml_path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001 - report parser errors, do not raise
        toml_error = str(exc)
    return TaskScan(root=root, files=files, dirs=dirs, symlinks=symlinks, toml=toml, toml_error=toml_error)


def path_has_symlink_component(root: Path, path: Path) -> bool:
    if root.is_symlink():
        return True
    try:
        rel = path.relative_to(root)
    except ValueError:
        return True
    current = root
    for part in rel.parts:
        current = current / part
        if current.is_symlink():
            return True
    return False


def slug_tokens(value: str) -> list[str]:
    return [t for t in re.split(r"[^a-z0-9]+", value.lower()) if t]


def is_multimodal_file(path: Path) -> bool:
    return path.suffix.lower() in MULTIMODAL_EXTENSIONS


def iter_under(root: Path, rel: str) -> list[Path]:
    base = root / rel
    if not base.exists() or path_has_symlink_component(root, base):
        return []
    return [p for p in base.rglob("*") if p.is_file() and not path_has_symlink_component(root, p)]

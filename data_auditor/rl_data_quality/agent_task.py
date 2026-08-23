from __future__ import annotations

import json
import re
import shutil
import tomllib
from pathlib import Path
from typing import Any, Iterable


TEXT_SUFFIXES = {
    ".bash",
    ".cfg",
    ".css",
    ".dockerfile",
    ".html",
    ".ini",
    ".js",
    ".json",
    ".md",
    ".py",
    ".sh",
    ".toml",
    ".ts",
    ".txt",
    ".xml",
    ".yaml",
    ".yml",
}
TEST_SOURCE_SUFFIXES = {".bash", ".js", ".py", ".sh", ".ts"}
ROOT_REVIEW_FILES = {
    ".gitattributes",
    ".lfsconfig",
    "instruction.md",
    "LICENSE",
    "LICENSE.md",
    "LICENSE.txt",
    "SOURCES.md",
    "task.toml",
}
ROOT_REVIEW_DIRS = {"data", "environment"}
AUTO_INSTRUCTION_FILES = {"agents.md", "agents.override.md"}
EXCLUDED_COMPONENTS = {
    ".build",
    ".git",
    ".pytest_cache",
    "__pycache__",
    "golden",
    "golden_output",
    "golden_outputs",
    "node_modules",
    "solution",
    "trajectories",
}
MAX_TEST_FILE_BYTES = 750_000
MAX_COMBINED_TEST_BYTES = 3_000_000


class TaskAdapterError(RuntimeError):
    pass


def normalize_task(task_dir: str | Path) -> dict[str, Any]:
    root = Path(task_dir).resolve()
    task_toml_path = root / "task.toml"
    if not task_toml_path.is_file():
        raise TaskAdapterError("task.toml is missing")

    try:
        task_toml = tomllib.loads(task_toml_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise TaskAdapterError(f"task.toml could not be read: {exc}") from exc

    step_names = _declared_step_names(task_toml)
    if step_names:
        prompt_text = _load_step_prompts(root, step_names)
        rubrics, rubric_paths, rubric_diagnostics = _load_step_rubrics(root, step_names)
        rubric_context = _load_shared_rubric_context(root, rubric_paths)
        test_dirs = [root / "tests", *(root / "steps" / name / "tests" for name in step_names)]
        test_sh = _collect_step_test_shells(root, step_names)
    else:
        instruction_path = root / "instruction.md"
        if not _safe_regular_file(root, instruction_path):
            raise TaskAdapterError("instruction.md is missing")
        prompt_text = instruction_path.read_text(encoding="utf-8", errors="replace")
        rubric_path, rubric_data, rubric_diagnostics = _load_rubrics(root)
        rubrics = flatten_rubrics(rubric_data)
        if not rubrics:
            raise TaskAdapterError(f"no rubric criteria were found in {rubric_path.relative_to(root)}")
        rubric_paths = [rubric_path]
        rubric_context = ""
        test_dirs = [root / "tests"]
        test_sh = _read_text(root / "tests" / "test.sh", MAX_TEST_FILE_BYTES)

    test_code, test_diagnostics = _collect_test_code(root, test_dirs)
    task_name = _task_name(task_toml, root.name)
    source = _task_source(task_toml)
    return {
        "task_id": root.name,
        "task_name": task_name,
        "source": source,
        "task_dir": str(root),
        "prompt_text": prompt_text,
        "rubrics": rubrics,
        "test_code": test_code,
        "test_sh": test_sh,
        "test_weights": {},
        "rubric_path": rubric_paths[0].relative_to(root).as_posix(),
        "rubric_paths": [path.relative_to(root).as_posix() for path in rubric_paths],
        "rubric_context": rubric_context,
        "task_steps": step_names,
        "task_group": _task_group(task_toml),
        "diagnostics": rubric_diagnostics + test_diagnostics,
    }


def flatten_rubrics(raw: Any) -> list[dict[str, Any]]:
    flattened: list[dict[str, Any]] = []

    def add_item(item: dict[str, Any], group: str = "", guidance: str = "") -> None:
        name = _first_text(item, "name", "id", "key", "rubric_name")
        source_ids = [
            str(item[key])
            for key in ("number", "rubric_number", "id", "key")
            if item.get(key) not in (None, "")
        ]
        predicate = _first_text(item, "predicate", "criterion", "description", "text", "requirement")
        if not predicate:
            predicate = name
        if not predicate:
            return
        points = _number(item.get("weight", item.get("points", item.get("score", 0))))
        extras = {
            key: value
            for key, value in item.items()
            if key not in {
                "name",
                "id",
                "key",
                "rubric_name",
                "predicate",
                "criterion",
                "description",
                "text",
                "requirement",
                "weight",
                "points",
                "score",
            }
        }
        criterion_parts = []
        if name and name != predicate:
            criterion_parts.append(f"{name}: {predicate}")
        else:
            criterion_parts.append(predicate)
        if group:
            criterion_parts.append(f"Group: {group}")
        if guidance:
            criterion_parts.append(f"Group guidance: {guidance}")
        if extras:
            criterion_parts.append(
                "Additional rubric fields: " + json.dumps(extras, ensure_ascii=False, sort_keys=True)
            )
        flattened.append(
            {
                "number": len(flattened) + 1,
                "points": points,
                "criterion": "\n".join(criterion_parts),
                "name": name or f"criterion_{len(flattened) + 1}",
                "group": group,
                "predicate": predicate,
                "source_ids": source_ids,
            }
        )

    def walk(value: Any, group: str = "", guidance: str = "") -> None:
        if isinstance(value, list):
            for entry in value:
                walk(entry, group, guidance)
            return
        if not isinstance(value, dict):
            return

        child_items = value.get("items")
        if isinstance(child_items, list):
            child_group = _first_text(value, "group", "name", "title") or group
            child_guidance = _first_text(value, "guidance", "description") or guidance
            for entry in child_items:
                if isinstance(entry, dict):
                    add_item(entry, child_group, child_guidance)
            return

        for key in ("rubric_items", "criteria", "rubrics"):
            nested = value.get(key)
            if isinstance(nested, list):
                walk(nested, group, guidance)
                return

        if any(key in value for key in ("predicate", "criterion", "description", "requirement")):
            add_item(value, group, guidance)

    walk(raw)
    return flattened


def stage_review_workspace(task_dir: str | Path, destination: str | Path) -> Path:
    source = Path(task_dir).resolve()
    dest = Path(destination).resolve()
    if dest == source or source in dest.parents:
        raise TaskAdapterError("review workspace must be outside the source task")
    dest.mkdir(parents=True, exist_ok=True)

    for name in sorted(ROOT_REVIEW_FILES):
        path = source / name
        if path.is_file() and not path.is_symlink():
            shutil.copy2(path, dest / name)

    for name in sorted(ROOT_REVIEW_DIRS):
        base = source / name
        if not base.is_dir() or base.is_symlink():
            continue
        for path in _safe_files(base):
            rel = path.relative_to(source)
            target = dest / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
    return dest


def rubric_aliases(rubrics: Iterable[dict[str, Any]]) -> dict[str, str]:
    aliases: dict[str, str] = {}
    for rubric in rubrics:
        number = str(rubric.get("number", ""))
        for value in (
            number,
            f"R{number}",
            rubric.get("name"),
            rubric.get("predicate"),
            rubric.get("criterion"),
            *(rubric.get("source_ids") or []),
        ):
            key = normalized_key(value)
            if key and key not in aliases:
                aliases[key] = number
    return aliases


def normalized_key(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value or "").lower())


def _load_rubrics(root: Path) -> tuple[Path, Any, list[str]]:
    candidates = [root / "tests" / "rubrics.json", root / "rubrics" / "rubrics.json"]
    loaded: list[tuple[Path, Any, str]] = []
    diagnostics: list[str] = []
    for path in candidates:
        if not path.is_file() or path.is_symlink():
            continue
        try:
            text = path.read_text(encoding="utf-8")
            loaded.append((path, json.loads(text), text))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            diagnostics.append(f"Could not parse {path.relative_to(root)}: {exc}")
    if not loaded:
        details = "; ".join(diagnostics) if diagnostics else "no candidate file exists"
        raise TaskAdapterError(f"rubric file could not be resolved: {details}")

    selected = loaded[0]
    if len(loaded) > 1:
        canonical = [json.dumps(item[1], sort_keys=True, separators=(",", ":")) for item in loaded]
        if canonical[0] != canonical[1]:
            diagnostics.append(
                "tests/rubrics.json differs from rubrics/rubrics.json; "
                "the verifier-side tests/rubrics.json was reviewed"
            )
    return selected[0], selected[1], diagnostics


def _load_step_prompts(root: Path, step_names: list[str]) -> str:
    sections = []
    for step_name in step_names:
        path = root / "steps" / step_name / "instruction.md"
        if not _safe_regular_file(root, path):
            raise TaskAdapterError(f"declared step {step_name!r} is missing steps/{step_name}/instruction.md")
        text = path.read_text(encoding="utf-8", errors="replace").strip()
        if not text:
            raise TaskAdapterError(f"declared step {step_name!r} has an empty instruction.md")
        sections.append(f"===== Step: {step_name} =====\n{text}")
    return "\n\n".join(sections) + "\n"


def _load_step_rubrics(
    root: Path,
    step_names: list[str],
) -> tuple[list[dict[str, Any]], list[Path], list[str]]:
    combined: list[dict[str, Any]] = []
    selected_paths: list[Path] = []
    diagnostics: list[str] = []
    for step_name in step_names:
        items: list[dict[str, Any]] = []
        selected_path: Path | None = None
        json_candidates = [
            root / "rubrics" / step_name / "rubrics.json",
            root / "steps" / step_name / "rubrics" / "rubrics.json",
            root / "steps" / step_name / "rubrics" / "rubric.json",
        ]
        for path in json_candidates:
            if not _safe_regular_file(root, path):
                continue
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                diagnostics.append(f"Could not parse {path.relative_to(root)}: {exc}")
                continue
            items = flatten_rubrics(raw)
            if not items and isinstance(raw, dict):
                markdown = raw.get("rubric_markdown")
                if isinstance(markdown, str) and markdown.strip():
                    items = [_step_markdown_rubric(step_name, markdown)]
            if items:
                selected_path = path
                break
            diagnostics.append(f"No rubric criteria were found in {path.relative_to(root)}")

        if not items:
            markdown_candidates = [
                root / "steps" / step_name / "rubrics" / "rubric.md",
                root / "rubrics" / step_name / "rubric.md",
            ]
            for path in markdown_candidates:
                if not _safe_regular_file(root, path):
                    continue
                markdown = path.read_text(encoding="utf-8", errors="replace")
                if markdown.strip():
                    items = [_step_markdown_rubric(step_name, markdown)]
                    selected_path = path
                    break

        if not items or selected_path is None:
            details = "; ".join(diagnostics[-3:]) or "no supported rubric file exists"
            raise TaskAdapterError(f"rubric for declared step {step_name!r} could not be resolved: {details}")

        selected_paths.append(selected_path)
        for item in items:
            original_number = str(item.get("number") or len(combined) + 1)
            original_name = str(item.get("name") or f"criterion_{original_number}")
            raw_source_ids = [str(value) for value in item.get("source_ids") or []]
            source_ids = [step_name] if step_name in raw_source_ids else []
            for value in raw_source_ids:
                source_ids.extend([f"{step_name}:{value}", f"{step_name}/{value}"])
            source_ids.extend(
                [
                    f"{step_name}:{original_number}",
                    f"{step_name}/{original_number}",
                    f"{step_name}:{original_name}",
                ]
            )
            item = dict(item)
            item.update(
                {
                    "number": len(combined) + 1,
                    "name": f"{step_name}/{original_name}",
                    "group": step_name,
                    "criterion": f"Step: {step_name}\n{item['criterion']}",
                    "source_ids": list(dict.fromkeys(source_ids)),
                    "step": step_name,
                }
            )
            combined.append(item)
    return combined, selected_paths, diagnostics


def _step_markdown_rubric(step_name: str, markdown: str) -> dict[str, Any]:
    text = markdown.strip()
    return {
        "number": 1,
        "points": 1.0,
        "criterion": text,
        "name": f"{step_name}_holistic_rubric",
        "group": step_name,
        "predicate": text,
        "source_ids": [step_name],
    }


def _load_shared_rubric_context(root: Path, selected_paths: list[Path]) -> str:
    path = root / "rubrics" / "rubrics.json"
    if path in selected_paths or not _safe_regular_file(root, path):
        return ""
    text = _read_text(path, MAX_TEST_FILE_BYTES).strip()
    return f"===== rubrics/rubrics.json (shared judge policy) =====\n{text}\n" if text else ""


def _collect_test_code(
    root: Path,
    test_dirs: Iterable[Path] | None = None,
) -> tuple[str, list[str]]:
    sections: list[str] = []
    diagnostics: list[str] = []
    total = 0
    seen: set[Path] = set()
    for tests in test_dirs or [root / "tests"]:
        if not tests.is_dir() or tests.is_symlink() or not _is_within(root, tests):
            continue
        for path in _safe_files(tests):
            if path in seen:
                continue
            seen.add(path)
            if path.suffix.lower() not in TEST_SOURCE_SUFFIXES and path.name != "Dockerfile":
                continue
            rel = path.relative_to(root).as_posix()
            try:
                raw = path.read_bytes()
            except OSError as exc:
                diagnostics.append(f"Could not read {rel}: {exc}")
                continue
            if len(raw) > MAX_TEST_FILE_BYTES:
                raw = raw[:MAX_TEST_FILE_BYTES]
                diagnostics.append(f"Review payload truncated {rel} at {MAX_TEST_FILE_BYTES} bytes")
            header = f"\n\n===== {rel} =====\n"
            text = header + raw.decode("utf-8", errors="replace")
            remaining = MAX_COMBINED_TEST_BYTES - total
            if remaining <= 0:
                diagnostics.append("Combined test-code payload was truncated")
                return "".join(sections).lstrip(), diagnostics
            if len(text.encode("utf-8")) > remaining:
                text = text.encode("utf-8")[:remaining].decode("utf-8", errors="ignore")
                diagnostics.append("Combined test-code payload was truncated")
            sections.append(text)
            total += len(text.encode("utf-8"))
    return "".join(sections).lstrip(), diagnostics


def _collect_step_test_shells(root: Path, step_names: list[str]) -> str:
    sections = []
    for step_name in step_names:
        path = root / "steps" / step_name / "tests" / "test.sh"
        if not _safe_regular_file(root, path):
            continue
        sections.append(
            f"===== steps/{step_name}/tests/test.sh =====\n"
            + _read_text(path, MAX_TEST_FILE_BYTES).strip()
        )
    return ("\n\n".join(sections) + "\n") if sections else ""


def remove_ephemeral_source_root(task_dir: str | Path, source_root: str | Path) -> None:
    task = Path(task_dir).resolve()
    root = Path(source_root).resolve()
    if root == Path(root.anchor) or len(root.parts) < 3:
        raise TaskAdapterError(f"refusing to remove unsafe ephemeral source root: {root}")
    if root != task and root not in task.parents:
        raise TaskAdapterError(f"task directory {task} is not inside ephemeral source root {root}")
    shutil.rmtree(root)


def _safe_files(root: Path) -> Iterable[Path]:
    for path in sorted(root.rglob("*")):
        if path.is_symlink() or not path.is_file():
            continue
        if path.name.lower() in AUTO_INSTRUCTION_FILES:
            continue
        rel_parts = path.relative_to(root).parts
        if any(_excluded_component(part) for part in rel_parts):
            continue
        yield path


def _excluded_component(part: str) -> bool:
    lower = part.lower()
    return lower in EXCLUDED_COMPONENTS or lower.startswith("trajectories")


def _declared_step_names(task_toml: dict[str, Any]) -> list[str]:
    raw_steps = task_toml.get("steps")
    if raw_steps is None:
        return []
    if not isinstance(raw_steps, list):
        raise TaskAdapterError("task.toml steps must be an array of tables")
    names = []
    for index, step in enumerate(raw_steps, start=1):
        name = step.get("name") if isinstance(step, dict) else None
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
            raise TaskAdapterError(f"task.toml step {index} has an invalid or missing name")
        if name in names:
            raise TaskAdapterError(f"task.toml declares duplicate step name {name!r}")
        names.append(name)
    return names


def _safe_regular_file(root: Path, path: Path) -> bool:
    if not _is_within(root, path):
        return False
    current = root
    for part in path.relative_to(root).parts:
        current = current / part
        if current.is_symlink():
            return False
    return path.is_file()


def _is_within(root: Path, path: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _read_text(path: Path, limit: int) -> str:
    try:
        return path.read_bytes()[:limit].decode("utf-8", errors="replace")
    except OSError:
        return ""


def _task_name(task_toml: dict[str, Any], fallback: str) -> str:
    task = task_toml.get("task")
    if isinstance(task, dict) and isinstance(task.get("name"), str):
        return task["name"]
    if isinstance(task_toml.get("name"), str):
        return task_toml["name"]
    return fallback


def _task_group(task_toml: dict[str, Any]) -> str:
    group = task_toml.get("group")
    if isinstance(group, str):
        return group
    metadata = task_toml.get("metadata")
    if isinstance(metadata, dict):
        for key in ("group", "category", "task-type"):
            if isinstance(metadata.get(key), str):
                return metadata[key]
    return str(group or "unknown")


def _task_source(task_toml: dict[str, Any]) -> str:
    metadata = task_toml.get("metadata")
    if isinstance(metadata, dict):
        for key in ("source", "category", "subcategory"):
            if isinstance(metadata.get(key), str):
                return metadata[key]
    return _task_group(task_toml)


def _first_text(value: dict[str, Any], *keys: str) -> str:
    for key in keys:
        candidate = value.get(key)
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()
    return ""


def _number(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0

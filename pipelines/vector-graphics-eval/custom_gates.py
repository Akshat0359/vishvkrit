"""Self-contained Vishvkrit pipeline gates."""

from __future__ import annotations

import asyncio
import json
import math
import os
import re
import shutil
import subprocess
import tomllib
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from engine_launcher.engine.context import BuildContext
from engine_launcher.engine.registry import STEP_REGISTRY, register_step


REPO_ROOT = Path(__file__).resolve().parents[2]
CHECK_FORMAT = REPO_ROOT / "check_format.sh"
QUESTION_AUXILIARY = re.compile(
    r"\b(?:does|do|is|are|has|have|can|will|was|were|did|should|could)\b",
    re.IGNORECASE,
)
SNAKE_CASE = re.compile(r"^[a-z][a-z0-9]*(?:_[a-z0-9]+)*$")
BANNED_PHRASING = (" not just ", " instead of ", " rather than ")
GENERIC_RUBRIC_ANCHORS = {
    "angle",
    "animation",
    "appearance",
    "area",
    "background",
    "camera",
    "candidate",
    "color",
    "component",
    "composition",
    "content",
    "detail",
    "direction",
    "duration",
    "effect",
    "element",
    "feature",
    "foreground",
    "frame",
    "framing",
    "geometry",
    "hierarchy",
    "image",
    "layout",
    "lighting",
    "match",
    "motion",
    "object",
    "overall",
    "page",
    "palette",
    "placement",
    "position",
    "quality",
    "reference",
    "render",
    "scale",
    "screen",
    "sequence",
    "shape",
    "similarity",
    "spacing",
    "state",
    "style",
    "surface",
    "text",
    "timing",
    "transition",
    "value",
    "video",
    "visual",
}
TASK_TOML_NAME_RE = re.compile(r"^(\s*)name\s*=.*$")
TASK_TABLE_BLOCK_RE = re.compile(r"(?ms)^(\[task\]\s*\n)(.*?)(?=^\[|\Z)")
TASK_NAME_IN_TABLE_RE = re.compile(r"(?m)^[ \t]*name[ \t]*=.*$")
TRACES_HEADER_RE = re.compile(r"(?m)^\[traces\](?:[ \t]*#.*)?[ \t]*$")
TRACES_TABLE_BLOCK_RE = re.compile(
    r"(?ms)^\[traces\](?:[ \t]*#.*)?[ \t]*\n.*?(?=^\[|\Z)"
)


@register_step("format.repair")
async def format_repair(
    ctx: BuildContext, params: dict[str, Any]
) -> tuple[bool, str | None]:
    previous = ctx.attempt_history[-1] if ctx.attempt_history else None
    if previous is None:
        return True, None
    if previous.get("failed_step") not in {"format.check", "vishvkrit.validate_rubrics"}:
        return True, None
    edit_step = STEP_REGISTRY.get("edit.codex")
    if edit_step is None:
        return False, "edit.codex is not registered"
    return await edit_step(ctx, params)


@register_step("format.check")
async def format_check(
    ctx: BuildContext, _params: dict[str, Any]
) -> tuple[bool, str | None]:
    if not CHECK_FORMAT.is_file():
        return False, f"Vishvkrit checker is missing: {CHECK_FORMAT}"
    process = await asyncio.create_subprocess_exec(
        str(CHECK_FORMAT),
        str(ctx.task_dir),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )
    stdout, _ = await process.communicate()
    output = (stdout or b"").decode(errors="replace").strip()
    if ctx.logger is not None:
        ctx.logger.info(
            "vishvkrit_format_check",
            task_dir=str(ctx.task_dir),
            returncode=process.returncode,
            output=output[-12000:],
        )
    if process.returncode == 0:
        return True, None
    return False, output or "Vishvkrit format checker failed without output"


def _task_toml_section_name(line: str) -> str | None:
    stripped = line.split("#", 1)[0].strip()
    if not stripped.startswith("[") or not stripped.endswith("]"):
        return None
    return stripped.strip("[]").strip()


def _rewrite_task_toml_name(text: str, folder_name: str) -> str:
    wanted = f"harbor/{folder_name}"
    name_line = f"name = {json.dumps(wanted)}"
    lines = text.splitlines()
    final_newline = text.endswith("\n")
    has_task_section = any(
        _task_toml_section_name(line) == "task" for line in lines
    )
    current_section: str | None = None
    task_header_index: int | None = None
    top_insert_index = 0

    for index, line in enumerate(lines):
        section = _task_toml_section_name(line)
        if section is not None:
            current_section = section
            if section == "task":
                task_header_index = index
            continue
        if current_section is None and line.lstrip().startswith("schema_version"):
            top_insert_index = index + 1
        match = TASK_TOML_NAME_RE.match(line)
        if match is None:
            continue
        if current_section == "task":
            lines[index] = f"{match.group(1)}{name_line}"
            return "\n".join(lines) + ("\n" if final_newline else "")
        if current_section is None and not has_task_section:
            lines[index] = f"{match.group(1)}{name_line}"
            return "\n".join(lines) + ("\n" if final_newline else "")

    if task_header_index is not None:
        lines.insert(task_header_index + 1, name_line)
    else:
        lines.insert(top_insert_index, name_line)
    return "\n".join(lines) + "\n"


@register_step("postbuild.normalize_task_toml_name")
async def normalize_task_toml_name(
    ctx: BuildContext, _params: dict[str, Any]
) -> tuple[bool, str | None]:
    task_toml = ctx.task_dir / "task.toml"
    if not task_toml.is_file():
        return False, f"task.toml is missing: {task_toml}"
    original = task_toml.read_text()
    updated = _rewrite_task_toml_name(original, ctx.task_dir.name)
    try:
        tomllib.loads(updated)
    except tomllib.TOMLDecodeError as exc:
        return False, f"normalized task.toml is invalid: {exc}"
    if updated != original:
        task_toml.write_text(updated)
    return True, None


def _sync_task_name(task_dir: Path, task_id: str) -> str | None:
    task_toml = task_dir / "task.toml"
    try:
        original = task_toml.read_text()
        parsed_original = tomllib.loads(original)
    except OSError as exc:
        return f"failed to read task.toml: {exc}"
    except tomllib.TOMLDecodeError as exc:
        return f"task.toml is invalid before identity synchronization: {exc}"
    if not isinstance(parsed_original.get("task"), dict):
        return "task.toml must contain a proper [task] table"

    matches = list(TASK_TABLE_BLOCK_RE.finditer(original))
    if len(matches) != 1:
        return f"task.toml must contain exactly one [task] table; found {len(matches)}"
    table = matches[0]
    desired = f"harbor/{task_id}"
    name_line = f"name = {json.dumps(desired)}"
    body = table.group(2)
    if TASK_NAME_IN_TABLE_RE.search(body):
        body = TASK_NAME_IN_TABLE_RE.sub(name_line, body, count=1)
    else:
        body = name_line + "\n" + body
    updated = original[: table.start()] + table.group(1) + body + original[table.end() :]

    try:
        parsed = tomllib.loads(updated)
    except tomllib.TOMLDecodeError as exc:
        return f"task identity update produced invalid TOML: {exc}"
    if parsed.get("task", {}).get("name") != desired:
        return f"task identity update did not set [task].name to {desired!r}"
    if updated != original:
        task_toml.write_text(updated)
    return None


@register_step("vishvkrit.sync_task_identity")
async def sync_task_identity(
    ctx: BuildContext, _params: dict[str, Any]
) -> tuple[bool, str | None]:
    if ctx.task_dir.name != ctx.task_id:
        return (
            False,
            f"task directory {ctx.task_dir.name!r} does not match "
            f"ctx.task_id {ctx.task_id!r}",
        )
    error = _sync_task_name(Path(ctx.task_dir), ctx.task_id)
    return error is None, error


def _latest_trace(
    entries: list[dict[str, str]], role: str
) -> dict[str, str] | None:
    candidates = [entry for entry in entries if entry.get("role") == role]
    return (
        max(candidates, key=lambda entry: entry.get("started", ""))
        if candidates
        else None
    )


def _expected_solver_trace_count(ctx: BuildContext) -> int:
    if ctx.config is None:
        raise RuntimeError("ctx.config is unset")
    count = sum(
        int(lane.trials) for lane in ctx.config.difficulty.solver_lane
    )
    if count < 1:
        raise RuntimeError("at least one configured solver trace is required")
    return count


def _canonical_trace_entries(ctx: BuildContext) -> list[dict[str, str]]:
    entries = list(ctx.trace_uris)
    unsupported = sorted(
        {
            str(entry.get("role"))
            for entry in entries
            if entry.get("role") not in {"oracle", "nop", "solver"}
        }
    )
    if unsupported:
        raise RuntimeError(f"unsupported trace roles recorded: {unsupported}")

    expected = _expected_solver_trace_count(ctx)
    oracle = _latest_trace(entries, "oracle")
    nop = _latest_trace(entries, "nop")
    solvers = sorted(
        (entry for entry in entries if entry.get("role") == "solver"),
        key=lambda entry: entry.get("started", ""),
    )
    if oracle is None:
        raise RuntimeError("canonical oracle trace is missing")
    if nop is None:
        raise RuntimeError("canonical NOP trace is missing")
    if len(solvers) < expected:
        raise RuntimeError(
            f"canonical solver traces are incomplete: {len(solvers)}/{expected}"
        )
    return [oracle, nop, *solvers[-expected:]]


def _validate_uploaded_trace(ctx: BuildContext, entry: dict[str, str]) -> str:
    if ctx.config is None:
        raise RuntimeError("ctx.config is unset")
    uri = entry.get("uri")
    if not isinstance(uri, str) or not uri or uri.strip() != uri:
        raise RuntimeError("a canonical trace URI is blank or malformed")
    parsed = urlparse(uri)
    trace_config = ctx.config.traces
    expected_root = (
        f"s3://{trace_config.s3_bucket}/"
        f"{trace_config.s3_prefix.rstrip('/')}/{ctx.run_id}/"
    )
    if (
        parsed.scheme != "s3"
        or parsed.netloc != trace_config.s3_bucket
        or not parsed.path.lstrip("/")
        or parsed.params
        or parsed.query
        or parsed.fragment
        or not uri.startswith(expected_root)
    ):
        raise RuntimeError(f"canonical trace URI is malformed or out of scope: {uri!r}")

    uploader = ctx.artifacts
    client = getattr(uploader, "_s3", None)
    if client is None:
        raise RuntimeError(f"cannot confirm S3 upload for canonical trace: {uri}")
    prefix = parsed.path.lstrip("/").rstrip("/") + "/"
    try:
        response = client.list_objects_v2(
            Bucket=parsed.netloc, Prefix=prefix, MaxKeys=1
        )
    except Exception as exc:
        raise RuntimeError(f"failed to confirm canonical trace upload: {uri}: {exc}") from exc
    if not response.get("Contents"):
        raise RuntimeError(f"canonical trace has no uploaded S3 objects: {uri}")
    return uri


def _replace_traces_table(
    original: str, rows: list[tuple[str, str]]
) -> str:
    try:
        tomllib.loads(original)
    except tomllib.TOMLDecodeError as exc:
        raise RuntimeError(f"task.toml is invalid before trace writing: {exc}") from exc

    headers = list(TRACES_HEADER_RE.finditer(original))
    if len(headers) > 1:
        raise RuntimeError("task.toml contains multiple stale [traces] tables")
    if headers:
        block = TRACES_TABLE_BLOCK_RE.search(original)
        if block is None or block.start() != headers[0].start():
            raise RuntimeError("existing stale [traces] table cannot be safely replaced")
        base = original[: block.start()] + original[block.end() :]
        if TRACES_HEADER_RE.search(base):
            raise RuntimeError("existing stale [traces] table cannot be safely replaced")
    else:
        base = original

    block_text = "[traces]\n" + "".join(
        f"{key} = {json.dumps(uri)}\n" for key, uri in rows
    )
    updated = base.rstrip() + "\n\n" + block_text
    try:
        parsed = tomllib.loads(updated)
    except tomllib.TOMLDecodeError as exc:
        raise RuntimeError(f"trace update produced invalid task.toml: {exc}") from exc
    if parsed.get("traces") != dict(rows):
        raise RuntimeError("trace update did not produce the exact canonical mapping")
    return updated


@register_step("inkscape_vector_construction.write_traces")
async def write_traces(
    ctx: BuildContext, _params: dict[str, Any]
) -> tuple[bool, str | None]:
    try:
        canonical = _canonical_trace_entries(ctx)
        uris = [_validate_uploaded_trace(ctx, entry) for entry in canonical]
        if len(set(uris)) != len(uris):
            raise RuntimeError("canonical trace URIs are duplicated")
        rows = [("oracle", uris[0]), ("nop", uris[1])]
        rows.extend(
            (f"agent_{index}", uri)
            for index, uri in enumerate(uris[2:], 1)
        )
        task_toml = Path(ctx.task_dir) / "task.toml"
        original = task_toml.read_text()
        updated = _replace_traces_table(original, rows)
        if updated != original:
            task_toml.write_text(updated)
        ctx.trace_uris[:] = canonical
    except (OSError, RuntimeError) as exc:
        return False, str(exc)
    return True, None


def _validate_grouped_rubrics(
    value: Any, *, min_items: int, max_items_per_group: int
) -> list[str]:
    errors: list[str] = []
    if not isinstance(value, list) or not value:
        return ["rubric root must be a non-empty list of groups"]

    names: set[str] = set()
    group_names: set[str] = set()
    total = 0
    for group_index, group in enumerate(value):
        label = f"group[{group_index}]"
        if not isinstance(group, dict):
            errors.append(f"{label} must be an object")
            continue
        extra = set(group) - {"group", "guidance", "items"}
        if extra:
            errors.append(f"{label} has unsupported keys: {sorted(extra)}")
        group_name = group.get("group")
        if not isinstance(group_name, str) or not group_name.strip():
            errors.append(f"{label}.group must be a non-empty string")
        elif not SNAKE_CASE.fullmatch(group_name):
            errors.append(f"{label}.group must be snake_case")
        elif group_name in group_names:
            errors.append(f"duplicate group name: {group_name}")
        else:
            group_names.add(group_name)
        if "guidance" in group and not isinstance(group["guidance"], str):
            errors.append(f"{label}.guidance must be a string")
        items = group.get("items")
        if not isinstance(items, list) or not items:
            errors.append(f"{label}.items must be a non-empty list")
            continue
        if len(items) > max_items_per_group:
            errors.append(
                f"{label} has {len(items)} items; maximum is {max_items_per_group}"
            )
        total += len(items)
        for item_index, item in enumerate(items):
            item_label = f"{label}.items[{item_index}]"
            if not isinstance(item, dict):
                errors.append(f"{item_label} must be an object")
                continue
            if set(item) != {"name", "predicate", "weight"}:
                errors.append(
                    f"{item_label} keys must be exactly name, predicate, weight"
                )
            name = item.get("name")
            if not isinstance(name, str) or not name.strip():
                errors.append(f"{item_label}.name must be a non-empty string")
            elif not SNAKE_CASE.fullmatch(name):
                errors.append(f"{item_label}.name must be snake_case")
            elif name in names:
                errors.append(f"duplicate rubric item name: {name}")
            else:
                names.add(name)
            predicate = item.get("predicate")
            if not isinstance(predicate, str):
                errors.append(f"{item_label}.predicate must be a string")
            else:
                normalized = f" {predicate.strip().lower()} "
                if (
                    not predicate.strip().endswith("?")
                    or not QUESTION_AUXILIARY.search(predicate.strip()[:120])
                ):
                    errors.append(f"{item_label}.predicate must be a yes/no question")
                if len(predicate) >= 400:
                    errors.append(f"{item_label}.predicate must be under 400 characters")
                if predicate.count(",") > 2:
                    errors.append(f"{item_label}.predicate lists too many alternatives")
                if any(phrase in normalized for phrase in BANNED_PHRASING):
                    errors.append(f"{item_label}.predicate uses banned contrast phrasing")
            weight = item.get("weight")
            if isinstance(weight, bool) or not isinstance(weight, int) or not 1 <= weight <= 5:
                errors.append(f"{item_label}.weight must be an integer from 1 through 5")

    if total < min_items:
        errors.append(f"rubrics contain {total} items; minimum is {min_items}")
    return errors


def _normalize_anchor(value: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", value.casefold()))


def _validate_rubric_specificity(
    value: Any, verifier_config: dict[str, Any], policy: Any
) -> list[str]:
    if not isinstance(policy, dict):
        return []
    errors: list[str] = []
    raw_terms = verifier_config.get("rubric_specificity_terms")
    if not isinstance(raw_terms, list):
        return ["verifier_config rubric_specificity_terms must be a list"]

    terms: list[str] = []
    seen: set[str] = set()
    for index, raw_term in enumerate(raw_terms):
        label = f"rubric_specificity_terms[{index}]"
        if not isinstance(raw_term, str):
            errors.append(f"{label} must be a string")
            continue
        term = _normalize_anchor(raw_term)
        if len(term) < 4:
            errors.append(f"{label} must contain at least four characters")
            continue
        if all(token in GENERIC_RUBRIC_ANCHORS for token in term.split()):
            errors.append(f"{label} is generic and cannot prove task specificity")
            continue
        if term in seen:
            errors.append(f"{label} duplicates another specificity term")
            continue
        seen.add(term)
        terms.append(term)

    min_terms = int(policy.get("min_terms", 12))
    if len(terms) < min_terms:
        errors.append(
            f"rubric_specificity_terms has {len(terms)} valid terms; "
            f"minimum is {min_terms}"
        )

    min_per_item = int(policy.get("min_anchors_per_item", 1))
    min_per_group = int(policy.get("min_distinct_anchors_per_group", 4))
    used: set[str] = set()
    if not isinstance(value, list):
        return errors
    for group_index, group in enumerate(value):
        if not isinstance(group, dict) or not isinstance(group.get("items"), list):
            continue
        group_used: set[str] = set()
        for item_index, item in enumerate(group["items"]):
            if not isinstance(item, dict) or not isinstance(item.get("predicate"), str):
                continue
            predicate = f" {_normalize_anchor(item['predicate'])} "
            matches = {term for term in terms if f" {term} " in predicate}
            if len(matches) < min_per_item:
                errors.append(
                    f"group[{group_index}].items[{item_index}].predicate uses "
                    f"{len(matches)} task-specific anchors; minimum is {min_per_item}"
                )
            group_used.update(matches)
            used.update(matches)
        if len(group_used) < min_per_group:
            errors.append(
                f"group[{group_index}] uses {len(group_used)} distinct "
                f"task-specific anchors; minimum is {min_per_group}"
            )

    min_distinct = int(policy.get("min_distinct_anchors_used", 10))
    if len(used) < min_distinct:
        errors.append(
            f"rubric predicates use {len(used)} distinct task-specific anchors; "
            f"minimum is {min_distinct}"
        )
    return errors


@register_step("vishvkrit.validate_rubrics")
async def validate_rubrics(
    ctx: BuildContext, params: dict[str, Any]
) -> tuple[bool, str | None]:
    tests_path = ctx.task_dir / "tests" / "rubrics.json"
    mirror_path = ctx.task_dir / "rubrics" / "rubrics.json"
    if not tests_path.is_file() or not mirror_path.is_file():
        return False, "tests/rubrics.json and rubrics/rubrics.json are both required"
    if tests_path.read_bytes() != mirror_path.read_bytes():
        return False, "rubric files must be byte-identical"
    try:
        value = json.loads(tests_path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        return False, f"invalid rubric JSON: {exc}"
    errors = _validate_grouped_rubrics(
        value,
        min_items=int(params.get("min_items", 15)),
        max_items_per_group=int(params.get("max_items_per_group", 5)),
    )
    required_prefixes = params.get("required_group_prefixes")
    if required_prefixes:
        actual_groups = [
            group.get("group") for group in value if isinstance(group, dict)
        ]
        for prefix in required_prefixes:
            if prefix not in actual_groups:
                errors.append(f"required base rubric group is missing: {prefix}")
        unsupported = [
            group_name
            for group_name in actual_groups
            if isinstance(group_name, str)
            and not any(
                group_name == prefix or group_name.startswith(f"{prefix}_")
                for prefix in required_prefixes
            )
        ]
        if unsupported:
            errors.append(
                "rubric groups must use an evidence-group prefix; unsupported: "
                + ", ".join(unsupported)
            )

    config_path = ctx.task_dir / "tests" / "verifier_config.json"
    try:
        verifier_config = json.loads(config_path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        errors.append(f"invalid verifier_config.json: {exc}")
    else:
        for key in ("deterministic_weight", "vlm_weight"):
            if key in params and verifier_config.get(key) != float(params[key]):
                errors.append(f"{key} must equal {float(params[key]):.1f}")
        if "scoring_mode" in params:
            expected_mode = str(params["scoring_mode"])
            if verifier_config.get("scoring_mode") != expected_mode:
                errors.append(f"scoring_mode must equal {expected_mode!r}")
        errors.extend(
            _validate_rubric_specificity(
                value, verifier_config, params.get("rubric_specificity")
            )
        )

    task_config_path = ctx.task_dir / "task.toml"
    try:
        task_config = tomllib.loads(task_config_path.read_text())
    except (OSError, tomllib.TOMLDecodeError) as exc:
        errors.append(f"invalid task.toml: {exc}")
    else:
        verifier_env = task_config.get("verifier", {}).get("env", {})
        for key in params.get("required_verifier_env", []):
            expected = f"${{{key}:-}}"
            if verifier_env.get(key) != expected:
                errors.append(
                    f"[verifier.env].{key} must equal {json.dumps(expected)}"
                )
        if (
            params.get("require_internet")
            and task_config.get("environment", {}).get("allow_internet") is not True
        ):
            errors.append("[environment].allow_internet must equal true")
        required_artifact = params.get("required_artifact")
        if isinstance(required_artifact, dict):
            artifacts = task_config.get("artifacts", [])
            if artifacts != [required_artifact]:
                errors.append(
                    "task.toml artifacts must equal exactly ["
                    + json.dumps(required_artifact, sort_keys=True)
                    + "]"
                )

    if errors:
        return False, "\n".join(f"- {error}" for error in errors)
    return True, None


def _svg_complexity(svg_path: Path) -> dict[str, int]:
    try:
        root = ET.parse(svg_path).getroot()
    except (OSError, ET.ParseError):
        return {"vector_elements": 0, "path_commands": 0, "text_elements": 0}
    vector_tags = {
        "path",
        "rect",
        "circle",
        "ellipse",
        "polygon",
        "polyline",
        "line",
        "text",
        "use",
    }
    vector_elements = 0
    path_commands = 0
    text_elements = 0
    for element in root.iter():
        tag = element.tag.rsplit("}", 1)[-1]
        if tag in vector_tags:
            vector_elements += 1
        if tag == "path":
            path_commands += len(
                re.findall(r"[MmZzLlHhVvCcSsQqTtAa]", element.attrib.get("d", ""))
            )
        if tag == "text":
            text_elements += 1
    return {
        "vector_elements": vector_elements,
        "path_commands": path_commands,
        "text_elements": text_elements,
    }


FIXED_TEMPLATE_FILES = (
    "environment/main.Dockerfile",
    "environment/computer-mcp.Dockerfile",
    "environment/computer-mcp/image-setup.sh",
    "environment/computer-mcp/server.py",
    "environment/docker-compose.yaml",
    "solution/solve.sh",
    "tests/test.sh",
    "tests/validators/validate.py",
    "tests/harness/grade.py",
    "tests/harness/artifact_judge.py",
    "tests/harness/openrouter_client.py",
)


@register_step("inkscape_vector_construction.validate_vector_task_scope")
async def validate_vector_task_scope(
    ctx: BuildContext, _params: dict[str, Any]
) -> tuple[bool, str | None]:
    """Validate the GUI-only, exact-target SVG reconstruction contract."""
    task_dir = Path(ctx.task_dir)
    paths = {
        "instruction": task_dir / "instruction.md",
        "task_toml": task_dir / "task.toml",
        "solution": task_dir / "solution" / "output.svg",
        "solve": task_dir / "solution" / "solve.sh",
        "compose": task_dir / "environment" / "docker-compose.yaml",
        "main_dockerfile": task_dir / "environment" / "main.Dockerfile",
        "computer_dockerfile": task_dir / "environment" / "computer-mcp.Dockerfile",
        "computer_server": task_dir / "environment" / "computer-mcp" / "server.py",
        "image_setup": task_dir / "environment" / "computer-mcp" / "image-setup.sh",
        "source_notes": task_dir / "environment" / "SOURCES.md",
        "reference": task_dir / "environment" / "resources" / "data" / "input.png",
        "verifier_reference": task_dir / "tests" / "reference" / "input.png",
        "validator": task_dir / "tests" / "validators" / "validate.py",
        "grade": task_dir / "tests" / "harness" / "grade.py",
        "judge": task_dir / "tests" / "harness" / "artifact_judge.py",
        "test": task_dir / "tests" / "test.sh",
    }
    missing = [label for label, path in paths.items() if not path.is_file()]
    if missing:
        return False, "missing vector task files: " + ", ".join(missing)

    if paths["reference"].is_symlink() or paths["verifier_reference"].is_symlink():
        return False, "reference PNG copies must be regular files, not symlinks"
    try:
        reference_bytes = paths["reference"].read_bytes()
        verifier_reference_bytes = paths["verifier_reference"].read_bytes()
    except OSError as exc:
        return False, f"could not read reference PNG copies: {exc}"
    if reference_bytes != verifier_reference_bytes:
        return False, (
            "environment/resources/data/input.png and "
            "tests/reference/input.png must be byte-identical"
        )

    allowed_rasters = {
        Path("environment/resources/data/input.png"),
        Path("tests/reference/input.png"),
    }
    raster_suffixes = {".avif", ".bmp", ".gif", ".jpeg", ".jpg", ".png", ".webp"}
    for candidate in task_dir.rglob("*"):
        if not candidate.is_file():
            continue
        relative = candidate.relative_to(task_dir)
        if relative in allowed_rasters:
            continue
        if candidate.suffix.casefold() in raster_suffixes:
            return False, f"solver-visible reference copy is forbidden: {relative}"
        try:
            if candidate.stat().st_size == len(reference_bytes):
                if candidate.read_bytes() == reference_bytes:
                    return False, f"solver-visible reference copy is forbidden: {relative}"
        except OSError as exc:
            return False, f"could not inspect task file {relative}: {exc}"

    template_dir = Path(__file__).resolve().parent / "example-task"
    if task_dir.resolve() != template_dir.resolve():
        for relative in FIXED_TEMPLATE_FILES:
            generated = task_dir / relative
            canonical = template_dir / relative
            try:
                matches = generated.read_bytes() == canonical.read_bytes()
            except OSError as exc:
                return False, f"could not compare fixed template file {relative}: {exc}"
            if not matches:
                return False, (
                    "fixed scoring/environment file differs from the pipeline "
                    f"template: {relative}"
                )

    instruction = paths["instruction"].read_text(errors="ignore").casefold()
    instruction_requirements = {
        "Inkscape": "inkscape",
        "computer tool": "computer",
        "visible reference image": "reference image",
        "SVG output path": "/workspace/output.svg",
        "vector reconstruction": "vector",
        "raster-embedding prohibition": "embed",
        "terminal prohibition": "terminal",
        "internet prohibition": "internet",
        "single submitted deliverable": "only",
    }
    absent = [
        label for label, phrase in instruction_requirements.items() if phrase not in instruction
    ]
    if absent:
        return False, "instruction.md is missing guidance for: " + ", ".join(absent)
    if "/workspace/input.png" in instruction:
        return False, "instruction.md must not reveal verifier-only /workspace/input.png"

    try:
        task = tomllib.loads(paths["task_toml"].read_text())
    except (OSError, tomllib.TOMLDecodeError) as exc:
        return False, f"invalid task.toml: {exc}"
    metadata = task.get("metadata")
    if not isinstance(metadata, dict):
        return False, "task.toml must define [metadata]"
    if metadata.get("terminal_policy") != "none":
        return False, '[metadata].terminal_policy must equal "none"'
    if metadata.get("coding_actions") is not False:
        return False, "[metadata].coding_actions must equal false"

    sources = task.get("sources")
    if not isinstance(sources, list) or not sources:
        return False, "task.toml must contain concrete [[sources]] provenance"
    source_text = json.dumps(sources, ensure_ascii=False).casefold()
    if "input.png" not in source_text or "https://" not in source_text:
        return False, "source provenance must cite input.png and a concrete HTTPS item"
    if not any(
        isinstance(source, dict)
        and str(source.get("direct_svg_url", "")).startswith("https://")
        for source in sources
    ):
        return False, "source provenance must include a direct_svg_url"
    if task_dir.name != "example-task" and re.search(
        r"\b(?:logo|wordmark|brand mark|app icon)\b", source_text
    ):
        return False, "this pipeline generates general vector reconstructions, not logo tasks"

    if (task_dir / "environment" / "resources" / "source").exists():
        return False, "the source SVG must not be solver-visible under environment/resources"
    if (task_dir / "data").exists():
        return False, "task-root data/ is forbidden because it is solver-visible"

    compose = paths["compose"].read_text(errors="ignore").casefold()
    for phrase in ("computer-mcp", "/workspace", "/downloads", "block_external_egress", "net_admin"):
        if phrase not in compose:
            return False, f"docker-compose.yaml is missing {phrase}"
    if "network_mode" in compose:
        return False, "docker-compose.yaml must not use network_mode"
    main_service = compose.split("\n  computer-mcp:", 1)[0]
    for phrase in ("resources/data", "/reference-data", "mcp-screenshots"):
        if phrase in main_service:
            return False, (
                "the main service must not expose reference-capable files: "
                f"{phrase}"
            )

    environment = task.get("environment")
    servers = environment.get("mcp_servers") if isinstance(environment, dict) else None
    if not (
        isinstance(servers, list)
        and len(servers) == 1
        and servers[0].get("name") == "computer"
        and servers[0].get("url") == "http://computer-mcp:8000/mcp"
    ):
        return False, "task.toml must expose only the computer-mcp server"

    docker_stack = "\n".join(
        paths[name].read_text(errors="ignore").casefold()
        for name in ("main_dockerfile", "computer_dockerfile", "computer_server")
    )
    for phrase in ("inkscape", "feh", "lpips", "scikit-image", "scipy", "librsvg"):
        if phrase not in docker_stack:
            return False, f"environment is missing required vector verifier component: {phrase}"
    for phrase in ("install_egress_firewall", "iptables", "/tmp/mcp-screenshots"):
        if phrase not in docker_stack:
            return False, f"computer-mcp is missing isolation evidence: {phrase}"

    main_dockerfile = paths["main_dockerfile"].read_text(errors="ignore").casefold()
    for phrase in ("resources/data", "/reference-data", "input.png"):
        if phrase in main_dockerfile:
            return False, (
                "environment/main.Dockerfile must not contain the reference "
                f"raster path: {phrase}"
            )

    computer_dockerfile = paths["computer_dockerfile"].read_text(
        errors="ignore"
    ).casefold()
    for phrase in (
        "copy resources/data/ /mcp/resources/data/",
        "root:referenceviewer",
        "chmod 750",
        "chmod 640",
    ):
        if phrase not in computer_dockerfile:
            return False, (
                "computer-mcp.Dockerfile is missing viewer-only reference "
                f"isolation: {phrase}"
            )

    image_setup = paths["image_setup"].read_text(errors="ignore").casefold()
    for phrase in ("referenceviewer", "0550 /var/lib/reference-viewer"):
        if phrase not in image_setup:
            return False, (
                "computer-mcp/image-setup.sh is missing the private viewer "
                f"identity: {phrase}"
            )

    computer_server = paths["computer_server"].read_text(errors="ignore")
    for phrase in (
        'REFERENCE_VIEWER_TITLE = "Reference Image"',
        'REFERENCE_VIEWER_USER = os.environ.get("REFERENCE_VIEWER_USER", "referenceviewer")',
        'os.environ.get("REFERENCE_VIEWER_HOME", "/var/lib/reference-viewer")',
        '"runuser",',
        "process = start_background(command, cwd=REFERENCE_VIEWER_HOME)",
        "for _ in range(3):",
        "except OSError:",
        "process.poll()",
        "Reference Image viewer did not become visible after 3 attempts",
        "Reference Image viewer disappeared during desktop setup",
    ):
        if phrase not in computer_server:
            return False, f"computer-mcp viewer supervision is missing {phrase}"
    for phrase in (
        'SCREENSHOT_RUNTIME_DIR = Path("/root/.computer-private")',
        "SCREENSHOT_RUNTIME_DIR.mkdir(parents=True, exist_ok=True, mode=0o700)",
        "SCREENSHOT_RUNTIME_DIR.chmod(0o700)",
        "SCREENSHOT_PATH.chmod(0o600)",
        "SCREENSHOT_PATH.unlink(missing_ok=True)",
    ):
        if phrase not in computer_server:
            return False, (
                "computer-mcp transient screenshot isolation is missing "
                f"{phrase}"
            )
    try:
        bootstrap = computer_server.split("def bootstrap_desktop()", 1)[1].split(
            "\ndef screenshot_bytes()", 1
        )[0]
        startup_order = [
            bootstrap.index("start_background(inkscape_command())"),
            bootstrap.index("wait_for_window()"),
            bootstrap.index("close_startup_windows()"),
            bootstrap.index("launch_reference_viewer()"),
            bootstrap.index("position_reference_viewer(reference_window)"),
        ]
    except (IndexError, ValueError):
        return False, "computer-mcp desktop bootstrap is missing required startup steps"
    if startup_order != sorted(startup_order):
        return False, (
            "computer-mcp must launch and position the reference viewer after "
            "Inkscape startup settles"
        )

    validator = paths["validator"].read_text(errors="ignore").casefold()
    for phrase in (
        "weighted_score",
        "rsvg-convert",
        "ssim",
        "lpips_score",
        "edge_iou",
        "chamfer_score",
        "hausdorff_score",
        "color_similarity",
        "rmse_score",
        "output_safe_svg",
        "/logs/artifacts/judge",
    ):
        if phrase not in validator:
            return False, f"deterministic validator is missing {phrase}"

    grade = paths["grade"].read_text(errors="ignore").casefold()
    for phrase in (
        "artifact_judge",
        "deterministic_weight",
        "vlm_weight",
        "required_validity_checks",
        "0.5",
    ):
        if phrase not in grade:
            return False, f"hybrid grader is missing {phrase}"

    test_script = paths["test"].read_text(errors="ignore").casefold()
    for phrase in (
        "cp /tests/reference/input.png /workspace/input.png",
        "trap 'rm -f /workspace/input.png' exit",
        "/tests/harness/grade.py",
    ):
        if phrase not in test_script:
            return False, f"tests/test.sh is missing {phrase}"
    for phrase in ("/reference-data", "/tmp/mcp-screenshots"):
        if phrase in test_script:
            return False, (
                "tests/test.sh must not use an agent-visible reference path: "
                f"{phrase}"
            )

    solve_lines = [
        line.strip()
        for line in paths["solve"].read_text(errors="ignore").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if solve_lines != [
        "set -euo pipefail",
        "mkdir -p /workspace",
        "cp /solution/output.svg /workspace/output.svg",
    ]:
        return False, "solution/solve.sh must only copy the oracle SVG to /workspace"

    if task_dir.name != "example-task":
        complexity = _svg_complexity(paths["solution"])
        if (
            complexity["vector_elements"] < 12
            and complexity["path_commands"] < 90
        ):
            return False, (
                "solution/output.svg is too simple for a general vector "
                f"reconstruction task: {complexity}"
            )

    if getattr(ctx, "logger", None) is not None:
        ctx.logger.info(
            "inkscape_vector_scope_validated",
            complexity=_svg_complexity(paths["solution"]),
        )
    return True, None


@register_step("vishvkrit.cleanup_task")
async def cleanup_task(
    ctx: BuildContext, _params: dict[str, Any]
) -> tuple[bool, str | None]:
    if not ctx.task_dir.is_dir():
        return False, f"task directory is missing: {ctx.task_dir}"
    removed: list[str] = []
    for name in (".build", ".build_tmp", ".builder", "tools"):
        path = ctx.task_dir / name
        if path.is_dir():
            shutil.rmtree(path)
            removed.append(name)
        elif path.exists():
            path.unlink()
            removed.append(name)
    skills = ctx.task_dir / "environment" / "skills"
    if skills.is_dir():
        shutil.rmtree(skills)
        removed.append("environment/skills")
    task_toml = ctx.task_dir / "task.toml"
    try:
        tomllib.loads(task_toml.read_text())
    except (OSError, tomllib.TOMLDecodeError) as exc:
        return False, f"invalid task.toml: {exc}"
    if ctx.logger is not None:
        ctx.logger.info("vishvkrit_cleanup_task", removed=removed)
    return True, None


def _deploy_artifact(ctx: BuildContext, step: str, key: str) -> str:
    result = ctx.step_results.get(step)
    if result is None or not result.artifacts.get(key):
        raise RuntimeError(f"missing {key!r} artifact from {step}")
    return str(result.artifacts[key])


def trial_variance_metrics(ctx: BuildContext) -> dict[str, Any]:
    result = ctx.step_results.get("difficulty.solver_lane")
    if result is None:
        raise RuntimeError("difficulty.solver_lane results are missing")
    raw_trials = result.artifacts.get("trials")
    if not isinstance(raw_trials, list) or not raw_trials:
        raise RuntimeError("difficulty.solver_lane produced no trial records")

    scores: list[float] = []
    for index, trial in enumerate(raw_trials, 1):
        if not isinstance(trial, dict) or trial.get("reward") is None:
            raise RuntimeError(f"solver trial {index} has no valid reward")
        try:
            score = float(trial["reward"])
        except (TypeError, ValueError) as exc:
            raise RuntimeError(f"solver trial {index} has an invalid reward") from exc
        if not math.isfinite(score) or score < 0.0 or score > 1.0:
            raise RuntimeError(f"solver trial {index} reward is outside [0, 1]")
        scores.append(score)

    average = sum(scores) / len(scores)
    maximum = max(scores)
    ratio = maximum / average if average > 0.0 else 0.0
    return {
        "trial_scores": scores,
        "trial_count": len(scores),
        "average_trial_score": average,
        "max_trial_score": maximum,
        "variance_ratio": ratio,
    }


@register_step("inkscape_vector_construction.validate_trial_variance")
async def validate_trial_variance(
    ctx: BuildContext, params: dict[str, Any]
) -> tuple[bool, str | None]:
    try:
        metrics = trial_variance_metrics(ctx)
        minimum_ratio = float(params.get("minimum_ratio", 1.15))
        expected = _expected_solver_trace_count(ctx)
        if metrics["trial_count"] != expected:
            raise RuntimeError(
                f"expected {expected} solver trials, got {metrics['trial_count']}"
            )
        if metrics["average_trial_score"] <= 0.0:
            raise RuntimeError("average trial score must be greater than 0")
        if metrics["variance_ratio"] < minimum_ratio:
            raise RuntimeError(
                f"variance ratio {metrics['variance_ratio']:.3f} is below "
                f"the required minimum {minimum_ratio:.3f}"
            )
    except (RuntimeError, ValueError, TypeError) as exc:
        return False, str(exc)
    return True, None


@register_step("vishvkrit.validation_comment")
async def validation_comment(
    ctx: BuildContext, params: dict[str, Any]
) -> tuple[bool, str | None]:
    try:
        if ctx.credentials is None:
            raise RuntimeError("GitHub credentials are unavailable")
        repo = _deploy_artifact(ctx, "deploy.gh_push", "repo")
        pr_url = _deploy_artifact(ctx, "deploy.open_pr", "pr_url")
        source_pipeline = str(params["source_pipeline"])
        variance = trial_variance_metrics(ctx)
        body = (
            f"Source-Pipeline: {source_pipeline}\n\n"
            "Generated with grouped binary rubrics. The pipeline hard-gates a "
            "minimum of 15 items and byte-identical rubric mirrors.\n\n"
            "Trial variance (max / average):\n"
            f"- scores: {variance['trial_scores']}\n"
            f"- average_trial_score: {variance['average_trial_score']:.6f}\n"
            f"- max_trial_score: {variance['max_trial_score']:.6f}\n"
            f"- variance_ratio: {variance['variance_ratio']:.6f}\n"
            "- required_minimum_ratio: 1.150000"
        )
        env = dict(os.environ)
        env["GH_TOKEN"] = ctx.credentials.github_token
        subprocess.run(
            ["gh", "pr", "comment", pr_url, "--repo", repo, "--body", body],
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )
    except Exception as exc:
        return False, f"validation comment failed: {exc}"
    return True, None

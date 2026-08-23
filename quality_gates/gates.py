from __future__ import annotations

import json
import math
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse

from . import llm_checks
from .llm_checks import LLM_CATEGORIES
from .models import CheckResult
from .scanner import TaskScan, iter_under, path_has_symlink_component
from .task_detect import VALID_GROUPS



REQUIRED_TRACE_KEYS = ("oracle", "nop", "agent_1", "agent_2", "agent_3")
OPTIONAL_TRACE_KEYS = ("agent_4", "agent_5")
AGENT_TRACE_KEYS = ("agent_1", "agent_2", "agent_3", "agent_4", "agent_5")
PR_TASK_CONTAINER_DIRS = {"tasks"}
SOURCE_PIPELINE_RE = re.compile(
    r"^[ \t]*Source-Pipeline[ \t]*:[ \t]*([A-Za-z0-9][A-Za-z0-9_. /-]{0,119})[ \t]*$",
    re.IGNORECASE | re.MULTILINE,
)
ORACLE_REWARD_MIN = 0.85
DEFAULT_AGENT_AVERAGE_MAX = 0.5
RELAXED_AGENT_AVERAGE_MAX = 0.66
RELAXED_SCORE_GROUPS = frozenset({"video-editing", "web-game"})
MAX_TO_AVERAGE_RATIO_MIN = 1.15
MAX_TO_AVERAGE_RATIO_TARGET = 1.3

ALLOWED_TRACE_OUTPUT_PREFIXES = (
    "output/",
    "artifacts/output/",
)

REQUIRED_TRACE_COMMON_FILENAMES = (
    "result.json",
    "reward.txt",
)

OPTIONAL_AGENT_LOG_ALTERNATIVES = (
    "codex.txt",
    "agent/transcript.txt",
    "trial.log",
)

OPTIONAL_SCORE_BREAKDOWN_ALTERNATIVES = (
    "score_breakdown.json",
    "verifier/score_breakdown.json",
    "verifier/score-breakdown.json",
)

OPTIONAL_ARTIFACT_MANIFEST_ALTERNATIVES = (
    "artifact_manifest.json",
    "artifacts/artifact_manifest.json",
)

@dataclass(frozen=True)
class S3Object:
    path: str
    size: int


class S3TraceListError(RuntimeError):
    pass


TraceLister = Callable[[str], list[S3Object]]


@dataclass
class CheckContext:
    scan: TaskScan
    detected_type: str
    policy: str
    llm_enabled: bool = True
    traces_enabled: bool = False
    repo_root: Path | None = None
    pr_context: dict[str, Any] | None = None
    trace_dir: Path | None = None


class Gate:
    id: str
    message: str
    description: str

    def check(self, context: CheckContext) -> dict[str, CheckResult]:
        return {self.id: self._evaluate(context)}

    def _evaluate(self, context: CheckContext) -> CheckResult:
        raise NotImplementedError


class FunctionGate(Gate):
    def __init__(
        self,
        gate_id: str,
        message: str,
        fn: Callable[[CheckContext], tuple[bool, dict[str, Any]]],
        *,
        description: str | None = None,
    ) -> None:
        self.id = gate_id
        self.message = message
        self.fn = fn
        self.description = description or message

    def _evaluate(self, context: CheckContext) -> CheckResult:
        passed, evidence = self.fn(context)
        return CheckResult(self.id, passed, self.message, self.description, evidence)


class LLMGate(Gate):
    def __init__(self) -> None:
        self.id = "llm.format_quality"
        self.message = "LLM format review passes all fuzzy rejection checks"
        self.description = "Source tracking, leftover artifacts, and rubric predicate wording must pass the LLM quality gate. The explicit Vishvkrit group value is checked by deterministic task.toml gates."

    def check(self, context: CheckContext) -> dict[str, CheckResult]:
        try:
            verdict = llm_checks.run_llm_format_review(context.scan)
        except Exception as exc:  # noqa: BLE001 - surface LLM infra failures as failed gates
            error_evidence = {"error": str(exc)[:1000]}
            return {
                meta["id"]: CheckResult(meta["id"], False, meta["message"], meta["description"], error_evidence)
                for meta in LLM_CATEGORIES.values()
            }
        return _llm_results(verdict, LLM_CATEGORIES)


def _llm_results(verdict: dict[str, Any], categories: dict[str, dict[str, str]]) -> dict[str, CheckResult]:
    results: dict[str, CheckResult] = {}
    expected_keys = set(categories)
    missing_keys = sorted(expected_keys - set(verdict))
    for key, meta in categories.items():
        value = verdict.get(key)
        if key in missing_keys:
            evidence = {"missing_from_verdict": True}
            results[meta["id"]] = CheckResult(meta["id"], False, meta["message"], meta["description"], evidence)
            continue
        if not isinstance(value, dict):
            evidence = {"invalid_category_type": type(value).__name__}
            results[meta["id"]] = CheckResult(meta["id"], False, meta["message"], meta["description"], evidence)
            continue
        allowed_value_keys = {"pass", "findings", "recommendation"}
        missing_value_keys = sorted(allowed_value_keys - set(value))
        passed = value.get("pass")
        findings = value.get("findings")
        recommendation = value.get("recommendation")
        if missing_value_keys:
            evidence = {
                "missing_keys": missing_value_keys,
            }
            results[meta["id"]] = CheckResult(meta["id"], False, meta["message"], meta["description"], evidence)
            continue
        if (
            not isinstance(passed, bool)
            or not isinstance(findings, list)
            or not all(isinstance(item, str) for item in findings)
            or not isinstance(recommendation, str)
        ):
            evidence = {
                "invalid_pass_type": type(passed).__name__,
                "invalid_findings_type": type(findings).__name__,
                "invalid_recommendation_type": type(recommendation).__name__,
            }
            results[meta["id"]] = CheckResult(meta["id"], False, meta["message"], meta["description"], evidence)
            continue
        evidence = {
            "findings": findings,
            "recommendation": recommendation,
        }
        results[meta["id"]] = CheckResult(meta["id"], passed, meta["message"], meta["description"], evidence)
    return results


def build_gates(context: CheckContext) -> list[Gate]:
    gates: list[Gate] = [
        FunctionGate("toml.parses", "task.toml parses as TOML", _toml_parses),
        FunctionGate(
            "layout.no_symlinks",
            "task tree contains no symlinks",
            _no_symlinks,
            description="Vishvkrit task packages must not contain symlinks. Symlinks can make the format checker, verifier, or review tooling read files outside the task tree.",
        ),
        FunctionGate("layout.common_paths", "required Vishvkrit task paths exist", _common_paths),
        FunctionGate(
            "task.group.detected",
            "task.toml declares a valid Vishvkrit group",
            _group_detected,
            description="task.toml must explicitly declare the Vishvkrit task group using a top-level group value. Accepted values are: general, video-editing, project-milestone, skills, audio-editing, tutorial, twitter-vibe, web-game.",
        ),
        FunctionGate(
            "layout.project_milestones",
            "project-milestone tasks have complete sequential milestone folders",
            _project_milestones,
            description="For group = \"project-milestone\", task.toml [[steps]] names must match sequential steps/milestone_N folders. Each milestone folder must include instruction.md, tests/test.sh, and solution/solve.sh.",
        ),
        FunctionGate("instruction.length", "instruction files stay within the 8000 character limit", _instruction_length),
        FunctionGate(
            "task.name",
            "task.toml name is present and matches the task folder convention",
            _task_name,
            description="The task.toml task name must be exactly harbor/<task-folder-name>.",
        ),
        FunctionGate(
            "toml.sources",
            "task.toml includes source provenance metadata",
            _sources_metadata,
            description="Every task.toml must include non-empty sources metadata, normally a [[sources]] table. A standalone SOURCES.md is useful documentation but does not satisfy this gate.",
        ),
        FunctionGate("data.visible_subset", "./data must be a content subset of ./environment/resources", _data_subset),
        FunctionGate("solution.present", "golden solution scripts are present", _solution_scripts_present),
        FunctionGate(
            "tests.no_solution_dir",
            "no tests/solution directory exists",
            _no_tests_solution_dir,
            description="The solution must live under ./solution. A tests/solution directory is an outdated layout and is not allowed; reference answers kept alongside tests must sit directly under ./tests, not under ./tests/solution.",
        ),
        FunctionGate("tests.reward_file", "test scripts write /logs/verifier/reward.txt", _tests_write_reward),
        FunctionGate(
            "rubrics.required",
            "Vishvkrit rubric files exist and are valid JSON",
            _rubrics_required,
            description="Every Vishvkrit task must include rubrics/rubrics.json and tests/rubrics.json, and both files must parse as JSON.",
        ),
        FunctionGate(
            "rubrics.mirrored",
            "root and tests rubric files are exact copies",
            _rubrics_mirrored,
            description="rubrics/rubrics.json and tests/rubrics.json must be byte-for-byte identical.",
        ),
        FunctionGate(
            "rubrics.schema",
            "rubrics use Vishvkrit grouped schema",
            _rubrics_schema,
            description="rubrics.json must be a list of groups. Each group may contain only group, optional guidance, and items. Each item may contain only name, predicate, and weight; predicate must be under 350 chars and weight must be a nonzero integer from -25 to 5. The LLM gate checks whether predicates are yes/no questions.",
        ),
    ]
    if context.pr_context is not None:
        gates.extend(
            [
                FunctionGate("pr_format.task_dirs_found", "PR contains one Vishvkrit task directory", _pr_task_dirs_found),
                FunctionGate(
                    "pr_format.single_task_pr",
                    "PR changes one Vishvkrit task directory",
                    _pr_single_task,
                    description="A Vishvkrit task PR should change exactly one task directory under tasks/. Put unrelated task edits in separate PRs.",
                ),
                FunctionGate(
                    "pr_format.task_dirs_have_task_toml",
                    "the discovered task directory has task.toml",
                    _pr_task_dirs_have_toml,
                ),
                FunctionGate(
                    "pr_format.pipeline_declared",
                    "PR description or comment declares the source pipeline",
                    _pr_pipeline_declared,
                    description="The PR description or a comment must contain an exact `Source-Pipeline: <pipeline-name>` line. Conflicting declarations are not allowed.",
                ),
                FunctionGate(
                    "pr_format.changed_files_available",
                    "changed-file diff is available for PR shape checks",
                    _pr_changed_files_available,
                ),
                FunctionGate(
                    "pr_format.changed_files_inside_task",
                    "PR changed files are contained inside the checked task directory",
                    _pr_changed_files_inside_task,
                    description="All changed files must stay inside the checked task directory, except allowed repository docs such as README.md, docs/, or .github/ files.",
                ),
                FunctionGate(
                    "pr_format.no_leftover_changed_files",
                    "PR does not add/change build leftovers",
                    _pr_no_leftover_changed_files,
                    description="Changed files must not include local caches, bytecode, logs, temp files, node_modules, or other build leftovers.",
                ),
            ]
        )
    if context.llm_enabled:
        gates.append(LLMGate())
    if context.traces_enabled:
        gates.extend(
            [
                FunctionGate(
                    "toml.traces",
                    "task.toml includes Vishvkrit S3 trace URLs",
                    _traces_metadata,
                    description="Every task.toml must include [traces] with oracle, nop, and agent_1 through agent_3 URLs. agent_4 and agent_5 are optional extra trials, but agent_5 requires agent_4. Every URL must be unique, point at s3://vishvkrit/, and have a non-empty prefix.",
                ),
                FunctionGate(
                    "trace.s3_structure",
                    "S3 trace bundles use the expected Vishvkrit artifact layout",
                    _s3_trace_structure,
                    description="Every downloaded trace bundle must expose result/reward evidence and verifier evidence. Single-step Oracle and solver outputs must be under root output/ or artifacts/output/. Project-milestone outputs may instead be under steps/<declared-step>/artifacts/output/. Solver bundles may use an explicit missing-delivery marker and must include agent evidence.",
                ),
                FunctionGate(
                    "trace.download_manifest",
                    "Vishvkrit S3 trace manifests match the task.toml URLs and roles",
                    _trace_download_manifest,
                    description="Each declared Vishvkrit trace URL must have one successful S3 download manifest, one downloaded root result.json, and exactly one listed trajectory. Agent manifests must list agent/trajectory.json; oversized trajectories may remain undownloaded when the S3 listing confirms their presence.",
                ),
                FunctionGate(
                    "trace.roles",
                    "trace result.json agent roles match task.toml keys",
                    _trace_roles,
                ),
                FunctionGate(
                    "trace.oracle_nop",
                    f"trace scores include Oracle >= {ORACLE_REWARD_MIN} and NOP = 0",
                    _trace_oracle_nop,
                ),
                FunctionGate(
                    "trace.pass_rate",
                    "declared agent trace scores satisfy group thresholds",
                    _trace_pass_rate,
                ),
            ]
        )
    return gates


def _toml_parses(context: CheckContext) -> tuple[bool, dict[str, Any]]:
    return context.scan.toml_error is None, {"error": context.scan.toml_error}


def _no_symlinks(context: CheckContext) -> tuple[bool, dict[str, Any]]:
    symlinks = sorted(context.scan.rel(path) for path in context.scan.symlinks)
    return not symlinks, {"symlinks": symlinks[:100], "total_symlinks": len(symlinks)}


def _common_paths(context: CheckContext) -> tuple[bool, dict[str, Any]]:
    required_files = ["task.toml"]
    if context.detected_type != "project-milestone":
        required_files.append("instruction.md")
    required_dirs = ["environment"]
    if context.detected_type == "project-milestone":
        required_dirs.append("steps")
    missing = [path for path in required_files + required_dirs if not context.scan.exists(path)]
    not_files = [path for path in required_files if context.scan.exists(path) and not (context.scan.root / path).is_file()]
    not_dirs = [path for path in required_dirs if context.scan.exists(path) and not (context.scan.root / path).is_dir()]
    return not missing and not not_files and not not_dirs, {
        "missing": missing,
        "not_files": not_files,
        "not_dirs": not_dirs,
        "detected_type": context.detected_type,
    }


def _group_detected(context: CheckContext) -> tuple[bool, dict[str, Any]]:
    required = VALID_GROUPS
    return context.detected_type in required, {
        "detected_group": context.detected_type,
        "group": context.scan.toml.get("group") if isinstance(context.scan.toml, dict) else None,
        "required_values": sorted(required),
        "accepted_fields": ["group"],
    }


def _project_milestones(context: CheckContext) -> tuple[bool, dict[str, Any]]:
    if context.detected_type != "project-milestone":
        return True, {"skipped_for_group": context.detected_type}
    milestone_dirs = _milestone_dirs(context.scan)
    indexes = [_milestone_index(path.name) for path in milestone_dirs]
    indexes = [idx for idx in indexes if idx is not None]
    expected = list(range(1, len(indexes) + 1))
    missing_children = []
    for idx in sorted(indexes):
        for child in ["instruction.md", "tests/test.sh", "solution/solve.sh"]:
            rel = f"steps/milestone_{idx}/{child}"
            if not context.scan.exists(rel):
                missing_children.append(rel)
    configured_steps = _configured_step_names(context.scan.toml)
    expected_step_names = [f"milestone_{idx}" for idx in expected]
    steps_missing = not configured_steps
    step_mismatch = bool(configured_steps) and configured_steps != expected_step_names
    passed = (
        bool(indexes)
        and sorted(indexes) == expected
        and not missing_children
        and not steps_missing
        and not step_mismatch
    )
    return passed, {
        "milestones": [path.name for path in milestone_dirs],
        "actual_indexes": sorted(indexes),
        "expected_indexes": expected,
        "missing_children": missing_children,
        "configured_steps": configured_steps,
        "expected_steps": expected_step_names,
        "steps_missing": steps_missing,
        "step_mismatch": step_mismatch,
    }


def _milestone_dirs(scan: TaskScan) -> list[Path]:
    base = scan.root / "steps"
    if not base.is_dir() or path_has_symlink_component(scan.root, base):
        return []
    return [
        path
        for path in sorted(base.iterdir())
        if path.is_dir() and _milestone_index(path.name) is not None and not path_has_symlink_component(scan.root, path)
    ]


def _milestone_index(name: str) -> int | None:
    match = re.fullmatch(r"milestone_(\d+)", name)
    return int(match.group(1)) if match else None


def _configured_step_names(toml: dict[str, Any]) -> list[str]:
    steps = toml.get("steps") if isinstance(toml, dict) else None
    if not isinstance(steps, list):
        return []
    names = []
    for step in steps:
        if isinstance(step, dict) and isinstance(step.get("name"), str):
            names.append(step["name"])
    return names


def _instruction_length(context: CheckContext) -> tuple[bool, dict[str, Any]]:
    too_long = []
    for path in context.scan.instruction_files():
        text = path.read_text(encoding="utf-8", errors="ignore")
        if len(text) > 8000:
            too_long.append({"path": context.scan.rel(path), "chars": len(text)})
    return not too_long, {"too_long": too_long}


def _task_name(context: CheckContext) -> tuple[bool, dict[str, Any]]:
    task = context.scan.toml.get("task", {}) if isinstance(context.scan.toml, dict) else {}
    name = task.get("name") if isinstance(task, dict) else None
    if name is None and isinstance(context.scan.toml, dict):
        name = context.scan.toml.get("name")
    if name is None:
        return False, {"name": name, "expected_task_name": f"harbor/{context.scan.root.name}"}
    folder = context.scan.root.name
    expected = f"harbor/{folder}"
    normalized = _normalized_task_name(name)
    return name == expected, {
        "folder": folder,
        "task_name": name,
        "expected_task_name": expected,
        "normalized_task_name": normalized,
        "has_harbor_prefix": isinstance(name, str) and name.lower().startswith("harbor/"),
    }


def _normalized_task_name(name: Any) -> str:
    normalized = str(name).strip().strip("/")
    if normalized.lower().startswith("harbor/"):
        normalized = normalized[len("harbor/") :]
    return normalized.strip("/")

def _sources_metadata(context: CheckContext) -> tuple[bool, dict[str, Any]]:
    if not isinstance(context.scan.toml, dict):
        return False, {"sources_key_present": False, "sources": None}
    if "sources" not in context.scan.toml:
        return False, {"sources_key_present": False, "sources": None}
    sources = context.scan.toml.get("sources")
    if isinstance(sources, list):
        return bool(sources), {"sources_key_present": True, "source_count": len(sources)}
    if isinstance(sources, dict):
        return bool(sources), {"sources_key_present": True, "source_count": 1}
    if isinstance(sources, str):
        return bool(sources.strip()), {"sources_key_present": True, "source_count": 1 if sources.strip() else 0}
    return False, {"sources_key_present": True, "sources_type": type(sources).__name__}


def _traces_metadata(context: CheckContext) -> tuple[bool, dict[str, Any]]:
    traces = context.scan.toml.get("traces") if isinstance(context.scan.toml, dict) else None
    return _validate_traces_metadata(traces)


def _validate_traces_metadata(traces: Any) -> tuple[bool, dict[str, Any]]:
    required = ["oracle", "nop", "agent_1", "agent_2", "agent_3"]
    optional = ["agent_4", "agent_5"]
    allowed = set(required + optional)
    if not isinstance(traces, dict):
        return False, {"missing_table": True, "required": required, "optional": optional}
    missing = [key for key in required if key not in traces]
    unknown = sorted(str(key) for key in traces if str(key) not in allowed)
    bad_values = []
    canonical_values = []
    for key in required + optional:
        if key not in traces:
            continue
        value = traces.get(key)
        if not isinstance(value, str) or not value.strip():
            bad_values.append({"key": key, "reason": "not_nonempty_string", "value_type": type(value).__name__})
            continue
        canonical, error = _canonical_trace_url(value)
        if error:
            bad_values.append({"key": key, "reason": error, "value": value.strip()})
            continue
        canonical_values.append(canonical)
    if "agent_5" in traces and "agent_4" not in traces:
        bad_values.append({"key": "agent_5", "reason": "agent_5_requires_agent_4"})
    duplicates = sorted({value for value in canonical_values if canonical_values.count(value) > 1})
    passed = not missing and not unknown and not bad_values and not duplicates
    return passed, {
        "required": required,
        "optional": optional,
        "missing": missing,
        "unknown": unknown,
        "bad_values": bad_values,
        "duplicates": duplicates,
    }


def _canonical_trace_url(url: str) -> tuple[str, str | None]:
    stripped = url.strip()
    parsed = urlparse(stripped)
    if parsed.scheme != "s3" or parsed.netloc != "vishvkrit":
        return stripped, "not_mm_vishvkrit_s3_url"
    prefix = parsed.path.lstrip("/").strip("/")
    if not prefix:
        return stripped, "empty_s3_prefix"
    return f"s3://{parsed.netloc}/{prefix}", None


def _s3_trace_structure(context: CheckContext) -> tuple[bool, dict[str, Any]]:
    traces = context.scan.toml.get("traces") if isinstance(context.scan.toml, dict) else None
    if not isinstance(traces, dict):
        return False, {"missing_table": True}
    metadata_passed, metadata = _validate_traces_metadata(traces)
    if not metadata_passed:
        return False, {"trace_metadata_failed": True, **metadata}
    output_prefixes = _trace_output_prefixes(context)
    if context.trace_dir is not None:
        objects_by_key = _downloaded_objects_by_trace_key(context)
        passed, details = validate_s3_trace_structure(
            traces,
            lister=lambda url: objects_by_key.get(_trace_key_for_url(traces, url), []),
            output_prefixes=output_prefixes,
        )
        details["downloaded_artifact_contents"] = True
        return passed, details
    return validate_s3_trace_structure(traces, output_prefixes=output_prefixes)


def _trace_output_prefixes(context: CheckContext) -> tuple[str, ...]:
    prefixes = list(ALLOWED_TRACE_OUTPUT_PREFIXES)
    if context.detected_type == "project-milestone":
        prefixes.extend(
            f"steps/{step_name}/artifacts/output/"
            for step_name in _configured_step_names(context.scan.toml)
        )
    return tuple(prefixes)


def _pr_changed_files(context: CheckContext) -> list[str] | None:
    files = context.pr_context.get("files") if isinstance(context.pr_context, dict) else None
    if not isinstance(files, list) or not all(isinstance(item, str) for item in files):
        return None
    return files


def _pr_task_dirs_found(context: CheckContext) -> tuple[bool, dict[str, Any]]:
    task_dirs = _changed_task_dirs_from_files(_pr_changed_files(context) or [])
    return bool(task_dirs), {"task_dirs": task_dirs}


def _pr_single_task(context: CheckContext) -> tuple[bool, dict[str, Any]]:
    changed_files = _pr_changed_files(context) or []
    changed_task_dirs = _changed_task_dirs_from_files(changed_files)
    return len(changed_task_dirs) == 1, {
        "changed_task_dirs": changed_task_dirs,
        "changed_file_count": len(changed_files),
    }


def _pr_task_dirs_have_toml(context: CheckContext) -> tuple[bool, dict[str, Any]]:
    task_dirs = _changed_task_dirs_from_files(_pr_changed_files(context) or [])
    root = context.repo_root
    missing = [task_dir for task_dir in task_dirs if root is None or not (root / task_dir / "task.toml").is_file()]
    return bool(task_dirs) and not missing, {"task_dirs": task_dirs, "missing": missing}


def _pr_pipeline_declared(context: CheckContext) -> tuple[bool, dict[str, Any]]:
    parts = context.pr_context.get("parts") if isinstance(context.pr_context, dict) else None
    if not isinstance(parts, list):
        return False, {"reason": "PR description/comments could not be read", "declarations": []}
    declarations = []
    for part in parts:
        if not isinstance(part, dict) or not isinstance(part.get("text"), str):
            continue
        source = str(part.get("source") or "unknown")
        for match in SOURCE_PIPELINE_RE.finditer(part["text"]):
            declarations.append({"source": source, "pipeline": match.group(1).strip()})
    pipeline_names = sorted({item["pipeline"] for item in declarations})
    passed = len(pipeline_names) == 1
    return passed, {
        "declarations": declarations[:40],
        "pipeline_names": pipeline_names,
        "reason": None if passed else ("missing_declaration" if not pipeline_names else "conflicting_declarations"),
    }


def _pr_changed_files_available(context: CheckContext) -> tuple[bool, dict[str, Any]]:
    files = _pr_changed_files(context)
    return files is not None, {"changed_file_count": len(files) if files is not None else None}


def _pr_changed_files_inside_task(context: CheckContext) -> tuple[bool, dict[str, Any]]:
    changed_files = _pr_changed_files(context) or []
    task_dirs = _changed_task_dirs_from_files(changed_files)
    outside = [
        path
        for path in changed_files
        if not any(_path_inside(path, task_dir) for task_dir in task_dirs)
        and not _allowed_non_task_pr_file(path)
    ]
    return not outside, {
        "task_dirs": task_dirs,
        "outside": outside[:80],
        "changed_file_count": len(changed_files),
    }


def _pr_no_leftover_changed_files(context: CheckContext) -> tuple[bool, dict[str, Any]]:
    leftovers = [path for path in (_pr_changed_files(context) or []) if _looks_like_leftover(path)]
    return not leftovers, {"leftovers": leftovers[:80]}


def _changed_task_dirs_from_files(files: list[str]) -> list[str]:
    task_dirs: set[str] = set()
    for filename in files:
        path = _normalize_pr_path(filename)
        parts = Path(path).parts
        if not parts:
            continue
        if len(parts) >= 2 and parts[0] in PR_TASK_CONTAINER_DIRS:
            task_dirs.add("/".join(parts[:2]))
    return sorted(task_dirs)


def _path_inside(path: str, directory: str) -> bool:
    normalized = _normalize_pr_path(path)
    directory = _normalize_pr_path(directory)
    if directory in {"", "."}:
        return True
    return normalized == directory or normalized.startswith(directory.rstrip("/") + "/")


def _normalize_pr_path(path: str) -> str:
    return str(path).replace("\\", "/").strip("/")


def _allowed_non_task_pr_file(path: str) -> bool:
    normalized = _normalize_pr_path(path)
    return normalized in {"README.md", "SKILLS.md"} or normalized.startswith(("docs/", ".github/"))


def _looks_like_leftover(path: str) -> bool:
    normalized = _normalize_pr_path(path)
    return bool(
        re.search(
            r"(^|/)(__MACOSX|__pycache__|node_modules|\.pytest_cache|\.mypy_cache|\.DS_Store|\.codex-logs)(/|$)"
            r"|(\.pyc|\.pyo|\.log|\.tmp)$",
            normalized,
        )
    )


def list_s3_prefix(url: str) -> list[S3Object]:
    bucket, prefix = _parse_s3_url(url)
    list_prefix = prefix.rstrip("/")
    if list_prefix:
        list_prefix += "/"

    cmd = [
        "aws",
        "s3api",
        "list-objects-v2",
        "--bucket",
        bucket,
        "--prefix",
        list_prefix,
        "--output",
        "json",
        "--query",
        "Contents[].{Key:Key,Size:Size}",
    ]
    env = os.environ.copy()
    env["AWS_PAGER"] = ""
    timeout = _s3_timeout_seconds()
    try:
        completed = subprocess.run(
            cmd,
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
        )
    except ValueError as exc:
        raise S3TraceListError(f"invalid S3 URL passed to aws CLI for {url}: {exc}") from exc
    except FileNotFoundError as exc:
        raise S3TraceListError("aws CLI is not installed or not on PATH") from exc
    except subprocess.TimeoutExpired as exc:
        raise S3TraceListError(f"timed out listing {url} after {timeout}s") from exc

    if completed.returncode != 0:
        stderr = completed.stderr.strip() or completed.stdout.strip()
        raise S3TraceListError(f"aws s3api list-objects-v2 failed for {url}: {stderr[:1000]}")

    try:
        raw = json.loads(completed.stdout or "[]")
    except json.JSONDecodeError as exc:
        raise S3TraceListError(f"aws returned non-JSON output for {url}: {completed.stdout[:500]}") from exc

    if raw is None:
        raw = []
    if not isinstance(raw, list):
        raise S3TraceListError(f"aws returned unexpected output for {url}: {type(raw).__name__}")

    objects: list[S3Object] = []
    for row in raw:
        if not isinstance(row, dict):
            continue
        key = row.get("Key")
        size = row.get("Size", 0)
        if not isinstance(key, str):
            continue
        rel = _relative_key(key, list_prefix)
        if not rel:
            continue
        try:
            parsed_size = int(size)
        except (TypeError, ValueError):
            parsed_size = 0
        objects.append(S3Object(path=rel, size=parsed_size))
    return objects


def validate_s3_trace_structure(
    traces: dict[str, Any],
    *,
    lister: TraceLister = list_s3_prefix,
    output_prefixes: tuple[str, ...] = ALLOWED_TRACE_OUTPUT_PREFIXES,
) -> tuple[bool, dict[str, Any]]:
    metadata_passed, metadata = _validate_traces_metadata(traces)
    if not metadata_passed:
        return False, {"trace_metadata_failed": True, **metadata}
    expected_keys = [key for key in REQUIRED_TRACE_KEYS + OPTIONAL_TRACE_KEYS if key in traces]

    per_trace: dict[str, dict[str, Any]] = {}
    listing_errors: list[dict[str, str]] = []
    for key in expected_keys:
        url = traces.get(key)
        if not isinstance(url, str) or not url.strip():
            per_trace[key] = {"url": url, "errors": ["trace URL is not a non-empty string"]}
            continue
        canonical_url, _ = _canonical_trace_url(url.strip())
        try:
            objects = lister(canonical_url)
        except S3TraceListError as exc:
            listing_errors.append({"key": key, "url": canonical_url, "error": str(exc)})
            continue
        per_trace[key] = _validate_single_s3_trace(
            key,
            canonical_url,
            objects,
            output_prefixes=output_prefixes,
        )

    failed_trace_errors = {
        key: value["errors"]
        for key, value in per_trace.items()
        if value.get("errors")
    }
    passed = not listing_errors and not failed_trace_errors
    return passed, {
        "checked_keys": expected_keys,
        "listing_errors": listing_errors,
        "trace_errors": failed_trace_errors,
        "summaries": {
            key: {
                "url": value.get("url"),
                "object_count": value.get("object_count"),
                "output_file_count": value.get("output_file_count"),
                "missing_output_evidence": value.get("missing_output_evidence"),
                "evidence_signature": value.get("evidence_signature"),
                "optional_evidence": value.get("optional_evidence"),
            }
            for key, value in per_trace.items()
        },
        "downloaded_artifact_contents": False,
    }


def _validate_single_s3_trace(
    key: str,
    url: str,
    objects: list[S3Object],
    *,
    output_prefixes: tuple[str, ...] = ALLOWED_TRACE_OUTPUT_PREFIXES,
) -> dict[str, Any]:
    paths = {obj.path for obj in objects}
    errors: list[str] = []
    if not paths:
        errors.append("S3 prefix has no objects")

    missing_common = [name for name in REQUIRED_TRACE_COMMON_FILENAMES if not _has_filename(paths, name)]
    if missing_common:
        errors.append("missing required file name(s): " + ", ".join(missing_common))

    if not _has_path_segment(paths, "verifier"):
        errors.append("missing verifier evidence")

    if key in AGENT_TRACE_KEYS and not _has_path_segment(paths, "agent"):
        errors.append("missing agent evidence")

    missing_output_markers = _missing_output_markers(output_prefixes)
    output_files = [
        obj.path
        for obj in objects
        if _is_allowed_output_payload(
            obj.path,
            output_prefixes=output_prefixes,
        )
    ]
    missing_output_evidence = any(
        obj.path in missing_output_markers for obj in objects
    )
    output_location = _output_location_description(output_prefixes)
    if output_files and missing_output_evidence:
        errors.append("trace contains both submitted output and missing-delivery evidence")
    if key == "oracle" and not output_files:
        errors.append(f"missing {output_location} payload")
    if key in AGENT_TRACE_KEYS and not output_files and not missing_output_evidence:
        errors.append(
            f"missing {output_location} payload or explicit missing-delivery evidence"
        )

    return {
        "url": url,
        "object_count": len(paths),
        "output_file_count": len(output_files),
        "missing_output_evidence": missing_output_evidence,
        "evidence_signature": _evidence_signature(
            paths,
            output_prefixes=output_prefixes,
        ),
        "optional_evidence": _optional_evidence(paths),
        "errors": errors,
    }


def _evidence_signature(
    paths: set[str],
    *,
    output_prefixes: tuple[str, ...] = ALLOWED_TRACE_OUTPUT_PREFIXES,
) -> tuple[str, ...]:
    missing_output_markers = _missing_output_markers(output_prefixes)
    signature = []
    if _has_filename(paths, "result.json"):
        signature.append("result.json")
    if _has_filename(paths, "reward.txt"):
        signature.append("reward.txt")
    if _has_path_segment(paths, "verifier"):
        signature.append("verifier")
    if _has_path_segment(paths, "agent"):
        signature.append("agent")
    if any(
        _is_allowed_output_payload(
            path,
            output_prefixes=output_prefixes,
        )
        for path in paths
    ):
        signature.append("output")
    if any(path in missing_output_markers for path in paths):
        signature.append("missing_output")
    return tuple(signature)


def _optional_evidence(paths: set[str]) -> tuple[str, ...]:
    evidence = []
    if _has_any(paths, OPTIONAL_SCORE_BREAKDOWN_ALTERNATIVES):
        evidence.append("score_breakdown")
    if _has_any(paths, OPTIONAL_ARTIFACT_MANIFEST_ALTERNATIVES):
        evidence.append("artifact_manifest")
    if _has_any(paths, OPTIONAL_AGENT_LOG_ALTERNATIVES):
        evidence.append("agent_log")
    return tuple(evidence)


def _has_filename(paths: set[str], filename: str) -> bool:
    return any(path.rsplit("/", 1)[-1] == filename for path in paths)


def _has_path_segment(paths: set[str], segment: str) -> bool:
    return any(segment in path.split("/") for path in paths)


def _is_allowed_output_payload(
    path: str,
    *,
    output_prefixes: tuple[str, ...] = ALLOWED_TRACE_OUTPUT_PREFIXES,
) -> bool:
    return (
        not path.endswith("/")
        and path.startswith(output_prefixes)
        and path not in _missing_output_markers(output_prefixes)
    )


def _missing_output_markers(output_prefixes: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(f"{prefix}missing_output.json" for prefix in output_prefixes)


def _output_location_description(output_prefixes: tuple[str, ...]) -> str:
    if output_prefixes == ALLOWED_TRACE_OUTPUT_PREFIXES:
        return "root output/ or artifacts/output/"
    return "root output/, artifacts/output/, or declared step artifacts/output/"


def _has_any(paths: set[str], candidates: tuple[str, ...]) -> bool:
    return any(path in paths for path in candidates)


def _trace_key_for_url(traces: dict[str, Any], url: str) -> str:
    canonical_url, _ = _canonical_trace_url(url)
    for key, value in traces.items():
        if not isinstance(value, str):
            continue
        canonical_value, error = _canonical_trace_url(value)
        if error is None and canonical_value == canonical_url:
            return str(key)
    return ""


def _downloaded_trace_sources(context: CheckContext) -> list[dict[str, Any]]:
    root = context.trace_dir
    if root is None or not root.is_dir():
        return []
    aggregate_path = root / "trace_sources_manifest.json"
    manifests: list[dict[str, Any]] = []
    if aggregate_path.is_file():
        try:
            aggregate = json.loads(aggregate_path.read_text(encoding="utf-8"))
        except Exception:
            aggregate = {}
        raw_manifests = aggregate.get("manifests") if isinstance(aggregate, dict) else None
        if isinstance(raw_manifests, list):
            manifests = [item if isinstance(item, dict) else {} for item in raw_manifests]
    if not manifests:
        for manifest_path in sorted(root.glob("source-*/trace_download_manifest.json")):
            try:
                value = json.loads(manifest_path.read_text(encoding="utf-8"))
            except Exception as exc:
                value = {"error": f"manifest_unreadable:{type(exc).__name__}"}
            manifests.append(value if isinstance(value, dict) else {})

    sources = []
    for index, manifest in enumerate(manifests, start=1):
        source_root = root / f"source-{index:03d}"
        source = manifest.get("source")
        canonical_source = None
        if isinstance(source, str):
            canonical_source, error = _canonical_trace_url(source)
            if error is not None:
                canonical_source = None
        physical_rels = _physical_trace_file_rels(source_root)
        object_rels = _manifest_rel_list(manifest, "object_rels") or physical_rels
        sources.append(
            {
                "source": source,
                "canonical_source": canonical_source,
                "root": source_root,
                "manifest": manifest,
                "object_rels": object_rels,
                "physical_rels": physical_rels,
            }
        )
    return sources


def _manifest_rel_list(manifest: dict[str, Any], key: str) -> list[str]:
    raw = manifest.get(key) if isinstance(manifest, dict) else None
    if not isinstance(raw, list):
        return []
    rels = []
    seen = set()
    for item in raw:
        rel = _safe_manifest_rel(item)
        if rel and rel not in seen:
            seen.add(rel)
            rels.append(rel)
    return rels


def _safe_manifest_rel(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    raw_parts = value.replace("\\", "/").strip("/").split("/")
    if any(part == ".." for part in raw_parts):
        return None
    parts = [
        part
        for part in raw_parts
        if part and part != "."
    ]
    return "/".join(parts) if parts else None


def _physical_trace_file_rels(source_root: Path) -> list[str]:
    return sorted(
        path.relative_to(source_root).as_posix()
        for path in source_root.rglob("*")
        if path.is_file() and path.name not in {"trace_download_manifest.json", "trace_fetch_error.json"}
    )


def _downloaded_objects_by_trace_key(context: CheckContext) -> dict[str, list[S3Object]]:
    traces = context.scan.toml.get("traces") if isinstance(context.scan.toml, dict) else {}
    if not isinstance(traces, dict):
        return {}
    by_key: dict[str, list[S3Object]] = {}
    for source in _downloaded_trace_sources(context):
        canonical_source = source.get("canonical_source")
        if not canonical_source:
            continue
        key = _trace_key_for_url(traces, canonical_source)
        if key:
            by_key[key] = [S3Object(path=rel, size=0) for rel in source["object_rels"]]
    return by_key


def _trace_download_manifest(context: CheckContext) -> tuple[bool, dict[str, Any]]:
    traces = context.scan.toml.get("traces") if isinstance(context.scan.toml, dict) else None
    if not isinstance(traces, dict):
        return False, {"reason": "missing_traces_table"}
    if context.trace_dir is None:
        return False, {"reason": "missing_trace_dir"}

    declared = {}
    for key in REQUIRED_TRACE_KEYS + OPTIONAL_TRACE_KEYS:
        value = traces.get(key)
        if isinstance(value, str):
            canonical, error = _canonical_trace_url(value)
            if error is None:
                declared[key] = canonical
    sources = _downloaded_trace_sources(context)
    sources_by_url = {item["canonical_source"]: item for item in sources if item.get("canonical_source")}
    missing = [key for key, url in declared.items() if url not in sources_by_url]
    unexpected = sorted(
        item["canonical_source"]
        for item in sources
        if item.get("canonical_source") and item["canonical_source"] not in declared.values()
    )
    invalid = []
    for key, url in declared.items():
        source = sources_by_url.get(url)
        if source is None:
            continue
        manifest = source["manifest"]
        paths = set(source["physical_rels"])
        listed_paths = set(source["object_rels"])
        problems = []
        if manifest.get("error"):
            problems.append("source_download_error")
        if not (source["root"] / "trace_download_manifest.json").is_file():
            problems.append("missing_trace_download_manifest")
        if not isinstance(manifest.get("total_objects"), int) or manifest.get("total_objects", 0) <= 0:
            problems.append("no_s3_objects_found")
        if not isinstance(manifest.get("downloaded_objects"), int) or manifest.get("downloaded_objects", 0) <= 0:
            problems.append("no_trace_objects_downloaded")
        if "result.json" not in paths or not (source["root"] / "result.json").is_file():
            problems.append("missing_downloaded_root_result_json")
        trace_ids = {_trace_id_from_rel(rel) for rel in (listed_paths | paths)}
        if len(trace_ids) != 1:
            problems.append("source_must_point_to_exactly_one_trace")
        if key in AGENT_TRACE_KEYS and not _has_trajectory_json(listed_paths | paths):
            problems.append("missing_agent_trajectory_json")
        if problems:
            invalid.append({"key": key, "url": url, "problems": problems})
    passed = len(sources) == len(declared) and not missing and not unexpected and not invalid
    return passed, {
        "declared_keys": list(declared),
        "source_count": len(sources),
        "missing_sources": missing,
        "unexpected_sources": unexpected,
        "invalid_sources": invalid,
    }


def _trace_id_from_rel(rel: str) -> str:
    first = re.split(r"[/\\]+", rel, maxsplit=1)[0]
    return first if "__" in first else "__root__"


def _has_trajectory_json(paths: set[str]) -> bool:
    return any(Path(path).name == "trajectory.json" for path in paths)


def _trace_result_rows(context: CheckContext) -> list[dict[str, Any]]:
    traces = context.scan.toml.get("traces") if isinstance(context.scan.toml, dict) else {}
    if not isinstance(traces, dict):
        return []
    sources_by_url = {
        item["canonical_source"]: item
        for item in _downloaded_trace_sources(context)
        if item.get("canonical_source")
    }
    rows = []
    for key in REQUIRED_TRACE_KEYS + OPTIONAL_TRACE_KEYS:
        value = traces.get(key)
        if not isinstance(value, str):
            continue
        canonical, error = _canonical_trace_url(value)
        source = sources_by_url.get(canonical) if error is None else None
        row = {
            "key": key,
            "url": canonical if error is None else value,
            "agent_name": None,
            "reward": None,
            "error": None,
            "object_rels": list(source["object_rels"]) if source is not None else [],
        }
        if source is None:
            row["error"] = "missing_downloaded_source"
            rows.append(row)
            continue
        result_path = source["root"] / "result.json"
        try:
            data = json.loads(result_path.read_text(encoding="utf-8"))
        except Exception as exc:
            row["error"] = f"root_result_json_unreadable:{type(exc).__name__}"
            rows.append(row)
            continue
        if not isinstance(data, dict):
            row["error"] = "root_result_json_not_object"
            rows.append(row)
            continue
        agent = data.get("config", {}).get("agent") if isinstance(data.get("config"), dict) else None
        agent_name = agent.get("name") if isinstance(agent, dict) else None
        if not agent_name and isinstance(data.get("agent_info"), dict):
            agent_name = data["agent_info"].get("name")
        if isinstance(agent_name, str) and agent_name.strip():
            row["agent_name"] = agent_name.strip().lower()
        rewards = data.get("verifier_result", {}).get("rewards") if isinstance(data.get("verifier_result"), dict) else None
        reward = rewards.get("reward") if isinstance(rewards, dict) else None
        if isinstance(reward, (int, float)) and not isinstance(reward, bool) and math.isfinite(float(reward)):
            row["reward"] = float(reward)
        rows.append(row)
    return rows


def _trace_roles(context: CheckContext) -> tuple[bool, dict[str, Any]]:
    rows = _trace_result_rows(context)
    output_prefixes = _trace_output_prefixes(context)
    invalid = []
    roles = {}
    for row in rows:
        key = row["key"]
        agent_name = row.get("agent_name")
        paths = set(row.get("object_rels") or [])
        has_oracle_evidence = "agent/oracle.txt" in paths
        has_agent_trajectory = _has_trajectory_json(paths)
        has_output = any(
            _is_allowed_output_payload(
                path,
                output_prefixes=output_prefixes,
            )
            for path in paths
        )
        if agent_name == "oracle" or has_oracle_evidence:
            actual = "oracle"
        elif agent_name in {"nop", "no-op", "noop"}:
            actual = "nop"
        elif agent_name or has_agent_trajectory:
            actual = "agent"
        elif not has_output:
            actual = "nop"
        else:
            actual = None
        expected = "agent" if key in AGENT_TRACE_KEYS else key
        roles[key] = actual
        if row.get("error") or actual != expected:
            invalid.append(
                {
                    "key": key,
                    "expected": expected,
                    "actual": actual,
                    "agent_name": agent_name,
                    "error": row.get("error"),
                }
            )
    return bool(rows) and not invalid, {"invalid": invalid, "roles": roles}


def _trace_oracle_nop(context: CheckContext) -> tuple[bool, dict[str, Any]]:
    rows = {row["key"]: row for row in _trace_result_rows(context)}
    oracle_reward = rows.get("oracle", {}).get("reward")
    nop_reward = rows.get("nop", {}).get("reward")
    passed = (
        oracle_reward is not None
        and oracle_reward >= ORACLE_REWARD_MIN
        and nop_reward is not None
        and nop_reward == 0.0
    )
    return passed, {
        "oracle_reward": oracle_reward,
        "oracle_minimum": ORACLE_REWARD_MIN,
        "nop_reward": nop_reward,
        "nop_expected": 0.0,
    }


def _trace_pass_rate(context: CheckContext) -> tuple[bool, dict[str, Any]]:
    agent_rows = [row for row in _trace_result_rows(context) if row["key"] in AGENT_TRACE_KEYS]
    missing = [row["key"] for row in agent_rows if row.get("reward") is None]
    rewards = [row["reward"] for row in agent_rows if row.get("reward") is not None]
    average = sum(rewards) / len(rewards) if rewards else None
    maximum_average = _agent_average_max(context)
    maximum_reward = max(rewards) if rewards else None
    ratio = maximum_reward / average if average is not None and average > 0 and maximum_reward is not None else None
    ratio_required = context.detected_type not in RELAXED_SCORE_GROUPS
    average_passed = _strictly_below(average, maximum_average)
    ratio_passed = not ratio_required or _strictly_above(ratio, MAX_TO_AVERAGE_RATIO_MIN)
    passed = bool(agent_rows) and not missing and average_passed and ratio_passed
    warnings = []
    if passed and ratio_required and not _strictly_above(ratio, MAX_TO_AVERAGE_RATIO_TARGET):
        warnings.append(
            f"Max/average reward ratio {ratio:.4g} is acceptable, but target is > {MAX_TO_AVERAGE_RATIO_TARGET}."
        )
    return passed, {
        "rewards": {row["key"]: row.get("reward") for row in agent_rows},
        "missing_rewards": missing,
        "average_reward": average,
        "maximum_average": maximum_average,
        "maximum_reward": maximum_reward,
        "max_to_average_ratio": ratio,
        "minimum_max_to_average_ratio": MAX_TO_AVERAGE_RATIO_MIN if ratio_required else None,
        "target_max_to_average_ratio": MAX_TO_AVERAGE_RATIO_TARGET if ratio_required else None,
        "ratio_required": ratio_required,
        "warnings": warnings,
        "comparison": "strictly_less_than",
    }


def _agent_average_max(context: CheckContext) -> float:
    if context.detected_type in RELAXED_SCORE_GROUPS:
        return RELAXED_AGENT_AVERAGE_MAX
    return DEFAULT_AGENT_AVERAGE_MAX


def _strictly_below(value: float | None, threshold: float) -> bool:
    return (
        value is not None
        and value < threshold
        and not math.isclose(value, threshold, rel_tol=1e-9, abs_tol=1e-12)
    )


def _strictly_above(value: float | None, threshold: float) -> bool:
    return (
        value is not None
        and value > threshold
        and not math.isclose(value, threshold, rel_tol=1e-9, abs_tol=1e-12)
    )


def _parse_s3_url(url: str) -> tuple[str, str]:
    canonical_url, error = _canonical_trace_url(url)
    if error:
        raise S3TraceListError(f"invalid S3 URL: {url} ({error})")
    parsed = urlparse(canonical_url)
    prefix = parsed.path.lstrip("/")
    return parsed.netloc, prefix


def _relative_key(key: str, prefix: str) -> str:
    if prefix and key.startswith(prefix):
        return key[len(prefix) :].lstrip("/")
    return key.lstrip("/")


def _s3_timeout_seconds() -> int:
    raw = os.environ.get("FORMAT_CHECK_S3_TIMEOUT_SEC")
    if not raw:
        return 60
    try:
        return max(1, int(raw))
    except ValueError:
        return 60


def _data_subset(context: CheckContext) -> tuple[bool, dict[str, Any]]:
    data_root = context.scan.root / "data"
    resources_root = context.scan.root / "environment/resources"
    if not data_root.exists():
        return True, {"skipped": "no_data_dir"}
    if not data_root.is_dir():
        return False, {"not_dirs": ["data"]}
    if not resources_root.is_dir():
        return False, {"missing_required_dir": "environment/resources", "reason": "data_dir_requires_environment_resources"}
    resource_files = iter_under(context.scan.root, "environment/resources")
    data_files = iter_under(context.scan.root, "data")
    resource_hashes = {}
    for path in resource_files:
        try:
            resource_hashes.setdefault(context.scan.sha256(path), []).append(context.scan.rel(path))
        except OSError:
            continue
    missing = []
    for path in data_files:
        try:
            digest = context.scan.sha256(path)
        except OSError:
            continue
        if digest not in resource_hashes:
            missing.append(context.scan.rel(path))
    return not missing, {"missing_from_assets": missing[:80]}


def _solution_scripts_present(context: CheckContext) -> tuple[bool, dict[str, Any]]:
    if context.detected_type == "project-milestone":
        milestone_dirs = _milestone_dirs(context.scan)
        expected = [f"steps/{path.name}/solution/solve.sh" for path in milestone_dirs]
        missing = [rel for rel in expected if not context.scan.exists(rel)]
        not_files = [rel for rel in expected if context.scan.exists(rel) and not (context.scan.root / rel).is_file()]
        if not expected:
            missing.append("steps/milestone_*/solution/solve.sh")
        return not missing and not not_files, {
            "missing": missing,
            "not_files": not_files,
            "checked": expected,
            "group": context.detected_type,
        }
    path = context.scan.root / "solution/solve.sh"
    missing = [] if path.exists() else ["solution/solve.sh"]
    not_files = ["solution/solve.sh"] if path.exists() and not path.is_file() else []
    return not missing and not not_files, {"missing": missing, "not_files": not_files}


def _no_tests_solution_dir(context: CheckContext) -> tuple[bool, dict[str, Any]]:
    offenders = []
    for path in context.scan.dirs:
        if path.name == "solution" and path.parent.name == "tests":
            offenders.append(context.scan.rel(path))
    return not offenders, {"offending_dirs": offenders}


def _tests_write_reward(context: CheckContext) -> tuple[bool, dict[str, Any]]:
    test_scripts = [path for path in context.scan.files if context.scan.rel(path).endswith("tests/test.sh")]
    missing = []
    for path in test_scripts:
        if not _test_script_writes_reward(context.scan, path):
            missing.append(context.scan.rel(path))
    return bool(test_scripts) and not missing, {
        "checked": [context.scan.rel(path) for path in test_scripts],
        "missing": missing,
    }


def _test_script_writes_reward(scan: TaskScan, path: Path) -> bool:
    rel = scan.rel(path)
    text = scan.text(rel)
    if _text_writes_reward(text):
        return True
    for candidate_rel in _referenced_test_files(text, rel):
        candidate = scan.root / candidate_rel
        if candidate.is_file() and _text_writes_reward(scan.text(candidate_rel)):
            return True
    return False


def _text_writes_reward(text: str) -> bool:
    return "reward.txt" in text and (
        "/logs/verifier" in text
        or "VERIFIER_LOGS" in text
        or "logs /" in text
        or "logs/" in text
    )


def _referenced_test_files(text: str, script_rel: str) -> list[str]:
    refs = []
    for match in re.finditer(r"(?:^|[\s'\"=])((?:/tests/|tests/|\./)?[A-Za-z0-9_./-]+\.(?:py|sh))", text):
        raw = match.group(1).strip("'\"")
        if raw.startswith("/tests/"):
            rel = "tests/" + raw.removeprefix("/tests/")
        elif raw.startswith("tests/"):
            rel = raw
        elif raw.startswith("./"):
            rel = str((Path(script_rel).parent / raw).as_posix())
        else:
            continue
        refs.append(rel)
    return sorted(set(refs))


def _rubrics_required(context: CheckContext) -> tuple[bool, dict[str, Any]]:
    missing = []
    errors = []
    parsed_types = {}
    for rel in ("rubrics/rubrics.json", "tests/rubrics.json"):
        path = context.scan.root / rel
        if not path.is_file():
            missing.append(rel)
            continue
        if path_has_symlink_component(context.scan.root, path):
            errors.append({"path": rel, "error": "file must not be a symlink"})
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            errors.append({"path": rel, "error": str(exc)})
            continue
        parsed_types[rel] = type(data).__name__
    return not missing and not errors, {"missing": missing, "errors": errors, "parsed_types": parsed_types}


def _rubrics_mirrored(context: CheckContext) -> tuple[bool, dict[str, Any]]:
    root_path = context.scan.root / "rubrics/rubrics.json"
    tests_path = context.scan.root / "tests/rubrics.json"
    if not root_path.is_file() or not tests_path.is_file():
        return False, {"missing": [rel for rel, p in [("rubrics/rubrics.json", root_path), ("tests/rubrics.json", tests_path)] if not p.is_file()]}
    symlinks = [
        rel
        for rel, p in [("rubrics/rubrics.json", root_path), ("tests/rubrics.json", tests_path)]
        if path_has_symlink_component(context.scan.root, p)
    ]
    if symlinks:
        return False, {"symlinks": symlinks}
    try:
        root_digest = context.scan.sha256(root_path)
        tests_digest = context.scan.sha256(tests_path)
    except OSError as exc:
        return False, {"error": str(exc)}
    return root_digest == tests_digest, {"root_sha256": root_digest, "tests_sha256": tests_digest}


def _rubrics_schema(context: CheckContext) -> tuple[bool, dict[str, Any]]:
    rel = "rubrics/rubrics.json"
    path = context.scan.root / rel
    if not path.is_file():
        return False, {"missing": [rel]}
    if path_has_symlink_component(context.scan.root, path):
        return False, {"path": rel, "error": "file must not be a symlink"}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return False, {"path": rel, "error": str(exc)}

    errors = []
    item_names = []
    if not isinstance(data, list) or not data:
        errors.append({"path": rel, "reason": "top_level_must_be_nonempty_list", "type": type(data).__name__})
        return False, {"errors": errors}

    allowed_group_keys = {"group", "guidance", "items"}
    allowed_item_keys = {"name", "predicate", "weight"}
    for group_idx, group in enumerate(data):
        if not isinstance(group, dict):
            errors.append({"group_index": group_idx, "reason": "group_must_be_object", "type": type(group).__name__})
            continue
        extra_group_keys = sorted(set(group) - allowed_group_keys)
        if extra_group_keys:
            errors.append({"group_index": group_idx, "reason": "unknown_group_keys", "keys": extra_group_keys})
        if not isinstance(group.get("group"), str) or not group.get("group", "").strip():
            errors.append({"group_index": group_idx, "reason": "missing_nonempty_group"})
        if "guidance" in group and not isinstance(group["guidance"], str):
            errors.append({"group_index": group_idx, "reason": "guidance_must_be_string"})
        items = group.get("items")
        if not isinstance(items, list) or not items:
            errors.append({"group_index": group_idx, "reason": "items_must_be_nonempty_list"})
            continue
        for item_idx, item in enumerate(items):
            location = {"group_index": group_idx, "item_index": item_idx}
            if not isinstance(item, dict):
                errors.append({**location, "reason": "item_must_be_object", "type": type(item).__name__})
                continue
            extra_item_keys = sorted(set(item) - allowed_item_keys)
            if extra_item_keys:
                errors.append({**location, "reason": "unknown_item_keys", "keys": extra_item_keys})
            name = item.get("name")
            predicate = item.get("predicate")
            weight = item.get("weight")
            if not isinstance(name, str) or not name.strip():
                errors.append({**location, "reason": "missing_nonempty_name"})
            else:
                item_names.append(name.strip())
            if not isinstance(predicate, str) or not predicate.strip():
                errors.append({**location, "reason": "missing_nonempty_predicate"})
            elif len(predicate) >= 350:
                errors.append({**location, "reason": "predicate_too_long", "chars": len(predicate), "max_chars": 349})
            if not isinstance(weight, int) or isinstance(weight, bool) or weight == 0 or weight < -25 or weight > 5:
                errors.append({**location, "reason": "weight_must_be_nonzero_integer_minus_25_to_5", "weight": weight})
    duplicate_names = sorted({name for name in item_names if item_names.count(name) > 1})
    if duplicate_names:
        errors.append({"reason": "duplicate_item_names", "names": duplicate_names})
    return not errors, {"errors": errors[:120], "group_count": len(data), "item_count": len(item_names)}


def _walk_toml(value: Any, path: tuple[str, ...] = ()):
    if isinstance(value, dict):
        for key, child in value.items():
            yield from _walk_toml(child, path + (str(key),))
    elif isinstance(value, list):
        for idx, child in enumerate(value):
            yield from _walk_toml(child, path + (str(idx),))
    else:
        yield path, value

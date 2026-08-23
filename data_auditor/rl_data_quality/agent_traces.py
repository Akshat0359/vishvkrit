from __future__ import annotations

import json
import math
import re
import shutil
from pathlib import Path
from typing import Any, Iterable

from .agent_task import normalized_key, rubric_aliases


MAX_METADATA_FILE_BYTES = 2 * 1024 * 1024
MAX_STAGED_TRACE_BYTES = 12 * 1024 * 1024
ROOT_RESULT_PATHS = ("result.json",)
DETAIL_PATHS = (
    "verifier/result.json",
    "verifier/artifact_judge.json",
    "verifier/video_judge.json",
    "verifier/metrics.json",
    "verifier/score_breakdown.json",
    "verifier/score-breakdown.json",
    "verifier/judge_raw.json",
    "verifier/judge.checkpoint.json",
    "score_breakdown.json",
    "score-breakdown.json",
    "verifier/test-stdout.txt",
)
STAGED_METADATA_PATHS = tuple(
    dict.fromkeys(ROOT_RESULT_PATHS + ("reward.txt", "verifier/reward.txt") + DETAIL_PATHS)
)


class TraceAdapterError(RuntimeError):
    pass


def normalize_trace_bundle(task: dict[str, Any], trace_dir: str | Path | None) -> dict[str, Any]:
    if not trace_dir:
        return _empty_summary("No trace metadata directory was provided")
    root = Path(trace_dir).resolve()
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        return _empty_summary("Trace metadata manifest.json is missing")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return _empty_summary(f"Trace metadata manifest.json could not be read: {exc}")

    entries = manifest.get("traces") if isinstance(manifest, dict) else None
    if not isinstance(entries, list):
        return _empty_summary("Trace metadata manifest has no traces list")
    declared_roles = {
        str(value).strip()
        for value in manifest.get("declared_roles", [])
        if isinstance(value, str) and _safe_role(str(value).strip())
    }

    rubrics = task.get("rubrics") if isinstance(task.get("rubrics"), list) else []
    aliases = rubric_aliases(rubrics)
    weights = {str(r.get("number")): _float(r.get("points")) for r in rubrics}
    criteria = {str(r.get("number")): r for r in rubrics}
    expected_task_identities = _task_identities(task)
    traces = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        role = str(entry.get("role") or "").strip()
        directory = str(entry.get("directory") or role).strip()
        if not role or not _safe_role(role) or not _safe_relative(directory):
            continue
        trace_root = (root / directory).resolve()
        if root not in trace_root.parents:
            continue
        normalized = _normalize_one_trace(
            trace_root,
            role,
            entry,
            aliases,
            weights,
            expected_task_identities,
        )
        traces.append(normalized)
        declared_roles.add(role)

    traces.sort(key=lambda item: _role_sort_key(item["role"]))
    agents = [item for item in traces if re.fullmatch(r"agent_[1-5]", item["role"])]
    declared_agent_roles = sorted(
        (role for role in declared_roles if re.fullmatch(r"agent_[1-5]", role)),
        key=_role_sort_key,
    )
    oracle = next((item for item in traces if item["role"] == "oracle"), None)
    nop = next((item for item in traces if item["role"] == "nop"), None)
    diagnostics = list(manifest.get("diagnostics") or []) if isinstance(manifest, dict) else []
    if oracle is None:
        diagnostics.append("Oracle trace metadata was not available")
    elif oracle["reward"] is None:
        diagnostics.append("Oracle overall reward was not available")
    if nop is None:
        diagnostics.append("NOP trace metadata was not available")
    elif nop["reward"] is None:
        diagnostics.append("NOP overall reward was not available")

    rewards_complete = bool(agents) and all(item["reward"] is not None for item in agents)
    if agents and not rewards_complete:
        missing = [item["role"] for item in agents if item["reward"] is None]
        diagnostics.append(
            "Solver reward statistics are partial because no overall reward was found for: "
            + ", ".join(missing)
        )

    common_criteria: set[str] = set()
    if agents and all(item["breakdown_supported"] for item in agents):
        sets = [set(item["per_criterion"]) for item in agents]
        common_criteria = set.intersection(*sets) if sets else set()
    elif agents:
        missing = [item["role"] for item in agents if not item["breakdown_supported"]]
        diagnostics.append(
            "Per-criterion zero-pass analysis is partial because no supported breakdown was "
            f"found for: {', '.join(missing)}"
        )
    else:
        diagnostics.append("No agent_1 through agent_5 trace metadata was available")

    if agents and all(item["breakdown_supported"] for item in agents) and not common_criteria:
        diagnostics.append("Agent traces had no common machine-readable criterion keys")

    expected_criteria = set(criteria)
    missing_common_criteria = expected_criteria - common_criteria
    usable_agent_roles = sorted(
        (
            item["role"]
            for item in agents
            if item["reward"] is not None and item["breakdown_supported"]
        ),
        key=_role_sort_key,
    )
    missing_or_unusable_agent_roles = sorted(
        set(declared_agent_roles) - set(usable_agent_roles),
        key=_role_sort_key,
    )
    if len(declared_agent_roles) < 3:
        diagnostics.append(
            "Trace coverage is partial: task.toml declared "
            f"{len(declared_agent_roles)} solver trace(s); at least 3 are expected"
        )
    if missing_or_unusable_agent_roles:
        diagnostics.append(
            "Trace coverage is partial because these declared solver traces are missing usable "
            "reward or per-criterion metadata: " + ", ".join(missing_or_unusable_agent_roles)
        )
    if missing_common_criteria:
        diagnostics.append(
            "Per-criterion coverage is partial: "
            f"{len(common_criteria)}/{len(expected_criteria)} task criteria were available in every "
            "solver trace; missing criteria: "
            + ", ".join(sorted(missing_common_criteria, key=_criterion_sort_key))
        )

    rollout_rows = []
    for item in agents:
        if item["reward"] is None:
            continue
        rollout_rows.append(
            {
                "task_id": task.get("task_id") or task.get("task_name"),
                "model": item["model"] or "unknown",
                "reward": item["reward"],
                "per_criterion": {
                    key: item["per_criterion"][key]
                    for key in sorted(common_criteria, key=_criterion_sort_key)
                    if key in item["per_criterion"]
                } if rewards_complete else {},
                "role": item["role"],
            }
        )

    for item in traces:
        diagnostics.extend(f"{item['role']}: {message}" for message in item["diagnostics"])

    evidence = {}
    for key in sorted(common_criteria, key=_criterion_sort_key):
        evidence[key] = {
            "rubric": criteria.get(key),
            "trials": [
                {
                    "role": item["role"],
                    "model": item["model"],
                    "score": item["per_criterion"].get(key),
                    "evidence": item["criterion_evidence"].get(key),
                }
                for item in agents
            ],
        }

    health_complete = (
        oracle is not None
        and oracle["reward"] is not None
        and nop is not None
        and nop["reward"] is not None
    )
    agent_coverage_complete = (
        len(declared_agent_roles) >= 3
        and set(declared_agent_roles) == set(usable_agent_roles)
    )
    criterion_coverage_complete = bool(expected_criteria) and not missing_common_criteria
    coverage_complete = agent_coverage_complete and criterion_coverage_complete
    coverage = {
        "status": "complete" if coverage_complete else "partial",
        "minimum_agent_count": 3,
        "declared_agent_roles": declared_agent_roles,
        "available_agent_roles": [item["role"] for item in agents],
        "usable_agent_roles": usable_agent_roles,
        "missing_or_unusable_agent_roles": missing_or_unusable_agent_roles,
        "expected_criteria": sorted(expected_criteria, key=_criterion_sort_key),
        "common_criteria": sorted(common_criteria, key=_criterion_sort_key),
        "missing_common_criteria": sorted(missing_common_criteria, key=_criterion_sort_key),
    }
    return {
        "status": "complete" if coverage_complete and rewards_complete and health_complete else "partial",
        "oracle": _public_trace(oracle),
        "nop": _public_trace(nop),
        "agents": [_public_trace(item) for item in agents],
        "rollout_rows": rollout_rows,
        "common_criteria": sorted(common_criteria, key=_criterion_sort_key),
        "criterion_evidence": evidence,
        "diagnostics": _dedupe(diagnostics),
        "source_count": len(traces),
        "coverage": coverage,
    }


def stage_trace_metadata(trace_dir: str | Path | None, destination: str | Path) -> list[str]:
    if not trace_dir:
        return []
    root = Path(trace_dir).resolve()
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file() or manifest_path.is_symlink():
        return ["Trace metadata could not be staged because manifest.json is missing"]
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return [f"Trace metadata could not be staged: {exc}"]
    entries = manifest.get("traces") if isinstance(manifest, dict) else None
    if not isinstance(entries, list):
        return ["Trace metadata could not be staged because the manifest has no traces list"]

    dest = Path(destination).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    diagnostics: list[str] = []
    staged_entries = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        role = str(entry.get("role") or "").strip()
        directory = str(entry.get("directory") or role).strip()
        if not _safe_role(role) or not _safe_relative(directory):
            continue
        trace_root = (root / directory).resolve()
        if root not in trace_root.parents:
            continue
        declared = {
            str(value)
            for value in entry.get("downloaded_files", [])
            if isinstance(value, str)
        }
        copied = []
        copied_bytes = 0
        for rel in STAGED_METADATA_PATHS:
            if rel not in declared:
                continue
            source = trace_root / rel
            resolved_source = source.resolve()
            if (
                trace_root not in resolved_source.parents
                or not source.is_file()
                or source.is_symlink()
            ):
                continue
            try:
                size = source.stat().st_size
                if size > MAX_METADATA_FILE_BYTES or copied_bytes + size > MAX_STAGED_TRACE_BYTES:
                    diagnostics.append(f"{role}: skipped oversized staged metadata file {rel}")
                    continue
                target = dest / role / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
                copied.append(rel)
                copied_bytes += size
            except OSError as exc:
                diagnostics.append(f"{role}: could not stage {rel}: {exc}")
        staged_entries.append(
            {
                "role": role,
                "downloaded_files": copied,
                "skipped_large_files": [
                    str(value) for value in entry.get("skipped_large_files", []) if value
                ],
                "errors": [str(value) for value in entry.get("errors", []) if value],
            }
        )
    (dest / "manifest.json").write_text(
        json.dumps(
            {
                "version": 1,
                "declared_roles": [
                    str(value).strip()
                    for value in manifest.get("declared_roles", [])
                    if isinstance(value, str) and _safe_role(str(value).strip())
                ],
                "traces": staged_entries,
            },
            ensure_ascii=False,
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    return diagnostics


def _normalize_one_trace(
    trace_root: Path,
    role: str,
    entry: dict[str, Any],
    aliases: dict[str, str],
    weights: dict[str, float],
    expected_task_identities: set[str],
) -> dict[str, Any]:
    diagnostics = [str(value) for value in entry.get("errors", []) if value]
    diagnostics.extend(
        f"Skipped oversized metadata file {value}"
        for value in entry.get("skipped_large_files", [])
        if value
    )
    root_result = _first_json(trace_root, ROOT_RESULT_PATHS, diagnostics)
    model = _extract_model(root_result)
    reported_task_name = _extract_trace_task_name(root_result)
    identity_valid = True
    if reported_task_name:
        reported_identity = _canonical_task_identity(reported_task_name)
        if reported_identity not in expected_task_identities:
            identity_valid = False
            expected = ", ".join(sorted(expected_task_identities)) or "unknown"
            diagnostics.append(
                f"Trace task identity mismatch: expected {expected}, found {reported_task_name}"
            )
    else:
        diagnostics.append("Trace result.json had no task_name; task identity could not be validated")

    root_reward = _validated_reward(_extract_reward(root_result), "result.json", diagnostics)
    text_reward = _validated_reward(
        _read_reward_text(trace_root),
        "verifier/reward.txt or reward.txt",
        diagnostics,
    )
    reward = root_reward if root_reward is not None else text_reward
    if (
        root_reward is not None
        and text_reward is not None
        and not math.isclose(root_reward, text_reward, rel_tol=1e-9, abs_tol=1e-6)
    ):
        diagnostics.append(
            "Overall reward disagreement between result.json "
            f"({root_reward}) and reward.txt ({text_reward})"
        )
        reward = None
    if not identity_valid:
        reward = None

    details: list[tuple[str, Any]] = []
    for rel in DETAIL_PATHS:
        path = trace_root / rel
        data = _read_structured(path, diagnostics)
        if data is not None:
            details.append((rel, data))
    if model is None:
        for _, data in details:
            model = _extract_model(data)
            if model:
                break

    per_criterion: dict[str, float] = {}
    criterion_evidence: dict[str, dict[str, Any]] = {}
    unmatched: set[str] = set()
    if identity_valid:
        for rel, data in details:
            _extract_breakdowns(
                data,
                rel,
                aliases,
                weights,
                per_criterion,
                criterion_evidence,
                unmatched,
            )
    if unmatched:
        sample = ", ".join(sorted(unmatched)[:8])
        suffix = "..." if len(unmatched) > 8 else ""
        diagnostics.append(f"Ignored unmapped trace criterion keys: {sample}{suffix}")
    if reward is None:
        diagnostics.append("Overall reward was not found in approved metadata files")
    if not per_criterion and role.startswith("agent_"):
        diagnostics.append("No supported machine-readable per-criterion breakdown was found")

    return {
        "role": role,
        "source": str(entry.get("source") or ""),
        "model": model,
        "reward": reward,
        "identity_valid": identity_valid,
        "per_criterion": per_criterion,
        "criterion_evidence": criterion_evidence,
        "breakdown_supported": bool(per_criterion),
        "downloaded_files": sorted(str(item) for item in entry.get("downloaded_files", [])),
        "diagnostics": _dedupe(diagnostics),
    }


def _extract_breakdowns(
    data: Any,
    source_file: str,
    aliases: dict[str, str],
    weights: dict[str, float],
    out: dict[str, float],
    evidence_out: dict[str, dict[str, Any]],
    unmatched: set[str],
) -> None:
    for items in _find_lists(data, {"rubric_scores", "details"}):
        for item in items:
            if not isinstance(item, dict):
                continue
            key_value = _first_value(item, "rubric_number", "criterion_key", "number", "name", "predicate")
            key = _map_criterion(key_value, aliases)
            if not key:
                if key_value:
                    unmatched.add(str(key_value))
                continue
            score = _item_success(item, weights.get(key))
            if score is None or key in out:
                continue
            out[key] = score
            evidence_out[key] = _criterion_evidence(item, source_file)

    for rubric_map in _find_dicts(data, {"rubrics"}):
        for raw_key, item in rubric_map.items():
            if not isinstance(item, dict):
                continue
            key = _map_criterion(raw_key, aliases) or _map_criterion(
                _first_value(item, "rubric_number", "number", "name", "predicate"), aliases
            )
            if not key:
                unmatched.add(str(raw_key))
                continue
            score = _item_success(item, weights.get(key))
            if score is None or key in out:
                continue
            out[key] = score
            evidence_out[key] = _criterion_evidence(item, source_file)

    for criterion_map in _find_dicts(data, {"per_criterion"}):
        for raw_key, raw_score in criterion_map.items():
            key = _map_criterion(raw_key, aliases)
            if not key:
                unmatched.add(str(raw_key))
                continue
            if weights.get(key, 0) < 0:
                continue
            score = _score_value(raw_score)
            if score is None or key in out:
                continue
            out[key] = score
            evidence_out[key] = {
                "source_file": source_file,
                "reported_value": _bounded(raw_score),
            }

    for score_map in _find_dicts(data, {"scores"}):
        for raw_key, raw_score in score_map.items():
            key = _map_criterion(raw_key, aliases)
            if not key or key in out or weights.get(key, 0) < 0:
                continue
            score = _score_value(raw_score)
            if score is None:
                continue
            out[key] = score
            evidence_out[key] = {
                "source_file": source_file,
                "reported_value": _bounded(raw_score),
            }


def _item_success(item: dict[str, Any], configured_weight: float | None) -> float | None:
    weight = _float(item.get("weight"))
    if weight is None:
        weight = configured_weight
    negative = weight is not None and weight < 0

    triggered = item.get("triggered")
    if isinstance(triggered, bool):
        return 0.0 if triggered else 1.0

    passed = item.get("passed")
    if isinstance(passed, bool):
        if negative:
            return 0.0 if passed else 1.0
        return 1.0 if passed else 0.0

    if negative:
        applied = _float(item.get("applied_weight"))
        if applied is not None:
            return 0.0 if applied < 0 else 1.0
        return None

    for key in ("score", "value", "awarded", "points_awarded"):
        if key not in item:
            continue
        raw = _float(item.get(key))
        if raw is None:
            continue
        if key in {"awarded", "points_awarded"} and weight and weight > 0:
            return _clamp(raw / weight)
        return _clamp(raw)
    return None


def _criterion_evidence(item: dict[str, Any], source_file: str) -> dict[str, Any]:
    result: dict[str, Any] = {"source_file": source_file}
    for key in ("name", "predicate", "evidence", "reason", "reasons", "scoring_role"):
        if key in item and item[key] not in (None, "", []):
            result[key] = _bounded(item[key])
    return result


def _first_json(root: Path, rels: Iterable[str], diagnostics: list[str]) -> Any:
    for rel in rels:
        value = _read_structured(root / rel, diagnostics)
        if value is not None:
            return value
    return None


def _read_structured(path: Path, diagnostics: list[str]) -> Any:
    if not path.is_file() or path.is_symlink():
        return None
    try:
        size = path.stat().st_size
        if size > MAX_METADATA_FILE_BYTES:
            diagnostics.append(f"Skipped oversized metadata file {path.name} ({size} bytes)")
            return None
        text = path.read_text(encoding="utf-8", errors="replace").lstrip()
    except OSError as exc:
        diagnostics.append(f"Could not read {path.name}: {exc}")
        return None
    if not text:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        try:
            value, _ = json.JSONDecoder().raw_decode(text)
            return value
        except json.JSONDecodeError:
            return None


def _extract_reward(data: Any) -> float | None:
    if not isinstance(data, dict):
        return None
    paths = (
        ("verifier_result", "rewards", "reward"),
        ("verifier_result", "reward"),
        ("rewards", "reward"),
        ("reward",),
        ("total_reward",),
    )
    for path in paths:
        value: Any = data
        for key in path:
            if not isinstance(value, dict) or key not in value:
                value = None
                break
            value = value[key]
        number = _float(value)
        if number is not None and math.isfinite(number):
            return number
    return None


def _validated_reward(
    value: float | None,
    source: str,
    diagnostics: list[str],
) -> float | None:
    if value is None:
        return None
    if not 0.0 <= value <= 1.0:
        diagnostics.append(f"Ignored out-of-range overall reward from {source}: {value}")
        return None
    return value


def _extract_trace_task_name(data: Any) -> str | None:
    if not isinstance(data, dict):
        return None
    value = data.get("task_name")
    return value.strip() if isinstance(value, str) and value.strip() else None


def _task_identities(task: dict[str, Any]) -> set[str]:
    return {
        identity
        for value in (task.get("task_id"), task.get("task_name"))
        if (identity := _canonical_task_identity(value))
    }


def _canonical_task_identity(value: Any) -> str:
    text = str(value or "").strip().strip("/")
    if text.lower().startswith("harbor/"):
        text = text.split("/", 1)[1]
    return text.lower()


def _extract_model(data: Any) -> str | None:
    if not isinstance(data, dict):
        return None
    paths = (
        ("agent_info", "model_info", "name"),
        ("config", "agent", "model_name"),
        ("judge_configuration", "model"),
        ("model",),
    )
    for path in paths:
        value: Any = data
        for key in path:
            if not isinstance(value, dict) or key not in value:
                value = None
                break
            value = value[key]
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _read_reward_text(root: Path) -> float | None:
    for rel in ("verifier/reward.txt", "reward.txt"):
        path = root / rel
        if not path.is_file() or path.is_symlink():
            continue
        try:
            match = re.search(r"[-+]?\d+(?:\.\d+)?", path.read_text(encoding="utf-8"))
        except OSError:
            continue
        if match:
            return _float(match.group(0))
    return None


def _find_lists(value: Any, names: set[str], depth: int = 0) -> Iterable[list[Any]]:
    if depth > 8:
        return
    if isinstance(value, dict):
        for key, child in value.items():
            if key in names and isinstance(child, list):
                yield child
            yield from _find_lists(child, names, depth + 1)
    elif isinstance(value, list):
        for child in value:
            yield from _find_lists(child, names, depth + 1)


def _find_dicts(value: Any, names: set[str], depth: int = 0) -> Iterable[dict[str, Any]]:
    if depth > 8:
        return
    if isinstance(value, dict):
        for key, child in value.items():
            if key in names and isinstance(child, dict):
                yield child
            yield from _find_dicts(child, names, depth + 1)
    elif isinstance(value, list):
        for child in value:
            yield from _find_dicts(child, names, depth + 1)


def _map_criterion(value: Any, aliases: dict[str, str]) -> str | None:
    key = normalized_key(value)
    if not key:
        return None
    if key in aliases:
        return aliases[key]
    if key.startswith("r") and key[1:].isdigit() and key[1:] in aliases:
        return aliases[key[1:]]
    return None


def _score_value(value: Any) -> float | None:
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return _clamp(float(value))
    if isinstance(value, str):
        match = re.fullmatch(r"\s*([-+]?\d+(?:\.\d+)?)\s*/\s*([-+]?\d+(?:\.\d+)?)\s*", value)
        if match:
            numerator = float(match.group(1))
            denominator = float(match.group(2))
            return _clamp(numerator / denominator) if denominator else None
        return _clamp(float(value)) if re.fullmatch(r"\s*[-+]?\d+(?:\.\d+)?\s*", value) else None
    if isinstance(value, dict):
        return _item_success(value, None)
    return None


def _public_trace(item: dict[str, Any] | None) -> dict[str, Any] | None:
    if item is None:
        return None
    return {
        "role": item["role"],
        "source": item["source"],
        "model": item["model"],
        "reward": item["reward"],
        "identity_valid": item["identity_valid"],
        "breakdown_supported": item["breakdown_supported"],
        "criterion_count": len(item["per_criterion"]),
        "downloaded_files": item["downloaded_files"],
        "diagnostics": item["diagnostics"],
    }


def _empty_summary(message: str) -> dict[str, Any]:
    return {
        "status": "partial",
        "oracle": None,
        "nop": None,
        "agents": [],
        "rollout_rows": [],
        "common_criteria": [],
        "criterion_evidence": {},
        "diagnostics": [message],
        "source_count": 0,
        "coverage": {
            "status": "partial",
            "minimum_agent_count": 3,
            "declared_agent_roles": [],
            "available_agent_roles": [],
            "usable_agent_roles": [],
            "missing_or_unusable_agent_roles": [],
            "expected_criteria": [],
            "common_criteria": [],
            "missing_common_criteria": [],
        },
    }


def _first_value(item: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        if item.get(key) not in (None, ""):
            return item[key]
    return None


def _float(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, value))


def _bounded(value: Any, limit: int = 2000) -> Any:
    if isinstance(value, str):
        return value[:limit] + ("..." if len(value) > limit else "")
    if isinstance(value, list):
        return [_bounded(item, limit=500) for item in value[:10]]
    if isinstance(value, dict):
        return {str(key): _bounded(child, limit=500) for key, child in list(value.items())[:20]}
    return value


def _safe_role(role: str) -> bool:
    return role in {"oracle", "nop", "agent_1", "agent_2", "agent_3", "agent_4", "agent_5"}


def _safe_relative(value: str) -> bool:
    path = Path(value)
    return bool(value) and not path.is_absolute() and ".." not in path.parts


def _role_sort_key(role: str) -> tuple[int, str]:
    if role == "oracle":
        return (0, role)
    if role == "nop":
        return (1, role)
    return (2, role)


def _criterion_sort_key(value: str) -> tuple[int, str]:
    return (int(value), value) if value.isdigit() else (10**9, value)


def _dedupe(values: Iterable[Any]) -> list[str]:
    out = []
    seen = set()
    for value in values:
        text = str(value).strip()
        if not text or text in seen:
            continue
        seen.add(text)
        out.append(text)
    return out

from __future__ import annotations

import concurrent.futures
import datetime as dt
import hashlib
import json
import math
import re
import threading
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

from .io_utils import atomic_write_json, read_json
from .media import prepare_manifest_media
from .models import (
    GROUP_GUIDANCE,
    GROUP_ORDER,
    ROLE_HOLDOUT,
    ROLE_ORACLE,
    ROLE_TRAINING,
    Candidate,
    RunConfig,
    TaskManifest,
    VideoSpec,
)
from .openrouter import OpenRouterClient


DESIGN_PROXY_TARGET_MB = 4.0
DESIGN_PROXY_MAX_MB = 5.0
DESIGN_PROXY_MAX_WIDTH = 854
DESIGN_PROXY_MAX_HEIGHT = 480


COMMON_SIMILARITY_WORDS = {
    "a",
    "an",
    "and",
    "any",
    "are",
    "at",
    "be",
    "by",
    "do",
    "does",
    "edit",
    "edited",
    "for",
    "from",
    "has",
    "have",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "their",
    "through",
    "to",
    "video",
    "when",
    "with",
}


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def calibration_solver_videos(
    manifest: TaskManifest,
    _config: RunConfig,
) -> tuple[VideoSpec, ...]:
    return manifest.by_role(ROLE_TRAINING)


def evaluation_solver_videos(
    manifest: TaskManifest,
    _config: RunConfig,
) -> tuple[VideoSpec, ...]:
    return manifest.by_role(ROLE_HOLDOUT)


class EventLogger:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def log(self, message: str, **details: Any) -> None:
        record: dict[str, Any] = {"at": utc_now(), "message": message}
        if details:
            record["details"] = details
        print(f"[{dt.datetime.now().strftime('%H:%M:%S')}] {message}", flush=True)
        line = json.dumps(record, sort_keys=True)
        with self._lock:
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")


def normalized_predicate(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def candidate_selection_safety(
    predicate: str,
    instruction: str,
) -> tuple[bool, str | None]:
    normalized = normalized_predicate(predicate)
    mechanical_phrases = (
        "total duration",
        "aspect ratio",
        "resolution",
        "file format",
        "video codec",
    )
    for phrase in mechanical_phrases:
        if phrase in normalized:
            return False, f"mechanical compliance check: {phrase}"

    instruction_normalized = normalized_predicate(instruction)
    quoted_details = re.findall(
        r"[\"'\u2018\u2019]([^\"'\u2018\u2019]{2,})[\"'\u2018\u2019]",
        predicate,
    )
    for detail in quoted_details:
        normalized_detail = normalized_predicate(detail)
        if normalized_detail and normalized_detail not in instruction_normalized:
            return False, f"unrequested quoted detail: {detail}"
    return True, None


VISUAL_CONTRACT_TYPES = {
    "instruction_outcome",
    "general_visual_craft",
    "instruction_explicit_detail",
}
VISUAL_EVIDENCE_SCOPES = {
    "single_moment_explicit_requirement",
    "multi_moment",
    "whole_edit",
}


def visual_candidate_contract_safety(
    candidate: Candidate,
    instruction: str,
) -> tuple[bool, str | None]:
    if (
        candidate.polarity != "positive"
        or candidate.group != "visual_source_content"
    ):
        return True, None

    if candidate.contract_type not in VISUAL_CONTRACT_TYPES:
        return False, "missing or invalid visual contract type"
    if candidate.evidence_scope not in VISUAL_EVIDENCE_SCOPES:
        return False, "missing or invalid visual evidence scope"
    if (
        candidate.evidence_scope == "single_moment_explicit_requirement"
        and candidate.contract_type != "instruction_explicit_detail"
    ):
        return False, (
            "single-moment visual criteria are allowed only for explicit "
            "instruction requirements"
        )

    anchor = (candidate.instruction_anchor or "").strip()
    normalized_anchor = normalized_predicate(anchor)
    normalized_instruction = normalized_predicate(instruction)
    if len(normalized_anchor.split()) < 3:
        return False, "visual instruction anchor must contain at least three words"
    if normalized_anchor not in normalized_instruction:
        return False, "visual instruction anchor is not present in the visible instruction"

    approaches = [
        normalized_predicate(item)
        for item in candidate.alternative_valid_approaches
        if normalized_predicate(item)
    ]
    if len(approaches) != 2 or len(set(approaches)) != 2:
        return False, "visual criterion must document two distinct valid approaches"

    unsupported_numbers = sorted(
        set(re.findall(r"\b\d+(?:\.\d+)?\b", candidate.predicate))
        - set(re.findall(r"\b\d+(?:\.\d+)?\b", instruction))
    )
    if unsupported_numbers:
        return False, (
            "visual criterion adds numeric oracle detail absent from instruction: "
            + ", ".join(unsupported_numbers)
        )
    return True, None


def canonical_similarity_token(token: str) -> str:
    if len(token) > 5 and token.endswith("ing"):
        token = token[:-3]
    elif len(token) > 4 and token.endswith("ed"):
        token = token[:-2]
    elif len(token) > 4 and token.endswith("ies"):
        token = token[:-3] + "y"
    elif len(token) > 3 and token.endswith("s"):
        token = token[:-1]
    return token


def similarity_tokens(text: str) -> set[str]:
    return {
        canonical_similarity_token(token)
        for token in re.findall(r"[a-z0-9]+", text.lower())
        if token not in COMMON_SIMILARITY_WORDS and len(token) > 1
    }


def jaccard_similarity(left: str, right: str) -> float:
    left_tokens = similarity_tokens(left)
    right_tokens = similarity_tokens(right)
    if not left_tokens or not right_tokens:
        return 1.0 if normalized_predicate(left) == normalized_predicate(right) else 0.0
    return len(left_tokens & right_tokens) / len(left_tokens | right_tokens)


def ensure_question(text: str) -> str:
    text = " ".join(text.strip().split())
    if not text:
        raise ValueError("Predicate is empty")
    return text if text.endswith("?") else text.rstrip(".") + "?"


def chunks(items: list[Candidate], size: int) -> list[list[Candidate]]:
    return [items[index : index + size] for index in range(0, len(items), size)]


def response_items(payload: dict[str, Any], key: str) -> list[Any]:
    items = payload.get(key)
    if items is None and key != "candidates":
        items = payload.get("candidates")
    if not isinstance(items, list):
        raise ValueError(f"Response requires a {key!r} list")
    return items


def validated_model_call(
    client: OpenRouterClient,
    *,
    action: str,
    prompt: str,
    video_paths: list[Path],
    temperature: float,
    max_tokens: int,
    validator: Callable[[dict[str, Any]], Any],
    response_format: dict[str, Any] | None = None,
    structured_attempts: int = 3,
) -> tuple[Any, list[dict[str, Any]]]:
    errors: list[str] = []
    metadata: list[dict[str, Any]] = []
    current_prompt = prompt
    for structured_attempt in range(1, structured_attempts + 1):
        payload, response_meta = client.chat_json(
            action=action,
            prompt=current_prompt,
            video_paths=video_paths,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format=response_format,
        )
        response_meta["structured_attempt"] = structured_attempt
        metadata.append(response_meta)
        try:
            return validator(payload), metadata
        except (KeyError, TypeError, ValueError) as exc:
            errors.append(f"{type(exc).__name__}: {exc}")
            current_prompt = (
                prompt
                + "\n\nYour previous response violated the required schema: "
                + errors[-1]
                + "\nReturn a corrected JSON object only."
            )
    raise RuntimeError(f"{action} returned invalid structured output: {errors}")


def strict_response_format(name: str, schema: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "json_schema",
        "json_schema": {
            "name": name,
            "strict": True,
            "schema": schema,
        },
    }


def positive_candidates_response_format(
    group: str, count: int
) -> dict[str, Any]:
    properties: dict[str, Any] = {
        "predicate": {
            "type": "string",
            "minLength": 2,
            "maxLength": 349,
            "pattern": r"\?$",
        },
        "reason": {"type": "string", "minLength": 1, "maxLength": 1200},
    }
    required = ["predicate", "reason"]
    if group == "visual_source_content":
        properties.update(
            {
                "contract_type": {
                    "type": "string",
                    "enum": [
                        "instruction_outcome",
                        "general_visual_craft",
                        "instruction_explicit_detail",
                    ],
                },
                "evidence_scope": {
                    "type": "string",
                    "enum": [
                        "multi_moment",
                        "whole_edit",
                        "single_moment_explicit_requirement",
                    ],
                },
                "instruction_anchor": {
                    "type": "string",
                    "minLength": 3,
                    "maxLength": 1000,
                },
                "alternative_valid_approaches": {
                    "type": "array",
                    "minItems": 2,
                    "maxItems": 2,
                    "items": {
                        "type": "string",
                        "minLength": 1,
                        "maxLength": 600,
                    },
                },
            }
        )
        required.extend(
            [
                "contract_type",
                "evidence_scope",
                "instruction_anchor",
                "alternative_valid_approaches",
            ]
        )
    candidate_schema = {
        "type": "object",
        "additionalProperties": False,
        "required": required,
        "properties": properties,
    }
    return strict_response_format(
        "rg4_positive_candidates",
        {
            "type": "object",
            "additionalProperties": False,
            "required": ["candidates"],
            "properties": {
                "candidates": {
                    "type": "array",
                    "minItems": count,
                    "maxItems": count,
                    "items": candidate_schema,
                }
            },
        },
    )


def negative_candidates_response_format(count: int) -> dict[str, Any]:
    return strict_response_format(
        "rg4_negative_candidates",
        {
            "type": "object",
            "additionalProperties": False,
            "required": ["candidates"],
            "properties": {
                "candidates": {
                    "type": "array",
                    "minItems": count,
                    "maxItems": count,
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["group", "predicate", "severity", "reason"],
                        "properties": {
                            "group": {"type": "string", "enum": list(GROUP_ORDER)},
                            "predicate": {
                                "type": "string",
                                "minLength": 2,
                                "maxLength": 349,
                                "pattern": r"\?$",
                            },
                            "severity": {
                                "type": "integer",
                                "minimum": 1,
                                "maximum": 5,
                            },
                            "reason": {
                                "type": "string",
                                "minLength": 1,
                                "maxLength": 1200,
                            },
                        },
                    },
                }
            },
        },
    )


def judgments_response_format(expected_ids: list[str]) -> dict[str, Any]:
    judgment = {
        "type": "object",
        "additionalProperties": False,
        "required": ["value", "evidence", "timestamps"],
        "properties": {
            "value": {"type": "boolean"},
            "evidence": {"type": "string", "minLength": 1, "maxLength": 1200},
            "timestamps": {
                "type": "array",
                "minItems": 1,
                "maxItems": 12,
                "items": {"type": "string", "minLength": 1, "maxLength": 100},
            },
        },
    }
    return strict_response_format(
        "rg4_candidate_judgments",
        {
            "type": "object",
            "additionalProperties": False,
            "required": ["results"],
            "properties": {
                "results": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": list(expected_ids),
                    "properties": {
                        candidate_id: judgment for candidate_id in expected_ids
                    },
                }
            },
        },
    )


def selection_response_format(
    positive_pools: dict[str, list[Candidate]],
    penalty_pool: list[Candidate],
    config: RunConfig,
    blocked_ids: set[str],
) -> dict[str, Any]:
    positive_properties = {}
    all_candidate_ids: list[str] = []
    for group in GROUP_ORDER:
        ids = [
            item.candidate_id
            for item in positive_pools[group]
            if item.candidate_id not in blocked_ids
        ]
        all_candidate_ids.extend(item.candidate_id for item in positive_pools[group])
        item_schema: dict[str, Any] = {"type": "string"}
        if ids:
            item_schema["enum"] = ids
        positive_properties[group] = {
            "type": "array",
            "minItems": config.min_positive_per_group,
            "maxItems": config.max_positive_per_group,
            "items": item_schema,
        }
    penalty_ids = [
        item.candidate_id
        for item in penalty_pool
        if item.candidate_id not in blocked_ids
    ]
    all_candidate_ids.extend(item.candidate_id for item in penalty_pool)
    penalty_item: dict[str, Any] = {"type": "string"}
    if penalty_ids:
        penalty_item["enum"] = penalty_ids
    any_id: dict[str, Any] = {"type": "string"}
    if all_candidate_ids:
        any_id["enum"] = sorted(set(all_candidate_ids))
    similarity = {
        "type": "object",
        "additionalProperties": False,
        "required": ["remove_id", "overlaps_id", "reason"],
        "properties": {
            "remove_id": any_id,
            "overlaps_id": any_id,
            "reason": {"type": "string", "minLength": 1, "maxLength": 1000},
        },
    }
    return strict_response_format(
        "rg4_final_selection",
        {
            "type": "object",
            "additionalProperties": False,
            "required": [
                "selected_positive_ids",
                "selected_penalty_ids",
                "removed_as_similar",
                "notes",
            ],
            "properties": {
                "selected_positive_ids": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": list(GROUP_ORDER),
                    "properties": positive_properties,
                },
                "selected_penalty_ids": {
                    "type": "array",
                    "minItems": 0,
                    "maxItems": config.max_final_penalties,
                    "items": penalty_item,
                },
                "removed_as_similar": {
                    "type": "array",
                    "minItems": 0,
                    "maxItems": len(all_candidate_ids),
                    "items": similarity,
                },
                "notes": {"type": "string", "maxLength": 4000},
            },
        },
    )


def semantic_review_response_format(valid_ids: set[str]) -> dict[str, Any]:
    id_schema: dict[str, Any] = {"type": "string", "enum": sorted(valid_ids)}
    conflict = {
        "type": "object",
        "additionalProperties": False,
        "required": ["keep_id", "remove_id", "reason"],
        "properties": {
            "keep_id": id_schema,
            "remove_id": id_schema,
            "reason": {"type": "string", "minLength": 1, "maxLength": 1000},
        },
    }
    return strict_response_format(
        "rg4_final_semantic_review",
        {
            "type": "object",
            "additionalProperties": False,
            "required": ["approved", "remove_ids", "conflicts"],
            "properties": {
                "approved": {"type": "boolean"},
                "remove_ids": {
                    "type": "array",
                    "minItems": 0,
                    "maxItems": 2,
                    "items": id_schema,
                },
                "conflicts": {
                    "type": "array",
                    "minItems": 0,
                    "maxItems": len(valid_ids),
                    "items": conflict,
                },
            },
        },
    )


def positive_design_prompt(
    manifest: TaskManifest,
    *,
    group: str,
    count: int,
) -> str:
    if group == "visual_source_content":
        return "\n".join(
            [
                "You are mining visual grading rubrics for a video-editing task.",
                "The VISIBLE TASK INSTRUCTION is the binding grading contract.",
                "Attached oracle video(s) come first and training solver video(s) follow; neither adds requirements.",
                "Use oracles to confirm safety and training solvers to seek fair, observable quality separation.",
                "",
                "VISIBLE TASK INSTRUCTION:",
                manifest.instruction,
                "",
                "RUBRIC ROLE: visual_source_content",
                f"ROLE GUIDANCE: {GROUP_GUIDANCE[group]}",
                "ROLE BOUNDARY: Focus on visual communication and source use: premise, subject or action clarity, relevance, legibility, composition, and connection to the requested message. Do not grade audio, pacing, cuts, duration, aspect ratio, metadata, provenance, or hidden implementation.",
                "",
                f"Generate exactly {count} diverse positive yes/no predicates.",
                "The instruction controls what may be required:",
                "- never require an exact oracle shot, crop, zoom, UI, chart region, icon, year, label, outfit, visual effect, or ordering unless the visible instruction explicitly requires that exact detail;",
                "- when the instruction offers alternatives such as charts, icons, OR callouts, grade whether the chosen visual supports the message instead of making one option mandatory;",
                "- a detail that merely appears in the oracle or source pack is not automatically required;",
                "- prefer outcome-level communication and transferable visual craft over ingredient checklists;",
                "- require meaningful clarity, relevance, integration, or readability rather than mere presence;",
                "- keep every predicate atomic, independently judgeable, and fair to materially different correct edits.",
                "",
                "For each candidate return:",
                "- contract_type: instruction_outcome, general_visual_craft, or instruction_explicit_detail;",
                "- evidence_scope: multi_moment or whole_edit for outcome/craft criteria; use single_moment_explicit_requirement only when the visible instruction explicitly mandates one binary ingredient;",
                "- instruction_anchor: an exact contiguous quote of at least three words from the visible instruction that authorizes the criterion;",
                "- alternative_valid_approaches: exactly two materially different visual approaches that would both pass;",
                "- reason: why the predicate measures the contract rather than copying the oracle.",
                "Use instruction_explicit_detail only for a detail the instruction genuinely makes mandatory.",
                "Most candidates should be instruction_outcome or general_visual_craft.",
                "At least half of the pool must require evidence across multiple moments or the whole edit.",
                "",
                "Return only this JSON shape:",
                '{"candidates":[{"predicate":"Does ...?","contract_type":"instruction_outcome","evidence_scope":"multi_moment","instruction_anchor":"exact words from instruction","alternative_valid_approaches":["approach one","approach two"],"reason":"Why both alternatives satisfy the visible contract."}]}',
            ]
        )

    role_boundary = {
        "visual_source_content": (
            "Focus on task-specific visual communication and source use: subject or action clarity, "
            "insert legibility and display duration, composition, relevance, and connection to the message. "
            "Do not use duration, aspect ratio, captions, audio, pacing or cuts, generic centered framing, "
            "file provenance, metadata, or hidden implementation."
        ),
        "edit_structure_quality": (
            "Focus on temporal construction. Do not use duration, aspect ratio, source-file provenance, "
            "caption accuracy, audio levels or noise, or mere ingredient presence."
        ),
        "audio_edit_integration": (
            "Focus on audible evidence and its synchronization or integration. Do not use visual framing, "
            "visual-only text legibility, aspect ratio, duration, source provenance, or hidden implementation."
        ),
    }[group]
    return "\n".join(
        [
            "You are mining candidate grading rubrics for a video-editing task.",
            "Attached oracle-quality edit(s) come first, followed by training solver edit(s).",
            "",
            "VISIBLE TASK INSTRUCTION:",
            manifest.instruction,
            "",
            f"RUBRIC ROLE: {group}",
            f"ROLE GUIDANCE: {GROUP_GUIDANCE[group]}",
            f"ROLE BOUNDARY: {role_boundary}",
            "",
            f"Generate exactly {count} diverse positive yes/no predicates.",
            "Every predicate must:",
            "- describe one visible or audible editing behavior earned by every oracle;",
            "- be fair to alternate correct edits, not just this oracle's exact shot order, exact frame, wording, or cut timing;",
            "- require meaningful integration, progression, clarity, or craft rather than mere presence of a person, object, title card, music cue, or source ingredient;",
            "- be independently judgeable from one submitted video;",
            "- be short, atomic, concrete, non-overlapping, and end in a question mark;",
            "- stay within the requested rubric role and not duplicate another role.",
            "",
            "Return only this JSON shape:",
            '{"candidates":[{"predicate":"Does ...?","reason":"Why this is task-grounded and fair to alternate edits."}]}',
        ]
    )


def negative_design_prompt(
    manifest: TaskManifest,
    *,
    count: int,
    solver_id: str,
) -> str:
    return "\n".join(
        [
            "You are mining severe, observable defects from a TRAINING solver edit.",
            f"The attached video is training solver {solver_id}.",
            "The holdout is not visible and must not influence candidate design or weight.",
            "A later stage keeps a defect only when it is stable on at least one training",
            "solver and never triggers on any oracle.",
            "",
            "VISIBLE TASK INSTRUCTION:",
            manifest.instruction,
            "",
            f"Generate exactly {count} diverse negative yes/no predicates.",
            "Each predicate must:",
            "- describe one severe visible or audible editing defect;",
            "- be supported by the attached training solver;",
            "- be independently judgeable from one submitted video;",
            "- state concrete evidence instead of vague quality language;",
            "- avoid exact-oracle comparison, filenames, metadata, implementation, or hidden context;",
            "- avoid mechanical compliance checks such as total duration, aspect ratio, resolution, file format, or codec;",
            "- avoid quoted labels or wording unless that exact detail appears in the visible task instruction;",
            "- be short, atomic, non-overlapping, and end in a question mark.",
            "Assign one role and a severity from 1 (minor) to 5 (severe).",
            "",
            "Allowed roles:",
            *[f"- {group}" for group in GROUP_ORDER],
            "",
            "Return only this JSON shape:",
            '{"candidates":[{"group":"edit_structure_quality","predicate":"Does ...?","severity":4,"reason":"Concrete observable evidence, generalized beyond one exact edit."}]}',
        ]
    )


def parse_positive_candidates(
    payload: dict[str, Any],
    *,
    group: str,
    count: int,
    instruction: str,
    visual_max_specific_items: int = 2,
    min_visual_temporal_craft_items: int = 3,
) -> list[tuple[str, str, str | None, str | None, str | None, list[str]]]:
    raw = response_items(payload, "candidates")
    if len(raw) != count:
        raise ValueError(f"Expected {count} candidates, got {len(raw)}")
    parsed: list[
        tuple[str, str, str | None, str | None, str | None, list[str]]
    ] = []
    seen: set[str] = set()
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError("Each positive candidate must be an object")
        predicate = ensure_question(str(item.get("predicate", "")))
        normalized = normalized_predicate(predicate)
        if normalized in seen:
            raise ValueError(f"Duplicate candidate: {predicate}")
        seen.add(normalized)

        reason = str(item.get("reason", "")).strip()
        contract_type: str | None = None
        evidence_scope: str | None = None
        instruction_anchor: str | None = None
        alternative_valid_approaches: list[str] = []
        if group == "visual_source_content":
            contract_type = str(item.get("contract_type", "")).strip()
            evidence_scope = str(item.get("evidence_scope", "")).strip()
            instruction_anchor = str(item.get("instruction_anchor", "")).strip()
            raw_approaches = item.get("alternative_valid_approaches")
            if not isinstance(raw_approaches, list):
                raise ValueError(
                    "Visual candidate requires alternative_valid_approaches list"
                )
            alternative_valid_approaches = [
                str(approach).strip() for approach in raw_approaches
            ]
            contract_candidate = Candidate(
                candidate_id="visual-contract-check",
                polarity="positive",
                group=group,
                predicate=predicate,
                design_reason=reason,
                contract_type=contract_type,
                evidence_scope=evidence_scope,
                instruction_anchor=instruction_anchor,
                alternative_valid_approaches=alternative_valid_approaches,
            )
            contract_safe, exclusion_reason = visual_candidate_contract_safety(
                contract_candidate,
                instruction,
            )
            selection_safe, selection_reason = candidate_selection_safety(
                predicate,
                instruction,
            )
            if not contract_safe or not selection_safe:
                raise ValueError(
                    "Unsafe visual candidate: "
                    + str(exclusion_reason or selection_reason)
                )

        parsed.append(
            (
                predicate,
                reason,
                contract_type,
                evidence_scope,
                instruction_anchor,
                alternative_valid_approaches,
            )
        )
    if group == "visual_source_content":
        required_nonspecific = min(
            count,
            max(min_visual_temporal_craft_items, count - visual_max_specific_items),
        )
        available_nonspecific = sum(
            contract_type != "instruction_explicit_detail"
            for _, _, contract_type, _, _, _ in parsed
        )
        available_temporal_craft = sum(
            contract_type != "instruction_explicit_detail"
            and evidence_scope in {"multi_moment", "whole_edit"}
            for _, _, contract_type, evidence_scope, _, _ in parsed
        )
        if available_nonspecific < required_nonspecific:
            raise ValueError(
                "Visual candidate pool has only "
                f"{available_nonspecific} outcome/craft candidates; need at least "
                f"{required_nonspecific}"
            )
        if available_temporal_craft < min_visual_temporal_craft_items:
            raise ValueError(
                "Visual candidate pool has only "
                f"{available_temporal_craft} multi-moment/whole-edit craft candidates; "
                f"need at least {min_visual_temporal_craft_items}"
            )
    return parsed


def parse_negative_candidates(
    payload: dict[str, Any],
    *,
    count: int,
) -> list[tuple[str, str, str, int]]:
    raw = response_items(payload, "candidates")
    if len(raw) != count:
        raise ValueError(f"Expected {count} candidates, got {len(raw)}")
    parsed: list[tuple[str, str, str, int]] = []
    seen: set[str] = set()
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError("Each negative candidate must be an object")
        group = str(item.get("group", "")).strip()
        if group not in GROUP_ORDER:
            raise ValueError(f"Invalid negative candidate group: {group!r}")
        predicate = ensure_question(str(item.get("predicate", "")))
        normalized = normalized_predicate(predicate)
        if normalized in seen:
            raise ValueError(f"Duplicate negative candidate: {predicate}")
        seen.add(normalized)
        severity = int(item.get("severity", 0))
        if not 1 <= severity <= 5:
            raise ValueError(f"Severity must be 1-5, got {severity}")
        parsed.append(
            (
                group,
                predicate,
                str(item.get("reason", "")).strip(),
                severity,
            )
        )
    return parsed


def negative_design_allocations(
    manifest: TaskManifest,
    config: RunConfig,
) -> list[tuple[VideoSpec, int, int]]:
    training = list(manifest.by_role(ROLE_TRAINING))
    if not training:
        raise ValueError("Negative design requires at least one training solver")
    base, remainder = divmod(config.negative_candidate_count, len(training))
    allocations: list[tuple[VideoSpec, int, int]] = []
    next_id = 1
    for index, video in enumerate(training):
        count = base + (1 if index < remainder else 0)
        if count <= 0:
            continue
        allocations.append((video, count, next_id))
        next_id += count
    return allocations


def design_candidates(
    client: OpenRouterClient,
    manifest: TaskManifest,
    config: RunConfig,
    logger: EventLogger,
    *,
    checkpoint_path: Path,
    positive_video_paths: list[Path] | None = None,
) -> tuple[list[Candidate], dict[str, Any]]:
    design_paths = positive_video_paths or [
        *[video.path for video in manifest.by_role(ROLE_ORACLE)],
        *[video.path for video in manifest.by_role(ROLE_TRAINING)],
    ]
    negative_allocations = negative_design_allocations(manifest, config)
    signature_payload = {
        "schema_version": "generator4-design-checkpoint-v1",
        "task_id": manifest.task_id,
        "instruction": manifest.instruction,
        "videos": [video.as_dict() for video in manifest.videos],
        "model": config.model,
        "positive_candidates_per_group": config.positive_candidates_per_group,
        "negative_candidate_count": config.negative_candidate_count,
        "visual_max_specific_items": config.visual_max_specific_items,
        "min_visual_temporal_craft_items": (
            config.min_visual_temporal_craft_items
        ),
    }
    signature = hashlib.sha256(
        json.dumps(signature_payload, sort_keys=True).encode("utf-8")
    ).hexdigest()
    checkpoint: dict[str, Any] = {
        "signature": signature,
        "jobs": {},
        "holdout_used": False,
    }
    if checkpoint_path.is_file():
        loaded = read_json(checkpoint_path)
        if loaded.get("signature") != signature:
            raise RuntimeError(
                f"Design checkpoint signature mismatch at {checkpoint_path}; "
                "use a new output directory"
            )
        checkpoint = loaded

    def positive_job(group: str) -> tuple[Any, list[dict[str, Any]]]:
        count = config.positive_candidates_per_group
        prompt = positive_design_prompt(manifest, group=group, count=count)
        prompt += (
            "\n\nATTACHMENT ORDER: oracle video(s) first, followed by training solver "
            "video(s). Mine fair criteria that every oracle satisfies and that distinguish "
            "observable training weaknesses. Do not sacrifice the visible instruction contract "
            "for separation."
        )
        return validated_model_call(
            client,
            action=f"design_positive_{group}",
            prompt=prompt,
            video_paths=design_paths,
            temperature=0.7,
            max_tokens=10_000,
            response_format=positive_candidates_response_format(group, count),
            validator=lambda payload: parse_positive_candidates(
                payload,
                group=group,
                count=count,
                instruction=manifest.instruction,
                visual_max_specific_items=config.visual_max_specific_items,
                min_visual_temporal_craft_items=(
                    config.min_visual_temporal_craft_items
                    if group == "visual_source_content"
                    else 0
                ),
            ),
        )

    def negative_job(
        video: VideoSpec,
        count: int,
    ) -> tuple[list[tuple[str, str, str, int]], list[dict[str, Any]]]:
        return validated_model_call(
            client,
            action=f"design_negative_{video.video_id}",
            prompt=negative_design_prompt(
                manifest,
                count=count,
                solver_id=video.video_id,
            ),
            video_paths=[video.path],
            temperature=0.7,
            max_tokens=10_000,
            response_format=negative_candidates_response_format(count),
            validator=lambda payload: parse_negative_candidates(
                payload,
                count=count,
            ),
        )

    logger.log(
        "designing positive pools and training-sourced negative defects "
        "with resumable sequential jobs"
    )
    for video, count, start_number in negative_allocations:
        job_id = f"negative:{video.video_id}"
        if job_id not in checkpoint["jobs"]:
            parsed, metadata = negative_job(video, count)
            checkpoint["jobs"][job_id] = {
                "kind": "negative",
                "solver_id": video.video_id,
                "count": count,
                "start_number": start_number,
                "parsed": parsed,
                "responses": metadata,
            }
            atomic_write_json(checkpoint_path, checkpoint)
            logger.log(
                f"designed and checkpointed {count} negative candidates "
                f"from {video.video_id}"
            )
        else:
            logger.log(f"loaded cached negative design job for {video.video_id}")

    positive_job_order = (
        "edit_structure_quality",
        "audio_edit_integration",
        "visual_source_content",
    )
    for group in positive_job_order:
        job_id = f"positive:{group}"
        if job_id not in checkpoint["jobs"]:
            parsed, metadata = positive_job(group)
            checkpoint["jobs"][job_id] = {
                "kind": "positive",
                "group": group,
                "count": len(parsed),
                "parsed": parsed,
                "responses": metadata,
            }
            atomic_write_json(checkpoint_path, checkpoint)
            logger.log(
                f"designed and checkpointed {len(parsed)} positive "
                f"candidates for {group}"
            )
        else:
            logger.log(f"loaded cached positive design job for {group}")

    candidates: list[Candidate] = []
    design_report: dict[str, Any] = {
        "mode": "resumable_sequential_jobs",
        "holdout_used": False,
        "checkpoint_path": str(checkpoint_path),
        "positive_media_mode": (
            "bounded_multi_video_proxies"
            if positive_video_paths is not None
            else "manifest_media"
        ),
        "positive_media": [
            {
                "path": str(path),
                "bytes": path.stat().st_size,
            }
            for path in design_paths
        ],
        "positive_video_order": [
            video.video_id
            for role in (ROLE_ORACLE, ROLE_TRAINING)
            for video in manifest.by_role(role)
        ],
    }
    positive_prefix = {
        "visual_source_content": "V",
        "edit_structure_quality": "S",
        "audio_edit_integration": "A",
    }
    for group in GROUP_ORDER:
        record = checkpoint["jobs"][f"positive:{group}"]
        design_report[group] = {"responses": record["responses"]}
        for index, item in enumerate(record["parsed"], start=1):
            (
                predicate,
                reason,
                contract_type,
                evidence_scope,
                instruction_anchor,
                alternative_valid_approaches,
            ) = item
            candidates.append(
                Candidate(
                    candidate_id=f"{positive_prefix[group]}{index:02d}",
                    polarity="positive",
                    group=group,
                    predicate=predicate,
                    design_reason=reason,
                    contract_type=contract_type,
                    evidence_scope=evidence_scope,
                    instruction_anchor=instruction_anchor,
                    alternative_valid_approaches=list(
                        alternative_valid_approaches
                    ),
                )
            )

    negative_report = {
        "mode": "training_solver_union",
        "holdout_used": False,
        "solvers": {},
    }
    for video, count, start_number in negative_allocations:
        record = checkpoint["jobs"][f"negative:{video.video_id}"]
        negative_report["solvers"][video.video_id] = {
            "candidate_count": len(record["parsed"]),
            "responses": record["responses"],
        }
        for offset, (group, predicate, reason, severity) in enumerate(
            record["parsed"]
        ):
            candidates.append(
                Candidate(
                    candidate_id=f"N{start_number + offset:02d}",
                    polarity="negative",
                    group=group,
                    predicate=predicate,
                    design_reason=reason,
                    severity=int(severity),
                )
            )
    design_report["negative"] = negative_report

    order = {group: index for index, group in enumerate(GROUP_ORDER)}
    candidates.sort(
        key=lambda item: (
            0 if item.polarity == "positive" else 1,
            order[item.group],
            item.candidate_id,
        )
    )
    return candidates, design_report


def judgment_prompt(
    manifest: TaskManifest,
    candidates: list[Candidate],
) -> str:
    lines = [
        "Judge one completed video-editing submission against atomic predicates.",
        "Before deciding, inspect the full video and silently inventory localized defects.",
        "Pay special attention to clipped phrases, abrupt audio boundaries, dead air, obscured or",
        "too-brief source inserts, illegible text, repetition, discontinuity, and unfinished endings.",
        "Do not let overall polish override a clear timestamped violation of a clean or consistent predicate.",
        "Use only visible or audible evidence in the attached video plus the visible task instruction.",
        "Do not compare against an unseen oracle and do not infer missing evidence.",
        "For every item return a boolean, concise item-specific evidence, and at least one timestamp.",
        "When a predicate is absent throughout, use the full inspected video range as the timestamp.",
        "Weak, brief, isolated, confusing, or merely present evidence is false when the predicate",
        "requires meaningful integration, progression, clarity, or editing craft.",
        "",
        "VISIBLE TASK INSTRUCTION:",
        manifest.instruction,
        "",
        "PREDICATES:",
    ]
    for candidate in candidates:
        lines.append(
            f"{candidate.candidate_id} [{candidate.polarity}; {candidate.group}]: "
            f"{candidate.predicate}"
        )
    lines.extend(
        [
            "",
            "Return only this JSON shape, with every listed id exactly once:",
            '{"results":{"V01":{"value":true,"evidence":"...","timestamps":["00:03-00:06"]}}}',
        ]
    )
    return "\n".join(lines)


def parse_judgments(
    payload: dict[str, Any],
    expected_ids: list[str],
) -> dict[str, dict[str, Any]]:
    raw = payload.get("results")
    by_id: dict[str, Any] = {}
    if isinstance(raw, list):
        for item in raw:
            if not isinstance(item, dict) or item.get("id") is None:
                raise ValueError("Every judgment result must be an object with an id")
            candidate_id = str(item["id"])
            if candidate_id in by_id:
                raise ValueError(f"Duplicate judgment id: {candidate_id}")
            by_id[candidate_id] = item
    elif isinstance(raw, dict):
        by_id = {str(key): value for key, value in raw.items()}
    elif all(candidate_id in payload for candidate_id in expected_ids):
        by_id = payload
    else:
        raise ValueError("Judgment response requires a results list or map")

    expected = set(expected_ids)
    actual = set(by_id)
    missing = expected - actual
    extra = actual - expected
    if missing:
        raise ValueError(f"Missing judgment ids: {sorted(missing)}")
    if extra:
        raise ValueError(f"Unknown judgment ids: {sorted(extra)}")

    parsed: dict[str, dict[str, Any]] = {}
    for candidate_id in expected_ids:
        raw_item = by_id[candidate_id]
        if not isinstance(raw_item, dict):
            raise ValueError(f"Judgment for {candidate_id} must be an object")
        raw_value = raw_item.get(
            "value",
            raw_item.get("answer", raw_item.get("holds")),
        )
        if not isinstance(raw_value, bool):
            raise ValueError(
                f"Judgment for {candidate_id} requires a JSON boolean"
            )
        evidence_value = raw_item.get("evidence")
        if not isinstance(evidence_value, str) or not evidence_value.strip():
            raise ValueError(
                f"Judgment for {candidate_id} requires non-empty evidence"
            )
        evidence = evidence_value.strip()
        raw_timestamps = raw_item.get("timestamps")
        if isinstance(raw_timestamps, str):
            timestamps = [raw_timestamps.strip()] if raw_timestamps.strip() else []
        elif isinstance(raw_timestamps, list):
            timestamps = [
                str(item).strip()
                for item in raw_timestamps
                if str(item).strip()
            ]
        else:
            timestamps = []
        if not timestamps:
            raise ValueError(
                f"Judgment for {candidate_id} requires timestamped evidence"
            )
        parsed[candidate_id] = {
            "value": raw_value,
            "evidence": evidence,
            "timestamps": timestamps,
        }
    return parsed


def judgment_signature(
    *,
    stage: str,
    candidates: list[Candidate],
    videos: list[VideoSpec],
    repetitions: int,
    batch_size: int,
    model: str,
) -> str:
    payload = {
        "stage": stage,
        "candidates": [
            {
                "id": candidate.candidate_id,
                "predicate": candidate.predicate,
                "polarity": candidate.polarity,
                "group": candidate.group,
            }
            for candidate in candidates
        ],
        "videos": [video.as_dict() for video in videos],
        "repetitions": repetitions,
        "batch_size": batch_size,
        "model": model,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode("utf-8")
    ).hexdigest()


def tally_judgments(
    candidates: list[Candidate],
    videos: list[VideoSpec],
    records: list[dict[str, Any]],
) -> dict[str, dict[str, dict[str, Any]]]:
    tally: dict[str, dict[str, dict[str, Any]]] = {
        video.video_id: {
            candidate.candidate_id: {
                "true_count": 0,
                "false_count": 0,
                "votes": [],
            }
            for candidate in candidates
        }
        for video in videos
    }
    for record in records:
        video_id = record["video_id"]
        for candidate_id, result in record["results"].items():
            slot = tally[video_id][candidate_id]
            slot["votes"].append(
                {
                    "repetition": record["repetition"],
                    "value": result["value"],
                    "evidence": result["evidence"],
                    "timestamps": result["timestamps"],
                }
            )
            key = "true_count" if result["value"] else "false_count"
            slot[key] += 1
    return tally


def judge_candidates(
    client: OpenRouterClient,
    manifest: TaskManifest,
    config: RunConfig,
    *,
    stage: str,
    candidates: list[Candidate],
    videos: list[VideoSpec],
    repetitions: int,
    checkpoint_path: Path,
    logger: EventLogger,
) -> dict[str, Any]:
    signature = judgment_signature(
        stage=stage,
        candidates=candidates,
        videos=videos,
        repetitions=repetitions,
        batch_size=config.batch_size,
        model=config.model,
    )
    checkpoint: dict[str, Any] = {
        "stage": stage,
        "signature": signature,
        "jobs": {},
    }
    if checkpoint_path.is_file():
        loaded = read_json(checkpoint_path)
        if loaded.get("signature") != signature:
            raise RuntimeError(
                f"Checkpoint signature mismatch at {checkpoint_path}; use a new output directory"
            )
        checkpoint = loaded

    batches = chunks(candidates, config.batch_size)
    jobs: list[tuple[VideoSpec, int, int, list[Candidate], str]] = []
    for video in videos:
        for repetition in range(1, repetitions + 1):
            for batch_index, batch in enumerate(batches, start=1):
                job_id = f"{video.video_id}|{repetition}|{batch_index}"
                if job_id not in checkpoint["jobs"]:
                    jobs.append((video, repetition, batch_index, batch, job_id))

    logger.log(
        f"{stage}: {len(checkpoint['jobs'])} cached, {len(jobs)} API jobs pending"
    )

    def run_job(
        video: VideoSpec,
        repetition: int,
        batch_index: int,
        batch: list[Candidate],
        job_id: str,
    ) -> tuple[str, dict[str, Any]]:
        expected_ids = [candidate.candidate_id for candidate in batch]
        parsed, response_metadata = validated_model_call(
            client,
            action=stage,
            prompt=judgment_prompt(manifest, batch),
            video_paths=[video.path],
            temperature=0.2,
            max_tokens=4_000,
            response_format=judgments_response_format(expected_ids),
            validator=lambda payload: parse_judgments(payload, expected_ids),
        )
        return (
            job_id,
            {
                "stage": stage,
                "video_id": video.video_id,
                "video_role": video.role,
                "repetition": repetition,
                "batch_index": batch_index,
                "candidate_ids": expected_ids,
                "results": parsed,
                "responses": response_metadata,
                "completed_at": utc_now(),
            },
        )

    if jobs:
        failures: list[tuple[str, Exception]] = []
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=config.concurrency
        ) as executor:
            futures = {
                executor.submit(run_job, *job): job[-1]
                for job in jobs
            }
            for future in concurrent.futures.as_completed(futures):
                pending_job_id = futures[future]
                try:
                    job_id, record = future.result()
                except Exception as exc:
                    failures.append((pending_job_id, exc))
                    logger.log(
                        f"{stage}: failed {pending_job_id}",
                        error=f"{type(exc).__name__}: {exc}",
                    )
                    continue
                checkpoint["jobs"][job_id] = record
                atomic_write_json(checkpoint_path, checkpoint)
                logger.log(f"{stage}: completed {job_id}")
        if failures:
            failed_ids = [job_id for job_id, _ in failures]
            raise RuntimeError(
                f"{stage}: {len(failures)} API jobs failed; all successful jobs "
                f"were checkpointed. Retry to resume failed jobs: {failed_ids}"
            ) from failures[0][1]

    records = list(checkpoint["jobs"].values())
    video_order = {video.video_id: index for index, video in enumerate(videos)}
    records.sort(
        key=lambda item: (
            video_order[item["video_id"]],
            item["repetition"],
            item["batch_index"],
        )
    )
    return {
        "stage": stage,
        "signature": signature,
        "repetitions": repetitions,
        "batch_size": config.batch_size,
        "videos": [video.as_dict() for video in videos],
        "records": records,
        "tally": tally_judgments(candidates, videos, records),
    }


def positive_weight(
    training_votes: dict[str, dict[str, int]],
    repetitions: int,
) -> int:
    """Weight fair positives by how consistently they separate training solvers."""
    majority_threshold = math.ceil(repetitions * 2 / 3)
    failed = [
        votes
        for votes in training_votes.values()
        if votes["false_count"] >= majority_threshold
    ]
    if not failed:
        return 1
    all_unanimous = all(votes["false_count"] == repetitions for votes in failed)
    all_solvers_fail = len(failed) == len(training_votes)
    if all_solvers_fail:
        return 5 if all_unanimous else 4
    return 3 if all_unanimous else 2


def training_negative_penalty(
    true_votes: int,
    total_votes: int,
    *,
    severity: int = 5,
    max_penalty: int = 5,
) -> int:
    """Freeze a negative weight from training support and defect severity."""
    if total_votes <= 0:
        return -1
    bounded_severity = min(5, max(1, int(severity)))
    bounded_maximum = min(25, max(1, int(max_penalty)))
    scaled = math.ceil(
        bounded_maximum
        * (true_votes / total_votes)
        * (bounded_severity / 5)
    )
    return -min(bounded_maximum, max(1, scaled))


def analyze_candidates(
    candidates: list[Candidate],
    validation: dict[str, Any],
    manifest: TaskManifest,
    config: RunConfig,
) -> dict[str, Any]:
    tally = validation["tally"]
    oracle_ids = [video.video_id for video in manifest.by_role(ROLE_ORACLE)]
    training_ids = [
        video.video_id for video in calibration_solver_videos(manifest, config)
    ]
    repetitions = config.validation_repetitions
    training_total = repetitions * len(training_ids)
    majority_threshold = math.ceil(repetitions * 2 / 3)
    analysis: dict[str, Any] = {}

    for candidate in candidates:
        candidate_id = candidate.candidate_id
        oracle_votes = {
            video_id: {
                "true_count": tally[video_id][candidate_id]["true_count"],
                "false_count": tally[video_id][candidate_id]["false_count"],
            }
            for video_id in oracle_ids
        }
        training_votes = {
            video_id: {
                "true_count": tally[video_id][candidate_id]["true_count"],
                "false_count": tally[video_id][candidate_id]["false_count"],
            }
            for video_id in training_ids
        }
        selection_safe, selection_exclusion_reason = candidate_selection_safety(
            candidate.predicate,
            manifest.instruction,
        )
        contract_safe, contract_exclusion_reason = visual_candidate_contract_safety(
            candidate,
            manifest.instruction,
        )
        if selection_safe and not contract_safe:
            selection_safe = False
            selection_exclusion_reason = contract_exclusion_reason

        if candidate.polarity == "positive":
            oracle_safe = all(
                item["true_count"] == repetitions
                for item in oracle_votes.values()
            )
            training_false_votes = sum(
                item["false_count"] for item in training_votes.values()
            )
            failed_solver_ids = sorted(
                video_id
                for video_id, item in training_votes.items()
                if item["false_count"] >= majority_threshold
            )
            unanimous_failed_solver_ids = sorted(
                video_id
                for video_id, item in training_votes.items()
                if item["false_count"] == repetitions
            )
            single_moment_explicit = (
                candidate.group == "visual_source_content"
                and candidate.contract_type == "instruction_explicit_detail"
                and candidate.evidence_scope == "single_moment_explicit_requirement"
            )
            discriminative = bool(failed_solver_ids) and not single_moment_explicit
            eligible = oracle_safe and selection_safe
            candidate.weight = (
                1
                if single_moment_explicit
                else positive_weight(training_votes, repetitions)
            )
            if eligible:
                reason = "eligible discriminator" if discriminative else "eligible easy coverage"
            elif not selection_safe:
                reason = selection_exclusion_reason
            else:
                reason = "not stable on every oracle"
            decision = {
                "eligible": eligible,
                "oracle_safe": oracle_safe,
                "selection_safe": selection_safe,
                "selection_exclusion_reason": selection_exclusion_reason,
                "contract_type": candidate.contract_type,
                "evidence_scope": candidate.evidence_scope,
                "instruction_anchor": candidate.instruction_anchor,
                "alternative_valid_approaches": candidate.alternative_valid_approaches,
                "oracle_votes": oracle_votes,
                "training_votes": training_votes,
                "training_false_votes": training_false_votes,
                "training_total_votes": training_total,
                "training_false_rate": (
                    training_false_votes / training_total if training_total else 0.0
                ),
                "failed_solver_ids": failed_solver_ids,
                "unanimous_failed_solver_ids": unanimous_failed_solver_ids,
                "training_failed_solver_count": len(failed_solver_ids),
                "discriminative": discriminative,
                "easy_coverage": not discriminative,
                "single_moment_explicit_requirement": single_moment_explicit,
                "weight": candidate.weight,
                "reason": reason,
            }
        else:
            oracle_safe = all(
                item["true_count"] == 0 for item in oracle_votes.values()
            )
            supported_solver_ids = sorted(
                video_id
                for video_id, item in training_votes.items()
                if item["true_count"] == repetitions
            )
            training_true_votes = sum(
                item["true_count"] for item in training_votes.values()
            )
            supported = bool(supported_solver_ids)
            eligible = oracle_safe and supported and selection_safe
            candidate.weight = training_negative_penalty(
                training_true_votes,
                training_total,
                severity=int(candidate.severity or 1),
                max_penalty=config.max_negative_penalty,
            )
            if eligible:
                reason = "eligible training-supported defect"
            elif not selection_safe:
                reason = selection_exclusion_reason
            elif not oracle_safe:
                reason = "triggered on an oracle"
            else:
                reason = "not stable on any training solver"
            decision = {
                "eligible": eligible,
                "oracle_safe": oracle_safe,
                "selection_safe": selection_safe,
                "selection_exclusion_reason": selection_exclusion_reason,
                "supported_on_any_training_solver": supported,
                "supported_solver_ids": supported_solver_ids,
                "required_true_votes_per_supported_solver": repetitions,
                "oracle_votes": oracle_votes,
                "training_votes": training_votes,
                "training_true_votes": training_true_votes,
                "training_total_votes": training_total,
                "training_true_rate": (
                    training_true_votes / training_total if training_total else 0.0
                ),
                "penalty": candidate.weight,
                "weight_source": "training_only",
                "reason": reason,
            }
        candidate.validation = decision
        analysis[candidate_id] = decision
    return analysis


def positive_rank(candidate: Candidate) -> tuple[int, int, float, int, int, str]:
    contract_priority = {
        "general_visual_craft": 3,
        "instruction_outcome": 2,
        "instruction_explicit_detail": 1,
    }.get(candidate.contract_type, 0)
    return (
        1 if candidate.validation.get("discriminative") else 0,
        int(candidate.validation.get("training_failed_solver_count", 0)),
        float(candidate.validation.get("training_false_rate", 0.0)),
        contract_priority,
        int(candidate.weight or 0),
        candidate.candidate_id,
    )


def negative_rank(candidate: Candidate) -> tuple[int, float, int, int, str]:
    return (
        len(candidate.validation.get("supported_solver_ids", [])),
        float(candidate.validation.get("training_true_rate", 0.0)),
        int(candidate.severity or 0),
        abs(int(candidate.weight or 0)),
        candidate.candidate_id,
    )


def draft_discriminative_selection(
    candidates: list[Candidate],
    config: RunConfig,
) -> list[Candidate] | None:
    """Build a conservative training-only draft to test pool feasibility."""
    eligible = [
        candidate
        for candidate in candidates
        if candidate.polarity == "positive"
        and candidate.validation.get("eligible")
    ]
    selected: list[Candidate] = []
    selected_ids: set[str] = set()
    counts = {group: 0 for group in GROUP_ORDER}

    def pass_rate(candidate: Candidate) -> float:
        votes = candidate.validation.get("training_votes", {})
        if not votes:
            return 1.0
        threshold = math.ceil(config.validation_repetitions * 2 / 3)
        return sum(
            item["true_count"] >= threshold for item in votes.values()
        ) / len(votes)

    def rank(candidate: Candidate) -> tuple[int, float, int, str]:
        return (
            0 if candidate.validation.get("discriminative") else 1,
            pass_rate(candidate),
            -int(candidate.weight or 1),
            candidate.candidate_id,
        )

    visual_temporal = sorted(
        (
            candidate
            for candidate in eligible
            if candidate.group == "visual_source_content"
            and candidate.contract_type in {
                "instruction_outcome",
                "general_visual_craft",
            }
            and candidate.evidence_scope in {"multi_moment", "whole_edit"}
        ),
        key=rank,
    )
    for candidate in visual_temporal[: config.min_visual_temporal_craft_items]:
        selected.append(candidate)
        selected_ids.add(candidate.candidate_id)
        counts[candidate.group] += 1

    for group in GROUP_ORDER:
        pool = sorted(
            (
                candidate
                for candidate in eligible
                if candidate.group == group
                and candidate.candidate_id not in selected_ids
            ),
            key=rank,
        )
        needed = max(0, config.min_positive_per_group - counts[group])
        if len(pool) < needed:
            return None
        for candidate in pool[:needed]:
            selected.append(candidate)
            selected_ids.add(candidate.candidate_id)
            counts[group] += 1

    remaining = sorted(
        (
            candidate
            for candidate in eligible
            if candidate.candidate_id not in selected_ids
        ),
        key=rank,
    )
    for candidate in remaining:
        if len(selected) >= config.min_final_positive_items:
            break
        if counts[candidate.group] >= config.max_positive_per_group:
            continue
        selected.append(candidate)
        selected_ids.add(candidate.candidate_id)
        counts[candidate.group] += 1
    if len(selected) < config.min_final_positive_items:
        return None
    return selected


def regeneration_requirements(
    candidates: list[Candidate],
    config: RunConfig,
) -> dict[str, Any]:
    groups: dict[str, list[str]] = {group: [] for group in GROUP_ORDER}
    eligible = [
        candidate
        for candidate in candidates
        if candidate.polarity == "positive"
        and candidate.validation.get("eligible")
    ]
    for group in GROUP_ORDER:
        group_candidates = [
            candidate for candidate in eligible if candidate.group == group
        ]
        discriminator_count = sum(
            bool(candidate.validation.get("discriminative"))
            for candidate in group_candidates
        )
        if len(group_candidates) < config.min_positive_per_group:
            groups[group].append("eligible_positive_supply")
        if discriminator_count < config.min_discriminators_per_group:
            groups[group].append("group_discriminator_supply")

    required_discriminators = (
        config.min_final_positive_items - config.max_easy_positive_items
    )
    total_discriminators = sum(
        bool(candidate.validation.get("discriminative")) for candidate in eligible
    )
    global_reasons: list[str] = []
    if total_discriminators < required_discriminators:
        global_reasons.append("total_discriminator_supply")

    temporal_visual_count = sum(
        candidate.group == "visual_source_content"
        and candidate.contract_type in {
            "instruction_outcome",
            "general_visual_craft",
        }
        and candidate.evidence_scope in {"multi_moment", "whole_edit"}
        for candidate in eligible
    )
    if temporal_visual_count < config.min_visual_temporal_craft_items:
        groups["visual_source_content"].append("temporal_visual_craft_supply")

    draft = draft_discriminative_selection(candidates, config)
    draft_metrics: dict[str, Any] | None = None
    if draft is None:
        global_reasons.append("minimum_selection_supply")
    else:
        draft_metrics = selection_training_metrics(
            draft,
            config.validation_repetitions,
        )
        if (
            draft_metrics["solver_positive_average"]
            > config.max_training_positive_average
            or draft_metrics["oracle_training_positive_gap"]
            < config.minimum_oracle_training_gap
            or draft_metrics["universal_pass_weight_fraction"]
            > config.max_universal_pass_weight_fraction
            or draft_metrics["easy_positive_count"]
            > config.max_easy_positive_items
        ):
            global_reasons.append("training_discrimination_gate")

    requested_groups = {
        group for group, reasons in groups.items() if reasons
    }
    if global_reasons:
        requested_groups.update(GROUP_ORDER)
    return {
        "satisfied": not requested_groups and not global_reasons,
        "groups": groups,
        "global_reasons": global_reasons,
        "requested_groups": [
            group for group in GROUP_ORDER if group in requested_groups
        ],
        "eligible_positive_count": len(eligible),
        "discriminator_count": total_discriminators,
        "required_discriminator_count": required_discriminators,
        "temporal_visual_count": temporal_visual_count,
        "draft_training_metrics": draft_metrics,
    }


def regeneration_positive_design_prompt(
    manifest: TaskManifest,
    *,
    group: str,
    count: int,
    requirements: dict[str, Any],
    existing: list[Candidate],
) -> str:
    base = positive_design_prompt(manifest, group=group, count=count)
    existing_lines = [
        f"- {candidate.predicate}"
        for candidate in existing
        if candidate.polarity == "positive" and candidate.group == group
    ]
    return "\n".join(
        [
            base,
            "",
            "REGENERATION ROUND:",
            "The attached videos are ordered as oracle(s), then training solver(s).",
            "Every new candidate must remain instruction-grounded and pass every oracle,",
            "but it must target an observable quality difference that at least one training",
            "solver is likely to fail. Mere ingredient presence is not useful separation.",
            "Focus on continuity, clarity, progression, framing, repetition, readability,",
            "integration, or another sustained craft outcome appropriate to this group.",
            f"Current deficits: {json.dumps(requirements, sort_keys=True)}",
            "Do not repeat these existing candidates:",
            *existing_lines,
        ]
    )


def generate_regeneration_candidates(
    client: OpenRouterClient,
    manifest: TaskManifest,
    config: RunConfig,
    candidates: list[Candidate],
    requirements: dict[str, Any],
    round_index: int,
    logger: EventLogger,
    *,
    positive_video_paths: list[Path] | None = None,
) -> tuple[list[Candidate], dict[str, Any]]:
    groups = requirements["requested_groups"]
    video_paths = positive_video_paths or [
        *[video.path for video in manifest.by_role(ROLE_ORACLE)],
        *[video.path for video in manifest.by_role(ROLE_TRAINING)],
    ]
    prefix = {
        "visual_source_content": "V",
        "edit_structure_quality": "S",
        "audio_edit_integration": "A",
    }
    generated: list[Candidate] = []
    report: dict[str, Any] = {
        "round": round_index,
        "requirements_before": requirements,
        "holdout_used": False,
        "positive_media_mode": (
            "bounded_multi_video_proxies"
            if positive_video_paths is not None
            else "manifest_media"
        ),
        "groups": {},
    }
    for group in groups:
        count = config.regeneration_candidates_per_group
        parsed, metadata = validated_model_call(
            client,
            action=f"regenerate_positive_{group}_round_{round_index}",
            prompt=regeneration_positive_design_prompt(
                manifest,
                group=group,
                count=count,
                requirements=requirements,
                existing=candidates,
            ),
            video_paths=video_paths,
            temperature=0.7,
            max_tokens=10_000,
            response_format=positive_candidates_response_format(group, count),
            validator=lambda payload, group=group: parse_positive_candidates(
                payload,
                group=group,
                count=count,
                instruction=manifest.instruction,
                visual_max_specific_items=config.visual_max_specific_items,
                min_visual_temporal_craft_items=(
                    min(config.min_visual_temporal_craft_items, count)
                    if group == "visual_source_content"
                    else 0
                ),
            ),
        )
        next_number = 1 + max(
            [
                int(match.group(1))
                for candidate in [*candidates, *generated]
                if candidate.group == group
                and (match := re.fullmatch(prefix[group] + r"(\d+)", candidate.candidate_id))
            ]
            or [0]
        )
        for offset, item in enumerate(parsed):
            (
                predicate,
                reason,
                contract_type,
                evidence_scope,
                instruction_anchor,
                alternative_valid_approaches,
            ) = item
            generated.append(
                Candidate(
                    candidate_id=f"{prefix[group]}{next_number + offset:02d}",
                    polarity="positive",
                    group=group,
                    predicate=predicate,
                    design_reason=reason,
                    contract_type=contract_type,
                    evidence_scope=evidence_scope,
                    instruction_anchor=instruction_anchor,
                    alternative_valid_approaches=alternative_valid_approaches,
                )
            )
        report["groups"][group] = {
            "candidate_count": len(parsed),
            "responses": metadata,
        }
        logger.log(
            f"regeneration round {round_index} designed {len(parsed)} "
            f"candidates for {group}"
        )
    return generated, report


def lexical_deduplicate(
    candidates: list[Candidate],
    threshold: float,
) -> tuple[list[Candidate], list[dict[str, Any]]]:
    kept: list[Candidate] = []
    removals: list[dict[str, Any]] = []
    seen_normalized: dict[str, Candidate] = {}
    for candidate in candidates:
        normalized = normalized_predicate(candidate.predicate)
        if normalized in seen_normalized:
            removals.append(
                {
                    "removed_id": candidate.candidate_id,
                    "kept_id": seen_normalized[normalized].candidate_id,
                    "similarity": 1.0,
                    "reason": "exact normalized duplicate",
                }
            )
            continue
        overlapping = next(
            (
                existing
                for existing in kept
                if jaccard_similarity(candidate.predicate, existing.predicate)
                >= threshold
            ),
            None,
        )
        if overlapping:
            removals.append(
                {
                    "removed_id": candidate.candidate_id,
                    "kept_id": overlapping.candidate_id,
                    "similarity": jaccard_similarity(
                        candidate.predicate,
                        overlapping.predicate,
                    ),
                    "reason": "high lexical overlap",
                }
            )
            continue
        seen_normalized[normalized] = candidate
        kept.append(candidate)
    return kept, removals


def build_selection_pools(
    candidates: list[Candidate],
    config: RunConfig,
) -> tuple[dict[str, list[Candidate]], list[Candidate], list[dict[str, Any]]]:
    positive_pools: dict[str, list[Candidate]] = {}
    lexical_removals: list[dict[str, Any]] = []
    for group in GROUP_ORDER:
        ranked = sorted(
            (
                candidate
                for candidate in candidates
                if candidate.polarity == "positive"
                and candidate.group == group
                and candidate.validation.get("eligible")
            ),
            key=positive_rank,
            reverse=True,
        )
        deduplicated, removed = lexical_deduplicate(
            ranked,
            config.lexical_similarity_threshold,
        )
        lexical_removals.extend(removed)
        pool = deduplicated[: config.candidate_pool_per_group]
        discriminator_count = sum(
            bool(candidate.validation.get("discriminative")) for candidate in pool
        )
        if len(pool) < config.min_positive_per_group:
            raise RuntimeError(
                f"Only {len(pool)} eligible, lexically distinct candidates remain "
                f"for {group}; need at least {config.min_positive_per_group}"
            )
        if discriminator_count < config.min_discriminators_per_group:
            raise RuntimeError(
                f"Only {discriminator_count} discriminators remain for {group}; "
                f"need at least {config.min_discriminators_per_group}"
            )
        positive_pools[group] = pool

    ranked_penalties = sorted(
        (
            candidate
            for candidate in candidates
            if candidate.polarity == "negative"
            and candidate.validation.get("eligible")
        ),
        key=negative_rank,
        reverse=True,
    )
    penalty_pool, removed = lexical_deduplicate(
        ranked_penalties,
        config.lexical_similarity_threshold,
    )
    lexical_removals.extend(removed)
    return (
        positive_pools,
        penalty_pool[: config.penalty_pool_size],
        lexical_removals,
    )


def selection_training_metrics(
    selected: list[Candidate],
    repetitions: int,
) -> dict[str, Any]:
    positives = [
        candidate for candidate in selected if candidate.polarity == "positive"
    ]
    solver_ids = sorted(
        {
            video_id
            for candidate in positives
            for video_id in candidate.validation.get("training_votes", {})
        }
    )
    majority_threshold = math.ceil(repetitions * 2 / 3)
    total_weight = sum(int(candidate.weight or 1) for candidate in positives)
    solver_positive_scores: dict[str, float] = {}
    for solver_id in solver_ids:
        earned = sum(
            int(candidate.weight or 1)
            for candidate in positives
            if candidate.validation["training_votes"][solver_id]["true_count"]
            >= majority_threshold
        )
        solver_positive_scores[solver_id] = (
            earned / total_weight if total_weight else 0.0
        )
    positive_average = (
        sum(solver_positive_scores.values()) / len(solver_positive_scores)
        if solver_positive_scores
        else 0.0
    )
    universal_pass_weight = sum(
        int(candidate.weight or 1)
        for candidate in positives
        if not candidate.validation.get("discriminative")
    )
    return {
        "positive_count": len(positives),
        "positive_total_weight": total_weight,
        "solver_positive_scores": solver_positive_scores,
        "solver_positive_average": positive_average,
        "oracle_positive_score": 1.0,
        "oracle_training_positive_gap": 1.0 - positive_average,
        "universal_pass_weight": universal_pass_weight,
        "universal_pass_weight_fraction": (
            universal_pass_weight / total_weight if total_weight else 1.0
        ),
        "easy_positive_count": sum(
            not bool(candidate.validation.get("discriminative"))
            for candidate in positives
        ),
        "discriminators_by_group": {
            group: sum(
                candidate.group == group
                and bool(candidate.validation.get("discriminative"))
                for candidate in positives
            )
            for group in GROUP_ORDER
        },
        "positive_counts_by_group": {
            group: sum(candidate.group == group for candidate in positives)
            for group in GROUP_ORDER
        },
    }


def validate_selected_contract(
    selected: list[Candidate],
    config: RunConfig,
) -> dict[str, Any]:
    positives = [
        candidate for candidate in selected if candidate.polarity == "positive"
    ]
    penalties = [
        candidate for candidate in selected if candidate.polarity == "negative"
    ]
    if any(not candidate.validation.get("eligible") for candidate in selected):
        raise RuntimeError("Frozen selection contains an ineligible candidate")
    if not (
        config.min_final_positive_items
        <= len(positives)
        <= config.max_final_positive_items
    ):
        raise RuntimeError(
            f"Frozen selection must contain {config.min_final_positive_items}-"
            f"{config.max_final_positive_items} positives, got {len(positives)}"
        )
    for group in GROUP_ORDER:
        group_positives = [
            candidate for candidate in positives if candidate.group == group
        ]
        if not (
            config.min_positive_per_group
            <= len(group_positives)
            <= config.max_positive_per_group
        ):
            raise RuntimeError(
                f"Frozen selection has {len(group_positives)} positives in "
                f"{group}; expected {config.min_positive_per_group}-"
                f"{config.max_positive_per_group}"
            )
        discriminators = sum(
            bool(candidate.validation.get("discriminative"))
            for candidate in group_positives
        )
        if discriminators < config.min_discriminators_per_group:
            raise RuntimeError(
                f"Frozen selection has {discriminators} discriminators in "
                f"{group}; need {config.min_discriminators_per_group}"
            )
    easy_count = sum(
        not bool(candidate.validation.get("discriminative"))
        for candidate in positives
    )
    if easy_count > config.max_easy_positive_items:
        raise RuntimeError(
            f"Frozen selection has {easy_count} easy positives; maximum is "
            f"{config.max_easy_positive_items}"
        )
    visual = [
        candidate
        for candidate in positives
        if candidate.group == "visual_source_content"
    ]
    if sum(
        candidate.contract_type == "instruction_explicit_detail"
        for candidate in visual
    ) > config.visual_max_specific_items:
        raise RuntimeError("Frozen selection exceeds the explicit visual-detail cap")
    temporal_visual = sum(
        candidate.contract_type in {"instruction_outcome", "general_visual_craft"}
        and candidate.evidence_scope in {"multi_moment", "whole_edit"}
        for candidate in visual
    )
    if temporal_visual < config.min_visual_temporal_craft_items:
        raise RuntimeError(
            f"Frozen selection has {temporal_visual} temporal visual craft items; "
            f"need {config.min_visual_temporal_craft_items}"
        )
    if len(penalties) > config.max_final_penalties:
        raise RuntimeError("Frozen selection has too many negative penalties")
    total_penalty = sum(abs(int(candidate.weight or -1)) for candidate in penalties)
    if total_penalty > config.max_total_negative_penalty:
        raise RuntimeError(
            f"Frozen selection penalty total {total_penalty} exceeds "
            f"{config.max_total_negative_penalty}"
        )
    metrics = selection_training_metrics(
        selected,
        config.validation_repetitions,
    )
    if metrics["solver_positive_average"] > config.max_training_positive_average:
        raise RuntimeError("Frozen selection fails the training-average gate")
    if metrics["oracle_training_positive_gap"] < config.minimum_oracle_training_gap:
        raise RuntimeError("Frozen selection fails the oracle-training gap gate")
    if (
        metrics["universal_pass_weight_fraction"]
        > config.max_universal_pass_weight_fraction
    ):
        raise RuntimeError("Frozen selection fails the universal-pass weight gate")
    return metrics


def selection_prompt(
    manifest: TaskManifest,
    positive_pools: dict[str, list[Candidate]],
    penalty_pool: list[Candidate],
    config: RunConfig,
    blocked_ids: set[str],
) -> str:
    candidate_lines: list[str] = []
    for group in GROUP_ORDER:
        candidate_lines.append(f"\nPOSITIVE POOL: {group}")
        for candidate in positive_pools[group]:
            if candidate.candidate_id in blocked_ids:
                continue
            contract_note = ""
            if candidate.group == "visual_source_content":
                alternatives = " | ".join(candidate.alternative_valid_approaches)
                contract_note = (
                    f"; contract_type={candidate.contract_type}; "
                    f"evidence_scope={candidate.evidence_scope}; "
                    f"instruction_anchor={candidate.instruction_anchor!r}; "
                    f"alternate_valid_approaches={alternatives}"
                )
            candidate_lines.append(
                f"- {candidate.candidate_id}: {candidate.predicate} "
                f"[solver_false_rate={candidate.validation['training_false_rate']:.3f}; "
                f"fails_on={candidate.validation.get('failed_solver_ids', [])}; "
                f"discriminator={bool(candidate.validation.get('discriminative'))}; "
                f"weight={candidate.weight}{contract_note}]"
            )
    candidate_lines.append("\nPENALTY POOL:")
    for candidate in penalty_pool:
        if candidate.candidate_id in blocked_ids:
            continue
        candidate_lines.append(
            f"- {candidate.candidate_id} [{candidate.group}]: {candidate.predicate} "
            f"[training_trigger_rate={candidate.validation['training_true_rate']:.3f}; "
            f"verified_on={candidate.validation.get('supported_solver_ids', [])}; "
            f"severity={candidate.severity}; frozen_penalty={candidate.weight}]"
        )

    return "\n".join(
        [
            "Perform the FINAL semantic-deduplication and selection pass for a video-editing rubric.",
            "No video is attached. Use predicate meaning, the visible task instruction, and TRAINING statistics only.",
            "The holdout is untouched and unavailable.",
            "",
            "VISIBLE TASK INSTRUCTION:",
            manifest.instruction,
            "",
            "Selection requirements (all are hard gates):",
            f"- select {config.min_final_positive_items} to {config.max_final_positive_items} positive ids total;",
            f"- select {config.min_positive_per_group} to {config.max_positive_per_group} positives from each group;",
            f"- select at least {config.min_discriminators_per_group} training discriminator from every group;",
            f"- select no more than {config.max_easy_positive_items} easy/non-discriminative positives total;",
            f"- keep weighted training positive average <= {config.max_training_positive_average:.3f};",
            f"- keep oracle-vs-training positive gap >= {config.minimum_oracle_training_gap:.3f};",
            f"- keep universally passed positive weight fraction <= {config.max_universal_pass_weight_fraction:.3f};",
            f"- select at least {config.min_visual_temporal_craft_items} visual outcome/craft ids with multi_moment or whole_edit evidence;",
            f"- select no more than {config.visual_max_specific_items} visual instruction_explicit_detail ids;",
            "- the instruction is the contract and the oracle is only one valid example; never trade fairness for discrimination;",
            "- reject one-shot ingredient presence unless the visible instruction explicitly mandates that ingredient;",
            "- prefer criteria measuring continuity, clarity, progression, framing, repetition, readability, or integration over time;",
            f"- select zero to {config.max_final_penalties} penalties with combined absolute penalty <= {config.max_total_negative_penalty};",
            "- remove semantic overlaps, cross-group duplicates, and positive/penalty double counting;",
            "- never select a blocked id.",
            *candidate_lines,
            "",
            "Return only this JSON shape:",
            (
                '{"selected_positive_ids":{'
                '"visual_source_content":["V01"],'
                '"edit_structure_quality":["S01"],'
                '"audio_edit_integration":["A01"]},'
                '"selected_penalty_ids":["N01"],'
                '"removed_as_similar":[{"remove_id":"V02","overlaps_id":"V01","reason":"..."}],'
                '"notes":"..."}'
            ),
        ]
    )


def parse_selection(
    payload: dict[str, Any],
    *,
    positive_pools: dict[str, list[Candidate]],
    penalty_pool: list[Candidate],
    config: RunConfig,
    blocked_ids: set[str],
) -> dict[str, Any]:
    raw_positive = payload.get("selected_positive_ids")
    if not isinstance(raw_positive, dict):
        raise ValueError("selected_positive_ids must be an object")
    candidates_by_id = {
        candidate.candidate_id: candidate
        for pool in positive_pools.values()
        for candidate in pool
    }
    valid_by_group = {
        group: {candidate.candidate_id for candidate in pool}
        for group, pool in positive_pools.items()
    }
    selected_positive: dict[str, list[str]] = {}
    all_ids: list[str] = []
    for group in GROUP_ORDER:
        raw_ids = raw_positive.get(group)
        if not isinstance(raw_ids, list):
            raise ValueError(f"Selection for {group} must be a list")
        ids = [str(candidate_id) for candidate_id in raw_ids]
        if not config.min_positive_per_group <= len(ids) <= config.max_positive_per_group:
            raise ValueError(
                f"Selection for {group} must contain "
                f"{config.min_positive_per_group}-{config.max_positive_per_group} ids"
            )
        if len(set(ids)) != len(ids):
            raise ValueError(f"Selection for {group} contains duplicate ids")
        invalid = set(ids) - valid_by_group[group]
        if invalid:
            raise ValueError(f"Invalid ids for {group}: {sorted(invalid)}")
        if set(ids) & blocked_ids:
            raise ValueError(
                f"Selection used blocked ids: {sorted(set(ids) & blocked_ids)}"
            )
        discriminator_count = sum(
            bool(candidates_by_id[candidate_id].validation.get("discriminative"))
            for candidate_id in ids
        )
        if discriminator_count < config.min_discriminators_per_group:
            raise ValueError(
                f"Selection for {group} has {discriminator_count} discriminators; "
                f"need {config.min_discriminators_per_group}"
            )
        selected_positive[group] = ids
        all_ids.extend(ids)

    if not config.min_final_positive_items <= len(all_ids) <= config.max_final_positive_items:
        raise ValueError(
            f"Final positive selection must contain {config.min_final_positive_items}-"
            f"{config.max_final_positive_items} items, got {len(all_ids)}"
        )
    easy_count = sum(
        not bool(candidates_by_id[candidate_id].validation.get("discriminative"))
        for candidate_id in all_ids
    )
    if easy_count > config.max_easy_positive_items:
        raise ValueError(
            f"Selection contains {easy_count} easy positives; maximum is "
            f"{config.max_easy_positive_items}"
        )

    visual_candidates = {
        candidate_id: candidates_by_id[candidate_id]
        for candidate_id in selected_positive["visual_source_content"]
    }
    specific_count = sum(
        candidate.contract_type == "instruction_explicit_detail"
        for candidate in visual_candidates.values()
    )
    if specific_count > config.visual_max_specific_items:
        raise ValueError(
            f"Visual selection contains {specific_count} instruction-specific "
            f"details; maximum is {config.visual_max_specific_items}"
        )
    temporal_craft_count = sum(
        candidate.contract_type in {"instruction_outcome", "general_visual_craft"}
        and candidate.evidence_scope in {"multi_moment", "whole_edit"}
        for candidate in visual_candidates.values()
    )
    if temporal_craft_count < config.min_visual_temporal_craft_items:
        raise ValueError(
            f"Visual selection has {temporal_craft_count} multi-moment/whole-edit "
            f"outcome/craft items; need {config.min_visual_temporal_craft_items}"
        )

    raw_penalties = payload.get("selected_penalty_ids") or []
    if not isinstance(raw_penalties, list):
        raise ValueError("selected_penalty_ids must be a list")
    penalty_ids = [str(candidate_id) for candidate_id in raw_penalties]
    if len(penalty_ids) > config.max_final_penalties:
        raise ValueError("Too many selected penalties")
    valid_penalties = {candidate.candidate_id for candidate in penalty_pool}
    invalid_penalties = set(penalty_ids) - valid_penalties
    if invalid_penalties:
        raise ValueError(f"Invalid penalty ids: {sorted(invalid_penalties)}")
    if set(penalty_ids) & blocked_ids:
        raise ValueError("Selection used a blocked penalty")
    penalty_by_id = {
        candidate.candidate_id: candidate for candidate in penalty_pool
    }
    total_penalty = sum(abs(int(penalty_by_id[item].weight or -1)) for item in penalty_ids)
    if total_penalty > config.max_total_negative_penalty:
        raise ValueError(
            f"Combined negative penalty is {total_penalty}; maximum is "
            f"{config.max_total_negative_penalty}"
        )
    if len(set(all_ids + penalty_ids)) != len(all_ids + penalty_ids):
        raise ValueError("Final selection contains duplicate ids")

    selected_candidates = [candidates_by_id[item] for item in all_ids]
    selected_candidates.extend(penalty_by_id[item] for item in penalty_ids)
    training_metrics = selection_training_metrics(
        selected_candidates,
        config.validation_repetitions,
    )
    if training_metrics["solver_positive_average"] > config.max_training_positive_average:
        raise ValueError(
            "Training positive average is too high: "
            f"{training_metrics['solver_positive_average']:.4f} > "
            f"{config.max_training_positive_average:.4f}"
        )
    if training_metrics["oracle_training_positive_gap"] < config.minimum_oracle_training_gap:
        raise ValueError(
            "Oracle-training positive gap is too small: "
            f"{training_metrics['oracle_training_positive_gap']:.4f} < "
            f"{config.minimum_oracle_training_gap:.4f}"
        )
    if training_metrics["universal_pass_weight_fraction"] > config.max_universal_pass_weight_fraction:
        raise ValueError(
            "Universal-pass weight fraction is too high: "
            f"{training_metrics['universal_pass_weight_fraction']:.4f} > "
            f"{config.max_universal_pass_weight_fraction:.4f}"
        )
    return {
        "selected_positive_ids": selected_positive,
        "selected_penalty_ids": penalty_ids,
        "removed_as_similar": list(payload.get("removed_as_similar") or []),
        "notes": str(payload.get("notes", "")),
        "training_metrics": training_metrics,
        "combined_negative_penalty": total_penalty,
    }


def semantic_review_prompt(
    manifest: TaskManifest,
    selected: list[Candidate],
) -> str:
    lines = [
        "This is the last semantic-similarity safety check before fresh oracle and solver judgments.",
        "Review only the selected rubric text. Mark an id for removal when it substantially",
        "duplicates another id, double-counts the same failure across positive and negative",
        "criteria, is an exact-oracle-only detail, or is ingredient-only rather than editing quality.",
        "Related criteria are not duplicates merely because they share a group or noun.",
        "Keep distinct task-requested source categories and independent dimensions such as",
        "legibility, display time, obstruction, relevance, timing, and transition quality.",
        "Keep the clearer, more atomic, more task-grounded criterion.",
        "Set approved to true only when remove_ids is empty.",
        "If any id should be removed, set approved to false and remove the smallest possible set.",
        "Never return more than two remove_ids in one review round.",
        "",
        "VISIBLE TASK INSTRUCTION:",
        manifest.instruction,
        "",
        "SELECTED RUBRICS:",
    ]
    for candidate in selected:
        lines.append(
            f"- {candidate.candidate_id} [{candidate.polarity}; {candidate.group}]: "
            f"{candidate.predicate}"
        )
    lines.extend(
        [
            "",
            "Return only:",
            '{"approved":true,"remove_ids":[],"conflicts":[{"keep_id":"V01","remove_id":"V02","reason":"..."}]}',
        ]
    )
    return "\n".join(lines)


def parse_semantic_review(
    payload: dict[str, Any],
    valid_ids: set[str],
) -> dict[str, Any]:
    approved = payload.get("approved")
    if not isinstance(approved, bool):
        raise ValueError("approved must be a JSON boolean")
    raw_remove = payload.get("remove_ids") or []
    if not isinstance(raw_remove, list):
        raise ValueError("remove_ids must be a list")
    remove_ids = [str(item) for item in raw_remove]
    if len(remove_ids) != len(set(remove_ids)):
        raise ValueError("remove_ids contains duplicates")
    if len(remove_ids) > 2:
        raise ValueError("Semantic review may remove at most two ids per round")
    invalid = set(remove_ids) - valid_ids
    if invalid:
        raise ValueError(f"Semantic review returned invalid ids: {sorted(invalid)}")
    if approved and remove_ids:
        raise ValueError("An approved review cannot request removals")
    if not approved and not remove_ids:
        raise ValueError("A rejected review must identify at least one remove_id")
    conflicts = payload.get("conflicts") or []
    if not isinstance(conflicts, list):
        raise ValueError("conflicts must be a list")
    return {
        "approved": approved,
        "remove_ids": sorted(remove_ids),
        "conflicts": conflicts,
    }


def verify_semantic_removals(
    selected: list[Candidate],
    proposed_remove_ids: list[str],
    threshold: float,
) -> dict[str, Any]:
    by_id = {candidate.candidate_id: candidate for candidate in selected}
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    for remove_id in proposed_remove_ids:
        candidate = by_id[remove_id]
        alternatives = [
            (
                other.candidate_id,
                jaccard_similarity(candidate.predicate, other.predicate),
            )
            for other in selected
            if other.candidate_id != remove_id
        ]
        strongest_id, strongest_similarity = max(
            alternatives,
            key=lambda item: item[1],
            default=(None, 0.0),
        )
        record = {
            "removed_id": remove_id,
            "closest_id": strongest_id,
            "similarity": strongest_similarity,
        }
        if strongest_similarity >= threshold:
            record["reason"] = "locally verified high lexical overlap"
            accepted.append(record)
        else:
            record["reason"] = "text-only removal lacked deterministic duplicate evidence"
            rejected.append(record)
    return {
        "accepted": accepted,
        "accepted_ids": sorted(item["removed_id"] for item in accepted),
        "rejected": rejected,
        "rejected_ids": sorted(item["removed_id"] for item in rejected),
    }


def selected_candidates_from_ids(
    candidates_by_id: dict[str, Candidate],
    selection: dict[str, Any],
) -> list[Candidate]:
    selected = [
        candidates_by_id[candidate_id]
        for group in GROUP_ORDER
        for candidate_id in selection["selected_positive_ids"][group]
    ]
    selected.extend(
        candidates_by_id[candidate_id]
        for candidate_id in selection["selected_penalty_ids"]
    )
    return selected


def estimate_calibration_scores(
    selected: list[Candidate],
    repetitions: int,
) -> dict[str, float]:
    solver_ids = sorted(
        {
            video_id
            for candidate in selected
            for video_id in candidate.validation.get("training_votes", {})
        }
    )
    positive_total = sum(
        int(candidate.weight or 1)
        for candidate in selected
        if candidate.polarity == "positive"
    )
    scores: dict[str, float] = {}
    for solver_id in solver_ids:
        positive_points = 0.0
        penalty_points = 0
        for candidate in selected:
            votes = candidate.validation["training_votes"][solver_id]
            if candidate.polarity == "positive":
                if votes["true_count"] >= math.ceil(repetitions * 2 / 3):
                    positive_points += int(candidate.weight or 1)
            elif votes["true_count"] >= math.ceil(repetitions * 2 / 3):
                penalty_points += int(candidate.weight or -1)
        positive_score = positive_points / positive_total if positive_total else 0.0
        scores[solver_id] = max(
            0.0,
            min(1.0, positive_score + penalty_points / 100.0),
        )
    return scores


def final_semantic_selection(
    client: OpenRouterClient,
    manifest: TaskManifest,
    candidates: list[Candidate],
    config: RunConfig,
    *,
    logger: EventLogger,
) -> tuple[list[Candidate], dict[str, Any]]:
    positive_pools, penalty_pool, lexical_removals = build_selection_pools(
        candidates,
        config,
    )
    candidates_by_id = {
        candidate.candidate_id: candidate
        for pool in positive_pools.values()
        for candidate in pool
    }
    candidates_by_id.update(
        {candidate.candidate_id: candidate for candidate in penalty_pool}
    )
    blocked_ids: set[str] = set()
    rounds: list[dict[str, Any]] = []

    def validate_selection_payload(payload: dict[str, Any]) -> dict[str, Any]:
        parsed = parse_selection(
            payload,
            positive_pools=positive_pools,
            penalty_pool=penalty_pool,
            config=config,
            blocked_ids=blocked_ids,
        )
        chosen = selected_candidates_from_ids(candidates_by_id, parsed)
        parsed["estimated_calibration_scores"] = estimate_calibration_scores(
            chosen,
            config.validation_repetitions,
        )
        parsed["training_metrics"] = selection_training_metrics(
            chosen,
            config.validation_repetitions,
        )
        return parsed

    for round_index in range(1, config.semantic_review_rounds + 1):
        selection, selection_responses = validated_model_call(
            client,
            action="final_semantic_selection",
            prompt=selection_prompt(
                manifest,
                positive_pools,
                penalty_pool,
                config,
                blocked_ids,
            ),
            video_paths=[],
            temperature=0.2,
            max_tokens=5_000,
            response_format=selection_response_format(
                positive_pools, penalty_pool, config, blocked_ids
            ),
            validator=validate_selection_payload,
        )
        selected = selected_candidates_from_ids(candidates_by_id, selection)
        valid_ids = {candidate.candidate_id for candidate in selected}
        review, review_responses = validated_model_call(
            client,
            action="final_semantic_review",
            prompt=semantic_review_prompt(manifest, selected),
            video_paths=[],
            temperature=0.0,
            max_tokens=3_000,
            response_format=semantic_review_response_format(valid_ids),
            validator=lambda payload: parse_semantic_review(payload, valid_ids),
        )
        review_verification = verify_semantic_removals(
            selected,
            review["remove_ids"],
            config.lexical_similarity_threshold,
        )
        round_record = {
            "round": round_index,
            "selection": selection,
            "selection_responses": selection_responses,
            "review": review,
            "review_responses": review_responses,
            "review_verification": review_verification,
        }
        rounds.append(round_record)
        effective_remove_ids = review_verification["accepted_ids"]
        if review["approved"] or not effective_remove_ids:
            ignored = review_verification["rejected_ids"]
            positive_count = sum(
                len(items) for items in selection["selected_positive_ids"].values()
            )
            logger.log(
                f"final semantic review accepted {positive_count} positives and "
                f"{len(selection['selected_penalty_ids'])} penalties",
                ignored_unverified_remove_ids=ignored,
            )
            return selected, {
                "lexical_removals": lexical_removals,
                "rounds": rounds,
                "final_selection": selection,
            }
        blocked_ids.update(effective_remove_ids)
        logger.log(
            f"semantic review round {round_index} blocked locally verified ids "
            f"{effective_remove_ids}"
        )
        for group in GROUP_ORDER:
            available = [
                candidate
                for candidate in positive_pools[group]
                if candidate.candidate_id not in blocked_ids
            ]
            if len(available) < config.min_positive_per_group:
                raise RuntimeError(
                    f"Semantic review exhausted the {group} pool after blocking "
                    f"{sorted(blocked_ids)}"
                )
            if sum(
                bool(candidate.validation.get("discriminative"))
                for candidate in available
            ) < config.min_discriminators_per_group:
                raise RuntimeError(
                    f"Semantic review exhausted discriminators for {group} after "
                    f"blocking {sorted(blocked_ids)}"
                )

    raise RuntimeError(
        f"Final semantic review did not approve the rubric after "
        f"{config.semantic_review_rounds} rounds"
    )


def rubric_name(candidate: Candidate) -> str:
    words = [
        word
        for word in re.findall(r"[a-z0-9]+", candidate.predicate.lower())
        if word not in COMMON_SIMILARITY_WORDS
    ][:5]
    stem = "_".join(words) or candidate.candidate_id.lower()
    return f"{candidate.candidate_id.lower()}_{stem}"[:64]


def build_rubrics(
    selected: list[Candidate],
    config: RunConfig | None = None,
) -> list[dict[str, Any]]:
    active_config = config or RunConfig()
    positive_count = sum(
        candidate.polarity == "positive" for candidate in selected
    )
    if not (
        active_config.min_final_positive_items
        <= positive_count
        <= active_config.max_final_positive_items
    ):
        raise RuntimeError(
            f"Expected {active_config.min_final_positive_items}-"
            f"{active_config.max_final_positive_items} final positives, "
            f"got {positive_count}"
        )
    rubrics: list[dict[str, Any]] = []
    for group in GROUP_ORDER:
        positives = [
            candidate
            for candidate in selected
            if candidate.polarity == "positive" and candidate.group == group
        ]
        penalties = [
            candidate
            for candidate in selected
            if candidate.polarity == "negative" and candidate.group == group
        ]
        if not (
            active_config.min_positive_per_group
            <= len(positives)
            <= active_config.max_positive_per_group
        ):
            raise RuntimeError(
                f"Expected {active_config.min_positive_per_group}-"
                f"{active_config.max_positive_per_group} final positives in "
                f"{group}, got {len(positives)}"
            )
        rubrics.append(
            {
                "group": group,
                "guidance": GROUP_GUIDANCE[group],
                "items": [
                    {
                        "name": rubric_name(candidate),
                        "predicate": candidate.predicate,
                        "weight": int(candidate.weight or 1),
                    }
                    for candidate in positives
                ],
                "penalties": [
                    {
                        "name": rubric_name(candidate),
                        "predicate": candidate.predicate,
                        "penalty": int(candidate.weight or -1),
                    }
                    for candidate in penalties
                ],
            }
        )
    return rubrics


def negative_training_weight_report(
    selected: list[Candidate],
    config: RunConfig | None = None,
) -> dict[str, Any]:
    active_config = config or RunConfig()
    penalties = [
        candidate for candidate in selected if candidate.polarity == "negative"
    ]
    total_penalty = sum(abs(int(candidate.weight or -1)) for candidate in penalties)
    if total_penalty > active_config.max_total_negative_penalty:
        raise ValueError(
            f"Combined negative penalty {total_penalty} exceeds "
            f"{active_config.max_total_negative_penalty}"
        )
    return {
        "weight_source": "training_only",
        "holdout_used": False,
        "formula": (
            "-min(max_negative_penalty, max(1, ceil("
            "max_negative_penalty * training_trigger_rate * severity/5)))"
        ),
        "max_negative_penalty": active_config.max_negative_penalty,
        "max_total_negative_penalty": active_config.max_total_negative_penalty,
        "combined_absolute_penalty": total_penalty,
        "items": [
            {
                "candidate_id": candidate.candidate_id,
                "training_true_votes": candidate.validation.get(
                    "training_true_votes", 0
                ),
                "training_total_votes": candidate.validation.get(
                    "training_total_votes", 0
                ),
                "supported_solver_ids": candidate.validation.get(
                    "supported_solver_ids", []
                ),
                "severity": int(candidate.severity or 1),
                "final_penalty": int(candidate.weight or -1),
            }
            for candidate in penalties
        ],
    }


def score_videos(
    selected: list[Candidate],
    judgment: dict[str, Any],
    repetitions: int,
) -> dict[str, Any]:
    by_id = {candidate.candidate_id: candidate for candidate in selected}
    positive_total = sum(
        int(candidate.weight or 1)
        for candidate in selected
        if candidate.polarity == "positive"
    )
    scores: dict[str, Any] = {}
    for video in judgment["videos"]:
        video_id = video["video_id"]
        positive_points = 0.0
        applied_penalties = 0
        item_scores: list[dict[str, Any]] = []
        group_points = defaultdict(float)
        group_totals = defaultdict(int)
        for candidate_id, tally in judgment["tally"][video_id].items():
            candidate = by_id[candidate_id]
            passed = tally["true_count"] > repetitions / 2
            if candidate.polarity == "positive":
                weight = int(candidate.weight or 1)
                group_totals[candidate.group] += weight
                vote_fraction = tally["true_count"] / repetitions
                contribution = float(weight) if passed else 0.0
                positive_points += contribution
                group_points[candidate.group] += contribution
                item_scores.append(
                    {
                        "id": candidate_id,
                        "polarity": "positive",
                        "group": candidate.group,
                        "weight": weight,
                        "passed": passed,
                        "true_count": tally["true_count"],
                        "false_count": tally["false_count"],
                        "vote_fraction": vote_fraction,
                        "contribution": contribution,
                        "votes": tally["votes"],
                    }
                )
            else:
                penalty = int(candidate.weight or -1)
                applied = penalty if passed else 0
                applied_penalties += applied
                item_scores.append(
                    {
                        "id": candidate_id,
                        "polarity": "negative",
                        "group": candidate.group,
                        "penalty": penalty,
                        "triggered": passed,
                        "true_count": tally["true_count"],
                        "false_count": tally["false_count"],
                        "applied": applied,
                        "votes": tally["votes"],
                    }
                )
        positive_score = (
            positive_points / positive_total if positive_total else 0.0
        )
        final_score = max(
            0.0,
            min(1.0, positive_score + applied_penalties / 100.0),
        )
        scores[video_id] = {
            "role": video["role"],
            "positive_points": positive_points,
            "positive_total": positive_total,
            "positive_score": positive_score,
            "applied_penalty_points": applied_penalties,
            "score": final_score,
            "group_scores": {
                group: (
                    group_points[group] / group_totals[group]
                    if group_totals[group]
                    else 0.0
                )
                for group in GROUP_ORDER
            },
            "items": item_scores,
        }
    return scores


def evaluation_summary(
    scores: dict[str, Any],
    config: RunConfig,
    training_metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    oracle = {
        video_id: score
        for video_id, score in scores.items()
        if score["role"] == ROLE_ORACLE
    }
    holdout = {
        video_id: score
        for video_id, score in scores.items()
        if score["role"] == ROLE_HOLDOUT
    }
    if not oracle or not holdout:
        raise ValueError("Final evaluation requires oracle and holdout scores")
    oracle_scores = [score["score"] for score in oracle.values()]
    holdout_scores = [score["score"] for score in holdout.values()]
    oracle_avg = sum(oracle_scores) / len(oracle_scores)
    holdout_avg = sum(holdout_scores) / len(holdout_scores)
    oracle_protected = all(
        score["score"] >= config.oracle_score_threshold
        and all(
            group_score >= config.minimum_oracle_group_score
            for group_score in score["group_scores"].values()
        )
        and score["applied_penalty_points"] == 0
        for score in oracle.values()
    )
    holdout_suppressed = all(
        score["score"] <= config.holdout_score_threshold
        for score in holdout.values()
    )
    gap = oracle_avg - holdout_avg
    training_metrics = dict(training_metrics or {})
    training_gates_passed = (
        training_metrics.get("solver_positive_average", 1.0)
        <= config.max_training_positive_average
        and training_metrics.get("oracle_training_positive_gap", 0.0)
        >= config.minimum_oracle_training_gap
        and training_metrics.get("universal_pass_weight_fraction", 1.0)
        <= config.max_universal_pass_weight_fraction
        and training_metrics.get("easy_positive_count", config.max_easy_positive_items + 1)
        <= config.max_easy_positive_items
    )
    if not oracle_protected:
        status = "ORACLE_PROTECTION_FAILURE"
    elif not training_gates_passed:
        status = "TRAINING_DISCRIMINATION_FAILURE"
    elif holdout_avg >= config.strong_solver_review_threshold:
        status = "REVIEW_STRONG_SOLVERS"
    elif not holdout_suppressed or gap < config.minimum_score_gap:
        status = "HOLDOUT_GENERALIZATION_FAILURE"
    else:
        status = "PASS"
    return {
        "status": status,
        "oracle_average_score": oracle_avg,
        "holdout_average_score": holdout_avg,
        "oracle_holdout_gap": gap,
        "evaluation_mode": "generator4_clean_holdout",
        "holdout_is_untouched": True,
        "holdout_solver_ids": sorted(holdout),
        "holdout_solver_average_score": holdout_avg,
        "oracle_holdout_solver_gap": gap,
        "oracle_protected": oracle_protected,
        "training_discrimination_gates_passed": training_gates_passed,
        "training_metrics": training_metrics,
        "holdout_suppressed": holdout_suppressed,
        "holdout_solvers_suppressed": holdout_suppressed,
        "gap_passed": gap >= config.minimum_score_gap,
        "overall_passed": status == "PASS",
        "holdout_interpretation": (
            "The holdout is evaluated once after rubric text and weights are frozen. "
            "A high holdout score triggers review or a generalization failure; it never "
            "causes rubric reselection or reweighting."
        ),
        "thresholds": {
            "oracle_score": config.oracle_score_threshold,
            "minimum_oracle_group_score": config.minimum_oracle_group_score,
            "max_training_positive_average": config.max_training_positive_average,
            "minimum_oracle_training_gap": config.minimum_oracle_training_gap,
            "max_universal_pass_weight_fraction": config.max_universal_pass_weight_fraction,
            "solver_score": config.holdout_score_threshold,
            "minimum_score_gap": config.minimum_score_gap,
            "strong_solver_review": config.strong_solver_review_threshold,
        },
    }


def aggregate_saved_usage(*roots: Any) -> dict[str, Any]:
    totals: dict[str, Any] = {
        "successful_calls": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "video_tokens": 0,
        "reported_cost": 0.0,
    }

    def visit(value: Any) -> None:
        if isinstance(value, dict):
            usage = value.get("usage")
            if isinstance(usage, dict) and (
                "structured_attempt" in value or "attempt" in value
            ):
                totals["successful_calls"] += 1
                for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                    token_value = usage.get(key, 0)
                    if isinstance(token_value, (int, float)):
                        totals[key] += int(token_value)
                details = usage.get("prompt_tokens_details")
                if isinstance(details, dict):
                    video_tokens = details.get("video_tokens", 0)
                    if isinstance(video_tokens, (int, float)):
                        totals["video_tokens"] += int(video_tokens)
                cost = usage.get("cost", 0)
                if isinstance(cost, (int, float)):
                    totals["reported_cost"] += float(cost)
            for nested in value.values():
                visit(nested)
        elif isinstance(value, list):
            for nested in value:
                visit(nested)

    for root in roots:
        visit(root)
    return totals


def run_pipeline(
    *,
    manifest: TaskManifest,
    config: RunConfig,
    output_dir: Path,
    api_key: str,
) -> dict[str, Any]:
    output_dir = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = EventLogger(output_dir / "pipeline.log")
    started_at = utc_now()

    run_identity = {
        "generator": "rubrics-generator-4",
        "manifest_path": str(manifest.source_path),
        "task_id": manifest.task_id,
        "instruction": manifest.instruction,
        "videos": [
            {
                **video.as_dict(),
                "bytes": video.path.stat().st_size,
                "mtime_ns": video.path.stat().st_mtime_ns,
            }
            for video in manifest.videos
        ],
        "config": config.as_dict(),
    }
    identity_hash = hashlib.sha256(
        json.dumps(run_identity, sort_keys=True).encode("utf-8")
    ).hexdigest()
    identity_path = output_dir / "run_identity.json"
    if identity_path.is_file():
        previous = read_json(identity_path)
        if previous.get("identity_hash") != identity_hash:
            raise RuntimeError(
                f"Output directory belongs to a different run: {output_dir}"
            )
    else:
        atomic_write_json(
            identity_path,
            {**run_identity, "identity_hash": identity_hash},
        )

    logger.log(
        f"preparing oracle/training media for task {manifest.task_id}; "
        "holdout media is deferred until the rubric is frozen"
    )
    design_source_manifest = TaskManifest(
        task_id=manifest.task_id,
        instruction=manifest.instruction,
        videos=tuple(
            video for video in manifest.videos if video.role != ROLE_HOLDOUT
        ),
        source_path=manifest.source_path,
    )
    prepared_manifest, media_report = prepare_manifest_media(
        design_source_manifest,
        output_dir / "media",
        target_mb=config.proxy_target_mb,
        max_mb=config.proxy_max_mb,
    )
    design_proxy_manifest, _design_proxy_report = prepare_manifest_media(
        prepared_manifest,
        output_dir / "media" / "design",
        target_mb=min(config.proxy_target_mb, DESIGN_PROXY_TARGET_MB),
        max_mb=min(config.proxy_max_mb, DESIGN_PROXY_MAX_MB),
        max_width=DESIGN_PROXY_MAX_WIDTH,
        max_height=DESIGN_PROXY_MAX_HEIGHT,
    )
    design_video_paths = [
        *[video.path for video in design_proxy_manifest.by_role(ROLE_ORACLE)],
        *[video.path for video in design_proxy_manifest.by_role(ROLE_TRAINING)],
    ]
    logger.log(
        "prepared bounded multi-video design proxies",
        video_count=len(design_video_paths),
        total_bytes=sum(path.stat().st_size for path in design_video_paths),
    )
    client = OpenRouterClient(
        api_key=api_key,
        model=config.model,
        retries=config.retries,
        timeout_seconds=config.timeout_seconds,
    )

    candidates_path = output_dir / "candidates_designed.json"
    if candidates_path.is_file():
        candidates_payload = read_json(candidates_path)
        candidates = [
            Candidate.from_dict(item)
            for item in candidates_payload["candidates"]
        ]
        design_report = candidates_payload.get("design_report") or {}
        logger.log(f"loaded {len(candidates)} designed candidates")
    else:
        candidates, design_report = design_candidates(
            client,
            prepared_manifest,
            config,
            logger,
            checkpoint_path=output_dir / "candidate_design.checkpoint.json",
            positive_video_paths=design_video_paths,
        )
        atomic_write_json(
            candidates_path,
            {
                "candidates": [candidate.as_dict() for candidate in candidates],
                "design_report": design_report,
            },
        )

    validation_videos = [
        *prepared_manifest.by_role(ROLE_ORACLE),
        *calibration_solver_videos(prepared_manifest, config),
    ]
    validation = judge_candidates(
        client,
        prepared_manifest,
        config,
        stage="candidate_validation",
        candidates=candidates,
        videos=validation_videos,
        repetitions=config.validation_repetitions,
        checkpoint_path=output_dir / "candidate_validation.checkpoint.json",
        logger=logger,
    )
    analysis = analyze_candidates(
        candidates,
        validation,
        prepared_manifest,
        config,
    )

    regeneration_report: list[dict[str, Any]] = []
    regeneration_validations: list[dict[str, Any]] = []
    requirements = regeneration_requirements(candidates, config)
    for round_index in range(1, config.regeneration_rounds + 1):
        if requirements["satisfied"]:
            break
        logger.log(
            f"candidate pool failed discrimination gates; starting regeneration "
            f"round {round_index}",
            requested_groups=requirements["requested_groups"],
            global_reasons=requirements["global_reasons"],
        )
        round_path = output_dir / f"candidate_regeneration_round_{round_index}.json"
        if round_path.is_file():
            saved_round = read_json(round_path)
            new_candidates = [
                Candidate.from_dict(item)
                for item in saved_round["candidates"]
            ]
            round_design = saved_round.get("design_report") or {
                "round": round_index,
                "holdout_used": False,
            }
            logger.log(
                f"loaded {len(new_candidates)} candidates from regeneration "
                f"round {round_index}"
            )
        else:
            new_candidates, round_design = generate_regeneration_candidates(
                client,
                prepared_manifest,
                config,
                candidates,
                requirements,
                round_index,
                logger,
                positive_video_paths=design_video_paths,
            )
            atomic_write_json(
                round_path,
                {
                    "candidates": [
                        candidate.as_dict() for candidate in new_candidates
                    ],
                    "design_report": round_design,
                },
            )
        round_validation = judge_candidates(
            client,
            prepared_manifest,
            config,
            stage=f"candidate_regeneration_validation_{round_index}",
            candidates=new_candidates,
            videos=validation_videos,
            repetitions=config.validation_repetitions,
            checkpoint_path=(
                output_dir
                / f"candidate_regeneration_validation_{round_index}.checkpoint.json"
            ),
            logger=logger,
        )
        round_analysis = analyze_candidates(
            new_candidates,
            round_validation,
            prepared_manifest,
            config,
        )
        candidates.extend(new_candidates)
        regeneration_validations.append(round_validation)
        requirements_after = regeneration_requirements(candidates, config)
        round_record = {
            **round_design,
            "candidate_ids": [
                candidate.candidate_id for candidate in new_candidates
            ],
            "analysis": round_analysis,
            "requirements_after": requirements_after,
        }
        regeneration_report.append(round_record)
        requirements = requirements_after

    atomic_write_json(
        output_dir / "candidate_analysis.json",
        {
            "candidates": [candidate.as_dict() for candidate in candidates],
            "analysis": {
                candidate.candidate_id: candidate.validation
                for candidate in candidates
            },
            "initial_validation": validation,
            "regeneration_validations": regeneration_validations,
            "regeneration": regeneration_report,
            "final_requirements": requirements,
            "holdout_used": False,
        },
    )
    eligible_positives = sum(
        candidate.polarity == "positive"
        and bool(candidate.validation.get("eligible"))
        for candidate in candidates
    )
    eligible_penalties = sum(
        candidate.polarity == "negative"
        and bool(candidate.validation.get("eligible"))
        for candidate in candidates
    )
    logger.log(
        f"validation retained {eligible_positives} positives and "
        f"{eligible_penalties} penalty candidates"
    )

    if not requirements["satisfied"]:
        completed_at = utc_now()
        summary = {
            "status": "INSUFFICIENT_DISCRIMINATION",
            "overall_passed": False,
            "holdout_is_untouched": True,
            "holdout_evaluated": False,
            "reason": (
                "The oracle-safe training pool still could not satisfy RG4's "
                "discrimination contract after all regeneration rounds."
            ),
            "requirements": requirements,
        }
        report = {
            "run": {
                "task_id": manifest.task_id,
                "started_at": started_at,
                "completed_at": completed_at,
                "manifest_path": str(manifest.source_path),
                "output_dir": str(output_dir),
                "model": config.model,
                "config": config.as_dict(),
                "usage": {
                    "cumulative_from_saved_responses": aggregate_saved_usage(
                        design_report,
                        validation["records"],
                        regeneration_report,
                        *[item["records"] for item in regeneration_validations],
                    ),
                    "current_process": client.usage_snapshot(),
                },
            },
            "explicit_video_roles": [video.as_dict() for video in manifest.videos],
            "media": media_report,
            "holdout_media_prepared": False,
            "candidate_counts": {
                "designed_total": len(candidates),
                "eligible_positive": eligible_positives,
                "eligible_negative": eligible_penalties,
            },
            "candidate_regeneration": regeneration_report,
            "summary": summary,
        }
        atomic_write_json(output_dir / "rubric_pipeline_report.json", report)
        atomic_write_json(output_dir / "summary.json", summary)
        logger.log(
            "complete: insufficient discrimination; holdout was not evaluated",
            requirements=requirements,
        )
        return report

    selection_path = output_dir / "final_selection.json"
    if selection_path.is_file():
        saved_selection = read_json(selection_path)
        selected = [
            Candidate.from_dict(item)
            for item in saved_selection["selected"]
        ]
        selection_report = saved_selection["selection_report"]
        logger.log(
            f"loaded frozen final selection with {len(selected)} candidates"
        )
    else:
        selected, selection_report = final_semantic_selection(
            client,
            prepared_manifest,
            candidates,
            config,
            logger=logger,
        )

    training_metrics = validate_selected_contract(selected, config)
    positive_weight_report = {
        "strategy": "training_discrimination_dynamic_1_to_5",
        "holdout_used": False,
        "training_metrics": training_metrics,
        "final_weights": {
            candidate.candidate_id: int(candidate.weight or 1)
            for candidate in selected
            if candidate.polarity == "positive"
        },
    }
    negative_weight_report = negative_training_weight_report(selected, config)
    rubrics = build_rubrics(selected, config)
    atomic_write_json(output_dir / "rubrics.json", rubrics)
    atomic_write_json(
        selection_path,
        {
            "selected": [candidate.as_dict() for candidate in selected],
            "selection_report": selection_report,
            "positive_weighting": positive_weight_report,
            "negative_training_weighting": negative_weight_report,
            "rubric_frozen_before_holdout": True,
        },
    )

    logger.log("rubric frozen; preparing holdout media for final evaluation")
    holdout_source_manifest = TaskManifest(
        task_id=manifest.task_id,
        instruction=manifest.instruction,
        videos=manifest.by_role(ROLE_HOLDOUT),
        source_path=manifest.source_path,
    )
    prepared_holdout, holdout_media_report = prepare_manifest_media(
        holdout_source_manifest,
        output_dir / "media",
        target_mb=config.proxy_target_mb,
        max_mb=config.proxy_max_mb,
    )
    media_report = {**media_report, **holdout_media_report}
    atomic_write_json(output_dir / "media" / "media_report.json", media_report)
    prepared_manifest = TaskManifest(
        task_id=prepared_manifest.task_id,
        instruction=prepared_manifest.instruction,
        videos=(*prepared_manifest.videos, *prepared_holdout.videos),
        source_path=prepared_manifest.source_path,
    )
    final_videos = [
        *prepared_manifest.by_role(ROLE_ORACLE),
        *evaluation_solver_videos(prepared_manifest, config),
    ]
    final_judgment = judge_candidates(
        client,
        prepared_manifest,
        config,
        stage="final_frozen_rubric_oracle_holdout_check",
        candidates=selected,
        videos=final_videos,
        repetitions=config.final_repetitions,
        checkpoint_path=output_dir / "final_evaluation.checkpoint.json",
        logger=logger,
    )
    scores = score_videos(
        selected,
        final_judgment,
        config.final_repetitions,
    )
    summary = evaluation_summary(scores, config, training_metrics)
    completed_at = utc_now()
    report = {
        "run": {
            "task_id": manifest.task_id,
            "started_at": started_at,
            "completed_at": completed_at,
            "manifest_path": str(manifest.source_path),
            "output_dir": str(output_dir),
            "model": config.model,
            "config": config.as_dict(),
            "usage": {
                "cumulative_from_saved_responses": aggregate_saved_usage(
                    design_report,
                    validation["records"],
                    regeneration_report,
                    *[item["records"] for item in regeneration_validations],
                    selection_report,
                    final_judgment["records"],
                ),
                "current_process": client.usage_snapshot(),
            },
        },
        "explicit_video_roles": [
            video.as_dict() for video in prepared_manifest.videos
        ],
        "media": media_report,
        "holdout_media_prepared": True,
        "candidate_counts": {
            "designed_total": len(candidates),
            "designed_positive": sum(
                candidate.polarity == "positive" for candidate in candidates
            ),
            "designed_negative": sum(
                candidate.polarity == "negative" for candidate in candidates
            ),
            "eligible_positive": eligible_positives,
            "eligible_negative": eligible_penalties,
            "final_positive": sum(
                candidate.polarity == "positive" for candidate in selected
            ),
            "final_penalties": sum(
                candidate.polarity == "negative" for candidate in selected
            ),
        },
        "candidate_regeneration": regeneration_report,
        "final_selected_candidates": [
            candidate.as_dict() for candidate in selected
        ],
        "semantic_selection": selection_report,
        "positive_weighting": positive_weight_report,
        "negative_training_weighting": negative_weight_report,
        "rubric_frozen_before_holdout": True,
        "rubrics": rubrics,
        "final_judgment": final_judgment,
        "scores": scores,
        "summary": summary,
    }
    atomic_write_json(output_dir / "rubric_pipeline_report.json", report)
    atomic_write_json(output_dir / "summary.json", summary)
    logger.log(
        "complete",
        status=summary["status"],
        oracle_average=summary["oracle_average_score"],
        solver_average=summary["holdout_solver_average_score"],
        gap=summary["oracle_holdout_solver_gap"],
        passed=summary["overall_passed"],
    )
    return report

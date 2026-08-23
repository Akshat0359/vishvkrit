from __future__ import annotations

import dataclasses
import re
from pathlib import Path
from typing import Any

from .io_utils import read_json, resolve_path


GROUP_ORDER = (
    "visual_source_content",
    "edit_structure_quality",
    "audio_edit_integration",
)

GROUP_GUIDANCE = {
    "visual_source_content": (
        "Judge whether source-specific visual evidence communicates the requested "
        "premise, subjects, setting, action, or product clearly. Do not award "
        "points for mere ingredient presence."
    ),
    "edit_structure_quality": (
        "Judge temporal construction: selection, ordering, progression, pacing, "
        "continuity, transitions, repetition, and the ending. Do not require the "
        "oracle's exact shots or cut timing."
    ),
    "audio_edit_integration": (
        "Judge the complete soundtrack while watching the edit: dialogue or "
        "voiceover completeness, music, ambience, effects, synchronization, mix, "
        "audio joins, and the ending."
    ),
}

ROLE_ORACLE = "oracle"
ROLE_TRAINING = "training_solver"
ROLE_HOLDOUT = "holdout_solver"
ALLOWED_ROLES = {ROLE_ORACLE, ROLE_TRAINING, ROLE_HOLDOUT}


@dataclasses.dataclass(frozen=True)
class VideoSpec:
    video_id: str
    role: str
    path: Path
    source_uri: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "video_id": self.video_id,
            "role": self.role,
            "path": str(self.path),
            "source_uri": self.source_uri,
        }


@dataclasses.dataclass(frozen=True)
class TaskManifest:
    task_id: str
    instruction: str
    videos: tuple[VideoSpec, ...]
    source_path: Path

    @classmethod
    def load(cls, path: Path) -> "TaskManifest":
        path = path.expanduser().resolve()
        payload = read_json(path)
        if not isinstance(payload, dict):
            raise ValueError("Manifest must be a JSON object")

        task_id = str(payload.get("task_id", "")).strip()
        if not task_id:
            raise ValueError("Manifest requires a non-empty task_id")

        instruction = str(payload.get("instruction", "")).strip()
        instruction_path = payload.get("instruction_path")
        if instruction and instruction_path:
            raise ValueError("Use either instruction or instruction_path, not both")
        if instruction_path:
            resolved_instruction = resolve_path(str(instruction_path), path.parent)
            instruction = resolved_instruction.read_text(encoding="utf-8").strip()
        if not instruction:
            raise ValueError("Manifest requires instruction or instruction_path")

        raw_videos = payload.get("videos")
        if not isinstance(raw_videos, list):
            raise ValueError("Manifest videos must be a list")

        videos: list[VideoSpec] = []
        seen_ids: set[str] = set()
        for index, item in enumerate(raw_videos, start=1):
            if not isinstance(item, dict):
                raise ValueError(f"Video entry {index} must be an object")
            video_id = str(item.get("id", item.get("video_id", ""))).strip()
            role = str(item.get("role", "")).strip()
            raw_path = str(item.get("path", "")).strip()
            if not video_id or not re.fullmatch(r"[A-Za-z0-9_.-]+", video_id):
                raise ValueError(
                    f"Video entry {index} id must use letters, numbers, dot, underscore, or dash"
                )
            if video_id in seen_ids:
                raise ValueError(f"Duplicate video id: {video_id}")
            if role not in ALLOWED_ROLES:
                raise ValueError(
                    f"Video {video_id} role must be one of {sorted(ALLOWED_ROLES)}, got {role!r}"
                )
            if not raw_path:
                raise ValueError(f"Video {video_id} requires a local path")
            resolved = resolve_path(raw_path, path.parent)
            if not resolved.is_file():
                raise ValueError(f"Video {video_id} does not exist: {resolved}")
            seen_ids.add(video_id)
            videos.append(
                VideoSpec(
                    video_id=video_id,
                    role=role,
                    path=resolved,
                    source_uri=(
                        str(item["source_uri"]).strip()
                        if item.get("source_uri")
                        else None
                    ),
                )
            )

        counts = {
            role: sum(video.role == role for video in videos)
            for role in ALLOWED_ROLES
        }
        if counts[ROLE_ORACLE] < 1:
            raise ValueError("Manifest requires at least one explicit oracle")
        if counts[ROLE_TRAINING] < 2:
            raise ValueError("Manifest requires at least two explicit training solvers")
        if counts[ROLE_HOLDOUT] != 1:
            raise ValueError("Manifest requires exactly one explicit holdout solver")

        return cls(
            task_id=task_id,
            instruction=instruction,
            videos=tuple(videos),
            source_path=path,
        )

    def by_role(self, role: str) -> tuple[VideoSpec, ...]:
        return tuple(video for video in self.videos if video.role == role)


@dataclasses.dataclass
class Candidate:
    candidate_id: str
    polarity: str
    group: str
    predicate: str
    design_reason: str
    contract_type: str | None = None
    evidence_scope: str | None = None
    instruction_anchor: str | None = None
    alternative_valid_approaches: list[str] = dataclasses.field(
        default_factory=list
    )
    severity: int | None = None
    weight: int | None = None
    validation: dict[str, Any] = dataclasses.field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "Candidate":
        return cls(
            candidate_id=str(payload["candidate_id"]),
            polarity=str(payload["polarity"]),
            group=str(payload["group"]),
            predicate=str(payload["predicate"]),
            design_reason=str(payload.get("design_reason", "")),
            contract_type=(
                str(payload["contract_type"])
                if payload.get("contract_type") is not None
                else None
            ),
            evidence_scope=(
                str(payload["evidence_scope"])
                if payload.get("evidence_scope") is not None
                else None
            ),
            instruction_anchor=(
                str(payload["instruction_anchor"])
                if payload.get("instruction_anchor") is not None
                else None
            ),
            alternative_valid_approaches=[
                str(item)
                for item in payload.get("alternative_valid_approaches") or []
            ],
            severity=(
                int(payload["severity"])
                if payload.get("severity") is not None
                else None
            ),
            weight=(
                int(payload["weight"])
                if payload.get("weight") is not None
                else None
            ),
            validation=dict(payload.get("validation") or {}),
        )


@dataclasses.dataclass(frozen=True)
class RunConfig:
    model: str = "google/gemini-3.6-flash"
    positive_candidates_per_group: int = 12
    negative_candidate_count: int = 12
    min_final_positive_items: int = 15
    max_final_positive_items: int = 18
    min_positive_per_group: int = 3
    max_positive_per_group: int = 8
    min_discriminators_per_group: int = 1
    max_easy_positive_items: int = 7
    min_visual_temporal_craft_items: int = 3
    max_final_penalties: int = 3
    max_negative_penalty: int = 5
    max_total_negative_penalty: int = 10
    visual_max_specific_items: int = 2
    validation_repetitions: int = 3
    final_repetitions: int = 3
    batch_size: int = 5
    concurrency: int = 6
    retries: int = 5
    timeout_seconds: int = 240
    candidate_pool_per_group: int = 18
    penalty_pool_size: int = 8
    semantic_review_rounds: int = 8
    regeneration_rounds: int = 3
    regeneration_candidates_per_group: int = 6
    lexical_similarity_threshold: float = 0.84
    proxy_target_mb: float = 20.0
    proxy_max_mb: float = 25.0
    oracle_score_threshold: float = 0.85
    minimum_oracle_group_score: float = 0.60
    max_training_positive_average: float = 0.75
    minimum_oracle_training_gap: float = 0.20
    max_universal_pass_weight_fraction: float = 0.30
    holdout_score_threshold: float = 0.65
    minimum_score_gap: float = 0.20
    strong_solver_review_threshold: float = 0.90

    @classmethod
    def load(cls, path: Path | None) -> "RunConfig":
        if path is None:
            return cls()
        payload = read_json(path.expanduser().resolve())
        if not isinstance(payload, dict):
            raise ValueError("Config must be a JSON object")
        allowed = {field.name for field in dataclasses.fields(cls)}
        unknown = sorted(set(payload) - allowed)
        if unknown:
            raise ValueError(f"Unsupported config keys: {', '.join(unknown)}")
        config = cls(**payload)
        config.validate()
        return config

    def validate(self) -> None:
        positive_ints = {
            "positive_candidates_per_group": self.positive_candidates_per_group,
            "negative_candidate_count": self.negative_candidate_count,
            "min_final_positive_items": self.min_final_positive_items,
            "max_final_positive_items": self.max_final_positive_items,
            "min_positive_per_group": self.min_positive_per_group,
            "max_positive_per_group": self.max_positive_per_group,
            "min_discriminators_per_group": self.min_discriminators_per_group,
            "min_visual_temporal_craft_items": self.min_visual_temporal_craft_items,
            "validation_repetitions": self.validation_repetitions,
            "final_repetitions": self.final_repetitions,
            "batch_size": self.batch_size,
            "concurrency": self.concurrency,
            "retries": self.retries,
            "timeout_seconds": self.timeout_seconds,
            "candidate_pool_per_group": self.candidate_pool_per_group,
            "semantic_review_rounds": self.semantic_review_rounds,
            "regeneration_rounds": self.regeneration_rounds,
            "regeneration_candidates_per_group": self.regeneration_candidates_per_group,
        }
        for key, value in positive_ints.items():
            if not isinstance(value, int) or value < 1:
                raise ValueError(f"{key} must be an integer >= 1")
        nonnegative_ints = {
            "max_easy_positive_items": self.max_easy_positive_items,
            "max_final_penalties": self.max_final_penalties,
        }
        for key, value in nonnegative_ints.items():
            if not isinstance(value, int) or value < 0:
                raise ValueError(f"{key} must be an integer >= 0")
        if self.min_final_positive_items > self.max_final_positive_items:
            raise ValueError(
                "min_final_positive_items must be <= max_final_positive_items"
            )
        if self.min_positive_per_group > self.max_positive_per_group:
            raise ValueError(
                "min_positive_per_group must be <= max_positive_per_group"
            )
        group_count = len(GROUP_ORDER)
        if self.min_final_positive_items < group_count * self.min_positive_per_group:
            raise ValueError(
                "min_final_positive_items cannot be below the per-group minimum total"
            )
        if self.max_final_positive_items > group_count * self.max_positive_per_group:
            raise ValueError(
                "max_final_positive_items cannot exceed the per-group maximum total"
            )
        if self.positive_candidates_per_group < self.min_positive_per_group:
            raise ValueError(
                "positive_candidates_per_group must be >= min_positive_per_group"
            )
        if self.candidate_pool_per_group < self.max_positive_per_group:
            raise ValueError(
                "candidate_pool_per_group must be >= max_positive_per_group"
            )
        if self.max_easy_positive_items > self.max_final_positive_items:
            raise ValueError(
                "max_easy_positive_items must be <= max_final_positive_items"
            )
        if not 0 <= self.max_final_penalties <= 3:
            raise ValueError("max_final_penalties must be between 0 and 3")
        if not 1 <= self.max_negative_penalty <= 25:
            raise ValueError("max_negative_penalty must be between 1 and 25")
        maximum_total_penalty = self.max_negative_penalty * max(
            1, self.max_final_penalties
        )
        if not (
            self.max_negative_penalty
            <= self.max_total_negative_penalty
            <= maximum_total_penalty
        ):
            raise ValueError(
                "max_total_negative_penalty must be between "
                "max_negative_penalty and "
                "max_negative_penalty * max(1, max_final_penalties)"
            )
        if not 0 <= self.visual_max_specific_items <= self.max_positive_per_group:
            raise ValueError(
                "visual_max_specific_items must be between 0 and "
                "max_positive_per_group"
            )
        if self.min_visual_temporal_craft_items > self.max_positive_per_group:
            raise ValueError(
                "min_visual_temporal_craft_items must be <= max_positive_per_group"
            )
        if not 0 < self.lexical_similarity_threshold <= 1:
            raise ValueError("lexical_similarity_threshold must be in (0, 1]")
        if not 0 < self.proxy_target_mb <= self.proxy_max_mb:
            raise ValueError("proxy_target_mb must be positive and <= proxy_max_mb")
        for key in (
            "oracle_score_threshold",
            "minimum_oracle_group_score",
            "max_training_positive_average",
            "minimum_oracle_training_gap",
            "max_universal_pass_weight_fraction",
            "holdout_score_threshold",
            "minimum_score_gap",
            "strong_solver_review_threshold",
        ):
            value = getattr(self, key)
            if not 0 <= value <= 1:
                raise ValueError(f"{key} must be between 0 and 1")

    def as_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

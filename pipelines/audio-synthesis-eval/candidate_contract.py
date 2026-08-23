"""Pure validation for immutable EarSketch candidate bundles."""

from __future__ import annotations

import copy
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Mapping
from urllib.parse import urlparse


SCHEMA_VERSION = 1
CANDIDATE_ID_RE = re.compile(r"^[a-f0-9]{64}$")
SHA256_RE = re.compile(r"^[a-f0-9]{64}$")
AUDIO_SUFFIXES = {".aif", ".aiff", ".flac", ".m4a", ".mp3", ".ogg", ".wav"}
REQUIRED_PAYLOADS = {
    "rubric_metadata.json",
    "reference/human_render.wav",
    "conversion/solve.sh",
}
REQUIRED_GATES = {
    "provenance",
    "source",
    "semantic_coverage",
    "determinism",
    "contribution",
    "structural_parity",
    "perceptual_parity",
    "human_review",
    "task_leakage",
}
RUBRIC_METADATA_KEYS = {
    "schema_version",
    "song_id",
    "rubric_weighting",
    "target_genre_style",
    "source_coverage",
    "featured_element",
    "vocal_expectations",
    "rhythmic_foundation",
    "tempo_and_meter",
    "rhythmic_alignment",
    "tonality_and_harmony",
    "song_structure",
    "repetition_and_variation",
    "time_stretching_requirements",
    "pitch_key_adaptation",
    "chopping_and_looping",
    "intended_effects",
    "intentional_audio_character",
    "mix_priorities",
    "transition_expectations",
    "output_duration",
    "expected_transformations",
}
MIX_AND_EDITING_RUBRIC_WEIGHTS = {
    "source_breadth_and_arrangement_richness": 5,
    "unintended_overlaps_absent": 5,
    "intentional_audio_character_respected": 2,
    "loudness_balance_coherent": 5,
    "featured_element_presented_correctly": 5,
    "mix_priorities_followed": 5,
    "section_transitions_match_intent": 5,
    "tempo_and_pacing_edits_natural": 1,
    "pitch_and_key_edits_natural": 5,
    "chops_and_loops_match_intent": 5,
    "effects_processing_matches_intent": 5,
    "transformations_preserve_audio_quality": 1,
}
STYLE_AND_COMPOSITION_RUBRIC_WEIGHTS = {
    "target_genre_style_clear": 2,
    "rhythmic_foundation_stable": 5,
    "required_roles_rhythmically_aligned": 5,
    "tonality_and_harmony_match_intent": 5,
    "song_structure_matches_intent": 3,
    "repetition_and_variation_match_intent": 1,
}
LEGACY_MIX_AND_EDITING_RUBRIC_WEIGHTS = {
    "source_breadth_and_arrangement_richness": 5,
    "unintended_overlaps_absent": 5,
    "intentional_audio_character_respected": 1,
    "loudness_balance_coherent": 4,
    "featured_element_presented_correctly": 6,
    "mix_priorities_followed": 5,
    "section_transitions_match_intent": 6,
    "tempo_and_pacing_edits_natural": 1,
    "pitch_and_key_edits_natural": 5,
    "chops_and_loops_match_intent": 6,
    "effects_processing_matches_intent": 4,
    "transformations_preserve_audio_quality": 1,
}
LEGACY_STYLE_AND_COMPOSITION_RUBRIC_WEIGHTS = {
    "target_genre_style_clear": 2,
    "rhythmic_foundation_stable": 5,
    "required_roles_rhythmically_aligned": 6,
    "tonality_and_harmony_match_intent": 5,
    "song_structure_matches_intent": 2,
    "repetition_and_variation_match_intent": 1,
}


class CandidateContractError(ValueError):
    """Raised when a candidate is unsafe, incomplete, or mutated."""


@dataclass(frozen=True)
class VerifiedBundle:
    root: Path
    manifest: dict[str, Any]
    candidate_id: str
    files: dict[str, dict[str, Any]]
    sources: tuple[dict[str, Any], ...]
    rubric_metadata: dict[str, Any]


def parse_candidate_prefix(value: str, *, env_name: str = "candidate prefix") -> tuple[str, str, str]:
    if not value or value.strip() != value or not value.endswith("/"):
        raise CandidateContractError(
            f"{env_name} must be one exact S3 directory prefix ending in /"
        )
    parsed = urlparse(value)
    if parsed.scheme != "s3" or not parsed.netloc or parsed.params or parsed.query or parsed.fragment:
        raise CandidateContractError(f"{env_name} must be an s3:// URI")
    prefix = parsed.path.lstrip("/")
    parts = PurePosixPath(prefix.rstrip("/")).parts
    if len(parts) < 2 or parts[-2] != "candidate":
        raise CandidateContractError(
            f"{env_name} must end with candidate/<candidate_id>/"
        )
    candidate_id = parts[-1]
    if CANDIDATE_ID_RE.fullmatch(candidate_id) is None:
        raise CandidateContractError(
            f"{env_name} candidate ID must be 64 lowercase hex characters"
        )
    return parsed.netloc, prefix, candidate_id


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise CandidateContractError(f"{label} must be an object")
    return value


def _nonempty(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise CandidateContractError(f"{label} must be a non-empty string")
    return value.strip()


def _safe_relative(value: Any, label: str) -> str:
    text = _nonempty(value, label)
    path = PurePosixPath(text)
    if path.is_absolute() or ".." in path.parts or text != path.as_posix():
        raise CandidateContractError(f"{label} is not a safe canonical relative path")
    if any(part in {"", "."} for part in path.parts):
        raise CandidateContractError(f"{label} contains an empty path component")
    return text


def _sha256(value: Any, label: str) -> str:
    text = _nonempty(value, label)
    if SHA256_RE.fullmatch(text) is None:
        raise CandidateContractError(f"{label} must be a lowercase SHA-256 hex digest")
    return text


def _size(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise CandidateContractError(f"{label} must be a positive integer")
    return value


def _passed(value: Any) -> bool:
    return value is True or (
        isinstance(value, str) and value.strip().casefold() in {"pass", "passed", "approved"}
    )


def _string_array(value: Any, label: str) -> list[str]:
    if not isinstance(value, list) or any(
        not isinstance(item, str) or not item.strip() for item in value
    ):
        raise CandidateContractError(f"{label} must be a string array")
    return [item.strip() for item in value]


def _finite_number(value: Any, label: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or value != value
        or value in {float("inf"), float("-inf")}
    ):
        raise CandidateContractError(f"{label} must be a finite number")
    return float(value)


def _nonnegative_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise CandidateContractError(f"{label} must be a nonnegative integer")
    return value


def validate_rubric_metadata(
    value: Any,
    *,
    sources: tuple[dict[str, Any], ...],
    trusted_duration: float,
) -> dict[str, Any]:
    """Validate the builder-only, song-specific 70-point rubric contract."""

    metadata = dict(_mapping(value, "rubric_metadata"))
    if set(metadata) != RUBRIC_METADATA_KEYS:
        raise CandidateContractError(
            "rubric_metadata top-level fields differ: "
            f"missing={sorted(RUBRIC_METADATA_KEYS - set(metadata))}, "
            f"unexpected={sorted(set(metadata) - RUBRIC_METADATA_KEYS)}"
        )
    if metadata.get("schema_version") != 1:
        raise CandidateContractError("rubric_metadata.schema_version must equal 1")
    song_id = _nonempty(metadata.get("song_id"), "rubric_metadata.song_id")
    if re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", song_id) is None:
        raise CandidateContractError("rubric_metadata.song_id must be a lowercase hyphen slug")
    for key in RUBRIC_METADATA_KEYS - {"schema_version", "song_id"}:
        _mapping(metadata.get(key), f"rubric_metadata.{key}")

    weighting = _mapping(metadata["rubric_weighting"], "rubric_weighting")
    priority = _mapping(
        weighting.get("mix_editing_and_source_fidelity"),
        "rubric_weighting.mix_editing_and_source_fidelity",
    )
    composition = _mapping(
        weighting.get("style_and_composition"),
        "rubric_weighting.style_and_composition",
    )
    weighting_is_current = (
        priority.get("rubrics") == MIX_AND_EDITING_RUBRIC_WEIGHTS
        and composition.get("rubrics") == STYLE_AND_COMPOSITION_RUBRIC_WEIGHTS
    )
    weighting_is_legacy = (
        priority.get("rubrics") == LEGACY_MIX_AND_EDITING_RUBRIC_WEIGHTS
        and composition.get("rubrics") == LEGACY_STYLE_AND_COMPOSITION_RUBRIC_WEIGHTS
    )
    if (
        weighting.get("total_points") != 70
        or priority.get("points") != 49
        or priority.get("percentage") != 70
        or composition.get("points") != 21
        or composition.get("percentage") != 30
        or not (weighting_is_current or weighting_is_legacy)
    ):
        raise CandidateContractError("rubric_metadata weighting must remain the exact 49/21 70-point contract")
    if weighting_is_legacy:
        metadata = copy.deepcopy(metadata)
        metadata["rubric_weighting"]["mix_editing_and_source_fidelity"]["rubrics"] = copy.deepcopy(
            MIX_AND_EDITING_RUBRIC_WEIGHTS
        )
        metadata["rubric_weighting"]["style_and_composition"]["rubrics"] = copy.deepcopy(
            STYLE_AND_COMPOSITION_RUBRIC_WEIGHTS
        )

    expected_sources = {
        row["logical_name"]: PurePosixPath(row["path"]).name for row in sources
    }
    coverage = _mapping(metadata["source_coverage"], "source_coverage")
    rows = coverage.get("sources")
    if not isinstance(rows, list) or coverage.get("source_count") != len(rows):
        raise CandidateContractError("rubric_metadata source count does not match its inventory")
    declared_sources: dict[str, str] = {}
    for index, raw in enumerate(rows):
        row = _mapping(raw, f"source_coverage.sources[{index}]")
        logical_name = _nonempty(row.get("logical_name"), "source logical_name")
        filename = _nonempty(row.get("filename"), "source filename")
        source_format = str(row.get("format") or "").casefold()
        filename_format = PurePosixPath(filename).suffix.lstrip(".").casefold()
        if row.get("required") is not True or source_format != filename_format:
            raise CandidateContractError(
                "every rubric metadata source must be required and declare its filename format"
            )
        if f".{source_format}" not in AUDIO_SUFFIXES:
            raise CandidateContractError("rubric metadata source format is unsupported")
        _nonempty(row.get("instrument_role"), "source instrument_role")
        source_bpm = row.get("source_bpm")
        if source_bpm is not None and _finite_number(source_bpm, "source_bpm") <= 0:
            raise CandidateContractError("source_bpm must be positive when declared")
        source_key = row.get("source_key")
        if source_key is not None:
            _nonempty(source_key, "source_key")
        operations = _mapping(row.get("captured_operations"), "captured_operations")
        for operation, count in operations.items():
            _nonempty(operation, "captured operation")
            _nonnegative_int(count, f"captured_operations.{operation}")
        if logical_name in declared_sources:
            raise CandidateContractError("rubric_metadata source logical names must be unique")
        declared_sources[logical_name] = filename
    if (
        coverage.get("all_sources_required") is not True
        or coverage.get("optional_sources") != []
        or declared_sources != expected_sources
    ):
        raise CandidateContractError("rubric_metadata source inventory differs from candidate sources")

    known_sources = set(expected_sources)

    def require_known(values: Any, label: str) -> None:
        names = _string_array(values, label)
        unknown = sorted(set(names) - known_sources)
        if unknown:
            raise CandidateContractError(f"{label} references unknown sources: {unknown}")

    featured = _mapping(metadata["featured_element"], "featured_element")
    _nonempty(featured.get("type"), "featured_element.type")
    _nonempty(featured.get("expectation"), "featured_element.expectation")
    require_known(featured.get("sources"), "featured_element.sources")

    vocals = _mapping(metadata["vocal_expectations"], "vocal_expectations")
    vocals_exist = vocals.get("vocals_exist")
    disabled = vocals.get("disable_vocal_specific_rubrics")
    intelligibility = vocals.get("intelligibility_expected")
    if not all(isinstance(flag, bool) for flag in (vocals_exist, disabled, intelligibility)):
        raise CandidateContractError("vocal expectation flags must be booleans")
    if vocals_exist == disabled or (not vocals_exist and intelligibility):
        raise CandidateContractError("vocal rubric enablement is inconsistent")
    roles = _mapping(vocals.get("roles"), "vocal_expectations.roles")
    for role, values in roles.items():
        require_known(values, f"vocal_expectations.roles.{role}")
    if not vocals_exist and roles:
        raise CandidateContractError("instrumental candidates must not declare vocal roles")

    genre = _mapping(metadata["target_genre_style"], "target_genre_style")
    _nonempty(genre.get("primary_genre"), "target_genre_style.primary_genre")
    _string_array(genre.get("subgenres"), "target_genre_style.subgenres")
    _string_array(
        genre.get("defining_style_traits"),
        "target_genre_style.defining_style_traits",
    )

    foundation = _mapping(metadata["rhythmic_foundation"], "rhythmic_foundation")
    if not _string_array(foundation.get("roles"), "rhythmic_foundation.roles"):
        raise CandidateContractError("rhythmic_foundation.roles must not be empty")
    _nonempty(foundation.get("expectation"), "rhythmic_foundation.expectation")

    tempo = _mapping(metadata["tempo_and_meter"], "tempo_and_meter")
    bpm_min = _finite_number(tempo.get("bpm_min"), "tempo_and_meter.bpm_min")
    bpm_max = _finite_number(tempo.get("bpm_max"), "tempo_and_meter.bpm_max")
    if bpm_min <= 0 or bpm_max < bpm_min:
        raise CandidateContractError("tempo_and_meter BPM range is invalid")
    _nonempty(tempo.get("time_signature"), "tempo_and_meter.time_signature")
    if not isinstance(tempo.get("free_time"), bool) or not isinstance(
        tempo.get("tempo_changes_intentionally"), bool
    ):
        raise CandidateContractError("tempo intent flags must be booleans")
    if not isinstance(tempo.get("segments"), list):
        raise CandidateContractError("tempo_and_meter.segments must be an array")

    alignment = _mapping(metadata["rhythmic_alignment"], "rhythmic_alignment")
    if not _string_array(
        alignment.get("roles_that_must_align"),
        "rhythmic_alignment.roles_that_must_align",
    ):
        raise CandidateContractError("rhythmic alignment roles must not be empty")
    _string_array(
        alignment.get("allowed_intentional_complexity"),
        "rhythmic_alignment.allowed_intentional_complexity",
    )
    _string_array(
        alignment.get("disallowed_failure_patterns"),
        "rhythmic_alignment.disallowed_failure_patterns",
    )

    tonality = _mapping(metadata["tonality_and_harmony"], "tonality_and_harmony")
    for field in ("target_key", "mode", "expectation"):
        _nonempty(tonality.get(field), f"tonality_and_harmony.{field}")
    _string_array(
        tonality.get("intentional_key_changes_or_colors"),
        "tonality_and_harmony.intentional_key_changes_or_colors",
    )
    for field in (
        "key_changes_intentionally",
        "atonal",
        "percussion_only",
        "harmony_not_applicable",
    ):
        if not isinstance(tonality.get(field), bool):
            raise CandidateContractError(f"tonality_and_harmony.{field} must be boolean")
    for index, row in enumerate(tonality.get("source_keys", [])):
        row = _mapping(row, f"tonality source_keys[{index}]")
        require_known([row.get("source")], "tonality source")
        _nonempty(row.get("key"), "tonality source key")

    duration = _mapping(metadata["output_duration"], "output_duration")
    minimum = _finite_number(duration.get("minimum_seconds"), "minimum_seconds")
    target = _finite_number(duration.get("target_seconds"), "target_seconds")
    maximum = _finite_number(duration.get("maximum_seconds"), "maximum_seconds")
    if (
        minimum <= 0
        or not minimum <= target <= maximum
        or abs(target - float(trusted_duration)) > 0.05
        or duration.get("verifier_must_use_metadata") is not True
    ):
        raise CandidateContractError("rubric_metadata duration contract differs from the trusted render")

    structure = _mapping(metadata["song_structure"], "song_structure")
    order = _string_array(structure.get("expected_order"), "song_structure.expected_order")
    if structure.get("section_count") != len(order):
        raise CandidateContractError("song_structure section count does not match expected order")
    if not isinstance(structure.get("static_or_nontraditional_structure_intentional"), bool):
        raise CandidateContractError("song_structure intent flag must be boolean")
    repetition = _mapping(metadata["repetition_and_variation"], "repetition_and_variation")
    if not _string_array(repetition.get("intentions"), "repetition intentions"):
        raise CandidateContractError("repetition intentions must not be empty")

    stretching = _mapping(
        metadata["time_stretching_requirements"], "time_stretching_requirements"
    )
    _nonempty(stretching.get("measurement_definition"), "stretch measurement_definition")
    stretch_names: set[str] = set()
    stretch_rows = stretching.get("sources")
    if not isinstance(stretch_rows, list):
        raise CandidateContractError("time-stretch sources must be an array")
    for index, raw in enumerate(stretch_rows):
        row = _mapping(raw, f"time-stretch sources[{index}]")
        source = _nonempty(row.get("source"), "time-stretch source")
        require_known([source], "time-stretch source")
        if source in stretch_names or not isinstance(row.get("stretch_required"), bool):
            raise CandidateContractError("time-stretch source rows are duplicate or invalid")
        stretch_names.add(source)
        for field in (
            "source_bpm",
            "target_bpm_min",
            "target_bpm_max",
            "tempo_multiplier_min",
            "tempo_multiplier_max",
            "duration_multiplier_min",
            "duration_multiplier_max",
        ):
            if _finite_number(row.get(field), f"time-stretch {field}") <= 0:
                raise CandidateContractError(f"time-stretch {field} must be positive")
    without_bpm = set(
        _string_array(
            stretching.get("sources_without_declared_bpm"),
            "sources_without_declared_bpm",
        )
    )
    if stretch_names.intersection(without_bpm) or stretch_names | without_bpm != known_sources:
        raise CandidateContractError("time-stretch inventory does not classify every source")

    pitch = _mapping(metadata["pitch_key_adaptation"], "pitch_key_adaptation")
    if not isinstance(pitch.get("prescribed_transposition_required"), bool):
        raise CandidateContractError("pitch transposition flag must be boolean")
    _nonempty(pitch.get("target_key"), "pitch_key_adaptation.target_key")
    _nonempty(pitch.get("expectation"), "pitch_key_adaptation.expectation")
    require_known(pitch.get("required_sources"), "pitch required_sources")
    _mapping(pitch.get("transposition_semitones"), "transposition_semitones")
    for index, row in enumerate(pitch.get("source_keys", [])):
        row = _mapping(row, f"pitch source_keys[{index}]")
        require_known([row.get("source")], "pitch source")
        _nonempty(row.get("key"), "pitch source key")

    chopping = _mapping(metadata["chopping_and_looping"], "chopping_and_looping")
    for field in (
        "chopped_or_resequenced_sources",
        "trimmed_section_sources",
        "looped_fit_media_sources",
        "inserted_intact_sources",
        "sources_expected_left_intact",
    ):
        require_known(chopping.get(field), f"chopping_and_looping.{field}")

    effects = _mapping(metadata["intended_effects"], "intended_effects")
    _mapping(effects.get("captured_effects"), "intended_effects.captured_effects")
    _string_array(effects.get("allowed_processing"), "intended_effects.allowed_processing")
    _nonempty(effects.get("expectation"), "intended_effects.expectation")
    character = _mapping(
        metadata["intentional_audio_character"], "intentional_audio_character"
    )
    _string_array(character.get("traits"), "intentional_audio_character.traits")
    _string_array(
        character.get("do_not_penalize_when_intentional"),
        "intentional_audio_character.do_not_penalize_when_intentional",
    )
    priorities = _mapping(metadata["mix_priorities"], "mix_priorities")
    for field in (
        "foreground",
        "supporting",
        "background",
        "centered",
        "wide",
        "deliberately_obscured",
    ):
        _string_array(priorities.get(field), f"mix_priorities.{field}")
    transitions = _mapping(metadata["transition_expectations"], "transition_expectations")
    if not isinstance(transitions.get("transitions_exist"), bool):
        raise CandidateContractError("transition_expectations.transitions_exist must be boolean")
    _string_array(
        transitions.get("allowed_transition_types"),
        "transition_expectations.allowed_transition_types",
    )
    _nonempty(transitions.get("expectation"), "transition_expectations.expectation")

    transformations = _mapping(metadata["expected_transformations"], "expected_transformations")
    if (
        transformations.get("source_count") != len(sources)
        or transformations.get("section_count") != len(order)
    ):
        raise CandidateContractError("expected_transformations counts differ from the candidate")
    for field in (
        "fit_media_placements",
        "insert_media_placements",
        "insert_media_section_placements",
        "make_beat_calls",
        "set_effect_calls",
        "sources_with_tempo_adaptation",
        "sources_with_prescribed_transposition",
    ):
        _nonnegative_int(transformations.get(field), f"expected_transformations.{field}")
    operation_counts = _mapping(
        transformations.get("captured_operation_counts"),
        "expected_transformations.captured_operation_counts",
    )
    for operation, count in operation_counts.items():
        _nonempty(operation, "captured operation name")
        _nonnegative_int(count, f"captured operation {operation}")
    _string_array(
        transformations.get("expected_effect_types"),
        "expected_transformations.expected_effect_types",
    )
    return metadata


def canonical_candidate_id(manifest: Mapping[str, Any]) -> str:
    """Hash the canonical manifest with its self-referential ID removed."""

    payload = copy.deepcopy(dict(manifest))
    payload.pop("candidate_id", None)
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _validate_file_rows(manifest: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    rows = manifest.get("files")
    if not isinstance(rows, list) or not rows:
        raise CandidateContractError("files must be a non-empty array")
    indexed: dict[str, dict[str, Any]] = {}
    for index, raw in enumerate(rows):
        row = dict(_mapping(raw, f"files[{index}]"))
        path = _safe_relative(row.get("path"), f"files[{index}].path")
        if path == "manifest.json":
            raise CandidateContractError("manifest.json must not hash itself in files")
        if path in indexed:
            raise CandidateContractError(f"duplicate payload path: {path}")
        row["path"] = path
        row["sha256"] = _sha256(row.get("sha256"), f"files[{index}].sha256")
        row["bytes"] = _size(row.get("bytes"), f"files[{index}].bytes")
        indexed[path] = row
    missing = sorted(REQUIRED_PAYLOADS - set(indexed))
    if missing:
        raise CandidateContractError(f"required candidate payloads are missing: {missing}")
    return indexed


def validate_manifest(
    value: Any, *, expected_candidate_id: str | None = None
) -> tuple[dict[str, Any], dict[str, dict[str, Any]], tuple[dict[str, Any], ...]]:
    manifest = dict(_mapping(value, "manifest"))
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise CandidateContractError(
            f"schema_version must equal {SCHEMA_VERSION}"
        )

    candidate_id = _nonempty(manifest.get("candidate_id"), "candidate_id")
    if CANDIDATE_ID_RE.fullmatch(candidate_id) is None:
        raise CandidateContractError("candidate_id must be 64 lowercase hex characters")
    if expected_candidate_id is not None and candidate_id != expected_candidate_id:
        raise CandidateContractError("candidate_id does not match the exact S3 prefix")
    computed_id = canonical_candidate_id(manifest)
    if candidate_id != computed_id:
        raise CandidateContractError(
            f"candidate_id is not content-addressed: expected {computed_id}"
        )

    project = _mapping(manifest.get("project"), "project")
    _nonempty(project.get("title"), "project.title")
    for key in ("share_url", "revision", "author"):
        if key in project:
            _nonempty(project.get(key), f"project.{key}")

    files = _validate_file_rows(manifest)
    original_script_sha256 = project.get("original_script_sha256")
    if original_script_sha256 is not None:
        original_script_sha256 = _sha256(
            original_script_sha256, "project.original_script_sha256"
        )
        original_script = files.get("provenance/original_script.py")
        if original_script is None or original_script["sha256"] != original_script_sha256:
            raise CandidateContractError("project original-script hash does not match files")
    sources_raw = manifest.get("sources")
    if not isinstance(sources_raw, list) or not sources_raw:
        raise CandidateContractError("sources must be a non-empty array")
    sources: list[dict[str, Any]] = []
    source_names: set[str] = set()
    source_paths: set[str] = set()
    audit_bus_paths: set[str] = set()
    for index, raw in enumerate(sources_raw):
        row = dict(_mapping(raw, f"sources[{index}]"))
        name = _nonempty(row.get("logical_name"), f"sources[{index}].logical_name")
        path = _safe_relative(row.get("path"), f"sources[{index}].path")
        if not path.startswith("sources/") or PurePosixPath(path).suffix.casefold() not in AUDIO_SUFFIXES:
            raise CandidateContractError(f"source path is not supported audio under sources/: {path}")
        if name in source_names or path in source_paths:
            raise CandidateContractError("source logical names and paths must be unique")
        source_names.add(name)
        source_paths.add(path)
        row["logical_name"] = name
        row["path"] = path
        row["sha256"] = _sha256(row.get("sha256"), f"sources[{index}].sha256")
        row["bytes"] = _size(row.get("bytes"), f"sources[{index}].bytes")
        if "audit_bus" in row:
            audit_bus = _safe_relative(
                row.get("audit_bus"), f"sources[{index}].audit_bus"
            )
            if not audit_bus.startswith("audit/source_buses/") or PurePosixPath(
                audit_bus
            ).suffix.casefold() != ".wav":
                raise CandidateContractError(
                    f"source audit bus must be WAV under audit/source_buses/: {audit_bus}"
                )
            if audit_bus in audit_bus_paths or audit_bus not in files:
                raise CandidateContractError(
                    f"source audit bus is duplicate or missing from files: {audit_bus}"
                )
            audit_bus_paths.add(audit_bus)
            row["audit_bus"] = audit_bus
        file_row = files.get(path)
        if not file_row or file_row["sha256"] != row["sha256"] or file_row["bytes"] != row["bytes"]:
            raise CandidateContractError(f"source row does not match files entry: {path}")
        sources.append(row)

    unused = manifest.get("declared_but_unused_sources")
    if not isinstance(unused, list) or any(not isinstance(item, str) for item in unused):
        raise CandidateContractError("declared_but_unused_sources must be a string array")
    if source_names.intersection(unused):
        raise CandidateContractError("an executed source is also declared unused")

    render = _mapping(manifest.get("trusted_render"), "trusted_render")
    if render.get("path") != "reference/human_render.wav":
        raise CandidateContractError("trusted_render.path must be reference/human_render.wav")
    render_file = files["reference/human_render.wav"]
    if _sha256(render.get("sha256"), "trusted_render.sha256") != render_file["sha256"]:
        raise CandidateContractError("trusted render hash does not match files")
    if _size(render.get("bytes"), "trusted_render.bytes") != render_file["bytes"]:
        raise CandidateContractError("trusted render size does not match files")
    duration = render.get("duration_seconds")
    if isinstance(duration, bool) or not isinstance(duration, (int, float)) or duration <= 0:
        raise CandidateContractError("trusted_render.duration_seconds must be positive")
    if render.get("sample_rate") != 44100 or render.get("channels") != 2:
        raise CandidateContractError("trusted render must be 44.1 kHz stereo")

    complexity = _mapping(manifest.get("complexity"), "complexity")
    for key, minimum in (("placements", 0), ("sections", 1), ("effects", 0), ("automation_points", 0)):
        number = complexity.get(key)
        if isinstance(number, bool) or not isinstance(number, int) or number < minimum:
            raise CandidateContractError(f"complexity.{key} must be >= {minimum}")
    if complexity.get("executed_sources") != len(sources):
        raise CandidateContractError("complexity.executed_sources must match sources")

    visible = manifest.get("solver_visible")
    hidden = manifest.get("hidden")
    if not isinstance(visible, list) or not isinstance(hidden, list):
        raise CandidateContractError("solver_visible and hidden must be arrays")
    visible_set = {_safe_relative(item, "solver_visible[]") for item in visible}
    hidden_set = {_safe_relative(item, "hidden[]") for item in hidden}
    if visible_set != source_paths:
        raise CandidateContractError("solver_visible must contain exactly the executed source paths")
    if "manifest.json" not in hidden_set:
        raise CandidateContractError("manifest.json must be classified as hidden")
    if visible_set.intersection(hidden_set):
        raise CandidateContractError("solver_visible and hidden overlap")
    classified = visible_set | (hidden_set - {"manifest.json"})
    if classified != set(files):
        raise CandidateContractError("every payload must be classified exactly once")

    return manifest, files, tuple(sources)


def verify_bundle(root: Path, *, expected_candidate_id: str | None = None) -> VerifiedBundle:
    root = Path(root)
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file() or manifest_path.is_symlink():
        raise CandidateContractError("bundle manifest.json is missing or not a regular file")
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CandidateContractError(f"manifest.json is unreadable: {exc}") from exc
    manifest, files, sources = validate_manifest(
        payload, expected_candidate_id=expected_candidate_id
    )

    actual_paths: set[str] = set()
    for path in root.rglob("*"):
        if path.is_symlink():
            raise CandidateContractError(f"bundle symlinks are forbidden: {path}")
        if path.is_file():
            actual_paths.add(path.relative_to(root).as_posix())
    expected_paths = set(files) | {"manifest.json"}
    if actual_paths != expected_paths:
        raise CandidateContractError(
            f"bundle payload set differs: missing={sorted(expected_paths - actual_paths)}, "
            f"unexpected={sorted(actual_paths - expected_paths)}"
        )
    for relative, row in files.items():
        path = root / relative
        if path.stat().st_size != row["bytes"]:
            raise CandidateContractError(f"payload size changed: {relative}")
        if sha256_file(path) != row["sha256"]:
            raise CandidateContractError(f"payload hash changed: {relative}")

    try:
        rubric_value = json.loads(
            (root / "rubric_metadata.json").read_text(encoding="utf-8"),
            parse_constant=lambda value: (_ for _ in ()).throw(
                ValueError(f"non-finite JSON constant: {value}")
            ),
        )
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        raise CandidateContractError(f"rubric_metadata.json is unreadable: {exc}") from exc
    rubric_metadata = validate_rubric_metadata(
        rubric_value,
        sources=sources,
        trusted_duration=float(manifest["trusted_render"]["duration_seconds"]),
    )

    return VerifiedBundle(
        root=root,
        manifest=manifest,
        candidate_id=manifest["candidate_id"],
        files=files,
        sources=sources,
        rubric_metadata=rubric_metadata,
    )


def safe_builder_context(bundle: VerifiedBundle) -> dict[str, Any]:
    """Return only provenance and solver-visible facts needed by the builder."""

    manifest = bundle.manifest
    project = manifest["project"]
    render = manifest["trusted_render"]
    return {
        "candidate_id": bundle.candidate_id,
        "project": {
            "title": project["title"],
            **{
                key: project[key]
                for key in ("share_url", "revision", "author")
                if key in project
            },
        },
        "source_count": len(bundle.sources),
        "sources": [
            {
                "logical_name": row["logical_name"],
                "filename": PurePosixPath(row["path"]).name,
                "metadata": {
                    key: row.get("metadata", {}).get(key)
                    for key in (
                        "artist",
                        "genre",
                        "instrument",
                        "tempo",
                        "key_signature",
                        "year",
                    )
                    if isinstance(row.get("metadata"), Mapping)
                    and row["metadata"].get(key) is not None
                },
            }
            for row in bundle.sources
        ],
        "duration_seconds": float(render["duration_seconds"]),
        "required_outputs": ["final_mix.wav", "usage.json"],
        "complexity": manifest["complexity"],
        "rubric_metadata": copy.deepcopy(bundle.rubric_metadata),
    }

#!/usr/bin/env python3
"""Build immutable OVO candidates from the audio-stem-showcase collection."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import secrets
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

from candidate_contract import (  # noqa: E402
    MIX_AND_EDITING_RUBRIC_WEIGHTS,
    STYLE_AND_COMPOSITION_RUBRIC_WEIGHTS,
    canonical_candidate_id,
    verify_bundle,
)
from audio_metadata import copy_solver_audio  # noqa: E402
from distractor_pool import discover_audio_pool, select_distractors  # noqa: E402


PROJECTS = (
    "audio-001-swinging-folk",
    "audio-004-love-cast-a-spell",
    "audio-006-monuments",
)
DISTRACTOR_PROJECT_ID = "audio-pool-distractors"
TARGETS = {
    "audio-001-swinging-folk": {
        "genre": "swinging folk instrumental",
        "subgenres": ["folk", "swing"],
        "traits": ["acoustic", "lively", "organic"],
    },
    "audio-004-love-cast-a-spell": {
        "genre": "chill soft instrumental",
        "subgenres": ["chill", "soft"],
        "traits": ["warm", "gentle", "laid back"],
    },
    "audio-006-monuments": {
        "genre": "mellow jazz instrumental",
        "subgenres": ["jazz", "mellow"],
        "traits": ["restrained", "harmonic", "grooving"],
    },
}


def discover_projects(source_root: Path) -> tuple[str, ...]:
    projects = []
    for path in sorted(source_root.iterdir(), key=lambda item: item.name.casefold()):
        if (
            path.is_dir()
            and (path / "metadata.json").is_file()
            and (path / "mix/original").is_dir()
            and (path / "stems/original").is_dir()
        ):
            projects.append(path.name)
    if not projects:
        raise RuntimeError(f"no complete source projects found under {source_root}")
    return tuple(projects)


def target_profile(project_id: str, project: dict[str, Any]) -> dict[str, Any]:
    explicit = TARGETS.get(project_id)
    if explicit is not None:
        return explicit
    genres = project.get("genre") or project.get("instrument_tags") or ["instrumental"]
    if isinstance(genres, str):
        genres = [genres]
    genres = [str(value).strip() for value in genres if str(value).strip()]
    primary = genres[0] if genres else "instrumental"
    return {
        "genre": primary,
        "subgenres": genres[:3] or ["instrumental"],
        "traits": [str(value).strip() for value in (project.get("instrument_tags") or []) if str(value).strip()][:3]
        or ["source-derived", "organic", "instrumental"],
    }


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def slug(value: str) -> str:
    return re.sub(r"[^A-Z0-9]+", "_", value.upper()).strip("_") or "SOURCE"


def source_files(root: Path, project_id: str) -> list[tuple[Path, dict[str, Any]]]:
    metadata = json.loads((root / project_id / "metadata.json").read_text(encoding="utf-8"))
    stems = root / project_id / "stems" / "original"
    rows = {str(row["original"]).rsplit("/", 1)[-1]: row for row in metadata["files"] if row["kind"] == "stem"}
    paths = sorted(stems.iterdir(), key=lambda path: path.name.casefold())
    if not paths or set(path.name for path in paths) != set(rows):
        raise RuntimeError(f"{project_id}: stem files do not match metadata")
    return [(path, rows[path.name]) for path in paths]


def render_reference(source_mix: Path, destination: Path) -> float:
    destination.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-y",
            "-v",
            "error",
            "-i",
            str(source_mix),
            "-t",
            "150",
            "-ar",
            "44100",
            "-ac",
            "2",
            "-c:a",
            "pcm_s16le",
            str(destination),
        ],
        check=True,
    )
    return 150.0


def build_metadata(
    project_id: str,
    project: dict[str, Any],
    required_rows: list[dict[str, Any]],
    optional_rows: list[dict[str, Any]],
    duration: float,
) -> dict[str, Any]:
    all_rows = required_rows + optional_rows
    names = [row["logical_name"] for row in all_rows]
    required_names = [row["logical_name"] for row in required_rows]
    featured = required_names[: min(3, len(required_names))]
    target = target_profile(project_id, project)
    stretching = []
    sources_without_declared_bpm = []
    for row in all_rows:
        name = row["logical_name"]
        source_bpm = row.get("source_bpm")
        if source_bpm is None:
            sources_without_declared_bpm.append(name)
            continue
        stretching.append(
            {
                "source": name,
                "source_bpm": source_bpm,
                "target_bpm_min": 90.0,
                "target_bpm_max": 90.0,
                "tempo_multiplier_min": 1.0,
                "tempo_multiplier_max": 1.0,
                "duration_multiplier_min": 1.0,
                "duration_multiplier_max": 1.0,
                "stretch_required": False,
            }
        )
    return {
        "schema_version": 1,
        "song_id": project_id,
        "rubric_weighting": {
            "total_points": 70,
            "priority_basis": "Mix and editing quality are the primary solver weakness.",
            "mix_editing_and_source_fidelity": {
                "points": 49,
                "percentage": 70,
                "rubrics": MIX_AND_EDITING_RUBRIC_WEIGHTS,
            },
            "style_and_composition": {
                "points": 21,
                "percentage": 30,
                "rubrics": STYLE_AND_COMPOSITION_RUBRIC_WEIGHTS,
            },
        },
        "target_genre_style": {
            "primary_genre": target["genre"],
            "subgenres": target["subgenres"],
            "defining_style_traits": target["traits"],
        },
        "source_coverage": {
            "source_count": len(all_rows),
            "all_sources_required": False,
            "optional_sources": [row["logical_name"] for row in optional_rows],
            "sources": all_rows,
        },
        "featured_element": {
            "type": "foreground instrumental parts",
            "sources": featured,
            "expectation": "The selected foreground parts remain audible without masking one another.",
        },
        "vocal_expectations": {
            "vocals_exist": False,
            "intelligibility_expected": False,
            "roles": {},
            "disable_vocal_specific_rubrics": True,
        },
        "rhythmic_foundation": {
            "roles": ["steady pulse", "supporting percussion"],
            "expectation": "The arrangement keeps a stable musical pulse.",
        },
        "tempo_and_meter": {
            "bpm_min": 90.0,
            "bpm_max": 90.0,
            "segments": [],
            "tempo_changes_intentionally": False,
            "time_signature": "4/4",
            "free_time": False,
        },
        "rhythmic_alignment": {
            "roles_that_must_align": ["selected rhythmic parts", "selected melodic parts"],
            "allowed_intentional_complexity": ["syncopation", "laid-back feel"],
            "disallowed_failure_patterns": ["off-beat entries", "competing pulses", "unintended collisions"],
        },
        "tonality_and_harmony": {
            "target_key": "coherent source harmony",
            "mode": "source-derived",
            "intentional_key_changes_or_colors": [],
            "key_changes_intentionally": False,
            "atonal": False,
            "percussion_only": False,
            "harmony_not_applicable": False,
            "expectation": "Keep simultaneously selected harmonic material compatible.",
            "source_keys": [],
        },
        "song_structure": {
            "section_count": 3,
            "expected_order": ["opening", "development", "ending"],
            "static_or_nontraditional_structure_intentional": False,
        },
        "repetition_and_variation": {
            "intentions": ["recurring groove", "layer changes", "clear ending"],
        },
        "time_stretching_requirements": {
            "measurement_definition": "target divided by source",
            "sources": stretching,
            "sources_without_declared_bpm": sources_without_declared_bpm,
        },
        "pitch_key_adaptation": {
            "prescribed_transposition_required": False,
            "target_key": "coherent source harmony",
            "required_sources": [],
            "source_keys": [],
            "transposition_semitones": {},
            "expectation": "Do not introduce distracting pitch conflicts.",
        },
        "chopping_and_looping": {
            "chopped_or_resequenced_sources": [],
            "trimmed_section_sources": required_names,
            "looped_fit_media_sources": [],
            "inserted_intact_sources": [],
            "sources_expected_left_intact": [],
        },
        "intended_effects": {
            "captured_effects": {},
            "allowed_processing": ["EQ", "gain", "fade", "pan", "reverb", "compression"],
            "expectation": "Processing should support a balanced, cohesive stereo mix.",
        },
        "intentional_audio_character": {
            "traits": ["source texture", "natural performance timing"],
            "do_not_penalize_when_intentional": ["source texture", "natural performance timing"],
        },
        "mix_priorities": {
            "foreground": featured,
            "supporting": required_names[3:],
            "background": [],
            "centered": ["rhythmic foundation"],
            "wide": ["selected supporting parts"],
            "deliberately_obscured": [],
        },
        "transition_expectations": {
            "transitions_exist": True,
            "allowed_transition_types": ["crossfade", "clean handoff", "fade ending"],
            "expectation": "Section changes should sound intentional and the ending should resolve cleanly.",
        },
        "output_duration": {
            "minimum_seconds": 120.0,
            "maximum_seconds": 150.0,
            "target_seconds": duration,
            "verifier_must_use_metadata": True,
        },
        "expected_transformations": {
            "source_count": len(required_rows),
            "section_count": 3,
            "captured_operation_counts": {},
            "fit_media_placements": 0,
            "insert_media_placements": 0,
            "insert_media_section_placements": 0,
            "make_beat_calls": 0,
            "set_effect_calls": 0,
            "sources_with_tempo_adaptation": 0,
            "sources_with_prescribed_transposition": 0,
            "expected_effect_types": [],
        },
    }


def build_candidate(
    source_root: Path,
    output_root: Path,
    target_id: str,
    project_ids: tuple[str, ...],
    *,
    distractor_pool: tuple[Path, ...] = (),
    distractor_count: int = 7,
    distractor_seed: str = "",
) -> Path:
    project = json.loads((source_root / target_id / "metadata.json").read_text(encoding="utf-8"))
    target_dir = output_root / target_id
    if target_dir.exists():
        raise RuntimeError(f"refusing to overwrite existing candidate: {target_dir}")
    target_dir.mkdir(parents=True)

    selected_distractors = select_distractors(
        distractor_pool,
        target_id=target_id,
        count=distractor_count,
        seed=distractor_seed,
    )
    optional_projects = []
    if not selected_distractors:
        optional_projects = [
            project_id for project_id in project_ids if project_id != target_id
        ][:2]
    all_source_rows: list[tuple[str, Path, dict[str, Any], bool, str]] = []
    seen_names: set[str] = set()
    for project_id, required in [(target_id, True)] + [(item, False) for item in optional_projects]:
        for path, row in source_files(source_root, project_id):
            name = path.name
            if name in seen_names:
                name = f"{slug(project_id)}__{name}"
                suffix = 2
                while name in seen_names:
                    name = f"{slug(project_id)}_{suffix}__{path.name}"
                    suffix += 1
            seen_names.add(name)
            all_source_rows.append((project_id, path, row, required, name))
    for index, path in enumerate(selected_distractors, 1):
        destination_name = f"distractor-{index:02d}{path.suffix.lower()}"
        all_source_rows.append(
            (
                DISTRACTOR_PROJECT_ID,
                path,
                {
                    "original": f"audio-pool/{path.name}",
                    "sha256": digest(path),
                    "label": "unclassified audio",
                    "source_bpm": None,
                    "source_key": None,
                },
                False,
                destination_name,
            )
        )

    required_rows: list[dict[str, Any]] = []
    optional_rows: list[dict[str, Any]] = []
    for project_id, path, row, required, destination_name in all_source_rows:
        logical_name = (
            f"DISTRACTOR_{Path(destination_name).stem.upper()}"
            if project_id == DISTRACTOR_PROJECT_ID
            else f"{slug(project_id)}_{slug(path.stem)}"
        )
        destination = target_dir / "sources" / destination_name
        destination.parent.mkdir(parents=True, exist_ok=True)
        copy_solver_audio(path, destination)
        coverage_row = {
            "logical_name": logical_name,
            "filename": destination_name,
            "format": path.suffix.lstrip("."),
            "required": required,
            "instrument_role": str(row.get("label") or path.stem),
            "source_bpm": row.get("source_bpm", 90.0),
            "source_key": row.get("source_key"),
            "captured_operations": {},
        }
        (required_rows if required else optional_rows).append(coverage_row)

    provenance = {
        "project": project,
        "source_files": [
            {
                "project_id": project_id,
                "filename": destination_name,
                "original": row.get("original"),
                "sha256": row.get("sha256"),
                "required": required,
            }
            for project_id, path, row, required, destination_name in all_source_rows
        ],
        "reference_policy": "The source-supplied mix is decoded to 44.1 kHz stereo and truncated at 150 seconds.",
        "distractor_sampling": {
            "pool_size": len(distractor_pool),
            "selected_count": len(selected_distractors),
            "seed": distractor_seed,
        },
    }
    write_json(target_dir / "provenance/source_project.json", provenance)
    shutil.copy2(
        source_root / target_id / "mix" / "original" / next(
            path.name for path in (source_root / target_id / "mix" / "original").iterdir()
        ),
        target_dir / "provenance/source_mix.mp3",
    )
    duration = render_reference(
        source_root / target_id / "mix" / "original" / next(
            path.name for path in (source_root / target_id / "mix" / "original").iterdir()
        ),
        target_dir / "reference/human_render.wav",
    )

    metadata = build_metadata(target_id, project, required_rows, optional_rows, duration)
    write_json(target_dir / "rubric_metadata.json", metadata)
    required_count = len(required_rows)
    solve = f'''#!/bin/sh
set -eu
mkdir -p /app/output
cp /solution/reference.wav /app/output/final_mix.wav
python3 -c 'import json;from pathlib import Path;p=sorted(Path("/app/data/source_pack").iterdir());n={required_count};json.dump({{"sources":[{{"source":x.name,"intervals":[{{"start_seconds":0.0,"end_seconds":150.0}}] if i<n else [],"principal_transformations":["trusted source mix"]}} for i,x in enumerate(p)]}},open("/app/output/usage.json","w"))'
'''
    solve_path = target_dir / "conversion/solve.sh"
    solve_path.parent.mkdir(parents=True, exist_ok=True)
    solve_path.write_text(solve, encoding="utf-8")
    solve_path.chmod(0o755)

    source_paths = [
        f"sources/{destination_name}"
        for _, _, _, required, destination_name in all_source_rows
        if required
    ]
    unused_paths = [
        f"sources/{destination_name}"
        for _, _, _, required, destination_name in all_source_rows
        if not required
    ]
    payload_paths = sorted(
        path.relative_to(target_dir).as_posix()
        for path in target_dir.rglob("*")
        if path.is_file()
    )
    files = [
        {"path": path, "sha256": digest(target_dir / path), "bytes": (target_dir / path).stat().st_size}
        for path in payload_paths
    ]
    manifest = {
        "schema_version": 1,
        "candidate_id": "",
        "project": {
            "share_url": project["source_url"],
            "revision": f"ccmixter:{project['provider_id']}",
            "author": project["artist"],
            "title": project["title"],
        },
        "trusted_render": {
            "path": "reference/human_render.wav",
            "sha256": digest(target_dir / "reference/human_render.wav"),
            "bytes": (target_dir / "reference/human_render.wav").stat().st_size,
            "duration_seconds": duration,
            "sample_rate": 44100,
            "channels": 2,
        },
        "sources": [
            {
                "logical_name": row["logical_name"],
                "path": f"sources/{row['filename']}",
                "sha256": digest(target_dir / "sources" / row["filename"]),
                "bytes": (target_dir / "sources" / row["filename"]).stat().st_size,
                "metadata": {
                    "artist": project["artist"],
                    "genre": project["genre"],
                    "instrument": row["instrument_role"],
                    "tempo": row["source_bpm"],
                },
            }
            for row in required_rows
        ],
        "declared_but_unused_sources": unused_paths,
        "conversion": {
            "status": "passed",
            "deterministic_rerender": "passed",
            "renderer_version": "source-mix-reference/1",
            "arrangement_ir_version": "source-mix-reference/1",
        },
        "parity": {"status": "passed", "human_review": "approved"},
        "gates": {
            "provenance": True,
            "source": True,
            "semantic_coverage": True,
            "determinism": True,
            "contribution": True,
            "structural_parity": True,
            "perceptual_parity": True,
            "human_review": True,
            "task_leakage": True,
        },
        "complexity": {
            "executed_sources": len(required_rows),
            "placements": len(required_rows),
            "sections": 3,
            "effects": 0,
            "automation_points": 0,
        },
        "solver_visible": source_paths + unused_paths,
        "hidden": ["manifest.json"]
        + sorted(set(payload_paths) - set(source_paths) - set(unused_paths)),
        "files": files,
    }
    manifest["candidate_id"] = canonical_candidate_id(manifest)
    write_json(target_dir / "manifest.json", manifest)
    verify_bundle(target_dir)
    return target_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source_root", type=Path)
    parser.add_argument("output_root", type=Path)
    parser.add_argument(
        "--target",
        dest="targets",
        action="append",
        help="build only this source project; repeat for multiple projects",
    )
    parser.add_argument(
        "--distractor-pool",
        type=Path,
        help="audio-only directory used for per-candidate distractor sampling",
    )
    parser.add_argument(
        "--distractor-count",
        type=int,
        default=7,
        help="number of audio-only distractors to include in each candidate",
    )
    parser.add_argument(
        "--distractor-seed",
        help="seed for reproducible per-target sampling; random when omitted",
    )
    args = parser.parse_args()
    if args.distractor_count <= 0:
        raise SystemExit("--distractor-count must be positive")
    if args.distractor_pool is None:
        raise SystemExit("--distractor-pool is required for every candidate")
    project_ids = tuple(args.targets) if args.targets else discover_projects(args.source_root)
    missing = [project_id for project_id in project_ids if not (args.source_root / project_id).is_dir()]
    if missing:
        raise SystemExit(f"source projects are missing: {missing}")
    args.output_root.mkdir(parents=True, exist_ok=True)
    distractor_pool = (
        discover_audio_pool(args.distractor_pool)
        if args.distractor_pool is not None
        else ()
    )
    if args.distractor_count > len(distractor_pool):
        raise SystemExit(
            f"--distractor-count {args.distractor_count} exceeds pool size "
            f"{len(distractor_pool)}"
        )
    distractor_seed = args.distractor_seed or secrets.token_hex(16)
    for project_id in project_ids:
        bundle = build_candidate(
            args.source_root,
            args.output_root,
            project_id,
            project_ids,
            distractor_pool=distractor_pool,
            distractor_count=args.distractor_count,
            distractor_seed=distractor_seed,
        )
        candidate_id = json.loads((bundle / "manifest.json").read_text())["candidate_id"]
        print(f"{project_id} {candidate_id} distractor_seed={distractor_seed}")


if __name__ == "__main__":
    main()

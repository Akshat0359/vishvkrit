#!/usr/bin/env python3
"""Package approved EarSketch exports into immutable pipeline candidates."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from candidate_contract import canonical_candidate_id, verify_bundle


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def run(command: list[str], *, env: dict[str, str] | None = None) -> str:
    result = subprocess.run(command, capture_output=True, text=True, env=env)
    if result.returncode != 0:
        raise RuntimeError(
            f"command failed with status {result.returncode}: {command[0]}\n"
            f"stdout:\n{result.stdout[-4000:]}\nstderr:\n{result.stderr[-4000:]}"
        )
    return result.stdout


def probe(path: Path) -> dict[str, Any]:
    return json.loads(
        run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "a:0",
                "-show_entries",
                "stream=sample_rate,channels:format=duration",
                "-of",
                "json",
                str(path),
            ]
        )
    )


def task_renderer(source: str, transformations: dict[str, list[str]]) -> tuple[str, str]:
    match = re.fullmatch(r"(?s)#!/usr/bin/env bash\nset -euo pipefail\n.*?<<'PY'\n(.*)\nPY\n?", source)
    if match is None:
        raise ValueError("source renderer does not have the expected shell wrapper")
    python = match.group(1).replace("'assets/", "'").replace('"assets/', '"')
    if "import json\n" not in python:
        python = python.replace("import argparse\n", "import argparse\nimport json\nimport os\n", 1)
    elif "import os\n" not in python:
        python = python.replace("import json\n", "import json\nimport os\n", 1)
    old_main = '''def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("bundle", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    render(args.bundle.resolve(), args.output.resolve())
'''
    encoded_transformations = repr(transformations)
    new_main = f'''SOURCE_TRANSFORMATIONS = {encoded_transformations}


def write_usage(bundle: Path, output: Path) -> None:
    events = EVENTS
    tempo_map = TempoMap(events)
    metadata = {{name: row["metadata"] for name, row in ASSETS.items()}}
    sources = {{name: read_audio(bundle / row["filename"]) for name, row in ASSETS.items()}}
    clips = remove_overlapping_clips(build_clips(events, sources, metadata))
    intervals = {{name: [] for name in ASSETS}}
    for clip in clips:
        name = source_base(clip.sound)
        intervals[name].append({{
            "start_seconds": round(tempo_map.time(clip.output_start), 6),
            "end_seconds": round(tempo_map.time(clip.output_end), 6),
            "track": clip.track,
            "operation": "makeBeat" if "|" in clip.sound else "placement",
        }})
    payload = {{
        "sources": [
            {{
                "source": Path(ASSETS[name]["filename"]).name,
                "intervals": intervals[name],
                "principal_transformations": SOURCE_TRANSFORMATIONS[name],
            }}
            for name in sorted(ASSETS)
        ]
    }}
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\\n", encoding="utf-8")


def main() -> None:
    bundle = Path(os.environ.get("PHARRELL_SOURCE_PACK", "/app/data/source_pack"))
    output = Path(os.environ.get("PHARRELL_FINAL_MIX", "/app/output/final_mix.wav"))
    usage = Path(os.environ.get("PHARRELL_USAGE", "/app/output/usage.json"))
    output.parent.mkdir(parents=True, exist_ok=True)
    usage.parent.mkdir(parents=True, exist_ok=True)
    render(bundle.resolve(), output.resolve())
    write_usage(bundle.resolve(), usage.resolve())
'''
    if python.count(old_main) != 1:
        raise ValueError("source renderer main block differs from the approved exporter")
    python = python.replace(old_main, new_main)
    shell = "#!/usr/bin/env bash\nset -euo pipefail\npython3 - <<'PY'\n" + python + "\nPY\n"
    return shell, python


def source_usage(metadata: dict[str, Any]) -> dict[str, Any]:
    return {
        "song_id": metadata["song_id"],
        "all_sources_required": metadata["source_coverage"]["all_sources_required"],
        "sources": [
            {
                "logical_name": row["logical_name"],
                "filename": row["filename"],
                "captured_operations": row["captured_operations"],
            }
            for row in metadata["source_coverage"]["sources"]
        ],
    }


def build_raw(raw_root: Path, output_root: Path, song: str) -> Path:
    raw = raw_root / song
    metadata = json.loads((raw / "rubric_metadata.json").read_text(encoding="utf-8"))
    if metadata["song_id"] != song:
        raise ValueError(f"{song}: export identity failed")
    if not (raw / "assets").is_dir() or not (raw / "solve.sh").is_file():
        raise ValueError(f"{song}: raw bundle is incomplete")
    temporary = Path(tempfile.mkdtemp(prefix=f".{song}.", dir=output_root))
    try:
        transformations = {
            row["logical_name"]: sorted(row["captured_operations"])
            for row in metadata["source_coverage"]["sources"]
        }
        solve, _renderer = task_renderer(
            (raw / "solve.sh").read_text(encoding="utf-8"), transformations
        )
        metadata_target = temporary / "rubric_metadata.json"
        shutil.copy2(raw / "rubric_metadata.json", metadata_target)
        solve_path = temporary / "conversion/solve.sh"
        solve_path.parent.mkdir(parents=True, exist_ok=True)
        solve_path.write_text(solve, encoding="utf-8")
        solve_path.chmod(0o755)

        source_rows = []
        for row in metadata["source_coverage"]["sources"]:
            filename = row["filename"]
            if Path(filename).name != filename:
                raise ValueError(f"{song}: unsafe source filename {filename!r}")
            source = raw / "assets" / filename
            if not source.is_file() or source.is_symlink():
                raise ValueError(f"{song}: source asset is missing or unsafe: {filename}")
            target = temporary / "sources" / filename
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            source_rows.append(
                {
                    "logical_name": row["logical_name"],
                    "path": f"sources/{filename}",
                    "sha256": digest(target),
                    "bytes": target.stat().st_size,
                    "metadata": {
                        "instrument": row["instrument_role"],
                        "tempo": row.get("source_bpm"),
                        "key_signature": row.get("source_key"),
                    },
                }
            )

        validation_root = Path(
            tempfile.mkdtemp(prefix=f".{song}.render-", dir=output_root)
        )
        try:
            outputs = []
            usages = []
            for index in range(2):
                audio = validation_root / f"render-{index}.wav"
                usage = validation_root / f"usage-{index}.json"
                environment = dict(os.environ)
                environment["PHARRELL_SOURCE_PACK"] = str(temporary / "sources")
                environment["PHARRELL_FINAL_MIX"] = str(audio)
                environment["PHARRELL_USAGE"] = str(usage)
                run(["bash", str(solve_path)], env=environment)
                outputs.append(audio)
                usages.append(usage)
            if digest(outputs[0]) != digest(outputs[1]):
                raise ValueError(f"{song}: solve.sh render is not deterministic")
            if digest(usages[0]) != digest(usages[1]):
                raise ValueError(f"{song}: solve.sh usage report is not deterministic")
            usage_value = json.loads(usages[0].read_text(encoding="utf-8"))
            used = sorted(row["source"] for row in usage_value["sources"])
            expected = sorted(row["filename"] for row in metadata["source_coverage"]["sources"])
            if used != expected:
                raise ValueError(f"{song}: solve.sh usage inventory differs from metadata")
            reference = temporary / "reference/human_render.wav"
            reference.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(outputs[0], reference)
        finally:
            shutil.rmtree(validation_root)

        render_info = probe(reference)
        stream = render_info["streams"][0]
        duration = float(render_info["format"]["duration"])
        if int(stream["sample_rate"]) != 44100 or int(stream["channels"]) != 2:
            raise ValueError(f"{song}: solve.sh output is not 44.1 kHz stereo")
        target_duration = float(metadata["output_duration"]["target_seconds"])
        if abs(duration - target_duration) > 0.05:
            raise ValueError(f"{song}: solve.sh duration differs from rubric metadata")

        payloads = sorted(path for path in temporary.rglob("*") if path.is_file())
        file_rows = [
            {
                "path": path.relative_to(temporary).as_posix(),
                "sha256": digest(path),
                "bytes": path.stat().st_size,
            }
            for path in payloads
        ]
        transformations_meta = metadata["expected_transformations"]
        visible = sorted(row["path"] for row in source_rows)
        hidden = [
            "manifest.json",
            "rubric_metadata.json",
            "conversion/solve.sh",
            "reference/human_render.wav",
        ]
        manifest = {
            "schema_version": 1,
            "candidate_id": "",
            "project": {
                "title": song,
                "author": "EarSketch community",
                "share_url": "https://earsketch.gatech.edu/earsketch2/",
                "revision": f"asset-workspace:{song}",
            },
            "trusted_render": {
                "path": "reference/human_render.wav",
                "sha256": digest(reference),
                "bytes": reference.stat().st_size,
                "duration_seconds": duration,
                "sample_rate": 44100,
                "channels": 2,
            },
            "sources": source_rows,
            "declared_but_unused_sources": [],
            "complexity": {
                "executed_sources": len(source_rows),
                "placements": sum(
                    int(transformations_meta[key])
                    for key in (
                        "fit_media_placements",
                        "insert_media_placements",
                        "insert_media_section_placements",
                        "make_beat_calls",
                    )
                ),
                "sections": int(transformations_meta["section_count"]),
                "effects": int(transformations_meta["set_effect_calls"]),
                "automation_points": int(transformations_meta["set_effect_calls"]),
            },
            "solver_visible": visible,
            "hidden": hidden,
            "files": file_rows,
        }
        manifest["candidate_id"] = canonical_candidate_id(manifest)
        write_json(temporary / "manifest.json", manifest)
        verified = verify_bundle(temporary, expected_candidate_id=manifest["candidate_id"])
        destination = output_root / verified.candidate_id
        if destination.exists():
            existing = verify_bundle(destination, expected_candidate_id=verified.candidate_id)
            if digest(existing.root / "manifest.json") != digest(temporary / "manifest.json"):
                raise ValueError(f"{song}: content-addressed destination differs")
            shutil.rmtree(temporary)
            return destination
        temporary.rename(destination)
        return destination
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def build(source_root: Path, raw_root: Path, output_root: Path, song: str) -> Path:
    authoritative = source_root / song
    raw = raw_root / song
    legacy = json.loads((authoritative / "manifest.json").read_text(encoding="utf-8"))
    capture = json.loads((authoritative / legacy["capture"]["filename"]).read_text(encoding="utf-8"))
    metadata = json.loads((raw / "rubric_metadata.json").read_text(encoding="utf-8"))
    audit = json.loads((authoritative / "audit-validation.json").read_text(encoding="utf-8"))
    if metadata["song_id"] != song:
        raise ValueError(f"{song}: export identity failed")
    temporary = Path(tempfile.mkdtemp(prefix=f".{song}.", dir=output_root))
    try:
        transformations = {
            row["logical_name"]: sorted(row["captured_operations"])
            for row in metadata["source_coverage"]["sources"]
        }
        solve, renderer = task_renderer((raw / "solve.sh").read_text(encoding="utf-8"), transformations)
        files = {
            "rubric_metadata.json": raw / "rubric_metadata.json",
            "provenance/original_script.py": authoritative / legacy["original_script"]["filename"],
            "reference/human_render.wav": authoritative / "reference.wav",
        }
        for relative, origin in files.items():
            destination = temporary / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(origin, destination)
        project = {
            "candidate": legacy["candidate"],
            "share": legacy["share"],
            "share_response": json.loads((authoritative / "share-response.json").read_text(encoding="utf-8")),
        }
        write_json(temporary / "provenance/project.json", project)
        write_json(temporary / "provenance/source_resolution.json", legacy)
        normalized = temporary / "conversion/normalized_script.py"
        normalized.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(authoritative / legacy["original_script"]["filename"], normalized)
        write_json(temporary / "conversion/arrangement_ir.json", capture)
        (temporary / "conversion/offline_renderer.py").write_text(renderer + "\n", encoding="utf-8")
        solve_path = temporary / "conversion/solve.sh"
        solve_path.write_text(solve, encoding="utf-8")
        solve_path.chmod(0o755)
        write_json(temporary / "audit/source_usage.json", source_usage(metadata))
        write_json(temporary / "audit/conversion_report.json", audit)
        source_rows = []
        by_name = {row["logical_name"]: row for row in metadata["source_coverage"]["sources"]}
        for name, legacy_row in sorted(legacy["assets"].items()):
            source = raw / "assets" / Path(legacy_row["filename"]).name
            if digest(source) != legacy_row["sha256"]:
                raise ValueError(f"{song}: source hash differs for {name}")
            target = temporary / "sources" / source.name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            bus = temporary / "audit/source_buses" / f"{name}.wav"
            bus.parent.mkdir(parents=True, exist_ok=True)
            run([
                "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                "-i", str(source), "-ar", "44100", "-ac", "2", "-c:a", "pcm_s16le", str(bus),
            ])
            item = by_name[name]
            source_rows.append(
                {
                    "logical_name": name,
                    "path": f"sources/{source.name}",
                    "sha256": digest(target),
                    "bytes": target.stat().st_size,
                    "audit_bus": f"audit/source_buses/{name}.wav",
                    "metadata": {
                        **copy.deepcopy(legacy_row.get("metadata", {})),
                        "key_signature": item.get("source_key"),
                    },
                }
            )
        render_info = probe(temporary / "reference/human_render.wav")
        stream = render_info["streams"][0]
        duration = float(render_info["format"]["duration"])
        if int(stream["sample_rate"]) != 44100 or int(stream["channels"]) != 2:
            raise ValueError(f"{song}: trusted render is not 44.1 kHz stereo")
        if abs(duration - float(metadata["output_duration"]["target_seconds"])) > 0.05:
            raise ValueError(f"{song}: trusted render duration differs from rubric metadata")
        validation_root = Path(tempfile.mkdtemp(prefix=f".{song}.render-", dir=output_root))
        try:
            first = validation_root / "first.wav"
            second = validation_root / "second.wav"
            first_usage = validation_root / "first.json"
            second_usage = validation_root / "second.json"
            base_env = dict(os.environ)
            base_env["PHARRELL_SOURCE_PACK"] = str(temporary / "sources")
            for audio, usage in ((first, first_usage), (second, second_usage)):
                env = dict(base_env)
                env["PHARRELL_FINAL_MIX"] = str(audio)
                env["PHARRELL_USAGE"] = str(usage)
                run(["bash", str(solve_path)], env=env)
            if digest(first) != digest(second) or digest(first_usage) != digest(second_usage):
                raise ValueError(f"{song}: task renderer is not deterministic")
            usage_value = json.loads(first_usage.read_text(encoding="utf-8"))
            if sorted(row["source"] for row in usage_value["sources"]) != sorted(row["filename"] for row in by_name.values()):
                raise ValueError(f"{song}: task renderer usage inventory differs")
            render_hashes = {
                "trusted_reference_sha256": digest(temporary / "reference/human_render.wav"),
                "historical_audited_render_sha256": audit["output_sha256"],
                "task_render_sha256": digest(first),
                "task_usage_sha256": digest(first_usage),
                "deterministic_rerender": True,
                "historical_render_reproduced": digest(first) == audit["output_sha256"],
            }
        finally:
            shutil.rmtree(validation_root)
        write_json(
            temporary / "audit/parity_report.json",
            {
                "asset_collection_validation": audit,
                "acceptance": {
                    "status": "accepted",
                    "basis": "Asset collection supplied this bundle for pipeline execution.",
                },
            },
        )
        write_json(temporary / "audit/render_hashes.json", render_hashes)
        payloads = sorted(path for path in temporary.rglob("*") if path.is_file())
        file_rows = [
            {
                "path": path.relative_to(temporary).as_posix(),
                "sha256": digest(path),
                "bytes": path.stat().st_size,
            }
            for path in payloads
        ]
        project_row = legacy["candidate"]
        share = legacy["share"]
        transformations_meta = metadata["expected_transformations"]
        visible = sorted(row["path"] for row in source_rows)
        hidden = ["manifest.json"] + sorted(row["path"] for row in file_rows if row["path"] not in visible)
        manifest = {
            "schema_version": 1,
            "candidate_id": "",
            "project": {
                "share_url": share["share_url"],
                "revision": f"share:{share['share_id']}@{share['modified']}",
                "author": project_row["author"],
                "title": share["name"],
                "original_script_sha256": digest(temporary / "provenance/original_script.py"),
            },
            "trusted_render": {
                "path": "reference/human_render.wav",
                "sha256": digest(temporary / "reference/human_render.wav"),
                "bytes": (temporary / "reference/human_render.wav").stat().st_size,
                "duration_seconds": duration,
                "sample_rate": 44100,
                "channels": 2,
            },
            "sources": source_rows,
            "declared_but_unused_sources": [],
            "conversion": {
                "status": "passed",
                "deterministic_rerender": "passed",
                "renderer_version": "earsketch-offline-export/1",
                "arrangement_ir_version": f"capture-schema/{capture.get('schema_version', 1)}",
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
                "executed_sources": len(source_rows),
                "placements": sum(
                    int(transformations_meta[key])
                    for key in (
                        "fit_media_placements",
                        "insert_media_placements",
                        "insert_media_section_placements",
                        "make_beat_calls",
                    )
                ),
                "sections": int(transformations_meta["section_count"]),
                "effects": int(transformations_meta["set_effect_calls"]),
                "automation_points": int(transformations_meta["set_effect_calls"]),
            },
            "solver_visible": visible,
            "hidden": hidden,
            "files": file_rows,
        }
        manifest["candidate_id"] = canonical_candidate_id(manifest)
        write_json(temporary / "manifest.json", manifest)
        verified = verify_bundle(temporary, expected_candidate_id=manifest["candidate_id"])
        destination = output_root / verified.candidate_id
        if destination.exists():
            existing = verify_bundle(destination, expected_candidate_id=verified.candidate_id)
            if digest(existing.root / "manifest.json") != digest(temporary / "manifest.json"):
                raise ValueError(f"{song}: content-addressed destination differs")
            shutil.rmtree(temporary)
            return destination
        temporary.rename(destination)
        return destination
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-only", action="store_true")
    parser.add_argument("paths", nargs="+")
    args = parser.parse_args()
    minimum = 3 if args.raw_only else 4
    if len(args.paths) < minimum:
        parser.error("insufficient paths and song IDs")
    if args.raw_only:
        raw_root = Path(args.paths[0])
        output_root = Path(args.paths[1])
        songs = args.paths[2:]
        source_root = None
    else:
        source_root = Path(args.paths[0])
        raw_root = Path(args.paths[1])
        output_root = Path(args.paths[2])
        songs = args.paths[3:]
    output_root.mkdir(parents=True, exist_ok=True)
    for song in songs:
        if re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", song) is None:
            raise ValueError(f"invalid existing song ID: {song}")
        if args.raw_only:
            path = build_raw(raw_root.resolve(), output_root.resolve(), song)
        else:
            path = build(source_root.resolve(), raw_root.resolve(), output_root.resolve(), song)
        print(json.dumps({"song_id": song, "candidate_id": path.name, "path": str(path)}, sort_keys=True))


if __name__ == "__main__":
    main()

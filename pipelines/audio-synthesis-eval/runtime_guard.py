"""Trusted template, builder-boundary, leakage, and package checks."""

from __future__ import annotations

import fnmatch
import base64
import json
import re
import tomllib
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Mapping

from candidate_contract import (
    MIX_AND_EDITING_RUBRIC_WEIGHTS,
    STYLE_AND_COMPOSITION_RUBRIC_WEIGHTS,
    VerifiedBundle,
    sha256_file,
)


FIXED_PATHS = (
    "environment/Dockerfile",
    "environment/schema.json",
    "tests/test.sh",
    "tests/test_outputs.py",
)
STATIC_FIXED_PATHS = tuple(
    relative
    for relative in FIXED_PATHS
    if relative not in {"environment/schema.json", "tests/test_outputs.py"}
)
BUILDER_EDITABLE_PATHS = {"instruction.md", "task.toml", "rubrics/rubrics.json"}
VERIFIER_CONTRACT_BEGIN = "_TRUSTED_SONG_CONTRACT_BEGIN = None"
VERIFIER_CONTRACT_END = "_TRUSTED_SONG_CONTRACT_END = None"
RUBRIC_GROUP_WEIGHTS = (
    (
        "mix_integrity_and_source_coverage",
        (
            ("source_breadth_and_arrangement_richness", 5),
            ("unintended_overlaps_absent", 5),
            ("intentional_audio_character_respected", 2),
            ("loudness_balance_coherent", 5),
            ("featured_element_presented_correctly", 5),
            ("mix_priorities_followed", 5),
            ("section_transitions_match_intent", 5),
        ),
    ),
    (
        "genre_and_composition_quality",
        tuple(STYLE_AND_COMPOSITION_RUBRIC_WEIGHTS.items()),
    ),
    (
        "track_editing_and_transformation_quality",
        tuple(
            (name, MIX_AND_EDITING_RUBRIC_WEIGHTS[name])
            for name in (
                "tempo_and_pacing_edits_natural",
                "pitch_and_key_edits_natural",
                "chops_and_loops_match_intent",
                "effects_processing_matches_intent",
                "transformations_preserve_audio_quality",
            )
        ),
    ),
)
SENSITIVE_FILENAMES = {
    ".credentials.yaml",
    ".env",
    "auth.json",
    "credentials",
    "credentials.json",
    "credentials.yaml",
}
FORBIDDEN_VISIBLE_TEXT = (
    "original_script.py",
    "arrangement_ir.json",
    "human_render.wav",
    "offline_renderer.py",
    "source_resolution.json",
    "parity_report.json",
    "/tests/reference.wav",
    "/solution/solve.sh",
)
SHA256_TEXT_RE = re.compile(r"\b[a-f0-9]{64}\b")
RUBRIC_PROSE_COMMA_LIMIT = 2
RUBRIC_PROSE_CONJUNCTION_LIMIT = 3
RUBRIC_PROSE_CONJUNCTION_RE = re.compile(r"(?<![-\w])(?:and|or)(?![-\w])", re.I)
SMALL_NUMBER_WORDS = (
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
)
TENS_NUMBER_WORDS = (
    "",
    "",
    "twenty",
    "thirty",
    "forty",
    "fifty",
    "sixty",
    "seventy",
    "eighty",
    "ninety",
)
STRUCTURE_NUMBER_WORDS = set(SMALL_NUMBER_WORDS[1:]) | set(TENS_NUMBER_WORDS[2:])
STRUCTURE_GENERIC_WORDS = {
    "part",
    "long",
    "featured",
    "resolved",
    "serial",
    "recurring",
    "continuous",
    "deliberately",
    "minimal",
}
STRUCTURE_CONTEXT_WORDS = {
    "opening",
    "passage",
    "interlude",
    "reprise",
    "outro",
    "return",
    "section",
    "ending",
}
STRUCTURE_SPECIFIC_SINGLETONS = {"reprise", "outro"}


class RuntimeGuardError(ValueError):
    """Raised when builder output violates the trusted task contract."""


def validate_rubric_prose(value: str, label: str) -> None:
    if value.count(",") > RUBRIC_PROSE_COMMA_LIMIT:
        raise RuntimeGuardError(f"rubric prose uses too many commas: {label}")
    if len(RUBRIC_PROSE_CONJUNCTION_RE.findall(value)) > RUBRIC_PROSE_CONJUNCTION_LIMIT:
        raise RuntimeGuardError(f"rubric prose chains too many conjunctions: {label}")


def integer_words(value: int) -> str:
    if value < 20:
        return SMALL_NUMBER_WORDS[value]
    if value < 100:
        tens, remainder = divmod(value, 10)
        return TENS_NUMBER_WORDS[tens] + (
            f" {SMALL_NUMBER_WORDS[remainder]}" if remainder else ""
        )
    if value < 1000:
        hundreds, remainder = divmod(value, 100)
        return f"{SMALL_NUMBER_WORDS[hundreds]} hundred" + (
            f" {integer_words(remainder)}" if remainder else ""
        )
    return str(value)


def mentions_count_near(text: str, value: Any, keywords: tuple[str, ...]) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    integer = int(value)
    if integer != value or integer < 0:
        return False
    normalized = re.sub(r"[-_]", " ", text.casefold())
    forms = {str(integer)}
    if integer < 1000:
        forms.add(integer_words(integer))
    for form in forms:
        for match in re.finditer(rf"(?<!\w){re.escape(form)}(?!\w)", normalized):
            window = normalized[max(0, match.start() - 48) : match.end() + 48]
            if any(keyword in window for keyword in keywords):
                return True
    return False


def normalize_fairness_text(value: Any) -> str:
    text = str(value or "").casefold()
    text = text.replace("♯", " sharp ").replace("♭", " flat ")
    text = re.sub(r"(?<=[a-g])#", " sharp", text)
    text = re.sub(r"(?<=[a-g])b(?=\s*(?:major|minor|mode|key))", " flat", text)
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text).split())


def exact_bpm_mentioned(text: str, value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    number = f"{float(value):g}"
    return re.search(rf"(?<![\d.]){re.escape(number)}(?:\.0+)?\s*[- ]?bpm\b", text, re.I) is not None


def target_key_name(value: Any) -> str:
    normalized = normalize_fairness_text(value)
    match = re.search(
        r"\b([a-g](?: sharp| flat)? (?:major|minor|dorian|phrygian|lydian|mixolydian|aeolian|locrian))\b",
        normalized,
    )
    return match.group(1) if match else ""


def structure_claim_tokens(value: Any) -> tuple[str, ...]:
    tokens = normalize_fairness_text(value).split()
    while tokens and (tokens[0].isdigit() or tokens[0] in STRUCTURE_NUMBER_WORDS):
        tokens.pop(0)
    return tuple(
        token
        for token in tokens
        if token not in STRUCTURE_NUMBER_WORDS
        and token not in STRUCTURE_GENERIC_WORDS
        and not token.isdigit()
    )


def structure_claim_mentioned(text: str, tokens: tuple[str, ...]) -> bool:
    normalized = set(normalize_fairness_text(text).split())
    if not tokens or not set(tokens).issubset(normalized):
        return False
    return len(tokens) > 1 or tokens[0] in STRUCTURE_SPECIFIC_SINGLETONS


def validate_rubric_fairness(
    task_dir: Path,
    bundle: VerifiedBundle,
    groups: list[dict[str, Any]],
) -> None:
    instruction = (Path(task_dir) / "instruction.md").read_text(
        encoding="utf-8", errors="ignore"
    )
    by_name = {
        item["name"]: (group["guidance"], item["predicate"])
        for group in groups
        for item in group["items"]
    }
    metadata = bundle.rubric_metadata
    structure = metadata["song_structure"]
    transformations = metadata["expected_transformations"]
    rules = (
        (
            "section_transitions_match_intent",
            "section count",
            structure["section_count"],
            ("section",),
        ),
        (
            "song_structure_matches_intent",
            "section count",
            structure["section_count"],
            ("section",),
        ),
        (
            "chops_and_loops_match_intent",
            "fit-media placement count",
            transformations["fit_media_placements"],
            ("fit media", "placement", "loop", "chop"),
        ),
        (
            "chops_and_loops_match_intent",
            "insert-media placement count",
            transformations["insert_media_placements"],
            ("insert media", "placement", "insert"),
        ),
        (
            "chops_and_loops_match_intent",
            "section-placement count",
            transformations["insert_media_section_placements"],
            ("section placement", "placement", "insert"),
        ),
        (
            "chops_and_loops_match_intent",
            "beat-call count",
            transformations["make_beat_calls"],
            ("beat", "call"),
        ),
        (
            "effects_processing_matches_intent",
            "automation-call count",
            transformations["set_effect_calls"],
            ("automation", "effect", "processing", "call"),
        ),
    )
    violations: list[str] = []
    for rubric_name, label, count, keywords in rules:
        if not count:
            continue
        guidance, predicate = by_name[rubric_name]
        if mentions_count_near(f"{guidance} {predicate}", count, keywords) and not mentions_count_near(
            instruction, count, keywords
        ):
            violations.append(f"{rubric_name} uses hidden {label}={int(count)}")
    tempo = metadata["tempo_and_meter"]
    for rubric_name in by_name:
        guidance, predicate = by_name[rubric_name]
        rubric_text = f"{guidance} {predicate}"
        for bpm in sorted({tempo["bpm_min"], tempo["bpm_max"]}):
            if exact_bpm_mentioned(rubric_text, bpm) and not exact_bpm_mentioned(instruction, bpm):
                violations.append(f"{rubric_name} uses hidden target BPM={float(bpm):g}")
        meter = str(tempo.get("time_signature") or "").strip()
        if meter and meter.casefold() not in {"not applicable", "none"}:
            if meter in rubric_text and meter not in instruction:
                violations.append(f"{rubric_name} uses hidden meter={meter}")
    key_values = {
        target_key_name(metadata["tonality_and_harmony"].get("target_key")),
        target_key_name(metadata["pitch_key_adaptation"].get("target_key")),
        *(
            target_key_name(row.get("key"))
            for row in metadata["tonality_and_harmony"].get("source_keys", [])
        ),
        *(
            target_key_name(row.get("key"))
            for row in metadata["pitch_key_adaptation"].get("source_keys", [])
        ),
    } - {""}
    for rubric_name in by_name:
        guidance, predicate = by_name[rubric_name]
        rubric_text = normalize_fairness_text(f"{guidance} {predicate}")
        visible_text = normalize_fairness_text(instruction)
        for key_name in sorted(key_values):
            if key_name in rubric_text and key_name not in visible_text:
                violations.append(f"{rubric_name} uses hidden target key={key_name}")
    structure_claims = [
        *structure.get("expected_order", []),
        *metadata["repetition_and_variation"].get("intentions", []),
    ]
    for rubric_name in by_name:
        guidance, predicate = by_name[rubric_name]
        rubric_text = f"{guidance} {predicate}"
        for claim in structure_claims:
            tokens = structure_claim_tokens(claim)
            if structure_claim_mentioned(rubric_text, tokens) and not structure_claim_mentioned(
                instruction, tokens
            ):
                violations.append(
                    f"{rubric_name} uses hidden structure claim={normalize_fairness_text(claim)}"
                )
    if violations:
        raise RuntimeGuardError(
            "rubric fairness violation: "
            + "; ".join(dict.fromkeys(violations))
            + ". Remove unsupported song-specific requirements. Do not add oracle details to instruction.md"
        )


def validated_builder_rubric_groups(
    task_dir: Path, bundle: VerifiedBundle
) -> list[dict[str, Any]]:
    raw = _validate_canonical_rubrics(task_dir, bundle)
    return json.loads(raw)


def load_template_lock(pipeline_dir: Path) -> dict[str, Any]:
    path = Path(pipeline_dir) / "verifier-template.json"
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeGuardError(f"verifier-template.json is unreadable: {exc}") from exc
    if not isinstance(value, dict) or not isinstance(value.get("files"), dict):
        raise RuntimeGuardError("verifier-template.json has an invalid shape")
    return value


def verify_pipeline_template(pipeline_dir: Path) -> dict[str, Any]:
    pipeline_dir = Path(pipeline_dir)
    template = pipeline_dir / "example-task"
    lock = load_template_lock(pipeline_dir)
    errors: list[str] = []
    for relative, expected in lock["files"].items():
        path = template / relative
        if not path.is_file() or path.is_symlink():
            errors.append(f"fixed template file is missing: {relative}")
        elif sha256_file(path) != expected:
            errors.append(f"fixed template hash changed: {relative}")
    rubric = template / "rubrics/rubrics.json"
    mirror = template / "tests/rubrics.json"
    if rubric.is_file() and mirror.is_file() and rubric.read_bytes() != mirror.read_bytes():
        errors.append("template rubric mirrors differ")
    if rubric.is_file():
        try:
            groups = json.loads(rubric.read_text(encoding="utf-8"))
            items = [item for group in groups for item in group["items"]]
            if len(items) != lock.get("rubric_items"):
                errors.append("template rubric item count differs from lock")
            if sum(item["weight"] for item in items) != lock.get("rubric_total_weight"):
                errors.append("template rubric weight differs from lock")
        except (KeyError, TypeError, json.JSONDecodeError) as exc:
            errors.append(f"template rubric is invalid: {exc}")
    if errors:
        raise RuntimeGuardError("; ".join(errors))
    return lock


def protected_task_paths(bundle: VerifiedBundle) -> tuple[str, ...]:
    sources = tuple(
        f"environment/resources/source_pack/{PurePosixPath(row['path']).name}"
        for row in bundle.sources
    )
    return tuple(FIXED_PATHS) + sources + (
        "solution/solve.sh",
        "tests/reference.wav",
        "tests/rubrics.json",
    )


def snapshot_protected(task_dir: Path, bundle: VerifiedBundle) -> dict[str, str]:
    task_dir = Path(task_dir)
    snapshot: dict[str, str] = {}
    for relative in protected_task_paths(bundle):
        path = task_dir / relative
        if not path.is_file() or path.is_symlink():
            raise RuntimeGuardError(f"protected task file is missing: {relative}")
        snapshot[relative] = sha256_file(path)
    return snapshot


def verify_builder_preserved(task_dir: Path, expected: Mapping[str, str]) -> None:
    changed: list[str] = []
    for relative, digest in expected.items():
        path = Path(task_dir) / relative
        if not path.is_file() or path.is_symlink() or sha256_file(path) != digest:
            changed.append(relative)
    if changed:
        raise RuntimeGuardError(f"builder changed protected files: {sorted(changed)}")


def _task_files(task_dir: Path) -> set[str]:
    files: set[str] = set()
    for path in Path(task_dir).rglob("*"):
        relative = path.relative_to(task_dir)
        if path.is_symlink():
            raise RuntimeGuardError(f"task symlink is forbidden: {relative.as_posix()}")
        if path.is_file():
            files.add(relative.as_posix())
    return files


def expected_package_files(
    bundle: VerifiedBundle, *, include_librarian: bool = False
) -> set[str]:
    sources = {
        f"environment/resources/source_pack/{PurePosixPath(row['path']).name}"
        for row in bundle.sources
    }
    files = {
        "instruction.md",
        "task.toml",
        "environment/Dockerfile",
        "environment/schema.json",
        "solution/solve.sh",
        "tests/reference.wav",
        "tests/test.sh",
        "tests/test_outputs.py",
        "rubrics/rubrics.json",
        "tests/rubrics.json",
        *sources,
    }
    if include_librarian:
        files.add("library-stamp.txt")
    return files


def verifier_contract(bundle: VerifiedBundle) -> dict[str, Any]:
    metadata = bundle.rubric_metadata
    coverage = metadata["source_coverage"]
    return {
        "song_id": metadata["song_id"],
        "expected_sources": sorted(row["filename"] for row in coverage["sources"]),
        "output_duration": metadata["output_duration"],
        "featured_element": metadata["featured_element"],
        "vocal_expectations": metadata["vocal_expectations"],
        "rhythmic_alignment": metadata["rhythmic_alignment"],
    }


def render_trusted_verifier(template: bytes, bundle: VerifiedBundle) -> bytes:
    try:
        text = template.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise RuntimeGuardError("verifier template is not UTF-8") from exc
    if text.count(VERIFIER_CONTRACT_BEGIN) != 1 or text.count(VERIFIER_CONTRACT_END) != 1:
        raise RuntimeGuardError("verifier template song-contract markers differ")
    before, remainder = text.split(VERIFIER_CONTRACT_BEGIN, 1)
    _old_contract, after = remainder.split(VERIFIER_CONTRACT_END, 1)
    encoded = base64.b64encode(
        json.dumps(
            verifier_contract(bundle),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).decode("ascii")
    rendered = (
        before
        + VERIFIER_CONTRACT_BEGIN
        + "\n"
        + f'SONG_CONTRACT_B64 = "{encoded}"\n'
        + VERIFIER_CONTRACT_END
        + after
    )
    return rendered.encode("utf-8")


def write_trusted_verifier(task_dir: Path, pipeline_dir: Path, bundle: VerifiedBundle) -> None:
    template_root = Path(pipeline_dir) / "example-task/tests"
    template_path = template_root / "test_outputs.py"
    destination = Path(task_dir) / "tests/test_outputs.py"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(render_trusted_verifier(template_path.read_bytes(), bundle))
    destination.chmod(0o755)


def render_trusted_schema(template: bytes, bundle: VerifiedBundle) -> bytes:
    try:
        schema = json.loads(template)
        sources = schema["properties"]["sources"]
    except (json.JSONDecodeError, KeyError, TypeError) as exc:
        raise RuntimeGuardError("schema template has an invalid sources contract") from exc
    count = len(bundle.sources)
    sources["minItems"] = count
    sources["maxItems"] = count
    return (json.dumps(schema, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def write_trusted_schema(task_dir: Path, pipeline_dir: Path, bundle: VerifiedBundle) -> None:
    template_path = Path(pipeline_dir) / "example-task/environment/schema.json"
    destination = Path(task_dir) / "environment/schema.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(render_trusted_schema(template_path.read_bytes(), bundle))


def verify_fixed_runtime(
    task_dir: Path, pipeline_dir: Path, bundle: VerifiedBundle
) -> dict[str, str]:
    verify_pipeline_template(pipeline_dir)
    template = Path(pipeline_dir) / "example-task"
    errors: list[str] = []
    hashes: dict[str, str] = {}
    for relative in STATIC_FIXED_PATHS:
        expected = template / relative
        actual = Path(task_dir) / relative
        if not actual.is_file() or actual.read_bytes() != expected.read_bytes():
            errors.append(f"fixed runtime differs from template: {relative}")
        else:
            hashes[relative] = sha256_file(actual)
    schema = Path(task_dir) / "environment/schema.json"
    expected_schema = render_trusted_schema(
        (template / "environment/schema.json").read_bytes(), bundle
    )
    if not schema.is_file() or schema.read_bytes() != expected_schema:
        errors.append("trusted schema differs from rendered candidate contract")
    else:
        hashes["environment/schema.json"] = sha256_file(schema)
    verifier = Path(task_dir) / "tests/test_outputs.py"
    expected_verifier = render_trusted_verifier(
        (template / "tests/test_outputs.py").read_bytes(), bundle
    )
    if not verifier.is_file() or verifier.read_bytes() != expected_verifier:
        errors.append("trusted verifier differs from rendered candidate contract")
    else:
        hashes["tests/test_outputs.py"] = sha256_file(verifier)
    if errors:
        raise RuntimeGuardError("; ".join(errors))
    return hashes


def _validate_canonical_rubrics(task_dir: Path, bundle: VerifiedBundle) -> bytes:
    path = Path(task_dir) / "rubrics/rubrics.json"
    try:
        raw = path.read_bytes()
        groups = json.loads(raw)
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeGuardError(f"canonical rubrics are unreadable: {exc}") from exc
    if not isinstance(groups, list) or len(groups) != len(RUBRIC_GROUP_WEIGHTS):
        raise RuntimeGuardError("rubrics must contain exactly the three trusted groups")
    names: list[str] = []
    total = 0
    for group, (expected_group, expected_items) in zip(
        groups, RUBRIC_GROUP_WEIGHTS, strict=True
    ):
        if not isinstance(group, dict) or set(group) != {"group", "guidance", "items"}:
            raise RuntimeGuardError("each rubric group must contain group, guidance, and items")
        if group.get("group") != expected_group:
            raise RuntimeGuardError(f"rubric group order/name differs: {expected_group}")
        guidance = group.get("guidance")
        if not isinstance(guidance, str) or not guidance.strip() or len(guidance) >= 1000:
            raise RuntimeGuardError(f"rubric group guidance is invalid: {expected_group}")
        validate_rubric_prose(guidance, expected_group)
        items = group.get("items")
        if not isinstance(items, list) or len(items) != len(expected_items):
            raise RuntimeGuardError(f"rubric item count differs: {expected_group}")
        for item, (expected_name, expected_weight) in zip(items, expected_items, strict=True):
            if not isinstance(item, dict) or set(item) != {"name", "predicate", "weight"}:
                raise RuntimeGuardError("each rubric item must contain name, predicate, and weight")
            if item.get("name") != expected_name or item.get("weight") != expected_weight:
                raise RuntimeGuardError(f"rubric ID or weight differs: {expected_name}")
            predicate = item.get("predicate")
            if (
                not isinstance(predicate, str)
                or not predicate.strip().endswith("?")
                or len(predicate) >= 400
            ):
                raise RuntimeGuardError(f"rubric predicate is invalid: {expected_name}")
            validate_rubric_prose(predicate, expected_name)
            names.append(expected_name)
            total += expected_weight
    if len(names) != 18 or len(set(names)) != 18 or total != 70:
        raise RuntimeGuardError("rubrics must contain 18 unique items totaling 70 points")
    validate_rubric_fairness(task_dir, bundle, groups)
    weighting = bundle.rubric_metadata["rubric_weighting"]
    if (
        sum(MIX_AND_EDITING_RUBRIC_WEIGHTS.values()) != 49
        or sum(STYLE_AND_COMPOSITION_RUBRIC_WEIGHTS.values()) != 21
        or weighting["total_points"] != total
    ):
        raise RuntimeGuardError("rubric weighting differs from the candidate metadata")
    encoded = raw.decode("utf-8", errors="ignore").casefold()
    vocals = bundle.rubric_metadata["vocal_expectations"]
    if vocals["disable_vocal_specific_rubrics"] and re.search(
        r"\b(vocal|vocals|rapper|rapping|sung|singing)\b", encoded
    ):
        raise RuntimeGuardError("instrumental rubric retains vocal-specific grading")
    for forbidden in FORBIDDEN_VISIBLE_TEXT:
        if forbidden.casefold() in encoded:
            raise RuntimeGuardError(f"rubric exposes hidden candidate material: {forbidden}")
    return raw


def finalize_builder_rubrics(task_dir: Path, bundle: VerifiedBundle) -> dict[str, Any]:
    raw = _validate_canonical_rubrics(task_dir, bundle)
    mirror = Path(task_dir) / "tests/rubrics.json"
    mirror.write_bytes(raw)
    return {"sha256": sha256_file(mirror), "items": 18, "weight": 70}


def validate_task_rubrics(task_dir: Path, bundle: VerifiedBundle) -> dict[str, Any]:
    raw = _validate_canonical_rubrics(task_dir, bundle)
    mirror = Path(task_dir) / "tests/rubrics.json"
    if not mirror.is_file() or mirror.read_bytes() != raw:
        raise RuntimeGuardError("task rubric mirrors are not byte-identical")
    return {"sha256": sha256_file(mirror), "items": 18, "weight": 70}


def validate_task_toml(
    task_dir: Path,
    task_id: str,
    bundle: VerifiedBundle,
    *,
    librarian: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    path = Path(task_dir) / "task.toml"
    try:
        with path.open("rb") as handle:
            data = tomllib.load(handle)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise RuntimeGuardError(f"task.toml is invalid: {exc}") from exc

    errors: list[str] = []
    exact_top = {
        "schema_version": "1.2",
        "group": "audio-editing",
        "client_category": 8,
        "artifacts": ["/app/output"],
    }
    for key, expected in exact_top.items():
        if data.get(key) != expected:
            errors.append(f"task.toml {key} must remain {expected!r}")
    if "traces" in data:
        errors.append("builder must not write a traces table")

    task = data.get("task")
    if not isinstance(task, dict) or task.get("name") != f"harbor/{task_id}":
        errors.append(f"[task].name must equal harbor/{task_id}")
    elif not isinstance(task.get("description"), str) or not task["description"].strip():
        errors.append("[task].description must be non-empty")

    sources = data.get("sources")
    project = bundle.manifest["project"]
    if not isinstance(sources, list) or len(sources) != 1 or not isinstance(sources[0], dict):
        errors.append("task.toml must contain exactly one project source row")
    else:
        source = sources[0]
        if source.get("source_name") != project["title"]:
            errors.append("source_name differs from the candidate manifest")
        if project.get("share_url") and source.get("source_url") != project["share_url"]:
            errors.append("source_url differs from the candidate manifest")
        expected_revision = f"candidate:{bundle.candidate_id}"
        if source.get("source_revision") != expected_revision:
            errors.append(f"source_revision must equal {expected_revision}")
        if source.get("derived_files") != []:
            errors.append("derived_files must remain empty")

    metadata = data.get("metadata")
    required_metadata = {
        "difficulty": "hard",
        "category": "audio-&-video-technicians",
        "subcategory": "sample-based-music-production",
        "modalities": ["text", "audio"],
        "action_kinds": ["terminal"],
        "coding_actions": True,
        "grading": "hybrid-deterministic-audio-rubric-judge",
    }
    if not isinstance(metadata, dict):
        errors.append("[metadata] is missing")
    else:
        for key, expected in required_metadata.items():
            if metadata.get(key) != expected:
                errors.append(f"metadata.{key} must remain {expected!r}")
        if librarian is None:
            if "librarian" in metadata:
                errors.append("metadata.librarian is unexpected")
        elif metadata.get("librarian") != dict(librarian):
            errors.append("metadata.librarian differs from the active loan")

    verifier = data.get("verifier")
    if verifier != {"timeout_sec": 1800.0, "env": {"OPENROUTER_API_KEY": "${OPENROUTER_API_KEY}"}}:
        errors.append("verifier settings must remain fixed")
    if data.get("agent") != {"timeout_sec": 3600.0}:
        errors.append("agent timeout must remain fixed")
    expected_environment = {
        "build_timeout_sec": 2400.0,
        "cpus": 8,
        "memory_mb": 16384,
        "storage_mb": 30720,
        "gpus": 0,
        "allow_internet": True,
        "workdir": "/app",
        "mcp_servers": [],
        "env": {},
    }
    if data.get("environment") != expected_environment:
        errors.append("environment settings must remain fixed")
    if data.get("solution") != {"env": {}}:
        errors.append("solution settings must remain fixed")
    if errors:
        raise RuntimeGuardError("; ".join(errors))
    return data


def validate_instruction(task_dir: Path, bundle: VerifiedBundle) -> dict[str, Any]:
    path = Path(task_dir) / "instruction.md"
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise RuntimeGuardError(f"instruction.md is unreadable: {exc}") from exc
    required = (
        "/app/data/source_pack/",
        "/app/output/final_mix.wav",
        "/app/output/usage.json",
        "/app/schema.json",
    )
    missing = [value for value in required if value not in text]
    lowered = text.casefold()
    leaked = [value for value in FORBIDDEN_VISIBLE_TEXT if value.casefold() in lowered]
    if missing or leaked:
        raise RuntimeGuardError(
            f"instruction contract failed: missing={missing}, hidden_mentions={leaked}"
        )
    if len(text.split()) > 150:
        raise RuntimeGuardError("instruction.md exceeds 150 words")
    if "supplied" not in lowered or "meaningful" not in lowered:
        raise RuntimeGuardError("instruction must describe meaningful use of supplied sources")
    duration = bundle.rubric_metadata["output_duration"]
    duration_values = (
        f"{float(duration['minimum_seconds']):g}",
        f"{float(duration['maximum_seconds']):g}",
    )
    if any(re.search(rf"(?<![\d.]){re.escape(value)}(?![\d.])", text) is None for value in duration_values):
        raise RuntimeGuardError(
            "instruction must state the metadata-driven minimum and maximum duration"
        )
    return {"words": len(text.split()), "bytes": len(text.encode("utf-8"))}


def scan_solver_visible_leaks(task_dir: Path, bundle: VerifiedBundle) -> None:
    task_dir = Path(task_dir)
    hidden_paths = set(bundle.manifest["hidden"]) - {"manifest.json"}
    hidden_hashes = {
        bundle.files[path]["sha256"]
        for path in hidden_paths
        if path in bundle.files
    }
    visible_files = [task_dir / "instruction.md", task_dir / "task.toml"]
    visible_files.extend((task_dir / "environment").rglob("*"))
    visible_text_parts: list[str] = []
    for path in visible_files:
        if not path.is_file():
            continue
        if sha256_file(path) in hidden_hashes:
            raise RuntimeGuardError(f"hidden candidate payload leaked solver-visible: {path}")
        if path.suffix.casefold() in {".md", ".toml", ".json", ".txt", ".py"}:
            text = path.read_text(encoding="utf-8", errors="ignore").casefold()
            visible_text_parts.append(text)
            for hidden in hidden_paths:
                if hidden.casefold() in text:
                    raise RuntimeGuardError(
                        f"hidden candidate path leaked in {path.relative_to(task_dir)}: {hidden}"
                    )
    visible_text = "\n".join(visible_text_parts)
    for hidden in sorted(hidden_paths):
        source = bundle.root / hidden
        if source.suffix.casefold() not in {".json", ".md", ".py", ".txt"}:
            continue
        hidden_text = source.read_text(encoding="utf-8", errors="ignore")
        for line in hidden_text.splitlines():
            fragment = " ".join(line.casefold().split())
            if len(fragment) >= 80 and fragment in " ".join(visible_text.split()):
                raise RuntimeGuardError(
                    f"hidden candidate text leaked solver-visible from {hidden}"
                )


def verify_candidate_materialization(task_dir: Path, bundle: VerifiedBundle) -> None:
    task_dir = Path(task_dir)
    errors: list[str] = []
    for row in bundle.sources:
        filename = PurePosixPath(row["path"]).name
        path = task_dir / "environment/resources/source_pack" / filename
        if not path.is_file() or path.is_symlink() or sha256_file(path) != row["sha256"]:
            errors.append(f"solver source differs from candidate: {filename}")
    candidate_owned = {
        "solution/solve.sh": "conversion/solve.sh",
        "tests/reference.wav": "reference/human_render.wav",
    }
    for task_relative, bundle_relative in candidate_owned.items():
        path = task_dir / task_relative
        expected = bundle.files[bundle_relative]["sha256"]
        if not path.is_file() or path.is_symlink() or sha256_file(path) != expected:
            errors.append(f"trusted task payload differs from candidate: {task_relative}")
    if errors:
        raise RuntimeGuardError("; ".join(errors))


def audit_task(
    task_dir: Path,
    pipeline_dir: Path,
    task_id: str,
    bundle: VerifiedBundle,
    *,
    librarian: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    task_dir = Path(task_dir)
    actual = _task_files(task_dir)
    expected = expected_package_files(bundle, include_librarian=librarian is not None)
    if actual != expected:
        raise RuntimeGuardError(
            f"package file set differs: missing={sorted(expected - actual)}, "
            f"unexpected={sorted(actual - expected)}"
        )
    for path in task_dir.rglob("*"):
        if path.is_file() and path.name.casefold() in SENSITIVE_FILENAMES:
            raise RuntimeGuardError(f"credential-shaped task file is forbidden: {path.name}")
    runtime = verify_fixed_runtime(task_dir, pipeline_dir, bundle)
    rubrics = validate_task_rubrics(task_dir, bundle)
    verify_candidate_materialization(task_dir, bundle)
    task = validate_task_toml(
        task_dir, task_id, bundle, librarian=librarian
    )
    if librarian is not None:
        stamp = task_dir / "library-stamp.txt"
        if (
            not stamp.is_file()
            or stamp.is_symlink()
            or sha256_file(stamp) != librarian.get("stamp_sha256")
        ):
            raise RuntimeGuardError("library-stamp.txt differs from the active loan")
    instruction = validate_instruction(task_dir, bundle)
    scan_solver_visible_leaks(task_dir, bundle)
    return {
        "files": sorted(actual),
        "runtime_sha256": runtime,
        "rubrics": rubrics,
        "task_name": task["task"]["name"],
        "instruction": instruction,
    }

"""Tests for the speech denoising pipeline.

Covers:
  - denoising_contract: parse_candidate_prefix, verify_bundle, safe_builder_context
  - runtime_guard: RUBRIC_GROUP_WEIGHTS structure, validate_instruction
  - Example task rubric contract (18 items, 60 positive points)
  - No stale OVO imports in runtime pipeline .py files
"""

from __future__ import annotations

import ast
import hashlib
import json
import sys
from pathlib import Path

import pytest

PIPELINE_DIR = Path(__file__).resolve().parents[1]
if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))

from denoising_contract import (
    CandidateContractError,
    VerifiedBundle,
    parse_candidate_prefix,
    safe_builder_context,
    sha256_file,
    verify_bundle,
)
from runtime_guard import (
    RUBRIC_GROUP_WEIGHTS,
    RUBRIC_GROUP_WEIGHTS_V2,
    RuntimeGuardError,
    validate_instruction,
)

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

GOOD_CANDIDATE_ID = hashlib.sha256(b"test-denoising-candidate").hexdigest()
assert len(GOOD_CANDIDATE_ID) == 64, "sanity: GOOD_CANDIDATE_ID must be 64 hex chars"


def _make_bundle(root: Path, *, candidate_id: str = GOOD_CANDIDATE_ID) -> VerifiedBundle:
    """Write a minimal valid bundle to *root* and return the VerifiedBundle."""
    root.mkdir(parents=True, exist_ok=True)
    noisy = root / "noisy.wav"
    clean = root / "clean.wav"
    solve = root / "solve.sh"
    noisy.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00\x00")
    clean.write_bytes(b"RIFF\x24\x00\x00\x01WAVEfmt \x10\x00\x00\x00")
    solve.write_bytes(b"#!/bin/bash\necho denoised\n")

    files_list = [
        {"path": "noisy.wav", "sha256": sha256_file(noisy), "bytes": noisy.stat().st_size},
        {"path": "clean.wav", "sha256": sha256_file(clean), "bytes": clean.stat().st_size},
        {"path": "solve.sh",  "sha256": sha256_file(solve),  "bytes": solve.stat().st_size},
    ]
    manifest = {
        "schema_version": 1,
        "pipeline": "denoise-pipeline",
        "candidate_id": candidate_id,
        "speaker": "speaker-001",
        "noisy": {
            "path": "noisy.wav",
            "sha256": sha256_file(noisy),
            "bytes": noisy.stat().st_size,
            "sample_rate": 16000,
            "channels": 1,
            "duration_seconds": 18.0,
        },
        "clean": {
            "path": "clean.wav",
            "sha256": sha256_file(clean),
            "bytes": clean.stat().st_size,
            "sample_rate": 16000,
            "channels": 1,
            "duration_seconds": 18.0,
        },
        "files": files_list,
    }
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return verify_bundle(root, expected_candidate_id=candidate_id)


# ---------------------------------------------------------------------------
# parse_candidate_prefix
# ---------------------------------------------------------------------------

class TestParseCandidatePrefix:
    def test_valid_prefix_returns_bucket_prefix_id(self):
        bucket, prefix, cid = parse_candidate_prefix(
            f"s3://my-bucket/runs/candidate/{GOOD_CANDIDATE_ID}/"
        )
        assert bucket == "my-bucket"
        assert cid == GOOD_CANDIDATE_ID
        assert f"candidate/{GOOD_CANDIDATE_ID}/" in prefix

    def test_empty_string_raises(self):
        with pytest.raises(CandidateContractError):
            parse_candidate_prefix("")

    def test_no_trailing_slash_raises(self):
        with pytest.raises(CandidateContractError):
            parse_candidate_prefix(
                f"s3://my-bucket/runs/candidate/{GOOD_CANDIDATE_ID}"
            )

    def test_leading_whitespace_raises(self):
        with pytest.raises(CandidateContractError):
            parse_candidate_prefix(
                f" s3://my-bucket/runs/candidate/{GOOD_CANDIDATE_ID}/"
            )

    def test_trailing_whitespace_raises(self):
        with pytest.raises(CandidateContractError):
            parse_candidate_prefix(
                f"s3://my-bucket/runs/candidate/{GOOD_CANDIDATE_ID}/ "
            )

    def test_wrong_scheme_raises(self):
        with pytest.raises(CandidateContractError):
            parse_candidate_prefix(
                f"gs://my-bucket/runs/candidate/{GOOD_CANDIDATE_ID}/"
            )

    def test_http_scheme_raises(self):
        with pytest.raises(CandidateContractError):
            parse_candidate_prefix(
                f"https://my-bucket/runs/candidate/{GOOD_CANDIDATE_ID}/"
            )

    def test_missing_candidate_segment_raises(self):
        with pytest.raises(CandidateContractError):
            parse_candidate_prefix(
                f"s3://my-bucket/runs/{GOOD_CANDIDATE_ID}/"
            )

    def test_id_too_short_raises(self):
        with pytest.raises(CandidateContractError):
            parse_candidate_prefix("s3://my-bucket/runs/candidate/abc123/")

    def test_uppercase_id_raises(self):
        with pytest.raises(CandidateContractError):
            parse_candidate_prefix(
                f"s3://my-bucket/runs/candidate/{GOOD_CANDIDATE_ID.upper()}/"
            )

    def test_non_hex_id_raises(self):
        bad_id = "z" * 64
        with pytest.raises(CandidateContractError):
            parse_candidate_prefix(f"s3://my-bucket/runs/candidate/{bad_id}/")


# ---------------------------------------------------------------------------
# verify_bundle
# ---------------------------------------------------------------------------

class TestVerifyBundle:
    def test_valid_bundle_returns_verified_bundle(self, tmp_path):
        bundle = _make_bundle(tmp_path)
        assert isinstance(bundle, VerifiedBundle)
        assert bundle.candidate_id == GOOD_CANDIDATE_ID
        assert bundle.root == tmp_path
        assert {"noisy.wav", "clean.wav", "solve.sh"}.issubset(bundle.files)

    def test_manifest_fields_preserved(self, tmp_path):
        bundle = _make_bundle(tmp_path)
        assert bundle.manifest["schema_version"] == 1
        assert bundle.manifest["pipeline"] == "denoise-pipeline"
        assert bundle.manifest["speaker"] == "speaker-001"

    def test_expected_id_accepted(self, tmp_path):
        # Should not raise when expected_candidate_id matches or is None
        bundle_dir = tmp_path / "bundle"
        _make_bundle(bundle_dir)
        result_none = verify_bundle(bundle_dir, expected_candidate_id=None)
        assert result_none.candidate_id == GOOD_CANDIDATE_ID
        result_exact = verify_bundle(bundle_dir, expected_candidate_id=GOOD_CANDIDATE_ID)
        assert result_exact.candidate_id == GOOD_CANDIDATE_ID

    def test_missing_manifest_raises(self, tmp_path):
        with pytest.raises(CandidateContractError, match="manifest.json"):
            verify_bundle(tmp_path)

    def test_wrong_schema_version_raises(self, tmp_path):
        manifest = {"schema_version": 99, "pipeline": "denoise-pipeline",
                    "candidate_id": GOOD_CANDIDATE_ID, "files": []}
        (tmp_path / "manifest.json").write_text(json.dumps(manifest))
        with pytest.raises(CandidateContractError, match="schema_version"):
            verify_bundle(tmp_path)

    def test_wrong_pipeline_raises(self, tmp_path):
        manifest = {"schema_version": 1, "pipeline": "ovo-pipeline",
                    "candidate_id": GOOD_CANDIDATE_ID, "files": []}
        (tmp_path / "manifest.json").write_text(json.dumps(manifest))
        with pytest.raises(CandidateContractError, match="pipeline"):
            verify_bundle(tmp_path)

    def test_bad_candidate_id_raises(self, tmp_path):
        manifest = {"schema_version": 1, "pipeline": "denoise-pipeline",
                    "candidate_id": "tooshort", "files": []}
        (tmp_path / "manifest.json").write_text(json.dumps(manifest))
        with pytest.raises(CandidateContractError, match="candidate_id"):
            verify_bundle(tmp_path)

    def test_expected_id_mismatch_raises(self, tmp_path):
        _make_bundle(tmp_path)
        other_id = hashlib.sha256(b"other").hexdigest()
        with pytest.raises(CandidateContractError, match="candidate_id"):
            verify_bundle(tmp_path, expected_candidate_id=other_id)

    def test_missing_required_file_in_manifest_raises(self, tmp_path):
        noisy = tmp_path / "noisy.wav"
        clean = tmp_path / "clean.wav"
        noisy.write_bytes(b"RIFF")
        clean.write_bytes(b"RIFF")
        # solve.sh intentionally absent from files list
        manifest = {
            "schema_version": 1,
            "pipeline": "denoise-pipeline",
            "candidate_id": GOOD_CANDIDATE_ID,
            "noisy": {"sample_rate": 16000, "channels": 1, "duration_seconds": 1.0},
            "clean": {"sample_rate": 16000, "channels": 1, "duration_seconds": 1.0},
            "files": [
                {"path": "noisy.wav", "sha256": sha256_file(noisy)},
                {"path": "clean.wav", "sha256": sha256_file(clean)},
            ],
        }
        (tmp_path / "manifest.json").write_text(json.dumps(manifest))
        with pytest.raises(CandidateContractError, match="solve.sh"):
            verify_bundle(tmp_path)

    def test_wrong_sample_rate_raises(self, tmp_path):
        noisy = tmp_path / "noisy.wav"
        clean = tmp_path / "clean.wav"
        solve = tmp_path / "solve.sh"
        noisy.write_bytes(b"RIFF")
        clean.write_bytes(b"RIFF")
        solve.write_bytes(b"#!/bin/bash")
        manifest = {
            "schema_version": 1,
            "pipeline": "denoise-pipeline",
            "candidate_id": GOOD_CANDIDATE_ID,
            "noisy": {"sample_rate": 44100, "channels": 1, "duration_seconds": 1.0},
            "clean": {"sample_rate": 16000, "channels": 1, "duration_seconds": 1.0},
            "files": [
                {"path": "noisy.wav", "sha256": sha256_file(noisy)},
                {"path": "clean.wav", "sha256": sha256_file(clean)},
                {"path": "solve.sh",  "sha256": sha256_file(solve)},
            ],
        }
        (tmp_path / "manifest.json").write_text(json.dumps(manifest))
        with pytest.raises(CandidateContractError, match="16kHz"):
            verify_bundle(tmp_path)

    def test_non_mono_raises(self, tmp_path):
        noisy = tmp_path / "noisy.wav"
        clean = tmp_path / "clean.wav"
        solve = tmp_path / "solve.sh"
        noisy.write_bytes(b"RIFF")
        clean.write_bytes(b"RIFF")
        solve.write_bytes(b"#!/bin/bash")
        manifest = {
            "schema_version": 1,
            "pipeline": "denoise-pipeline",
            "candidate_id": GOOD_CANDIDATE_ID,
            "noisy": {"sample_rate": 16000, "channels": 2, "duration_seconds": 1.0},
            "clean": {"sample_rate": 16000, "channels": 1, "duration_seconds": 1.0},
            "files": [
                {"path": "noisy.wav", "sha256": sha256_file(noisy)},
                {"path": "clean.wav", "sha256": sha256_file(clean)},
                {"path": "solve.sh",  "sha256": sha256_file(solve)},
            ],
        }
        (tmp_path / "manifest.json").write_text(json.dumps(manifest))
        with pytest.raises(CandidateContractError, match="16kHz mono"):
            verify_bundle(tmp_path)

    def test_hash_mismatch_raises(self, tmp_path):
        bundle_dir = tmp_path / "bundle"
        _make_bundle(bundle_dir)
        # Corrupt noisy.wav after bundle is built
        (bundle_dir / "noisy.wav").write_bytes(b"CORRUPTED")
        with pytest.raises(CandidateContractError, match="hash"):
            verify_bundle(bundle_dir)


# ---------------------------------------------------------------------------
# safe_builder_context
# ---------------------------------------------------------------------------

class TestSafeBuilderContext:
    EXPECTED_KEYS = {"candidate_id", "speaker", "duration_seconds", "sample_rate", "pipeline"}

    def test_returns_expected_keys_only(self, tmp_path):
        bundle = _make_bundle(tmp_path)
        ctx = safe_builder_context(bundle)
        assert set(ctx.keys()) == self.EXPECTED_KEYS

    def test_candidate_id_matches(self, tmp_path):
        bundle = _make_bundle(tmp_path)
        ctx = safe_builder_context(bundle)
        assert ctx["candidate_id"] == GOOD_CANDIDATE_ID

    def test_pipeline_is_denoise(self, tmp_path):
        bundle = _make_bundle(tmp_path)
        ctx = safe_builder_context(bundle)
        assert ctx["pipeline"] == "denoise-pipeline"

    def test_sample_rate_is_int_16000(self, tmp_path):
        bundle = _make_bundle(tmp_path)
        ctx = safe_builder_context(bundle)
        assert ctx["sample_rate"] == 16000
        assert isinstance(ctx["sample_rate"], int)

    def test_duration_seconds_is_float(self, tmp_path):
        bundle = _make_bundle(tmp_path)
        ctx = safe_builder_context(bundle)
        assert isinstance(ctx["duration_seconds"], float)
        assert ctx["duration_seconds"] > 0

    def test_no_raw_file_data_exposed(self, tmp_path):
        bundle = _make_bundle(tmp_path)
        ctx = safe_builder_context(bundle)
        for key in ("noisy", "clean", "files", "manifest", "root"):
            assert key not in ctx


# ---------------------------------------------------------------------------
# RUBRIC_GROUP_WEIGHTS
# ---------------------------------------------------------------------------

class TestRubricGroupWeights:
    def test_exactly_three_groups(self):
        assert len(RUBRIC_GROUP_WEIGHTS) == 3

    def test_group_names_in_order(self):
        names = [g[0] for g in RUBRIC_GROUP_WEIGHTS]
        assert names == [
            "denoising_quality",
            "signal_processing_approach",
            "perceptual_naturalness",
        ]

    def test_item_counts_per_group(self):
        counts = [len(g[1]) for g in RUBRIC_GROUP_WEIGHTS]
        assert counts == [7, 6, 5]

    def test_total_item_count_is_18(self):
        assert sum(len(g[1]) for g in RUBRIC_GROUP_WEIGHTS) == 18

    def test_positive_weights_sum_to_50(self):
        total = sum(w for _, items in RUBRIC_GROUP_WEIGHTS for _, w in items if w > 0)
        assert total == 50

    def test_all_item_names_unique(self):
        names = [name for _, items in RUBRIC_GROUP_WEIGHTS for name, _ in items]
        assert len(names) == len(set(names))

    def test_denoising_quality_weights(self):
        item_dict = dict(dict(RUBRIC_GROUP_WEIGHTS)["denoising_quality"])
        assert item_dict["speech_audibility_preserved"] == 5
        assert item_dict["musical_noise_absent"] == 5
        assert item_dict["residual_noise_failure"] == -23
        assert item_dict["clipping_failure"] == -12
        assert item_dict["comb_filter_failure"] == -14
        assert item_dict["noise_floor_consistent"] == 4
        assert item_dict["output_format_valid"] == 3

    def test_signal_processing_approach_weights(self):
        item_dict = dict(dict(RUBRIC_GROUP_WEIGHTS)["signal_processing_approach"])
        assert item_dict["noise_profile_estimated"] == -10
        assert item_dict["spectral_detail_retained"] == 5
        assert item_dict["gain_floor_failure"] == -10
        assert item_dict["phase_coherence_maintained"] == 4
        assert item_dict["temporal_continuity"] == 4
        assert item_dict["loudness_appropriate"] == 4

    def test_perceptual_naturalness_weights(self):
        item_dict = dict(dict(RUBRIC_GROUP_WEIGHTS)["perceptual_naturalness"])
        assert item_dict["speech_naturalness"] == 5
        assert item_dict["intelligibility_improved"] == -8
        assert item_dict["over_suppression_absent"] == 5
        assert item_dict["silence_naturalness"] == 3
        assert item_dict["output_better_than_input"] == 3


# ---------------------------------------------------------------------------
# validate_instruction
# ---------------------------------------------------------------------------

class TestValidateInstruction:
    @staticmethod
    def _write(task_dir: Path, text: str) -> None:
        (task_dir / "instruction.md").write_text(text, encoding="utf-8")

    def test_valid_instruction_passes(self, tmp_path):
        bundle = _make_bundle(tmp_path / "bundle")
        task_dir = tmp_path / "task"
        task_dir.mkdir()
        self._write(
            task_dir,
            "Read /app/data/noisy_speech.wav and write the result "
            "to /app/output/denoised.wav at the same sample rate.",
        )
        result = validate_instruction(task_dir, bundle)
        assert "words" in result
        assert "bytes" in result
        assert result["words"] <= 100

    def test_missing_noisy_path_fails(self, tmp_path):
        bundle = _make_bundle(tmp_path / "bundle")
        task_dir = tmp_path / "task"
        task_dir.mkdir()
        self._write(task_dir, "Write clean speech to /app/output/denoised.wav.")
        with pytest.raises(RuntimeGuardError, match="noisy_speech.wav"):
            validate_instruction(task_dir, bundle)

    def test_missing_output_path_fails(self, tmp_path):
        bundle = _make_bundle(tmp_path / "bundle")
        task_dir = tmp_path / "task"
        task_dir.mkdir()
        self._write(task_dir, "Read /app/data/noisy_speech.wav and produce clean audio.")
        with pytest.raises(RuntimeGuardError, match="denoised.wav"):
            validate_instruction(task_dir, bundle)

    def test_both_paths_missing_fails(self, tmp_path):
        bundle = _make_bundle(tmp_path / "bundle")
        task_dir = tmp_path / "task"
        task_dir.mkdir()
        self._write(task_dir, "Denoise the audio file and save the result.")
        with pytest.raises(RuntimeGuardError):
            validate_instruction(task_dir, bundle)

    def test_over_100_words_fails(self, tmp_path):
        bundle = _make_bundle(tmp_path / "bundle")
        task_dir = tmp_path / "task"
        task_dir.mkdir()
        # 4 real tokens + 97 filler = 101 words
        filler = " ".join(["word"] * 97)
        self._write(
            task_dir,
            f"Read /app/data/noisy_speech.wav then /app/output/denoised.wav {filler}",
        )
        with pytest.raises(RuntimeGuardError, match="100 words"):
            validate_instruction(task_dir, bundle)

    def test_exactly_100_words_passes(self, tmp_path):
        bundle = _make_bundle(tmp_path / "bundle")
        task_dir = tmp_path / "task"
        task_dir.mkdir()
        # 4 real tokens + 96 filler = 100 words exactly
        filler = " ".join(["word"] * 96)
        self._write(
            task_dir,
            f"Read /app/data/noisy_speech.wav then /app/output/denoised.wav {filler}",
        )
        result = validate_instruction(task_dir, bundle)
        assert result["words"] == 100

    def test_missing_file_raises(self, tmp_path):
        bundle = _make_bundle(tmp_path / "bundle")
        task_dir = tmp_path / "task"
        task_dir.mkdir()
        # instruction.md not created
        with pytest.raises(RuntimeGuardError, match="unreadable"):
            validate_instruction(task_dir, bundle)


# ---------------------------------------------------------------------------
# Example task rubric contract
# ---------------------------------------------------------------------------

class TestExampleTaskRubric:
    RUBRIC_PATH = (
        PIPELINE_DIR / "speech-denoising-example-task" / "rubrics" / "rubrics.json"
    )
    MIRROR_PATH = (
        PIPELINE_DIR / "speech-denoising-example-task" / "tests" / "rubrics.json"
    )

    def _load(self) -> list:
        return json.loads(self.RUBRIC_PATH.read_text(encoding="utf-8"))

    def test_rubric_file_exists(self):
        assert self.RUBRIC_PATH.is_file(), f"missing: {self.RUBRIC_PATH}"

    def test_exactly_three_groups(self):
        assert len(self._load()) == 3

    def test_group_names_in_order(self):
        names = [g["group"] for g in self._load()]
        assert names == [
            "denoising_quality",
            "signal_processing_approach",
            "perceptual_naturalness",
        ]

    def test_total_items_is_18(self):
        items = [item for g in self._load() for item in g["items"]]
        assert len(items) == 18

    def test_positive_points_sum_to_50(self):
        total = sum(
            max(0, item["weight"])
            for g in self._load()
            for item in g["items"]
        )
        assert total == 50

    def test_all_item_names_unique(self):
        names = [item["name"] for g in self._load() for item in g["items"]]
        assert len(names) == len(set(names))

    def test_item_names_and_weights_match_rubric_group_weights(self):
        groups = self._load()
        for group, (exp_name, exp_items) in zip(groups, RUBRIC_GROUP_WEIGHTS):
            assert group["group"] == exp_name
            assert len(group["items"]) == len(exp_items)
            for item, (item_name, item_weight) in zip(group["items"], exp_items):
                assert item["name"] == item_name, (
                    f"name mismatch in {exp_name}: {item['name']!r} != {item_name!r}"
                )
                assert item["weight"] == item_weight, (
                    f"weight mismatch for {item_name}: {item['weight']} != {item_weight}"
                )

    def test_each_predicate_ends_with_question_mark(self):
        for g in self._load():
            for item in g["items"]:
                assert item["predicate"].strip().endswith("?"), (
                    f"predicate for {item['name']!r} must end with '?'"
                )

    def test_mirror_is_byte_identical(self):
        assert self.MIRROR_PATH.is_file(), f"mirror missing: {self.MIRROR_PATH}"
        assert self.RUBRIC_PATH.read_bytes() == self.MIRROR_PATH.read_bytes(), (
            "rubrics/rubrics.json and tests/rubrics.json are not byte-identical"
        )


# ---------------------------------------------------------------------------
# v2 example task rubric contract
# ---------------------------------------------------------------------------

class TestExampleTaskV2Rubric:
    RUBRIC_PATH = (
        PIPELINE_DIR / "speech-denoising-v2-example-task" / "rubrics" / "rubrics.json"
    )
    MIRROR_PATH = (
        PIPELINE_DIR / "speech-denoising-v2-example-task" / "tests" / "rubrics.json"
    )

    def _load(self) -> list:
        return json.loads(self.RUBRIC_PATH.read_text(encoding="utf-8"))

    def test_rubric_file_exists(self):
        assert self.RUBRIC_PATH.is_file(), f"missing: {self.RUBRIC_PATH}"

    def test_exactly_three_groups(self):
        assert len(self._load()) == 3

    def test_group_names_in_order(self):
        names = [g["group"] for g in self._load()]
        assert names == [
            "denoising_quality",
            "signal_processing_approach",
            "perceptual_naturalness",
        ]

    def test_total_items_is_18(self):
        items = [item for g in self._load() for item in g["items"]]
        assert len(items) == 18

    def test_positive_points_sum_to_50(self):
        total = sum(
            max(0, item["weight"])
            for g in self._load()
            for item in g["items"]
        )
        assert total == 50

    def test_all_item_names_unique(self):
        names = [item["name"] for g in self._load() for item in g["items"]]
        assert len(names) == len(set(names))

    def test_v2_items_present_with_correct_weights(self):
        items = {item["name"]: item["weight"] for g in self._load() for item in g["items"]}
        assert items["segment_order_correct"] == 5
        assert items["segment_boundaries_seamless"] == -4
        assert items["speech_naturalness"] == 5
        assert items["noise_floor_consistent"] == 5

    def test_item_names_and_weights_match_rubric_group_weights_v2(self):
        groups = self._load()
        for group, (exp_name, exp_items) in zip(groups, RUBRIC_GROUP_WEIGHTS_V2):
            assert group["group"] == exp_name
            assert len(group["items"]) == len(exp_items)
            for item, (item_name, item_weight) in zip(group["items"], exp_items):
                assert item["name"] == item_name, (
                    f"name mismatch in {exp_name}: {item['name']!r} != {item_name!r}"
                )
                assert item["weight"] == item_weight, (
                    f"weight mismatch for {item_name}: {item['weight']} != {item_weight}"
                )

    def test_v1_only_items_absent(self):
        names = {item["name"] for g in self._load() for item in g["items"]}
        assert "silence_naturalness" not in names
        assert "output_better_than_input" not in names

    def test_each_predicate_ends_with_question_mark(self):
        for g in self._load():
            for item in g["items"]:
                assert item["predicate"].strip().endswith("?"), (
                    f"predicate for {item['name']!r} must end with '?'"
                )

    def test_mirror_is_byte_identical(self):
        assert self.MIRROR_PATH.is_file(), f"mirror missing: {self.MIRROR_PATH}"
        assert self.RUBRIC_PATH.read_bytes() == self.MIRROR_PATH.read_bytes(), (
            "rubrics/rubrics.json and tests/rubrics.json are not byte-identical"
        )


# ---------------------------------------------------------------------------
# No stale OVO imports in runtime pipeline files
#
# scripts/ is excluded: build_ccmixter_candidates.py is a legacy data-prep
# utility for the old OVO music pipeline and is not part of the runtime.
# ---------------------------------------------------------------------------

_STALE_MODULES = frozenset(
    {"candidate_contract", "audio_metadata", "package_authoritative_candidates"}
)


def _runtime_py_files() -> list[Path]:
    """All .py files under PIPELINE_DIR except __pycache__ and scripts/."""
    return [
        p for p in PIPELINE_DIR.rglob("*.py")
        if "__pycache__" not in p.parts
        and "scripts" not in p.parts
        and p.name != "test_pipeline.py"
    ]


class TestNoStaleOVOImports:
    def test_no_stale_imports_in_runtime_files(self):
        violations: list[str] = []
        for py_file in _runtime_py_files():
            try:
                source = py_file.read_text(encoding="utf-8", errors="ignore")
                tree = ast.parse(source, filename=str(py_file))
            except SyntaxError:
                continue
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        root_mod = alias.name.split(".")[0]
                        if root_mod in _STALE_MODULES:
                            violations.append(
                                f"{py_file.relative_to(PIPELINE_DIR)}: "
                                f"import {alias.name}"
                            )
                elif isinstance(node, ast.ImportFrom):
                    module = node.module or ""
                    root_mod = module.split(".")[0]
                    if root_mod in _STALE_MODULES:
                        violations.append(
                            f"{py_file.relative_to(PIPELINE_DIR)}: "
                            f"from {module} import ..."
                        )
        assert not violations, (
            "Stale OVO module imports found in runtime pipeline files:\n"
            + "\n".join(f"  {v}" for v in violations)
        )

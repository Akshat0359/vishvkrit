from __future__ import annotations

import ast
import asyncio
import hashlib
import importlib.util
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
import types
import unittest
from pathlib import Path
from unittest import mock

import yaml


PIPELINE_DIR = Path(__file__).resolve().parents[1]
if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))

from candidate_contract import (
    MIX_AND_EDITING_RUBRIC_WEIGHTS,
    REQUIRED_PAYLOADS,
    STYLE_AND_COMPOSITION_RUBRIC_WEIGHTS,
    CandidateContractError,
    canonical_candidate_id,
    parse_candidate_prefix,
    safe_builder_context,
    verify_bundle,
)
from package_authoritative_candidates import task_renderer
from runtime_guard import (
    RUBRIC_GROUP_WEIGHTS,
    RuntimeGuardError,
    audit_task,
    finalize_builder_rubrics,
    render_trusted_verifier,
    render_trusted_schema,
    scan_solver_visible_leaks,
    snapshot_protected,
    verify_builder_preserved,
    verify_candidate_materialization,
    verify_pipeline_template,
    write_trusted_schema,
    write_trusted_verifier,
)


def load_custom_gates():
    engine_launcher = types.ModuleType("engine_launcher")

    def register_step(_name):
        return lambda function: function

    engine_launcher.register_step = register_step
    context = types.ModuleType("engine_launcher.engine.context")

    class StepResult:
        def __init__(
            self,
            *,
            name,
            success,
            artifacts,
            duration_s=0.0,
            retry_count=0,
            error=None,
        ):
            self.name = name
            self.success = success
            self.artifacts = artifacts
            self.duration_s = duration_s
            self.retry_count = retry_count
            self.error = error

    context.StepResult = StepResult
    harbor = types.ModuleType("engine_launcher.harbor")
    harbor.reward = lambda result: result.score
    harbor.run_trial = None
    harbor.trial_dir = lambda result: Path(result.trial_dir)
    traces = types.ModuleType("engine_launcher.traces")
    traces.record_trial_trace = lambda *_args, **_kwargs: None
    traces.write_traces_toml = lambda _ctx: True
    sys.modules["engine_launcher"] = engine_launcher
    sys.modules.setdefault("engine_launcher.engine", types.ModuleType("engine_launcher.engine"))
    sys.modules["engine_launcher.engine.context"] = context
    sys.modules["engine_launcher.harbor"] = harbor
    sys.modules["engine_launcher.traces"] = traces
    spec = importlib.util.spec_from_file_location(
        "pharrell_test_custom_gates", PIPELINE_DIR / "custom_gates.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, StepResult


CUSTOM_GATES, FakeStepResult = load_custom_gates()
LIBRARIAN = sys.modules["librarian"]


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_audio_verifier():
    path = PIPELINE_DIR / "example-task/tests/test_outputs.py"
    spec = importlib.util.spec_from_file_location("pharrell_audio_verifier", path)
    verifier = importlib.util.module_from_spec(spec)
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(verifier)
    finally:
        sys.dont_write_bytecode = previous
    return verifier


def load_judge_verifier():
    path = PIPELINE_DIR / "judge-runtime/test_outputs.py"
    spec = importlib.util.spec_from_file_location("pharrell_judge_verifier", path)
    verifier = importlib.util.module_from_spec(spec)
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(verifier)
    finally:
        sys.dont_write_bytecode = previous
    return verifier


class FakeLibrarianClient:
    def __init__(self):
        self.asset = LIBRARIAN.Asset(
            status="available",
            asset_id="00000000-0000-4000-8000-000000000001",
            asset_name="candidate-one",
            asset_prefix="s3://vishvkrit/job-artifacts/sample-based-music-production/candidate/"
            + "1" * 64
            + "/",
            collection="pharrells-folder",
            subcollection_prefix="s3://vishvkrit/job-artifacts/sample-based-music-production/candidate/",
        )
        self.calls = []
        self.return_error = None
        self.steal_error = None

    def value(self, status=None, task_url=None):
        current = self.asset
        return LIBRARIAN.Asset(
            status=status or current.status,
            asset_id=current.asset_id,
            asset_name=current.asset_name,
            asset_prefix=current.asset_prefix,
            collection=current.collection,
            subcollection_prefix=current.subcollection_prefix,
            return_count=current.return_count,
            task_url=current.task_url if task_url is None else task_url,
        )

    def loan(self, collection, asset_prefix=None):
        self.calls.append(("loan", collection, asset_prefix))
        if collection != self.asset.collection:
            raise AssertionError(collection)
        if asset_prefix and asset_prefix != self.asset.asset_prefix:
            raise AssertionError(asset_prefix)
        self.asset = self.value("loaned")
        return self.asset

    def status(self, asset_prefix):
        self.calls.append(("status", asset_prefix))
        return self.asset

    def return_asset(self, asset_prefix):
        self.calls.append(("return", asset_prefix))
        if self.return_error:
            raise self.return_error
        self.asset = LIBRARIAN.Asset(
            **{
                **self.asset.__dict__,
                "status": "available",
                "return_count": self.asset.return_count + 1,
            }
        )
        return self.asset

    def steal(self, asset_prefix):
        self.calls.append(("steal", asset_prefix))
        if self.steal_error:
            raise self.steal_error
        self.asset = self.value("stolen")
        return self.asset

    def link_task(self, asset_prefix, task_url):
        self.calls.append(("link-task", asset_prefix, task_url))
        self.asset = self.value(task_url=task_url)
        return self.asset


class FakeReview:
    def __init__(self, state="open", found=None):
        self.review_state = state
        self.found = found
        self.calls = []

    def state(self, _ctx, pr_url):
        self.calls.append(("state", pr_url))
        return self.review_state

    def find_branch(self, _ctx, repo, branch):
        self.calls.append(("find", repo, branch))
        return self.found


class FakeS3:
    def __init__(self, bucket, prefix, objects):
        self.bucket = bucket
        self.prefix = prefix
        self.objects = objects

    def list_objects_v2(self, **request):
        if request["Bucket"] != self.bucket or request["Prefix"] != self.prefix:
            raise AssertionError(request)
        return {
            "Contents": [
                {"Key": self.prefix + relative, "Size": len(data)}
                for relative, data in self.objects.items()
            ],
            "IsTruncated": False,
        }

    def download_file(self, bucket, key, destination):
        if bucket != self.bucket or not key.startswith(self.prefix):
            raise AssertionError((bucket, key))
        Path(destination).write_bytes(self.objects[key[len(self.prefix) :]])

    def get_object(self, **request):
        if request["Bucket"] != self.bucket or not request["Key"].startswith(self.prefix):
            raise AssertionError(request)
        relative = request["Key"][len(self.prefix) :]
        return {"Body": io.BytesIO(self.objects[relative])}


class LibrarianLifecycleTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.client = FakeLibrarianClient()
        self.review = FakeReview()
        self.ctx = types.SimpleNamespace(
            run_id="run-one",
            task_id="task-one",
            pipeline_dir=self.root,
            task_dir=self.root / "task",
            step_results={},
            feedback=[],
            credentials=types.SimpleNamespace(github_token="github-token"),
            retry_attempt=0,
        )

    def tearDown(self):
        LIBRARIAN._ACTIVE_LOANS.clear()
        self.temporary.cleanup()

    def manager(self, registry):
        return LIBRARIAN.ManagedPipeline(
            client=self.client,
            journal=LIBRARIAN.JournalStore(self.root / ".librarian-state"),
            review=self.review,
            registry=registry,
            process_is_active=lambda _pid, _start: False,
        )

    @staticmethod
    def step(success=True, error=None, artifacts=None, *, observe=None):
        async def execute(ctx, _params):
            if observe:
                observe(ctx)
            if artifacts is not None:
                ctx.step_results[execute.step_name] = FakeStepResult(
                    name=execute.step_name,
                    success=success,
                    artifacts=artifacts,
                )
            return success, error

        execute.step_name = "step"
        return execute

    def test_asset_parser_accepts_every_live_api_state(self):
        for status in ("available", "loaned", "blocked", "stolen"):
            payload = {**self.client.asset.__dict__, "status": status}
            self.assertEqual(LIBRARIAN.Asset.from_payload(payload).status, status)

    def test_success_without_pr_returns_asset_to_available(self):
        step = self.step()
        registry = {"build": step}
        passed, message = asyncio.run(
            self.manager(registry).run(
                self.ctx,
                {"collection": "pharrells-folder", "steps": [{"step": "build"}]},
            )
        )
        self.assertTrue(passed, message)
        self.assertEqual(self.client.asset.status, "available")
        self.assertEqual([call[0] for call in self.client.calls].count("return"), 1)
        journal = next((self.root / ".librarian-state").glob("loan-*.json"))
        self.assertEqual(json.loads(journal.read_text())["state"], "returned")

    def test_ordinary_failure_returns_asset(self):
        step = self.step(False, "builder failed")
        passed, message = asyncio.run(
            self.manager({"build": step}).run(
                self.ctx,
                {"collection": "pharrells-folder", "steps": [{"step": "build"}]},
            )
        )
        self.assertFalse(passed)
        self.assertIn("builder failed", message)
        self.assertEqual(self.client.asset.status, "available")

    def test_repairable_freeze_failure_reruns_builder_and_freeze(self):
        calls = []
        freeze_attempts = 0

        async def edit(ctx, _params):
            calls.append(("edit", list(ctx.feedback)))
            return True, None

        async def freeze(_ctx, _params):
            nonlocal freeze_attempts
            freeze_attempts += 1
            calls.append(("freeze", freeze_attempts))
            if freeze_attempts == 1:
                return False, (
                    "task freeze failed: RuntimeGuardError: rubric prose chains "
                    "too many conjunctions: transformations_preserve_audio_quality"
                )
            return True, None

        passed, message = asyncio.run(
            self.manager(
                {"edit.codex": edit, "pharrell.freeze_task": freeze}
            ).run(
                self.ctx,
                {
                    "collection": "pharrells-folder",
                    "builder_repair_attempts": 2,
                    "steps": [
                        {"step": "edit.codex", "params": {"timeout_sec": 10}},
                        {"step": "pharrell.freeze_task"},
                    ],
                },
            )
        )
        self.assertTrue(passed, message)
        self.assertEqual([name for name, _value in calls], [
            "edit",
            "freeze",
            "edit",
            "freeze",
        ])
        self.assertEqual(calls[0][1], [])
        self.assertIn("exact trusted validation failure", calls[2][1][0])
        self.assertIn("too many conjunctions", calls[2][1][0])
        self.assertEqual(self.ctx.feedback, [])

    def test_non_builder_freeze_failure_does_not_rerun_builder(self):
        edit_calls = 0

        async def edit(_ctx, _params):
            nonlocal edit_calls
            edit_calls += 1
            return True, None

        async def freeze(_ctx, _params):
            return False, (
                "task freeze failed: RuntimeGuardError: builder changed protected "
                "files: ['tests/rubrics.json']"
            )

        passed, message = asyncio.run(
            self.manager(
                {"edit.codex": edit, "pharrell.freeze_task": freeze}
            ).run(
                self.ctx,
                {
                    "collection": "pharrells-folder",
                    "builder_repair_attempts": 2,
                    "steps": [
                        {"step": "edit.codex"},
                        {"step": "pharrell.freeze_task"},
                    ],
                },
            )
        )
        self.assertFalse(passed)
        self.assertIn("protected files", message)
        self.assertEqual(edit_calls, 1)

    def test_fairness_freeze_failure_reruns_builder_with_specific_feedback(self):
        calls = []
        freeze_attempts = 0

        async def edit(ctx, _params):
            calls.append(("edit", list(ctx.feedback)))
            return True, None

        async def freeze(_ctx, _params):
            nonlocal freeze_attempts
            freeze_attempts += 1
            calls.append(("freeze", freeze_attempts))
            if freeze_attempts == 1:
                return False, (
                    "task freeze failed: RuntimeGuardError: rubric fairness violation: "
                    "song_structure_matches_intent uses hidden section count=5"
                )
            return True, None

        passed, message = asyncio.run(
            self.manager(
                {"edit.codex": edit, "pharrell.freeze_task": freeze}
            ).run(
                self.ctx,
                {
                    "collection": "pharrells-folder",
                    "builder_repair_attempts": 2,
                    "steps": [
                        {"step": "edit.codex", "params": {"timeout_sec": 10}},
                        {"step": "pharrell.freeze_task"},
                    ],
                },
            )
        )
        self.assertTrue(passed, message)
        self.assertEqual([name for name, _value in calls], [
            "edit",
            "freeze",
            "edit",
            "freeze",
        ])
        self.assertIn("Remove each unsupported claim", calls[2][1][0])
        self.assertIn("hidden section count=5", calls[2][1][0])
        self.assertEqual(self.ctx.feedback, [])

    def test_semantic_fairness_freeze_failure_is_repairable(self):
        self.assertTrue(
            LIBRARIAN.ManagedPipeline.repairable_freeze_error(
                "Step 'pharrell.freeze_task' failed: task freeze failed: RuntimeGuardError: "
                "rubric fairness semantic audit failed: song_structure_matches_intent: resolved ending"
            )
        )

    def test_builder_repair_stops_after_configured_attempts(self):
        edit_calls = 0
        freeze_calls = 0

        async def edit(_ctx, _params):
            nonlocal edit_calls
            edit_calls += 1
            return True, None

        async def freeze(_ctx, _params):
            nonlocal freeze_calls
            freeze_calls += 1
            return False, (
                "task freeze failed: RuntimeGuardError: rubric prose uses too "
                "many commas: mix_priorities_followed"
            )

        passed, message = asyncio.run(
            self.manager(
                {"edit.codex": edit, "pharrell.freeze_task": freeze}
            ).run(
                self.ctx,
                {
                    "collection": "pharrells-folder",
                    "builder_repair_attempts": 2,
                    "steps": [
                        {"step": "edit.codex"},
                        {"step": "pharrell.freeze_task"},
                    ],
                },
            )
        )
        self.assertFalse(passed)
        self.assertIn("too many commas", message)
        self.assertEqual(edit_calls, 3)
        self.assertEqual(freeze_calls, 3)
        self.assertEqual(self.ctx.feedback, [])

    def test_too_easy_failure_steals_asset(self):
        async def gate(ctx, _params):
            ctx.step_results["pharrell.validate_scores"] = FakeStepResult(
                name="pharrell.validate_scores",
                success=False,
                artifacts={"librarian_disposition": "steal"},
            )
            return False, "solver average is too high"

        passed, message = asyncio.run(
            self.manager({"pharrell.validate_scores": gate}).run(
                self.ctx,
                {
                    "collection": "pharrells-folder",
                    "steps": [{"step": "pharrell.validate_scores"}],
                },
            )
        )
        self.assertFalse(passed)
        self.assertIn("solver average", message)
        self.assertEqual(self.client.asset.status, "stolen")
        self.assertEqual([call[0] for call in self.client.calls].count("steal"), 1)
        journal = next((self.root / ".librarian-state").glob("loan-*.json"))
        value = json.loads(journal.read_text())
        self.assertEqual(value["state"], "stolen")
        self.assertEqual(value["disposition_reason"], "solver_average_too_high")

    def test_open_pr_keeps_asset_loaned_and_links_it(self):
        push = self.step(artifacts={"repo": "owner/repo", "branch": "task/one"})
        push.step_name = "deploy.gh_push"
        opened = self.step(artifacts={"pr_number": "42"})
        opened.step_name = "deploy.open_pr"
        passed, message = asyncio.run(
            self.manager(
                {"deploy.gh_push": push, "deploy.open_pr": opened}
            ).run(
                self.ctx,
                {
                    "collection": "pharrells-folder",
                    "steps": [
                        {"step": "deploy.gh_push"},
                        {"step": "deploy.open_pr"},
                    ],
                },
            )
        )
        self.assertTrue(passed, message)
        self.assertEqual(self.client.asset.status, "loaned")
        self.assertEqual(
            self.client.asset.task_url,
            "https://github.com/owner/repo/pull/42",
        )
        self.assertNotIn("return", [call[0] for call in self.client.calls])
        journal = next((self.root / ".librarian-state").glob("loan-*.json"))
        self.assertEqual(json.loads(journal.read_text())["state"], "awaiting_review")

    def test_failure_after_open_pr_keeps_asset_loaned(self):
        push = self.step(artifacts={"repo": "owner/repo", "branch": "task/one"})
        push.step_name = "deploy.gh_push"
        opened = self.step(artifacts={"pr_number": "42"})
        opened.step_name = "deploy.open_pr"
        later = self.step(False, "comment failed")
        passed, _ = asyncio.run(
            self.manager(
                {
                    "deploy.gh_push": push,
                    "deploy.open_pr": opened,
                    "comment": later,
                }
            ).run(
                self.ctx,
                {
                    "collection": "pharrells-folder",
                    "steps": [
                        {"step": "deploy.gh_push"},
                        {"step": "deploy.open_pr"},
                        {"step": "comment"},
                    ],
                },
            )
        )
        self.assertFalse(passed)
        self.assertEqual(self.client.asset.status, "loaned")

    def test_cancelled_run_returns_asset_then_reraises(self):
        async def cancel(_ctx, _params):
            raise asyncio.CancelledError()

        with self.assertRaises(asyncio.CancelledError):
            asyncio.run(
                self.manager({"cancel": cancel}).run(
                    self.ctx,
                    {
                        "collection": "pharrells-folder",
                        "steps": [{"step": "cancel"}],
                    },
                )
            )
        self.assertEqual(self.client.asset.status, "available")

    def test_ambiguous_return_is_not_repeated(self):
        self.client.return_error = LIBRARIAN.AmbiguousMutation("timeout")
        step = self.step()
        passed, message = asyncio.run(
            self.manager({"build": step}).run(
                self.ctx,
                {"collection": "pharrells-folder", "steps": [{"step": "build"}]},
            )
        )
        self.assertFalse(passed)
        self.assertIn("operator attention", message)
        self.assertEqual([call[0] for call in self.client.calls].count("return"), 1)
        journal = next((self.root / ".librarian-state").glob("loan-*.json"))
        self.assertEqual(json.loads(journal.read_text())["state"], "cleanup_required")

    def test_exact_prefix_rejects_multi_task_run_before_loan(self):
        with mock.patch.dict(
            os.environ,
            {LIBRARIAN.EXACT_PREFIX_ENV: self.client.asset.asset_prefix},
            clear=False,
        ), mock.patch.object(LIBRARIAN, "requested_task_count", return_value=2):
            passed, message = asyncio.run(
                self.manager({"build": self.step()}).run(
                    self.ctx,
                    {
                        "collection": "pharrells-folder",
                        "steps": [{"step": "build"}],
                    },
                )
            )
        self.assertFalse(passed)
        self.assertIn("--count 1", message)
        self.assertEqual(self.client.calls, [])

    def test_active_loan_is_context_local(self):
        observed = []

        def inspect(ctx):
            observed.append(LIBRARIAN.active_loan(ctx))

        step = self.step(observe=inspect)
        passed, message = asyncio.run(
            self.manager({"build": step}).run(
                self.ctx,
                {"collection": "pharrells-folder", "steps": [{"step": "build"}]},
            )
        )
        self.assertTrue(passed, message)
        self.assertEqual(observed[0].asset_id, self.client.asset.asset_id)
        self.assertIsNone(LIBRARIAN.active_loan(self.ctx))

    def write_review_journal(self, state):
        journal = LIBRARIAN.JournalStore(self.root / ".librarian-state")
        path = journal.start_intent(self.ctx, "pharrells-folder", None)
        self.client.asset = self.client.value("loaned")
        journal.attach(path, self.client.asset)
        journal.update(path, "awaiting_review", pr_url="https://github.test/pr/1")
        self.review.review_state = state
        return journal, path

    def test_reconcile_open_pr_retains_loan(self):
        journal, path = self.write_review_journal("open")
        error = self.manager({}).reconcile(self.ctx)
        self.assertIsNone(error)
        self.assertEqual(self.client.asset.status, "loaned")
        self.assertEqual(journal.read(path)["state"], "awaiting_review")

    def test_reconcile_merged_pr_steals_asset(self):
        journal, path = self.write_review_journal("merged")
        error = self.manager({}).reconcile(self.ctx)
        self.assertIsNone(error)
        self.assertEqual(self.client.asset.status, "stolen")
        self.assertEqual(journal.read(path)["state"], "stolen")

    def test_reconcile_closed_pr_returns_asset(self):
        journal, path = self.write_review_journal("closed")
        error = self.manager({}).reconcile(self.ctx)
        self.assertIsNone(error)
        self.assertEqual(self.client.asset.status, "available")
        self.assertEqual(journal.read(path)["state"], "returned")

    def test_journal_never_contains_api_key(self):
        secret = "librarian-secret-value"
        manager = self.manager({"build": self.step()})
        manager.client._api_key = secret
        asyncio.run(
            manager.run(
                self.ctx,
                {"collection": "pharrells-folder", "steps": [{"step": "build"}]},
            )
        )
        journal = next((self.root / ".librarian-state").glob("loan-*.json"))
        self.assertNotIn(secret, journal.read_text())

    def test_stamp_matches_the_context_local_active_loan(self):
        asset = self.client.value("loaned")
        LIBRARIAN._ACTIVE_LOANS[LIBRARIAN.active_key(self.ctx)] = asset
        bucket, prefix, _ = parse_candidate_prefix(asset.asset_prefix)
        stamp = json.dumps(
            {
                "asset_id": asset.asset_id,
                "asset_prefix": asset.asset_prefix,
                "status": "loaned",
                "logical_collection": asset.collection,
            },
            sort_keys=True,
        ).encode()
        client = FakeS3(bucket, prefix, {"library-stamp.txt": stamp})
        destination = self.root / "stamp/library-stamp.txt"
        with mock.patch.object(CUSTOM_GATES, "_s3_client", return_value=client):
            path, stamp_hash = CUSTOM_GATES._read_librarian_stamp(
                self.ctx, asset.asset_prefix, destination
            )
        self.assertEqual(path.read_bytes(), stamp)
        self.assertEqual(stamp_hash, digest(stamp))

    def test_stamp_mismatch_is_rejected(self):
        asset = self.client.value("loaned")
        LIBRARIAN._ACTIVE_LOANS[LIBRARIAN.active_key(self.ctx)] = asset
        bucket, prefix, _ = parse_candidate_prefix(asset.asset_prefix)
        stamp = json.dumps(
            {
                "asset_id": asset.asset_id,
                "asset_prefix": asset.asset_prefix,
                "status": "available",
                "logical_collection": asset.collection,
            }
        ).encode()
        client = FakeS3(bucket, prefix, {"library-stamp.txt": stamp})
        with mock.patch.object(CUSTOM_GATES, "_s3_client", return_value=client):
            with self.assertRaisesRegex(CandidateContractError, "active loan"):
                CUSTOM_GATES._read_librarian_stamp(
                    self.ctx, asset.asset_prefix, self.root / "library-stamp.txt"
                )

    def test_librarian_stamp_is_not_part_of_candidate_content_address(self):
        source = self.root / "source"
        bundle, _ = make_bundle(source)
        bucket = "vishvkrit"
        prefix = f"job-artifacts/sample-based-music-production/candidate/{bundle.candidate_id}/"
        objects = {
            path.relative_to(source).as_posix(): path.read_bytes()
            for path in source.rglob("*")
            if path.is_file()
        }
        objects["library-stamp.txt"] = b"librarian-state"
        client = FakeS3(bucket, prefix, objects)
        destination = self.root / "downloaded"
        with mock.patch.object(CUSTOM_GATES, "_s3_client", return_value=client):
            downloaded = CUSTOM_GATES._download_bundle(
                self.ctx,
                prefix_uri=f"s3://{bucket}/{prefix}",
                destination=destination,
                max_objects=100,
                max_total_bytes=1024 * 1024,
                min_free_reserve_bytes=0,
                ignored_paths={"library-stamp.txt"},
            )
        self.assertEqual(downloaded.candidate_id, bundle.candidate_id)
        self.assertFalse((destination / "library-stamp.txt").exists())


def make_bundle(root: Path):
    payloads: dict[str, bytes] = {
        path: f"payload:{path}\n".encode("utf-8") for path in REQUIRED_PAYLOADS
    }
    payloads["sources/KICK.flac"] = b"fake-flac-source"
    payloads["audit/source_buses/KICK.wav"] = b"fake-audit-bus"
    payloads["provenance/original_script.py"] = (
        b"def hidden_arrangement_detail_that_must_never_reach_the_solver(): "
        b"return 'private placement and effect automation instructions'\n"
    )
    payloads["reference/human_render.wav"] = b"fake-reference"
    payloads["conversion/solve.sh"] = (
        b"#!/bin/sh\n# /app/data/source_pack\n"
        b"# /app/output/final_mix.wav /app/output/usage.json\n"
    )
    rubric_metadata = {
        "schema_version": 1,
        "song_id": "test-project",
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
            "primary_genre": "test funk",
            "subgenres": ["sample collage"],
            "defining_style_traits": ["rhythmic", "layered"],
        },
        "source_coverage": {
            "source_count": 1,
            "all_sources_required": True,
            "optional_sources": [],
            "sources": [{
                "logical_name": "KICK",
                "filename": "KICK.flac",
                "format": "flac",
                "required": True,
                "instrument_role": "DRUMS",
                "source_bpm": 90.0,
                "source_key": None,
                "captured_operations": {"fitMedia": 1},
            }],
        },
        "featured_element": {
            "type": "lead instrument",
            "sources": ["KICK"],
            "expectation": "The featured source carries the foreground pulse.",
        },
        "vocal_expectations": {
            "vocals_exist": False,
            "intelligibility_expected": False,
            "roles": {},
            "disable_vocal_specific_rubrics": True,
        },
        "rhythmic_foundation": {"roles": ["kick pulse"], "expectation": "A stable pulse."},
        "tempo_and_meter": {"bpm_min": 90.0, "bpm_max": 90.0, "segments": [], "tempo_changes_intentionally": False, "time_signature": "4/4", "free_time": False},
        "rhythmic_alignment": {"roles_that_must_align": ["featured source", "pulse"], "allowed_intentional_complexity": ["syncopation"], "disallowed_failure_patterns": ["timing drift"]},
        "tonality_and_harmony": {"target_key": "not applicable", "mode": "rhythmic", "intentional_key_changes_or_colors": [], "key_changes_intentionally": False, "atonal": True, "percussion_only": True, "harmony_not_applicable": True, "expectation": "Judge rhythmic cohesion.", "source_keys": []},
        "song_structure": {"section_count": 2, "expected_order": ["opening", "development"], "static_or_nontraditional_structure_intentional": False},
        "repetition_and_variation": {"intentions": ["recurring pulse", "layer changes"]},
        "time_stretching_requirements": {"measurement_definition": "target divided by source", "sources": [{"source": "KICK", "source_bpm": 90.0, "target_bpm_min": 90.0, "target_bpm_max": 90.0, "tempo_multiplier_min": 1.0, "tempo_multiplier_max": 1.0, "duration_multiplier_min": 1.0, "duration_multiplier_max": 1.0, "stretch_required": False}], "sources_without_declared_bpm": []},
        "pitch_key_adaptation": {"prescribed_transposition_required": False, "target_key": "not applicable", "required_sources": [], "source_keys": [], "transposition_semitones": {}, "expectation": "No pitch adaptation required."},
        "chopping_and_looping": {"chopped_or_resequenced_sources": [], "trimmed_section_sources": [], "looped_fit_media_sources": ["KICK"], "inserted_intact_sources": [], "sources_expected_left_intact": []},
        "intended_effects": {"captured_effects": {}, "allowed_processing": ["EQ"], "expectation": "Processing supports the mix."},
        "intentional_audio_character": {"traits": ["dry transient"], "do_not_penalize_when_intentional": ["dry transient"]},
        "mix_priorities": {"foreground": ["featured pulse"], "supporting": [], "background": [], "centered": ["kick"], "wide": [], "deliberately_obscured": []},
        "transition_expectations": {"transitions_exist": True, "allowed_transition_types": ["clean handoff"], "expectation": "Transitions are deliberate."},
        "output_duration": {"minimum_seconds": 140.0, "maximum_seconds": 160.0, "target_seconds": 150.0, "verifier_must_use_metadata": True},
        "expected_transformations": {"source_count": 1, "section_count": 2, "captured_operation_counts": {"fitMedia": 1}, "fit_media_placements": 1, "insert_media_placements": 0, "insert_media_section_placements": 0, "make_beat_calls": 0, "set_effect_calls": 0, "sources_with_tempo_adaptation": 0, "sources_with_prescribed_transposition": 0, "expected_effect_types": []},
    }
    payloads["rubric_metadata.json"] = (
        json.dumps(rubric_metadata, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")
    file_rows = [
        {"path": path, "sha256": digest(data), "bytes": len(data)}
        for path, data in sorted(payloads.items())
    ]
    hidden = ["manifest.json"] + sorted(set(payloads) - {"sources/KICK.flac"})
    manifest = {
        "schema_version": 1,
        "candidate_id": "",
        "project": {
            "share_url": "https://earsketch.gatech.edu/earsketch2/?sharing=test",
            "revision": "share:test",
            "author": "Test Author",
            "title": "Test Project",
            "original_script_sha256": digest(payloads["provenance/original_script.py"]),
        },
        "trusted_render": {
            "path": "reference/human_render.wav",
            "sha256": digest(payloads["reference/human_render.wav"]),
            "bytes": len(payloads["reference/human_render.wav"]),
            "duration_seconds": 150.0,
            "sample_rate": 44100,
            "channels": 2,
        },
        "sources": [
            {
                "logical_name": "KICK",
                "path": "sources/KICK.flac",
                "sha256": digest(payloads["sources/KICK.flac"]),
                "bytes": len(payloads["sources/KICK.flac"]),
                "audit_bus": "audit/source_buses/KICK.wav",
                "metadata": {"tempo": 90, "instrument": "DRUMS"},
            }
        ],
        "declared_but_unused_sources": [],
        "conversion": {
            "status": "passed",
            "deterministic_rerender": "passed",
            "renderer_version": "test-renderer/1",
            "arrangement_ir_version": "test-ir/1",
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
            "executed_sources": 1,
            "placements": 8,
            "sections": 3,
            "effects": 1,
            "automation_points": 2,
        },
        "solver_visible": ["sources/KICK.flac"],
        "hidden": hidden,
        "files": file_rows,
    }
    manifest["candidate_id"] = canonical_candidate_id(manifest)
    for relative, data in payloads.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    (root / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return verify_bundle(root), payloads


def rewrite_manifest(root: Path, mutate, *, readdress: bool = True) -> dict:
    path = root / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    mutate(manifest)
    if readdress:
        manifest["candidate_id"] = canonical_candidate_id(manifest)
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def write_task_toml(path: Path, *, task_id: str, candidate_id: str) -> None:
    path.write_text(
        f'''schema_version = "1.2"
group = "audio-editing"
client_category = 8
artifacts = ["/app/output"]

[task]
name = "harbor/{task_id}"
description = "Build a deliberate sample-based arrangement."
keywords = ["audio-mixing", "music-production"]

[[sources]]
source_name = "Test Project"
source_url = "https://earsketch.gatech.edu/earsketch2/?sharing=test"
source_type = "earsketch-share"
source_license = "evaluation-only"
source_revision = "candidate:{candidate_id}"
source_provenance = "Approved immutable candidate bundle."
derived_files = []
notes = "Only the raw source pack is solver-visible."

[metadata]
difficulty = "hard"
category = "audio-&-video-technicians"
subcategory = "sample-based-music-production"
modalities = ["text", "audio"]
action_kinds = ["terminal"]
coding_actions = true
grading = "hybrid-deterministic-audio-rubric-judge"

[verifier]
timeout_sec = 1800.0

[verifier.env]
OPENROUTER_API_KEY = "${{OPENROUTER_API_KEY}}"

[agent]
timeout_sec = 3600.0

[environment]
build_timeout_sec = 2400.0
cpus = 8
memory_mb = 16384
storage_mb = 30720
gpus = 0
allow_internet = true
workdir = "/app"
mcp_servers = []

[environment.env]
[solution.env]
''',
        encoding="utf-8",
    )


def write_test_rubrics(task_dir: Path, bundle) -> None:
    primary_genre = bundle.rubric_metadata["target_genre_style"]["primary_genre"]
    groups = []
    for group_name, expected_items in RUBRIC_GROUP_WEIGHTS:
        items = []
        for name, weight in expected_items:
            if name == "target_genre_style_clear":
                predicate = f"Does the result establish a clear {primary_genre} identity?"
            else:
                subject = name.replace("_", " ")
                predicate = f"Does the result satisfy the declared {subject} intent?"
            items.append({"name": name, "predicate": predicate, "weight": weight})
        groups.append(
            {
                "group": group_name,
                "guidance": f"Judge the declared {primary_genre} candidate-specific intent.",
                "items": items,
            }
        )
    (task_dir / "rubrics/rubrics.json").write_text(
        json.dumps(groups, indent=2) + "\n", encoding="utf-8"
    )


class CandidateContractTests(unittest.TestCase):
    def test_valid_content_addressed_bundle(self):
        with tempfile.TemporaryDirectory() as temporary:
            bundle, _ = make_bundle(Path(temporary))
            self.assertEqual(len(bundle.sources), 1)
            self.assertEqual(bundle.candidate_id, canonical_candidate_id(bundle.manifest))

    def test_exact_s3_prefix_contract(self):
        with tempfile.TemporaryDirectory() as temporary:
            bundle, _ = make_bundle(Path(temporary))
            uri = f"s3://example/candidate/{bundle.candidate_id}/"
            self.assertEqual(parse_candidate_prefix(uri), ("example", f"candidate/{bundle.candidate_id}/", bundle.candidate_id))
            bad = (
                uri.rstrip("/"),
                f"https://example/candidate/{bundle.candidate_id}/",
                f"s3://example/not-candidate/{bundle.candidate_id}/",
                "s3://example/candidate/not-a-digest/",
            )
            for value in bad:
                with self.subTest(value=value), self.assertRaises(CandidateContractError):
                    parse_candidate_prefix(value)

    def test_manifest_edit_without_new_content_id_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            make_bundle(root)
            rewrite_manifest(
                root,
                lambda manifest: manifest["project"].update(title="Changed"),
                readdress=False,
            )
            with self.assertRaisesRegex(CandidateContractError, "not content-addressed"):
                verify_bundle(root)

    def test_asset_collection_promotion_fields_are_not_builder_requirements(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            make_bundle(root)
            rewrite_manifest(root, lambda manifest: manifest["gates"].update(human_review=False))
            self.assertEqual(len(verify_bundle(root).sources), 1)

    def test_source_without_duplicate_audit_bus_is_accepted(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            make_bundle(root)
            rewrite_manifest(root, lambda manifest: manifest["sources"][0].pop("audit_bus"))
            self.assertEqual(len(verify_bundle(root).sources), 1)

    def test_visible_hidden_overlap_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            make_bundle(root)
            rewrite_manifest(root, lambda manifest: manifest["hidden"].append("sources/KICK.flac"))
            with self.assertRaisesRegex(CandidateContractError, "overlap"):
                verify_bundle(root)

    def test_project_script_hash_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            make_bundle(root)
            rewrite_manifest(
                root,
                lambda manifest: manifest["project"].update(original_script_sha256="0" * 64),
            )
            with self.assertRaisesRegex(CandidateContractError, "original-script hash"):
                verify_bundle(root)

    def test_bundle_symlink_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            make_bundle(root)
            source = root / "sources/KICK.flac"
            outside = root / "outside.flac"
            outside.write_bytes(source.read_bytes())
            source.unlink()
            source.symlink_to(outside)
            with self.assertRaisesRegex(CandidateContractError, "symlink"):
                verify_bundle(root)

    def test_builder_context_excludes_hidden_material(self):
        with tempfile.TemporaryDirectory() as temporary:
            bundle, _ = make_bundle(Path(temporary))
            encoded = json.dumps(safe_builder_context(bundle), sort_keys=True)
            for forbidden in ("original_script", "human_render", "arrangement_ir", "audit_bus"):
                self.assertNotIn(forbidden, encoded)
            self.assertEqual(
                safe_builder_context(bundle)["rubric_metadata"]["rubric_weighting"]["total_points"],
                70,
            )

    def test_rubric_metadata_weighting_is_immutable(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            make_bundle(root)
            metadata_path = root / "rubric_metadata.json"
            metadata = json.loads(metadata_path.read_text())
            metadata["rubric_weighting"]["total_points"] = 69
            data = (json.dumps(metadata, indent=2, sort_keys=True) + "\n").encode()
            metadata_path.write_bytes(data)
            rewrite_manifest(
                root,
                lambda manifest: next(
                    row.update(sha256=digest(data), bytes=len(data))
                    for row in manifest["files"]
                    if row["path"] == "rubric_metadata.json"
                ),
            )
            with self.assertRaisesRegex(CandidateContractError, "49/21"):
                verify_bundle(root)

    def test_legacy_six_point_metadata_is_normalized(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            make_bundle(root)
            metadata_path = root / "rubric_metadata.json"
            metadata = json.loads(metadata_path.read_text())
            priority = metadata["rubric_weighting"]["mix_editing_and_source_fidelity"]["rubrics"]
            priority.update(
                {
                    "intentional_audio_character_respected": 1,
                    "loudness_balance_coherent": 4,
                    "featured_element_presented_correctly": 6,
                    "section_transitions_match_intent": 6,
                    "chops_and_loops_match_intent": 6,
                    "effects_processing_matches_intent": 4,
                }
            )
            composition = metadata["rubric_weighting"]["style_and_composition"]["rubrics"]
            composition.update(
                {"required_roles_rhythmically_aligned": 6, "song_structure_matches_intent": 2}
            )
            data = (json.dumps(metadata, indent=2, sort_keys=True) + "\n").encode()
            metadata_path.write_bytes(data)
            rewrite_manifest(
                root,
                lambda manifest: next(
                    row.update(sha256=digest(data), bytes=len(data))
                    for row in manifest["files"]
                    if row["path"] == "rubric_metadata.json"
                ),
            )
            bundle = verify_bundle(root)
            weighting = bundle.rubric_metadata["rubric_weighting"]
            self.assertEqual(
                weighting["mix_editing_and_source_fidelity"]["rubrics"],
                MIX_AND_EDITING_RUBRIC_WEIGHTS,
            )
            self.assertEqual(
                weighting["style_and_composition"]["rubrics"],
                STYLE_AND_COMPOSITION_RUBRIC_WEIGHTS,
            )

    def test_rubric_metadata_source_inventory_must_match_candidate(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            make_bundle(root)
            metadata_path = root / "rubric_metadata.json"
            metadata = json.loads(metadata_path.read_text())
            metadata["source_coverage"]["sources"][0]["filename"] = "OTHER.flac"
            data = (json.dumps(metadata, indent=2, sort_keys=True) + "\n").encode()
            metadata_path.write_bytes(data)
            rewrite_manifest(
                root,
                lambda manifest: next(
                    row.update(sha256=digest(data), bytes=len(data))
                    for row in manifest["files"]
                    if row["path"] == "rubric_metadata.json"
                ),
            )
            with self.assertRaisesRegex(CandidateContractError, "inventory differs"):
                verify_bundle(root)

    def test_mutated_payload_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            make_bundle(root)
            (root / "sources/KICK.flac").write_bytes(b"changed")
            with self.assertRaisesRegex(CandidateContractError, "size changed"):
                verify_bundle(root)

    def test_unclassified_extra_payload_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            make_bundle(root)
            (root / "surprise.txt").write_text("unexpected", encoding="utf-8")
            with self.assertRaisesRegex(CandidateContractError, "payload set differs"):
                verify_bundle(root)


class RuntimeGuardTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        root = Path(self.temporary.name)
        self.bundle, payloads = make_bundle(root / "bundle")
        self.task = root / "task"
        shutil.copytree(PIPELINE_DIR / "example-task", self.task)
        source_pack = self.task / "environment/resources/source_pack"
        for source in source_pack.iterdir():
            source.unlink()
        (source_pack / "KICK.flac").write_bytes(payloads["sources/KICK.flac"])
        (self.task / "solution/solve.sh").write_bytes(payloads["conversion/solve.sh"])
        (self.task / "tests/reference.wav").write_bytes(
            payloads["reference/human_render.wav"]
        )
        self.task_id = "task-under-review"
        write_task_toml(
            self.task / "task.toml",
            task_id=self.task_id,
            candidate_id=self.bundle.candidate_id,
        )
        (self.task / "instruction.md").write_text(
            "Use a broad and meaningful selection of supplied files in /app/data/source_pack/ "
            "and create a polished arrangement lasting 140 to 160 seconds. Write /app/output/final_mix.wav and "
            "/app/output/usage.json following /app/schema.json.\n",
            encoding="utf-8",
        )
        write_test_rubrics(self.task, self.bundle)
        finalize_builder_rubrics(self.task, self.bundle)
        write_trusted_schema(self.task, PIPELINE_DIR, self.bundle)
        write_trusted_verifier(self.task, PIPELINE_DIR, self.bundle)
        self.original_builder_fairness = CUSTOM_GATES._audit_builder_fairness

        async def passed_builder_fairness(_ctx, _bundle, groups):
            return {
                "model": CUSTOM_GATES.BUILDER_FAIRNESS_MODEL,
                "items": sum(len(group["items"]) for group in groups),
                "passed": 18,
            }

        CUSTOM_GATES._audit_builder_fairness = passed_builder_fairness

    def tearDown(self):
        CUSTOM_GATES._audit_builder_fairness = self.original_builder_fairness
        self.temporary.cleanup()

    def test_template_lock_and_valid_task(self):
        verify_pipeline_template(PIPELINE_DIR)
        result = audit_task(self.task, PIPELINE_DIR, self.task_id, self.bundle)
        self.assertEqual(result["task_name"], f"harbor/{self.task_id}")

    def test_judge_guardrail_is_removed_before_publication(self):
        protected = snapshot_protected(self.task, self.bundle)
        ctx = types.SimpleNamespace(
            task_dir=self.task,
            pipeline_dir=PIPELINE_DIR,
            task_id=self.task_id,
            step_results={
                "pharrell.stage_candidate": FakeStepResult(
                    name="pharrell.stage_candidate",
                    success=True,
                    artifacts={
                        "candidate_id": self.bundle.candidate_id,
                        "candidate_cache": str(self.bundle.root),
                        "protected_sha256": protected,
                    },
                )
            },
        )
        passed, message = asyncio.run(CUSTOM_GATES.install_judge_guardrail(ctx, {}))
        self.assertTrue(passed, message)
        self.assertTrue((self.task / "tests/semantic_audit.py").is_file())
        passed, message = asyncio.run(CUSTOM_GATES.restore_publishable_verifier(ctx, {}))
        self.assertTrue(passed, message)
        self.assertFalse((self.task / "tests/semantic_audit.py").exists())
        published = (self.task / "tests/test_outputs.py").read_text()
        self.assertNotIn("semantic_audit", published)
        self.assertNotIn("apply_failure_guardrail", published)

    def test_protected_builder_edit_is_rejected(self):
        snapshot = snapshot_protected(self.task, self.bundle)
        (self.task / "tests/test.sh").write_text("changed\n", encoding="utf-8")
        with self.assertRaisesRegex(RuntimeGuardError, "builder changed protected"):
            verify_builder_preserved(self.task, snapshot)

    def test_canonical_builder_rubric_is_editable_but_mirror_is_protected(self):
        snapshot = snapshot_protected(self.task, self.bundle)
        path = self.task / "rubrics/rubrics.json"
        path.write_text(path.read_text().replace("declared", "candidate", 1))
        verify_builder_preserved(self.task, snapshot)
        (self.task / "tests/rubrics.json").write_text("[]\n")
        with self.assertRaisesRegex(RuntimeGuardError, "builder changed protected"):
            verify_builder_preserved(self.task, snapshot)

    def test_mutated_source_is_rejected(self):
        (self.task / "environment/resources/source_pack/KICK.flac").write_bytes(b"changed")
        with self.assertRaisesRegex(RuntimeGuardError, "source differs"):
            verify_candidate_materialization(self.task, self.bundle)

    def test_mutated_hidden_reference_is_rejected(self):
        (self.task / "tests/reference.wav").write_bytes(b"changed")
        with self.assertRaisesRegex(RuntimeGuardError, "trusted task payload differs"):
            verify_candidate_materialization(self.task, self.bundle)

    def test_fixed_verifier_edit_is_rejected(self):
        (self.task / "tests/test_outputs.py").write_text("changed\n", encoding="utf-8")
        with self.assertRaisesRegex(RuntimeGuardError, "trusted verifier differs"):
            audit_task(self.task, PIPELINE_DIR, self.task_id, self.bundle)

    def test_rubric_mirror_edit_is_rejected(self):
        (self.task / "tests/rubrics.json").write_text("[]\n", encoding="utf-8")
        with self.assertRaises(RuntimeGuardError):
            audit_task(self.task, PIPELINE_DIR, self.task_id, self.bundle)

    def test_changed_rubric_weight_is_rejected(self):
        path = self.task / "rubrics/rubrics.json"
        groups = json.loads(path.read_text())
        groups[0]["items"][0]["weight"] = 4
        path.write_text(json.dumps(groups) + "\n")
        with self.assertRaisesRegex(RuntimeGuardError, "ID or weight"):
            finalize_builder_rubrics(self.task, self.bundle)

    def test_comma_heavy_rubric_prose_is_rejected(self):
        path = self.task / "rubrics/rubrics.json"
        groups = json.loads(path.read_text())
        groups[0]["items"][0]["predicate"] = (
            "Does the mix use EQ, compression, filtering, and ambience well?"
        )
        path.write_text(json.dumps(groups) + "\n")
        with self.assertRaisesRegex(RuntimeGuardError, "too many commas"):
            finalize_builder_rubrics(self.task, self.bundle)

    def test_generic_genre_predicate_is_fair(self):
        path = self.task / "rubrics/rubrics.json"
        groups = json.loads(path.read_text())
        groups[1]["items"][0]["predicate"] = (
            "Does the result establish a clear and coherent sample-based identity?"
        )
        path.write_text(json.dumps(groups) + "\n")
        result = finalize_builder_rubrics(self.task, self.bundle)
        self.assertEqual(result["weight"], 70)

    def test_robotic_rubric_conjunction_chain_is_rejected(self):
        path = self.task / "rubrics/rubrics.json"
        groups = json.loads(path.read_text())
        groups[0]["items"][0]["predicate"] = (
            "Does the mix use trims and chops and loops and repeats and fades?"
        )
        path.write_text(json.dumps(groups) + "\n")
        with self.assertRaisesRegex(RuntimeGuardError, "too many conjunctions"):
            finalize_builder_rubrics(self.task, self.bundle)

    def test_hidden_oracle_counts_are_rejected_as_unfair(self):
        metadata = self.bundle.rubric_metadata
        metadata["song_structure"]["section_count"] = 9
        metadata["expected_transformations"].update(
            fit_media_placements=107,
            set_effect_calls=7,
        )
        path = self.task / "rubrics/rubrics.json"
        groups = json.loads(path.read_text())
        groups[0]["items"][6]["predicate"] = (
            "Do transitions connect all nine sections cleanly?"
        )
        groups[1]["items"][4]["predicate"] = (
            "Does the nine-section arrangement create a purposeful arc?"
        )
        groups[2]["items"][2]["predicate"] = (
            "Are all 107 fit-media placements seamless?"
        )
        groups[2]["items"][3]["predicate"] = (
            "Do seven volume-automation calls support the mix?"
        )
        path.write_text(json.dumps(groups) + "\n")
        with self.assertRaisesRegex(RuntimeGuardError, "rubric fairness violation") as raised:
            finalize_builder_rubrics(self.task, self.bundle)
        message = str(raised.exception)
        for rubric_name in (
            "section_transitions_match_intent",
            "song_structure_matches_intent",
            "chops_and_loops_match_intent",
            "effects_processing_matches_intent",
        ):
            self.assertIn(rubric_name, message)

    def test_exact_counts_are_allowed_when_solver_visible(self):
        metadata = self.bundle.rubric_metadata
        metadata["song_structure"]["section_count"] = 9
        metadata["expected_transformations"].update(
            fit_media_placements=107,
            set_effect_calls=7,
        )
        path = self.task / "rubrics/rubrics.json"
        groups = json.loads(path.read_text())
        groups[0]["items"][6]["predicate"] = (
            "Do transitions connect all nine sections cleanly?"
        )
        groups[1]["items"][4]["predicate"] = (
            "Does the nine-section arrangement create a purposeful arc?"
        )
        groups[2]["items"][2]["predicate"] = (
            "Are all 107 fit-media placements seamless?"
        )
        groups[2]["items"][3]["predicate"] = (
            "Do seven volume-automation calls support the mix?"
        )
        path.write_text(json.dumps(groups) + "\n")
        instruction = self.task / "instruction.md"
        instruction.write_text(
            instruction.read_text().rstrip()
            + " Use 9 sections with 107 fit-media placements and 7 automation calls.\n"
        )
        result = finalize_builder_rubrics(self.task, self.bundle)
        self.assertEqual(result["weight"], 70)

    def test_hidden_bpm_key_and_golden_structure_are_rejected_as_unfair(self):
        metadata = self.bundle.rubric_metadata
        metadata["tempo_and_meter"].update(
            bpm_min=99.0,
            bpm_max=99.0,
            time_signature="4/4",
        )
        metadata["tonality_and_harmony"].update(target_key="E major")
        metadata["pitch_key_adaptation"].update(target_key="E major-centered")
        metadata["song_structure"].update(
            section_count=4,
            expected_order=[
                "adlib opening",
                "choir passage",
                "adlib reprise",
                "string outro",
            ],
        )
        metadata["expected_transformations"]["section_count"] = 4
        metadata["repetition_and_variation"]["intentions"] = ["adlib reprise"]
        path = self.task / "rubrics/rubrics.json"
        groups = json.loads(path.read_text())
        groups[1]["items"][1]["predicate"] = (
            "Do the supplied layers maintain a convincing 99 BPM pulse in 4/4?"
        )
        groups[1]["items"][3]["predicate"] = (
            "Do pitched layers remain cohesive around the E-major center?"
        )
        groups[1]["items"][4]["predicate"] = (
            "Does the arrangement move from an adlib opening through a choir passage "
            "into an adlib reprise and string outro?"
        )
        groups[1]["items"][5]["predicate"] = (
            "Does variation support the adlib reprise without becoming aimless?"
        )
        groups[2]["items"][0]["predicate"] = (
            "Do adaptations into the 99 BPM arrangement preserve natural timing?"
        )
        groups[2]["items"][1]["predicate"] = (
            "Do pitched sources remain cohesive around the E-major intent?"
        )
        path.write_text(json.dumps(groups) + "\n")

        with self.assertRaisesRegex(RuntimeGuardError, "rubric fairness violation") as raised:
            finalize_builder_rubrics(self.task, self.bundle)

        message = str(raised.exception)
        for detail in (
            "hidden target BPM=99",
            "hidden target key=e major",
            "hidden structure claim=adlib reprise",
            "hidden structure claim=string outro",
        ):
            self.assertIn(detail, message)

    def test_hidden_targets_are_allowed_only_when_genuine_requirements_are_visible(self):
        metadata = self.bundle.rubric_metadata
        metadata["tempo_and_meter"].update(bpm_min=99.0, bpm_max=99.0)
        metadata["tonality_and_harmony"].update(target_key="E major")
        metadata["pitch_key_adaptation"].update(target_key="E major")
        metadata["song_structure"].update(
            section_count=2,
            expected_order=["adlib opening", "string outro"],
        )
        metadata["expected_transformations"]["section_count"] = 2
        path = self.task / "rubrics/rubrics.json"
        groups = json.loads(path.read_text())
        groups[1]["items"][1]["predicate"] = "Does the mix maintain the required 99 BPM pulse?"
        groups[1]["items"][3]["predicate"] = "Does the mix remain cohesive in E major?"
        groups[1]["items"][4]["predicate"] = (
            "Does the arrangement move from the adlib opening into the string outro?"
        )
        groups[2]["items"][0]["predicate"] = "Do edits into the 99 BPM mix sound natural?"
        groups[2]["items"][1]["predicate"] = "Do pitch edits remain natural in E major?"
        path.write_text(json.dumps(groups) + "\n")
        instruction = self.task / "instruction.md"
        instruction.write_text(
            instruction.read_text().rstrip()
            + " Keep the supplied 99 BPM pulse and E major center. Use an adlib opening and string outro.\n"
        )

        result = finalize_builder_rubrics(self.task, self.bundle)

        self.assertEqual(result["weight"], 70)

    def test_instrumental_rubric_rejects_stale_vocal_wording(self):
        path = self.task / "rubrics/rubrics.json"
        groups = json.loads(path.read_text())
        groups[0]["items"][4]["predicate"] = "Are the vocals clear and intelligible?"
        path.write_text(json.dumps(groups) + "\n")
        with self.assertRaisesRegex(RuntimeGuardError, "vocal-specific"):
            finalize_builder_rubrics(self.task, self.bundle)

    def test_rendered_verifier_uses_candidate_sources_and_duration(self):
        template = (PIPELINE_DIR / "example-task/tests/test_outputs.py").read_bytes()
        rendered = render_trusted_verifier(template, self.bundle).decode()
        contract_match = re.search(r'SONG_CONTRACT_B64 = "([A-Za-z0-9+/=]+)"', rendered)
        self.assertIsNotNone(contract_match)
        contract = json.loads(
            __import__("base64").b64decode(contract_match.group(1))
        )
        self.assertEqual(contract["expected_sources"], ["KICK.flac"])
        self.assertEqual(contract["output_duration"]["minimum_seconds"], 140.0)
        self.assertNotIn("rubric_metadata.json", rendered)

    def test_rendered_schema_uses_candidate_source_count(self):
        template = (PIPELINE_DIR / "example-task/environment/schema.json").read_bytes()
        schema = json.loads(render_trusted_schema(template, self.bundle))
        self.assertEqual(schema["properties"]["sources"]["minItems"], 1)
        self.assertEqual(schema["properties"]["sources"]["maxItems"], 1)

    def test_materialization_keeps_metadata_builder_only(self):
        CUSTOM_GATES._materialize_candidate(
            self.task, PIPELINE_DIR, self.bundle, write_context=True
        )
        context = json.loads((self.task / ".build/context.json").read_text())
        self.assertEqual(context["rubric_metadata"]["song_id"], "test-project")
        self.assertEqual(context["rubric_metadata"]["rubric_weighting"]["total_points"], 70)
        self.assertFalse(any(path.name == "rubric_metadata.json" for path in self.task.rglob("*")))
        verifier = (self.task / "tests/test_outputs.py").read_text()
        schema = json.loads((self.task / "environment/schema.json").read_text())
        self.assertIn("SONG_CONTRACT_B64", verifier)
        self.assertNotIn("rubric_metadata.json", verifier)
        self.assertEqual(schema["properties"]["sources"]["minItems"], 1)
        self.assertEqual(schema["properties"]["sources"]["maxItems"], 1)

    def test_freeze_integration_mirrors_rubric_and_removes_builder_context(self):
        CUSTOM_GATES._materialize_candidate(
            self.task, PIPELINE_DIR, self.bundle, write_context=True
        )
        (self.task / ".pytest_cache").mkdir()
        (self.task / ".pytest_cache/CACHEDIR.TAG").write_text("cache\n")
        (self.task / "tests/__pycache__").mkdir()
        (self.task / "tests/__pycache__/test_outputs.pyc").write_bytes(b"cache")
        protected = snapshot_protected(self.task, self.bundle)
        write_test_rubrics(self.task, self.bundle)
        ctx = types.SimpleNamespace(
            task_dir=self.task,
            pipeline_dir=PIPELINE_DIR,
            task_id=self.task_id,
            step_results={
                "pharrell.stage_candidate": FakeStepResult(
                    name="pharrell.stage_candidate",
                    success=True,
                    artifacts={
                        "candidate_id": self.bundle.candidate_id,
                        "candidate_cache": str(self.bundle.root),
                        "protected_sha256": protected,
                    },
                )
            },
        )
        passed, message = asyncio.run(CUSTOM_GATES.freeze_task(ctx, {}))
        self.assertTrue(passed, message)
        self.assertFalse((self.task / ".build").exists())
        self.assertFalse((self.task / ".pytest_cache").exists())
        self.assertFalse((self.task / "tests/__pycache__").exists())
        self.assertEqual(
            (self.task / "rubrics/rubrics.json").read_bytes(),
            (self.task / "tests/rubrics.json").read_bytes(),
        )
        self.assertEqual(
            ctx.step_results["pharrell.freeze_task"].artifacts["builder_rubrics"]["weight"],
            70,
        )

    def test_freeze_preserves_librarian_provenance_outside_solver_inputs(self):
        CUSTOM_GATES._materialize_candidate(
            self.task, PIPELINE_DIR, self.bundle, write_context=True
        )
        protected = snapshot_protected(self.task, self.bundle)
        write_test_rubrics(self.task, self.bundle)
        stamp = b'{"status":"loaned"}\n'
        stamp_path = self.task.parent / "source-library-stamp.txt"
        stamp_path.write_bytes(stamp)
        asset = LIBRARIAN.Asset(
            status="loaned",
            asset_id="00000000-0000-4000-8000-000000000001",
            asset_name="candidate-one",
            asset_prefix=f"s3://vishvkrit/candidate/{self.bundle.candidate_id}/",
            collection="pharrells-folder",
            subcollection_prefix="s3://vishvkrit/candidate/",
        )
        ctx = types.SimpleNamespace(
            run_id="run-stamp",
            task_id=self.task_id,
            task_dir=self.task,
            pipeline_dir=PIPELINE_DIR,
            step_results={
                "pharrell.stage_candidate": FakeStepResult(
                    name="pharrell.stage_candidate",
                    success=True,
                    artifacts={
                        "candidate_id": self.bundle.candidate_id,
                        "candidate_cache": str(self.bundle.root),
                        "protected_sha256": protected,
                        "librarian_stamp_path": str(stamp_path),
                        "librarian_stamp_sha256": digest(stamp),
                    },
                )
            },
        )
        LIBRARIAN._ACTIVE_LOANS[LIBRARIAN.active_key(ctx)] = asset
        try:
            passed, message = asyncio.run(CUSTOM_GATES.freeze_task(ctx, {}))
        finally:
            LIBRARIAN._ACTIVE_LOANS.pop(LIBRARIAN.active_key(ctx), None)
        self.assertTrue(passed, message)
        self.assertEqual((self.task / "library-stamp.txt").read_bytes(), stamp)
        task = tomllib.loads((self.task / "task.toml").read_text())
        self.assertEqual(task["metadata"]["librarian"]["asset_id"], asset.asset_id)
        self.assertNotIn("library-stamp.txt", task["metadata"]["librarian"]["asset_prefix"])
        self.assertFalse((self.task / "environment/resources/library-stamp.txt").exists())

    def test_builder_written_trace_table_is_rejected(self):
        with (self.task / "task.toml").open("a", encoding="utf-8") as handle:
            handle.write('\n[traces]\noracle = "s3://wrong"\n')
        with self.assertRaisesRegex(RuntimeGuardError, "must not write a traces"):
            audit_task(self.task, PIPELINE_DIR, self.task_id, self.bundle)

    def test_changed_resource_limits_are_rejected(self):
        path = self.task / "task.toml"
        path.write_text(path.read_text().replace("memory_mb = 16384", "memory_mb = 1024"))
        with self.assertRaisesRegex(RuntimeGuardError, "environment settings"):
            audit_task(self.task, PIPELINE_DIR, self.task_id, self.bundle)

    def test_credential_file_is_rejected(self):
        (self.task / ".credentials.yaml").write_text("token: nope\n", encoding="utf-8")
        with self.assertRaises(RuntimeGuardError):
            audit_task(self.task, PIPELINE_DIR, self.task_id, self.bundle)

    def test_unexpected_helper_is_rejected(self):
        (self.task / "helper.py").write_text("print('no')\n", encoding="utf-8")
        with self.assertRaisesRegex(RuntimeGuardError, "unexpected"):
            audit_task(self.task, PIPELINE_DIR, self.task_id, self.bundle)

    def test_hidden_dot_file_is_rejected(self):
        (self.task / ".secret-note").write_text("not allowed\n", encoding="utf-8")
        with self.assertRaisesRegex(RuntimeGuardError, "unexpected"):
            audit_task(self.task, PIPELINE_DIR, self.task_id, self.bundle)

    def test_hidden_path_mention_is_rejected(self):
        (self.task / "instruction.md").write_text(
            "Use /app/data/source_pack/ for a 140 to 160 second mix and arrangement_ir.json, then write "
            "/app/output/final_mix.wav and /app/output/usage.json using /app/schema.json.\n",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(RuntimeGuardError, "hidden_mentions"):
            audit_task(self.task, PIPELINE_DIR, self.task_id, self.bundle)

    def test_hidden_script_fragment_is_rejected(self):
        hidden_line = (
            self.bundle.root / "provenance/original_script.py"
        ).read_text().strip()
        (self.task / "instruction.md").write_text(
            "Use every supplied file in /app/data/source_pack/ for 140 to 160 seconds. Write "
            "/app/output/final_mix.wav and /app/output/usage.json following "
            f"/app/schema.json. {hidden_line}\n",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(RuntimeGuardError, "hidden candidate text"):
            scan_solver_visible_leaks(self.task, self.bundle)

    def test_instruction_missing_metadata_duration_is_rejected(self):
        path = self.task / "instruction.md"
        path.write_text(
            path.read_text().replace("140 to 160 seconds", "an appropriate duration"),
            encoding="utf-8",
        )
        with self.assertRaisesRegex(RuntimeGuardError, "minimum and maximum duration"):
            audit_task(self.task, PIPELINE_DIR, self.task_id, self.bundle)


class TraceStageTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.calls = []
        self.uploads = []
        self._originals = {
            "run_trial": CUSTOM_GATES.run_trial,
            "record_trial_trace": CUSTOM_GATES.record_trial_trace,
            "write_traces_toml": CUSTOM_GATES.write_traces_toml,
        }
        scores = {
            "oracle": iter((0.96, 0.97)),
            "nop": iter((0.0,)),
            "codex": iter((0.1, 0.2, 0.3, 0.4)),
        }

        async def fake_run_trial(_ctx, **kwargs):
            agent = kwargs["agent"]
            index = len(self.calls) + 1
            self.calls.append(kwargs)
            directory = self.root / f"trial-{index}"
            directory.mkdir()
            (directory / ".parsewave-parent-proxy-token").write_text("ephemeral")
            score = next(scores[agent])
            verifier = directory / "verifier"
            verifier.mkdir()
            (verifier / "evaluation.json").write_text(
                json.dumps({"status": "evaluated", "scored": True, "score": score})
            )
            return types.SimpleNamespace(
                score=score,
                trial_dir=str(directory),
                trial_name=directory.name,
                started_at=f"2026-08-10T00:00:{index:02d}Z",
            )

        def fake_record(ctx, *, role, result):
            ctx.trace_uris.append(
                {
                    "role": role,
                    "name": result.trial_name,
                    "uri": f"s3://test/{result.trial_name}",
                    "started": result.started_at,
                }
            )

        class Artifacts:
            def upload(inner_self, path, *, relative_to):
                self.uploads.append((Path(path), Path(relative_to)))

        CUSTOM_GATES.run_trial = fake_run_trial
        CUSTOM_GATES.record_trial_trace = fake_record
        CUSTOM_GATES.write_traces_toml = lambda _ctx: True
        lane = types.SimpleNamespace(
            agent="codex",
            model="gpt-5.6-sol",
            trials=4,
            reasoning_effort="xhigh",
        )
        self.ctx = types.SimpleNamespace(
            artifacts=Artifacts(),
            config=types.SimpleNamespace(
                difficulty=types.SimpleNamespace(
                    solver_lane=[lane], solver_timeout_sec=3600
                )
            ),
            step_results={},
            trace_uris=[],
            trial_semaphore=None,
        )

    def tearDown(self):
        for name, value in self._originals.items():
            setattr(CUSTOM_GATES, name, value)
        self.temporary.cleanup()

    def test_two_oracles_one_nop_and_four_launchpad_codex_solvers(self):
        passed, message = asyncio.run(CUSTOM_GATES.run_oracle(self.ctx, {"trials": 2}))
        self.assertTrue(passed, message)
        passed, message = asyncio.run(CUSTOM_GATES.run_nop(self.ctx, {"trials": 1}))
        self.assertTrue(passed, message)
        passed, message = asyncio.run(CUSTOM_GATES.run_solver(self.ctx, {}))
        self.assertTrue(passed, message)

        self.assertEqual([call["agent"] for call in self.calls], [
            "oracle", "oracle", "nop", "codex", "codex", "codex", "codex"
        ])
        for call in self.calls[3:]:
            self.assertEqual(call["model"], "gpt-5.6-sol")
            self.assertEqual(call["reasoning_effort"], "xhigh")
            self.assertEqual(call["outer_timeout_sec"], 3600)
        self.assertEqual(len(self.uploads), 7)
        self.assertFalse(any(self.root.glob("trial-*/.parsewave-parent-proxy-token")))
        for index in range(1, 4):
            self.assertFalse(
                (self.root / f"trial-{index}/artifacts/output/missing_output.json").exists()
            )
        for index in range(4, 8):
            marker = self.root / f"trial-{index}/artifacts/output/missing_output.json"
            self.assertTrue(marker.is_file())
            self.assertEqual(json.loads(marker.read_text())["status"], "missing_submission")
        self.assertEqual(
            self.ctx.step_results["pharrell.run_oracle"].artifacts["scores"],
            [0.96, 0.97],
        )
        self.assertAlmostEqual(
            self.ctx.step_results["pharrell.run_solver"].artifacts["score"], 0.25
        )

        passed, message = asyncio.run(
            CUSTOM_GATES.validate_scores(
                self.ctx,
                {"minimum_oracle": 0.90, "expected_nop": 0.0, "maximum_solver": 0.50},
            )
        )
        self.assertTrue(passed, message)
        passed, message = asyncio.run(
            CUSTOM_GATES.finalize_traces(
                self.ctx,
                {
                    "expected_oracle": 2,
                    "expected_nop": 1,
                    "minimum_solver": 3,
                    "maximum_solver": 4,
                },
            )
        )
        self.assertTrue(passed, message)
        self.assertEqual(
            self.ctx.step_results["pharrell.finalize_traces"].artifacts["role_counts"],
            {"oracle": 2, "nop": 1, "solver": 4},
        )

    def test_solver_delivery_marker_is_removed_when_output_exists(self):
        directory = self.root / "delivered"
        output = directory / "artifacts/output/final_mix.wav"
        marker = directory / "artifacts/output/missing_output.json"
        output.parent.mkdir(parents=True)
        output.write_bytes(b"audio")
        marker.write_text("stale")

        published = CUSTOM_GATES._publish_solver_delivery_evidence(directory, 0.4)

        self.assertIsNone(published)
        self.assertTrue(output.is_file())
        self.assertFalse(marker.exists())

    def test_score_gate_rejects_missing_trial_score(self):
        self.ctx.step_results = {
            "pharrell.run_oracle": FakeStepResult(
                name="pharrell.run_oracle", success=True, artifacts={"scores": [1.0]}
            ),
            "pharrell.run_nop": FakeStepResult(
                name="pharrell.run_nop", success=True, artifacts={"scores": [0.0]}
            ),
            "pharrell.run_solver": FakeStepResult(
                name="pharrell.run_solver",
                success=True,
                artifacts={"scores": [0.1, 0.2, 0.3, 0.4]},
            ),
        }
        passed, message = asyncio.run(CUSTOM_GATES.validate_scores(self.ctx, {}))
        self.assertFalse(passed)
        self.assertIn("expected 2 oracle scores", message)

    def test_missing_verifier_reward_retries_without_uploading_invalid_trial(self):
        original = CUSTOM_GATES.run_trial
        attempts = 0

        async def flaky(ctx, **kwargs):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                directory = self.root / "invalid-trial"
                directory.mkdir()
                return types.SimpleNamespace(
                    verifier_result=types.SimpleNamespace(rewards=None),
                    trial_dir=str(directory),
                    trial_name=directory.name,
                )
            return await original(ctx, **kwargs)

        CUSTOM_GATES.run_trial = flaky
        passed, message = asyncio.run(
            CUSTOM_GATES.run_nop(
                self.ctx,
                {"trials": 1, "infrastructure_retries": 1},
            )
        )
        self.assertTrue(passed, message)
        self.assertEqual(attempts, 2)
        self.assertEqual(len(self.uploads), 1)
        result = self.ctx.step_results["pharrell.run_nop"].artifacts
        self.assertEqual(result["scores"], [0.0])
        self.assertEqual(len(result["infrastructure_failures"]), 1)

    def test_exhausted_solver_slot_is_dropped_when_three_valid_trials_remain(self):
        attempts = 0
        responses = iter((0.0, 0.1, 0.2, 0.3))

        async def one_dropped(_ctx, **kwargs):
            nonlocal attempts
            attempts += 1
            value = next(responses)
            directory = self.root / f"replacement-{attempts}"
            directory.mkdir()
            rewards = {"reward": value}
            if attempts > 1:
                logs = directory / "logs"
                logs.mkdir()
                (logs / "evaluation.json").write_text(
                    json.dumps({"status": "evaluated", "scored": True, "score": value})
                )
            return types.SimpleNamespace(
                verifier_result=types.SimpleNamespace(rewards=rewards),
                trial_dir=str(directory),
                trial_name=directory.name,
                started_at=f"2026-08-10T01:00:{attempts:02d}Z",
            )

        CUSTOM_GATES.run_trial = one_dropped
        passed, message = asyncio.run(
            CUSTOM_GATES.run_solver(self.ctx, {"infrastructure_retries": 0})
        )
        self.assertTrue(passed, message)
        self.assertEqual(attempts, 4)
        result = self.ctx.step_results["pharrell.run_solver"].artifacts
        self.assertEqual(result["scores"], [0.1, 0.2, 0.3])
        self.assertAlmostEqual(result["score"], 0.2)
        self.assertEqual(result["trial_count"], 3)
        self.assertEqual(result["configured_trial_count"], 4)
        self.assertEqual([row["slot"] for row in result["trials"]], [2, 3, 4])
        self.assertEqual(len(result["dropped_trials"]), 1)
        self.assertEqual(len(result["infrastructure_failures"]), 1)
        self.assertEqual(len(self.uploads), 3)
        self.assertEqual(len(self.ctx.trace_uris), 3)

        self.ctx.step_results["pharrell.run_oracle"] = FakeStepResult(
            name="pharrell.run_oracle",
            success=True,
            artifacts={"scores": [0.95, 0.96]},
        )
        self.ctx.step_results["pharrell.run_nop"] = FakeStepResult(
            name="pharrell.run_nop",
            success=True,
            artifacts={"scores": [0.0]},
        )
        passed, message = asyncio.run(CUSTOM_GATES.validate_scores(self.ctx, {}))
        self.assertTrue(passed, message)

    def test_agent_exception_without_output_is_not_a_valid_zero(self):
        attempts = 0
        responses = iter((0.0, 0.1, 0.2, 0.3))

        async def capacity_failure(_ctx, **kwargs):
            nonlocal attempts
            attempts += 1
            value = next(responses)
            directory = self.root / f"capacity-{attempts}"
            verifier = directory / "verifier"
            verifier.mkdir(parents=True)
            (verifier / "evaluation.json").write_text(
                json.dumps({"status": "evaluated", "scored": True, "score": value})
            )
            return types.SimpleNamespace(
                score=value,
                exception_info=(
                    {
                        "exception_type": "NonZeroAgentExitCodeError",
                        "exception_message": "Selected model is at capacity",
                    }
                    if attempts == 1
                    else None
                ),
                trial_dir=str(directory),
                trial_name=directory.name,
                started_at=f"2026-08-10T03:00:{attempts:02d}Z",
            )

        CUSTOM_GATES.run_trial = capacity_failure
        passed, message = asyncio.run(
            CUSTOM_GATES.run_solver(self.ctx, {"infrastructure_retries": 0})
        )

        self.assertTrue(passed, message)
        result = self.ctx.step_results["pharrell.run_solver"].artifacts
        self.assertEqual(result["scores"], [0.1, 0.2, 0.3])
        self.assertEqual([row["slot"] for row in result["trials"]], [2, 3, 4])
        self.assertIn("Selected model is at capacity", result["infrastructure_failures"][0]["error"])
        self.assertEqual(len(self.uploads), 3)
        self.assertFalse(
            (self.root / "capacity-1/artifacts/output/missing_output.json").exists()
        )

    def test_task_is_rejected_when_only_two_solver_trials_are_valid(self):
        attempts = 0
        responses = iter((None, None, 0.1, 0.2))

        async def two_valid(_ctx, **kwargs):
            nonlocal attempts
            attempts += 1
            value = next(responses)
            directory = self.root / f"two-valid-{attempts}"
            directory.mkdir()
            rewards = None if value is None else {"reward": value}
            if value is not None:
                logs = directory / "logs"
                logs.mkdir()
                (logs / "evaluation.json").write_text(
                    json.dumps({"status": "evaluated", "scored": True, "score": value})
                )
            return types.SimpleNamespace(
                verifier_result=types.SimpleNamespace(rewards=rewards),
                trial_dir=str(directory),
                trial_name=directory.name,
                started_at=f"2026-08-10T02:00:{attempts:02d}Z",
            )

        CUSTOM_GATES.run_trial = two_valid
        passed, message = asyncio.run(
            CUSTOM_GATES.run_solver(self.ctx, {"infrastructure_retries": 0})
        )
        self.assertFalse(passed)
        self.assertIn("only 2 of 4 solver trials", message)
        self.assertNotIn("pharrell.run_solver", self.ctx.step_results)
        self.assertEqual(len(self.uploads), 2)
        self.assertEqual(len(self.ctx.trace_uris), 2)

    def test_score_gate_rejects_solver_average_equal_to_half(self):
        self.ctx.step_results = {
            "pharrell.run_oracle": FakeStepResult(
                name="pharrell.run_oracle",
                success=True,
                artifacts={"scores": [0.95, 0.96]},
            ),
            "pharrell.run_nop": FakeStepResult(
                name="pharrell.run_nop", success=True, artifacts={"scores": [0.0]}
            ),
            "pharrell.run_solver": FakeStepResult(
                name="pharrell.run_solver",
                success=True,
                artifacts={"scores": [0.4, 0.4, 0.6, 0.6]},
            ),
        }
        passed, message = asyncio.run(
            CUSTOM_GATES.validate_scores(self.ctx, {"maximum_solver": 0.50})
        )
        self.assertFalse(passed)
        self.assertIn("solver average 0.500000 is not below 0.500000", message)

    def test_trace_finalizer_rejects_an_incomplete_role_set(self):
        self.ctx.trace_uris = [
            {"role": "oracle"},
            {"role": "oracle"},
            {"role": "nop"},
            {"role": "solver"},
            {"role": "solver"},
        ]
        passed, message = asyncio.run(
            CUSTOM_GATES.finalize_traces(
                self.ctx,
                {
                    "expected_oracle": 2,
                    "expected_nop": 1,
                    "minimum_solver": 3,
                    "maximum_solver": 4,
                },
            )
        )
        self.assertFalse(passed)
        self.assertIn("expected trace roles", message)

    def test_trace_finalizer_accepts_three_solver_trials(self):
        self.ctx.trace_uris = [
            {"role": "oracle"},
            {"role": "oracle"},
            {"role": "nop"},
            {"role": "solver"},
            {"role": "solver"},
            {"role": "solver"},
        ]
        passed, message = asyncio.run(
            CUSTOM_GATES.finalize_traces(
                self.ctx,
                {
                    "expected_oracle": 2,
                    "expected_nop": 1,
                    "minimum_solver": 3,
                    "maximum_solver": 4,
                },
            )
        )
        self.assertTrue(passed, message)
        result = self.ctx.step_results["pharrell.finalize_traces"].artifacts
        self.assertEqual(result["role_counts"]["solver"], 3)

    def test_results_comment_contains_every_trace_and_gate(self):
        asyncio.run(CUSTOM_GATES.run_oracle(self.ctx, {"trials": 2}))
        asyncio.run(CUSTOM_GATES.run_nop(self.ctx, {"trials": 1}))
        asyncio.run(CUSTOM_GATES.run_solver(self.ctx, {}))
        self.ctx.task_id = "audio-test"
        self.ctx.run_id = "run-test"
        body = CUSTOM_GATES.render_results_comment(self.ctx)
        self.assertTrue(body.startswith(
            "<!-- audio-synthesis-eval-results -->\n"
            "## Audio Synthesis Pipeline results\n"
        ))
        self.assertEqual(body.count("s3://test/trial-"), 7)
        for label in ("oracle_1", "oracle_2", "nop", "agent_1", "agent_4"):
            self.assertIn(f"`{label}`", body)
        self.assertIn("Solver average: `0.250000`", body)
        self.assertIn("Valid solver trials: `4/4`", body)
        self.assertIn("Excluded invalid solver trials: `0`", body)
        self.assertIn("Gate: `PASS`", body)

    def test_results_comment_accepts_three_valid_solver_trials(self):
        asyncio.run(CUSTOM_GATES.run_oracle(self.ctx, {"trials": 2}))
        asyncio.run(CUSTOM_GATES.run_nop(self.ctx, {"trials": 1}))
        asyncio.run(CUSTOM_GATES.run_solver(self.ctx, {}))
        solver = self.ctx.step_results["pharrell.run_solver"].artifacts
        solver["scores"].pop(2)
        solver["trials"].pop(2)
        solver["trial_count"] = 3
        solver["score"] = sum(solver["scores"]) / 3
        solver_traces = [
            row for row in self.ctx.trace_uris if row["role"] == "solver"
        ]
        self.ctx.trace_uris.remove(solver_traces[2])
        self.ctx.task_id = "audio-test"
        self.ctx.run_id = "run-test"
        body = CUSTOM_GATES.render_results_comment(self.ctx)
        self.assertIn("Valid solver trials: `3/4`", body)
        self.assertIn("Excluded invalid solver trials: `1`", body)
        self.assertNotIn("`agent_3`", body)
        self.assertIn("`agent_4`", body)

    def test_results_comment_creates_then_updates(self):
        asyncio.run(CUSTOM_GATES.run_oracle(self.ctx, {"trials": 2}))
        asyncio.run(CUSTOM_GATES.run_nop(self.ctx, {"trials": 1}))
        asyncio.run(CUSTOM_GATES.run_solver(self.ctx, {}))
        self.ctx.task_id = "audio-test"
        self.ctx.run_id = "run-test"
        self.ctx.credentials = types.SimpleNamespace(github_token="test-token")
        self.ctx.step_results["deploy.gh_push"] = FakeStepResult(
            name="deploy.gh_push",
            success=True,
            artifacts={"repo": "owner/repo"},
        )
        self.ctx.step_results["deploy.open_pr"] = FakeStepResult(
            name="deploy.open_pr",
            success=True,
            artifacts={"pr_number": "12"},
        )
        original = CUSTOM_GATES._github_call
        calls = []

        def create_call(_ctx, arguments, payload=None):
            calls.append((arguments, payload))
            if "--slurp" in arguments:
                return [[]]
            return {"id": 91, "html_url": "https://github.test/comment/91"}

        try:
            CUSTOM_GATES._github_call = create_call
            passed, message = asyncio.run(CUSTOM_GATES.results_comment(self.ctx, {}))
            self.assertTrue(passed, message)
            self.assertIn("POST", calls[-1][0])
            self.assertEqual(
                self.ctx.step_results["pharrell.results_comment"].artifacts["action"],
                "created",
            )

            calls.clear()

            def update_call(_ctx, arguments, payload=None):
                calls.append((arguments, payload))
                if "--slurp" in arguments:
                    return [[{
                        "id": 91,
                        "body": CUSTOM_GATES.RESULTS_MARKER,
                    }]]
                return {"id": 91, "html_url": "https://github.test/comment/91"}

            CUSTOM_GATES._github_call = update_call
            passed, message = asyncio.run(CUSTOM_GATES.results_comment(self.ctx, {}))
            self.assertTrue(passed, message)
            self.assertIn("PATCH", calls[-1][0])
            self.assertEqual(
                self.ctx.step_results["pharrell.results_comment"].artifacts["action"],
                "updated",
            )
        finally:
            CUSTOM_GATES._github_call = original


class PipelineShapeTests(unittest.TestCase):
    def test_audio_output_accepts_unlisted_pcm_sample_rate(self):
        if importlib.util.find_spec("numpy") is None or importlib.util.find_spec("soundfile") is None:
            self.skipTest("audio verifier dependencies are tested in its Docker environment")
        import numpy as np
        import soundfile as sf

        verifier = load_audio_verifier()
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "final_mix.wav"
            sf.write(output, np.zeros((96_000 * 3, 2), dtype=np.float32), 96_000, subtype="PCM_16")
            with mock.patch.object(verifier, "OUTPUT", output), mock.patch.object(
                verifier, "MINIMUM_DURATION_SECONDS", 2.0
            ), mock.patch.object(verifier, "MAXIMUM_DURATION_SECONDS", 4.0):
                result = verifier.validate_output()
        self.assertTrue(result["passed"], result)

    def test_audio_usage_rejects_malformed_source_names_without_crashing(self):
        verifier = load_audio_verifier()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source_dir = root / "source_pack"
            source_dir.mkdir()
            for name in verifier.EXPECTED_SOURCES:
                (source_dir / name).touch()
            usage = root / "usage.json"
            rows = [{"source": name, "intervals": []} for name in verifier.EXPECTED_SOURCES]
            rows[0].pop("source")
            usage.write_text(json.dumps({"sources": rows}), encoding="utf-8")
            with mock.patch.object(verifier, "SOURCE_DIR", source_dir), mock.patch.object(
                verifier, "OUTPUT", root / "missing.wav"
            ), mock.patch.object(verifier, "USAGE", usage):
                result = verifier.validate_usage(60.0)
        self.assertFalse(result["passed"])
        self.assertIn("source must be a string", " ".join(result["errors"]))

    def test_audio_usage_requires_transformation_metadata(self):
        verifier = load_audio_verifier()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source_dir = root / "source_pack"
            source_dir.mkdir()
            for name in verifier.EXPECTED_SOURCES:
                (source_dir / name).touch()
            usage = root / "usage.json"
            rows = [
                {"source": name, "intervals": [], "principal_transformations": []}
                for name in verifier.EXPECTED_SOURCES
            ]
            rows[0].pop("principal_transformations")
            usage.write_text(json.dumps({"sources": rows}), encoding="utf-8")
            with mock.patch.object(verifier, "SOURCE_DIR", source_dir), mock.patch.object(
                verifier, "OUTPUT", root / "missing.wav"
            ), mock.patch.object(verifier, "USAGE", usage):
                result = verifier.validate_usage(60.0)
        self.assertFalse(result["passed"])
        self.assertIn("principal_transformations is required", " ".join(result["errors"]))

    def test_audio_evidence_is_compact_and_source_grounded(self):
        if importlib.util.find_spec("numpy") is None or importlib.util.find_spec("soundfile") is None:
            self.skipTest("audio verifier dependencies are tested in its Docker environment")
        import numpy as np

        path = PIPELINE_DIR / "judge-runtime/test_outputs.py"
        verifier = load_judge_verifier()
        sample_rate = 8_000
        seconds = 12
        times = np.arange(sample_rate * seconds) / sample_rate
        tone = (0.08 * np.sin(2 * np.pi * 440 * times)).astype(np.float32)
        audio = np.column_stack([tone, 0.5 * tone])
        with tempfile.TemporaryDirectory() as temporary:
            excerpt = verifier.build_candidate_excerpt(
                Path(temporary),
                audio,
                sample_rate,
                [(0.0, 1.0), (2.0, 3.0), (4.0, 5.0), (6.0, 7.0)],
                "test",
            )
            excerpt_duration = float(verifier.probe(excerpt)["format"]["duration"])
        self.assertEqual(
            verifier.select_excerpt_intervals(
                [(0.0, 1.0), (2.0, 3.0), (4.0, 5.0), (6.0, 7.0)]
            ),
            [(0.0, 1.0), (2.0, 3.0), (6.0, 7.0)],
        )
        self.assertAlmostEqual(excerpt_duration, 4.0, delta=0.2)
        role_sources = [
            sources
            for sources in verifier.SONG_CONTRACT["vocal_expectations"]["roles"].values()
            if sources
        ]
        first_source = verifier.contract_source_filename(role_sources[0][0])
        second_source = verifier.contract_source_filename(role_sources[1][0])
        timeline = verifier.build_vocal_activity_timeline(
            {
                first_source: [(0.0, 4.0)],
                second_source: [(3.0, 7.0)],
            }
        )
        self.assertEqual(len(timeline["multi_role_activity"]), 1)
        self.assertEqual(timeline["multi_role_activity"][0]["start_seconds"], 3.0)
        self.assertEqual(timeline["multi_role_activity"][0]["end_seconds"], 4.0)
        active_roles = list(timeline["multi_role_activity"][0]["active_roles"])
        self.assertIsNone(verifier.validate_failure_grounding(
            {
                "passed": False,
                "failure_basis": "vocal_overlap",
                "conflicting_vocal_roles": active_roles,
                "vocal_overlap_timestamps_seconds": [3.5],
                "evidence": "Two competing lead roles overlap at 3.5 seconds.",
            },
            timeline,
        ))
        unsupported = {
            "name": "mix_priorities_followed",
            "passed": False,
            "failure_basis": "vocal_overlap",
            "conflicting_vocal_roles": active_roles,
            "vocal_overlap_timestamps_seconds": [1.0],
            "evidence": "Two competing lead roles overlap at 1 second.",
        }
        correction = verifier.apply_failure_guardrail(unsupported, timeline)
        self.assertIn("contradicts", correction["reason"])
        self.assertFalse(correction["original_row"]["passed"])
        self.assertTrue(unsupported["passed"])
        self.assertEqual(unsupported["failure_basis"], "none")
        self.assertEqual(
            unsupported["evidence"],
            "No conflicting vocal overlap is present at the cited timestamps.",
        )
        independent = {
            "name": "loudness_balance_coherent",
            "passed": False,
            "failure_basis": "other",
            "conflicting_vocal_roles": [],
            "vocal_overlap_timestamps_seconds": [],
            "evidence": "The lead clips audibly at 4.0 seconds.",
        }
        self.assertIsNone(verifier.apply_failure_guardrail(independent, timeline))
        self.assertFalse(independent["passed"])
        contradictory = {
            "name": "loudness_balance_coherent",
            "passed": False,
            "failure_basis": "other",
            "conflicting_vocal_roles": active_roles,
            "vocal_overlap_timestamps_seconds": [3.5],
            "evidence": "The mix hierarchy fails at 3.5 seconds.",
        }
        correction = verifier.apply_failure_guardrail(contradictory, timeline)
        self.assertIn("contradictory", correction["reason"])
        self.assertTrue(contradictory["passed"])
        self.assertEqual(
            contradictory["evidence"],
            "No conflicting vocal overlap is present at the cited timestamps.",
        )
        malformed_failure = {
            "name": "loudness_balance_coherent",
            "passed": False,
            "failure_basis": "none",
            "conflicting_vocal_roles": [],
            "vocal_overlap_timestamps_seconds": [],
            "evidence": "The mix hierarchy fails at 3.5 seconds.",
        }
        correction = verifier.apply_failure_guardrail(malformed_failure, timeline)
        self.assertIn("no valid failure_basis", correction["reason"])
        self.assertTrue(malformed_failure["passed"])
        self.assertEqual(verifier.judge_seed(0, 0), verifier.JUDGE_SEEDS[0])
        self.assertEqual(
            verifier.judge_seed(0, 1),
            verifier.JUDGE_SEEDS[0] + verifier.JUDGE_RETRY_SEED_OFFSET,
        )
        source = path.read_text()
        self.assertGreaterEqual(len(source.splitlines()), 800)
        self.assertLessEqual(len(source.splitlines()), 1_000)
        self.assertNotIn('"temperature":', source)
        self.assertIn('"seed": seed', source)
        self.assertIn("source_breadth_and_arrangement_richness", source)
        self.assertNotIn("source_prompt_template", source)
        self.assertIn("Before claiming competing lead singers", source)
        self.assertEqual(source.count("verify the proposed failure twice"), 2)
        self.assertEqual(source.count("separate adversarial check"), 2)
        self.assertEqual(source.count("Keep this reasoning internal"), 2)
        self.assertIn('"source_coverage": []', source)

    def test_semantic_audit_batches_rows_and_corrects_only_contradictions(self):
        if importlib.util.find_spec("numpy") is None or importlib.util.find_spec("soundfile") is None:
            self.skipTest("audio verifier dependencies are tested in its Docker environment")
        verifier = load_judge_verifier()
        quality_rows = [
            {
                "name": "mix_priorities_followed",
                "passed": False,
                "failure_basis": "other",
                "conflicting_vocal_roles": [],
                "vocal_overlap_timestamps_seconds": [],
                "evidence": "Colliding vocal stems create two distinct singers at 32 seconds.",
            },
            {
                "name": "chops_and_loops_match_intent",
                "passed": False,
                "failure_basis": "other",
                "conflicting_vocal_roles": [],
                "vocal_overlap_timestamps_seconds": [],
                "evidence": "A fragment of the same vocal source stacks awkwardly at 44 seconds.",
            },
            {
                "name": "section_transitions_match_intent",
                "passed": False,
                "failure_basis": "other",
                "conflicting_vocal_roles": [],
                "vocal_overlap_timestamps_seconds": [],
                "evidence": "The kick is appropriately loud throughout the song.",
            },
        ]
        sync_row = {
            "name": "required_roles_rhythmically_aligned",
            "passed": True,
            "failure_basis": "none",
            "conflicting_vocal_roles": [],
            "vocal_overlap_timestamps_seconds": [],
            "problem_timestamps_seconds": [],
            "evidence": "Required roles remain aligned.",
        }
        quality = {
            "raw_review": {"items": quality_rows},
            "checks": {},
            "details": [],
            "row_guardrail_corrections": [],
        }
        sync = {
            "raw_review": {"items": [sync_row]},
            "checks": {sync_row["name"]: True},
            "details": [],
            "row_guardrail_corrections": [],
            "problem_timestamps_seconds": [],
        }
        calls = []

        def request(prompt, attachments, seed, **kwargs):
            calls.append((prompt, attachments, seed, kwargs))
            return {
                "items": [
                    {
                        "row_id": "quality:mix_priorities_followed",
                        "semantic_class": "distinct_vocal_overlap",
                        "reasoning_status": "supports_failure",
                        "context_status": "not_verifiable",
                        "explanation": "The evidence alleges two distinct voices but uses other.",
                    },
                    {
                        "row_id": "quality:chops_and_loops_match_intent",
                        "semantic_class": "same_source_stacking",
                        "reasoning_status": "supports_failure",
                        "context_status": "not_verifiable",
                        "explanation": "The evidence describes a same-source editing defect.",
                    },
                    {
                        "row_id": "quality:section_transitions_match_intent",
                        "semantic_class": "other",
                        "reasoning_status": "does_not_support_failure",
                        "context_status": "not_applicable",
                        "explanation": "The evidence is positive and does not address transitions.",
                    },
                ]
            }, {"total_tokens": 321}

        result = verifier.audit_selected_failures(
            quality,
            sync,
            {
                "mix_priorities_followed": "Does the mix maintain a clear hierarchy?",
                "chops_and_loops_match_intent": "Are edits seamless and intentional?",
                "section_transitions_match_intent": "Do transitions support the arrangement?",
                sync_row["name"]: "Are the required roles rhythmically aligned?",
            },
            {"role_sources": {"lead": ["lead.flac"]}, "multi_role_activity": []},
            request,
            verifier.parse_binary_review,
        )
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][1], [])
        self.assertEqual(calls[0][2], 196613)
        self.assertEqual(calls[0][3]["model"], "google/gemini-3.1-flash-lite")
        self.assertNotIn("all_input_tracks_used", calls[0][0])
        self.assertIn("multiple vocal stems, tracks, sections", calls[0][0])
        self.assertIn("no supplied multi_role_activity segment covers it", calls[0][0])
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["row_count"], 3)
        self.assertEqual(len(result["corrections"]), 2)
        self.assertTrue(quality["checks"]["mix_priorities_followed"])
        self.assertFalse(quality["checks"]["chops_and_loops_match_intent"])
        self.assertTrue(quality["checks"]["section_transitions_match_intent"])
        self.assertEqual(
            quality_rows[0]["evidence"],
            "No conflicting vocal overlap is present at the cited timestamps.",
        )
        self.assertIn("same vocal source stacks", quality_rows[1]["evidence"])
        self.assertEqual(
            quality_rows[2]["evidence"],
            "The cited evidence does not establish a failure for this criterion.",
        )

    def test_semantic_audit_fails_open_for_unavailable_or_malformed_responses(self):
        if importlib.util.find_spec("numpy") is None or importlib.util.find_spec("soundfile") is None:
            self.skipTest("audio verifier dependencies are tested in its Docker environment")
        verifier = load_judge_verifier()

        def run(request):
            failed = {
                "name": "mix_priorities_followed",
                "passed": False,
                "failure_basis": "other",
                "conflicting_vocal_roles": [],
                "vocal_overlap_timestamps_seconds": [],
                "evidence": "The hierarchy is unclear.",
            }
            passed = {
                "name": "required_roles_rhythmically_aligned",
                "passed": True,
                "failure_basis": "none",
                "conflicting_vocal_roles": [],
                "vocal_overlap_timestamps_seconds": [],
                "problem_timestamps_seconds": [],
                "evidence": "The roles remain aligned.",
            }
            quality = {"raw_review": {"items": [failed]}, "checks": {failed["name"]: False},
                       "details": [], "row_guardrail_corrections": []}
            sync = {"raw_review": {"items": [passed]}, "checks": {passed["name"]: True},
                    "details": [], "row_guardrail_corrections": [],
                    "problem_timestamps_seconds": []}
            result = verifier.audit_selected_failures(
                quality,
                sync,
                {failed["name"]: "Is the hierarchy clear?", passed["name"]: "Are roles aligned?"},
                {"role_sources": {}, "multi_role_activity": []},
                request,
                verifier.parse_binary_review,
            )
            self.assertEqual(result["status"], "unavailable")
            self.assertFalse(failed["passed"])
            self.assertEqual(result["corrections"], [])

        def unavailable(*_args, **_kwargs):
            raise RuntimeError("provider unavailable")

        def malformed(*_args, **_kwargs):
            return {"items": []}, {}

        run(unavailable)
        run(malformed)

    def test_deployment_preflight_adds_user_local_bin_to_path(self):
        with tempfile.TemporaryDirectory() as temporary:
            environment = {"HOME": temporary, "PATH": "/usr/local/bin:/usr/bin"}
            with mock.patch.dict(os.environ, environment, clear=False):
                CUSTOM_GATES._include_user_local_bin()
                self.assertEqual(
                    os.environ["PATH"].split(os.pathsep)[0],
                    str(Path(temporary) / ".local/bin"),
                )

    def test_server_only_aws_sentinels_use_the_default_credential_chain(self):
        self.assertEqual(CUSTOM_GATES._usable_credential("<server-only>"), "")
        self.assertEqual(CUSTOM_GATES._usable_credential("us-east-1"), "us-east-1")

    def test_lfs_credentials_are_reused_when_present(self):
        with mock.patch.object(
            CUSTOM_GATES,
            "_git_credentials",
            return_value={"username": "x-access-token", "password": "present"},
        ), mock.patch.object(CUSTOM_GATES, "_run") as run:
            self.assertEqual(CUSTOM_GATES._ensure_lfs_credentials(), "lfs.parsewave.ai")
            run.assert_not_called()

    def test_lfs_credentials_are_configured_without_storing_the_token(self):
        with mock.patch.object(
            CUSTOM_GATES,
            "_git_credentials",
            side_effect=[{}, {"username": "x-access-token", "password": "present"}],
        ), mock.patch.object(CUSTOM_GATES, "_run") as run:
            self.assertEqual(CUSTOM_GATES._ensure_lfs_credentials(), "lfs.parsewave.ai")
            command = run.call_args.args[0]
            self.assertEqual(command[:3], ["git", "config", "--global"])
            self.assertIn("gh auth token", command[-1])
            self.assertNotIn("present", command[-1])

    def test_lfs_credentials_fail_before_pipeline_work_if_setup_does_not_help(self):
        with mock.patch.object(
            CUSTOM_GATES,
            "_git_credentials",
            side_effect=[{}, {}],
        ), mock.patch.object(CUSTOM_GATES, "_run"):
            with self.assertRaisesRegex(RuntimeError, "Git LFS credentials"):
                CUSTOM_GATES._ensure_lfs_credentials()

    def test_pw_harness_checkout_requires_exact_pinned_head(self):
        with tempfile.TemporaryDirectory() as temporary:
            checkout = Path(temporary) / "pw-harness"
            subprocess.run(["git", "init", "-q", str(checkout)], check=True)
            (checkout / "probe.txt").write_text("ready\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(checkout), "add", "probe.txt"], check=True)
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(checkout),
                    "-c",
                    "user.name=Pipeline Test",
                    "-c",
                    "user.email=pipeline-test@example.invalid",
                    "commit",
                    "-q",
                    "-m",
                    "probe",
                ],
                check=True,
            )
            head = subprocess.run(
                ["git", "-C", str(checkout), "rev-parse", "HEAD"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
            runner = types.SimpleNamespace(
                pw_harness_path=str(checkout), pw_harness_ref=head
            )
            ctx = types.SimpleNamespace(config=types.SimpleNamespace(runner=runner))
            self.assertEqual(CUSTOM_GATES._verify_pw_harness_checkout(ctx), head)
            runner.pw_harness_ref = "0" * 40
            with self.assertRaisesRegex(RuntimeError, "differs from pinned ref"):
                CUSTOM_GATES._verify_pw_harness_checkout(ctx)

    def test_config_stage_order_and_trace_trial_counts(self):
        config = yaml.safe_load((PIPELINE_DIR / "config.yaml").read_text())
        self.assertEqual(
            [row["step"] for row in config["pipeline"]],
            ["pharrell.librarian_managed_pipeline"],
        )
        managed = config["pipeline"][0]["params"]
        self.assertEqual(managed["collection"], "pharrells-folder")
        self.assertEqual(managed["base_url"], "https://alexandria.parsewave.ai")
        self.assertEqual(managed["builder_repair_attempts"], 4)
        steps = [row["step"] for row in managed["steps"]]
        self.assertEqual(
            steps,
            [
                "pharrell.deployment_preflight",
                "setup.instantiate_template",
                "pharrell.stage_candidate",
                "edit.codex",
                "pharrell.freeze_task",
                "preflight.required_files",
                "preflight.word_limit",
                "pharrell.install_judge_guardrail",
                "pharrell.run_oracle",
                "pharrell.run_nop",
                "pharrell.run_solver",
                "pharrell.validate_scores",
                "pharrell.restore_publishable_verifier",
                "pharrell.finalize_traces",
                "deploy.gh_push",
                "deploy.open_pr",
                "pharrell.results_comment",
                "deploy.post_bot_check",
                "deploy.post_bot_check",
            ],
        )
        self.assertEqual(config["ideation"], {"type": "custom"})
        self.assertEqual(config["preflight"]["word_limit"], 150)
        self.assertEqual(
            config["runner"]["pw_harness_repo"],
            "https://github.com/Parsewave-internal/pw-harness.git",
        )
        self.assertEqual(
            config["runner"]["pw_harness_ref"],
            "4779ae93ed0fe1a7a82abb39c40726bca9c61701",
        )
        self.assertEqual(config["difficulty"]["solver_lane"][0]["trials"], 4)
        self.assertEqual(config["difficulty"]["threshold"], 0.50)
        by_step = {row["step"]: row for row in managed["steps"]}
        self.assertEqual(by_step["pharrell.run_oracle"]["params"]["trials"], 2)
        self.assertEqual(by_step["pharrell.run_nop"]["params"]["trials"], 1)
        self.assertEqual(
            by_step["pharrell.run_solver"]["params"]["infrastructure_retries"], 2
        )
        self.assertEqual(
            by_step["pharrell.run_oracle"]["params"]["infrastructure_retries"],
            2,
        )
        self.assertEqual(
            by_step["pharrell.run_nop"]["params"]["infrastructure_retries"],
            2,
        )
        self.assertEqual(
            by_step["pharrell.finalize_traces"]["params"],
            {
                "expected_oracle": 2,
                "expected_nop": 1,
                "minimum_solver": 3,
                "maximum_solver": 4,
            },
        )
        self.assertEqual(
            by_step["pharrell.validate_scores"]["params"][
                "minimum_valid_solver_trials"
            ],
            3,
        )
        self.assertEqual(
            by_step["pharrell.validate_scores"]["params"]["maximum_solver"], 0.50
        )
        self.assertIn(
            "library-stamp.txt",
            by_step["preflight.required_files"]["params"]["files"],
        )
        self.assertEqual(config["deploy"]["branch_pattern"], "task/{id}")
        self.assertEqual(config["deploy"]["pr_base"], "accepted")
        self.assertEqual(
            config["deploy"]["ci_trigger"],
            "/bot3 vishvkrit-format-check --check-traces",
        )
        review_steps = [
            row
            for row in managed["steps"]
            if row["step"] == "deploy.post_bot_check"
        ]
        self.assertEqual(
            review_steps[1]["params"]["comment"],
            "/bot3 vishvkrit-review --pre-rollout",
        )
        self.assertEqual(
            by_step["deploy.open_pr"]["params"]["title_prefix"], "[audio]"
        )
        self.assertLess(steps.index("pharrell.finalize_traces"), steps.index("deploy.gh_push"))
        self.assertLess(
            steps.index("pharrell.install_judge_guardrail"),
            steps.index("pharrell.run_oracle"),
        )
        self.assertLess(
            steps.index("pharrell.validate_scores"),
            steps.index("pharrell.restore_publishable_verifier"),
        )
        self.assertLess(
            steps.index("pharrell.restore_publishable_verifier"),
            steps.index("pharrell.finalize_traces"),
        )
        self.assertLess(steps.index("deploy.open_pr"), steps.index("pharrell.results_comment"))
        self.assertLess(steps.index("pharrell.results_comment"), steps.index("deploy.post_bot_check"))

    def test_authoritative_renderer_is_retargeted_without_arrangement_changes(self):
        source = '''#!/usr/bin/env bash
set -euo pipefail
root="$(pwd)"
python3 - "$root" "$root/offline.wav" <<'PY'
import argparse
from pathlib import Path

ASSETS = {"KICK": {"filename": "assets/KICK.flac", "metadata": {}}}
EVENTS = []

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("bundle", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    render(args.bundle.resolve(), args.output.resolve())

if __name__ == "__main__":
    main()
PY
'''
        shell, python = task_renderer(source, {"KICK": ["fitMedia"]})
        compile(python, "offline_renderer.py", "exec")
        self.assertIn('/app/data/source_pack', shell)
        self.assertIn('/app/output/final_mix.wav', shell)
        self.assertIn('/app/output/usage.json', shell)
        self.assertIn('"filename": "KICK.flac"', shell)
        self.assertNotIn('"filename": "assets/KICK.flac"', shell)
        self.assertIn('SOURCE_TRANSFORMATIONS = {\'KICK\': [\'fitMedia\']}', shell)
        self.assertNotIn('parser.add_argument("bundle"', shell)

    def test_every_custom_config_step_is_registered(self):
        config = yaml.safe_load((PIPELINE_DIR / "config.yaml").read_text())
        rows = config["pipeline"] + config["pipeline"][0]["params"]["steps"]
        configured = {
            row["step"] for row in rows if row["step"].startswith("pharrell.")
        }
        sources = [
            (PIPELINE_DIR / "custom_gates.py").read_text(),
            (PIPELINE_DIR / "librarian.py").read_text(),
        ]
        registered = set().union(
            *(set(re.findall(r'@register_step\("([^"]+)"\)', source)) for source in sources)
        )
        self.assertEqual(configured, registered)

    def test_authoritative_template_contract(self):
        lock = verify_pipeline_template(PIPELINE_DIR)
        rubric = json.loads(
            (PIPELINE_DIR / "example-task/rubrics/rubrics.json").read_text()
        )
        items = [item for group in rubric for item in group["items"]]
        self.assertEqual(len(items), 18)
        self.assertEqual(sum(item["weight"] for item in items), 70)
        prose = [group["guidance"] for group in rubric]
        prose.extend(item["predicate"] for item in items)
        self.assertTrue(all(text.count(",") <= 2 for text in prose))
        self.assertNotIn(" and chops and loops and ", " ".join(prose))
        self.assertEqual(lock["authoritative_commit"], "7fbff938171a9284386467c824746f59a32a9d6f")
        verifier = (PIPELINE_DIR / "example-task/tests/test_outputs.py").read_text()
        builder_instructions = (PIPELINE_DIR / "instructions.txt").read_text()
        self.assertIn("EXPECTED_TOTAL_WEIGHT = 70", verifier)
        self.assertIn('SYNC_RUBRIC = "required_roles_rhythmically_aligned"', verifier)
        self.assertIn("MINIMUM_DURATION_SECONDS", verifier)
        self.assertNotIn("semantic_audit", verifier)
        self.assertNotIn("apply_failure_guardrail", verifier)
        self.assertTrue((PIPELINE_DIR / "judge-runtime/test_outputs.py").is_file())
        self.assertIn("`candidate:{candidate_id}`", builder_instructions)
        self.assertIn("Do not put\nany project revision in `source_revision`", builder_instructions)
        self.assertEqual(
            (PIPELINE_DIR / "example-task/rubrics/rubrics.json").read_bytes(),
            (PIPELINE_DIR / "example-task/tests/rubrics.json").read_bytes(),
        )

    def test_audio_judge_selects_lowest_guarded_complete_response(self):
        path = PIPELINE_DIR / "judge-runtime/test_outputs.py"
        source = path.read_text()
        tree = ast.parse(source)
        functions = [
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef)
            and node.name in {"select_lowest_scoring_sample", "retry_prompt"}
        ]
        isolated = ast.Module(
            body=[
                ast.ImportFrom(
                    module="__future__",
                    names=[ast.alias(name="annotations")],
                    level=0,
                ),
                *functions,
            ],
            type_ignores=[],
        )
        namespace = {}
        exec(compile(ast.fix_missing_locations(isolated), str(path), "exec"), namespace)
        select = namespace["select_lowest_scoring_sample"]
        samples = [
            {"seed": 3, "checks": {"mix": True, "style": True}},
            {"seed": 2, "checks": {"mix": False, "style": True}},
            {"seed": 1, "checks": {"mix": True, "style": False}},
        ]
        selected = select(samples, {"mix": 5, "style": 2})
        self.assertIs(selected, samples[1])
        self.assertEqual([sample["passed_weight"] for sample in samples], [7, 2, 5])
        self.assertIs(select([samples[0]], {"mix": 5, "style": 2}), samples[0])
        with self.assertRaisesRegex(ValueError, "without a valid"):
            select([], {"mix": 5})
        retry = namespace["retry_prompt"]
        self.assertEqual(retry("original", []), "original")
        corrected = retry("original", ["bad timestamp", "bad timestamp"])
        self.assertEqual(corrected.count("bad timestamp"), 1)
        self.assertIn("does not prescribe pass or fail", corrected)
        self.assertIn("Answer every exact rubric question", source)
        self.assertIn("parse_binary_review(review, quality_names)", source)
        self.assertIn("passed = selected_quality[\"checks\"][name]", source)
        self.assertIn("sync_passed = selected_sync[\"checks\"][SYNC_RUBRIC]", source)
        self.assertIn("select_lowest_scoring_sample(quality_samples, quality_weights)", source)
        self.assertIn("quality_degraded_quorum", source)

    def test_builder_instructions_define_metadata_rubric_boundary(self):
        text = (PIPELINE_DIR / "instructions.txt").read_text()
        normalized_text = " ".join(text.split())
        for required in (
            "rubric_metadata.json",
            "49-point mix/editing/source-fidelity",
            "21-point style/composition",
            "rubrics/rubrics.json",
            "tests/rubrics.json",
            "disable_vocal_specific_rubrics",
            "exactly 18",
            "unique items totaling 70",
            "Edit every inherited rubric predicate one by one",
            "Change only the song-specific facts",
            "Do not merge, split, broaden, narrow, replace, add, or remove criteria",
            "Leave universal wording as close to the inherited predicate as possible",
            "natural professional English",
            "Avoid long comma-separated inventories",
            "short parenthetical with two or three examples",
            "Do not create robotic lists",
        ):
            self.assertIn(required, normalized_text)
        self.assertIn("limit: 150", (PIPELINE_DIR / "config.yaml").read_text())

    def test_shell_and_json_files_parse(self):
        for relative in ("example-task/solution/solve.sh", "example-task/tests/test.sh"):
            subprocess.run(["bash", "-n", str(PIPELINE_DIR / relative)], check=True)
        json.loads((PIPELINE_DIR / "example-task/environment/schema.json").read_text())
        with (PIPELINE_DIR / "example-task/task.toml").open("rb") as handle:
            tomllib.load(handle)

    def test_server_credential_template_covers_live_trace_dependencies(self):
        template = yaml.safe_load(
            (PIPELINE_DIR / ".credentials.yaml.example").read_text()
        )
        self.assertEqual(
            set(template),
            {
                "AWS_ACCESS_KEY_ID",
                "AWS_SECRET_ACCESS_KEY",
                "AWS_REGION",
                "GH_TOKEN",
                "OPENROUTER_API_KEY",
                "PROXY_TOKEN",
                "LIBRARIAN",
            },
        )

    def test_lfs_rules_cover_template_audio(self):
        attributes = PIPELINE_DIR.parents[1] / ".gitattributes"
        text = attributes.read_text(encoding="utf-8")
        self.assertIn("source_pack/*.flac filter=lfs", text)
        self.assertIn("example-task/tests/reference.wav filter=lfs", text)


if __name__ == "__main__":
    unittest.main()

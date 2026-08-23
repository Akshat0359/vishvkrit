import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from format_check.gates import (
    CheckContext,
    S3Object,
    _canonical_trace_url,
    _pr_changed_files_available,
    _pr_changed_files_inside_task,
    _pr_no_leftover_changed_files,
    _pr_pipeline_declared,
    _pr_single_task,
    _pr_task_dirs_found,
    _rubrics_schema,
    _s3_trace_structure,
    TraceFileValidationResult,
    _verify_trace_file,
    check_agent_scores,
    check_artifact_locations,
    check_forbidden_files,
    check_meta_description_quality,
    check_nop_score,
    check_one_shot_oracle_quality,
    check_oracle_score,
    check_required_files,
    check_required_traces,
    check_role_manifest_integrity,
    validate_manifest,
    validate_s3_trace_structure,
)
from quality_gates.models import Report
from quality_gates.reports import comment_markdown
from quality_gates.task_detect import VALID_GROUPS


def _trace_urls() -> dict[str, str]:
    return {
        "oracle": "s3://vishvkrit/task/oracle",
        "nop": "s3://vishvkrit/task/nop",
        "agent_1": "s3://vishvkrit/task/agent_1",
        "agent_2": "s3://vishvkrit/task/agent_2",
        "agent_3": "s3://vishvkrit/task/agent_3",
    }


class RubricSchemaTests(unittest.TestCase):
    def test_rubric_predicate_must_be_under_350_characters(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rubric_path = root / "rubrics/rubrics.json"
            rubric_path.parent.mkdir(parents=True)
            context = SimpleNamespace(scan=SimpleNamespace(root=root))

            for length, expected in [(349, True), (350, False)]:
                rubric_path.write_text(
                    json.dumps(
                        [
                            {
                                "group": "quality",
                                "items": [{"name": "criterion", "predicate": "x" * length, "weight": 1}],
                            }
                        ]
                    ),
                    encoding="utf-8",
                )
                passed, details = _rubrics_schema(context)
                self.assertEqual(passed, expected, details)

    def test_rubric_weight_may_be_negative_but_must_stay_bounded(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rubric_path = root / "rubrics/rubrics.json"
            rubric_path.parent.mkdir(parents=True)
            context = SimpleNamespace(scan=SimpleNamespace(root=root))

            for weight, expected in [
                (-25, True),
                (-5, True),
                (-1, True),
                (1, True),
                (5, True),
                (0, False),
                (-26, False),
                (6, False),
            ]:
                rubric_path.write_text(
                    json.dumps(
                        [
                            {
                                "group": "quality",
                                "items": [
                                    {
                                        "name": "criterion",
                                        "predicate": "Is the criterion satisfied?",
                                        "weight": weight,
                                    }
                                ],
                            }
                        ]
                    ),
                    encoding="utf-8",
                )
                passed, details = _rubrics_schema(context)
                self.assertEqual(passed, expected, details)


class TraceStructureTests(unittest.TestCase):
    def test_trace_manifest_gate_uses_vishvkrit_terminology(self) -> None:
        context = CheckContext(
            scan=SimpleNamespace(),
            detected_type="general",
            policy="vishvkrit",
            llm_enabled=False,
            traces_enabled=True,
        )
        gate = next(gate for gate in build_gates(context) if gate.id == "trace.download_manifest")

        self.assertIn("Vishvkrit", gate.message)
        self.assertIn("Vishvkrit", gate.description)
        self.assertNotIn("Ruby", gate.description)

    def test_trace_metadata_accepts_loose_mm_vishvkrit_urls(self) -> None:
        traces = {
            "oracle": " s3://vishvkrit/task/oracle/ ",
            "nop": "s3://vishvkrit/task/nop?ignored=true",
            "agent_1": "s3://vishvkrit/task/agent_1#ignored",
            "agent_2": "s3://vishvkrit//task/agent_2//",
            "agent_3": "s3://vishvkrit/task/agent 3",
        }

        passed, details = _validate_traces_metadata(traces)

        self.assertTrue(passed, details)
        self.assertEqual(_canonical_trace_url(traces["oracle"]), ("s3://vishvkrit/task/oracle", None))
        self.assertEqual(_canonical_trace_url(traces["nop"]), ("s3://vishvkrit/task/nop", None))

    def test_trace_metadata_still_rejects_wrong_bucket(self) -> None:
        traces = _trace_urls()
        traces["agent_3"] = "s3://parsewave-multi-modal-jobs/task/agent_3"

        passed, details = _validate_traces_metadata(traces)

        self.assertFalse(passed)
        self.assertEqual(details["bad_values"][0]["reason"], "not_mm_vishvkrit_s3_url")

    def test_trace_structure_allows_extra_nested_output_dirs(self) -> None:
        def lister(url: str) -> list[S3Object]:
            if url.endswith("/nop"):
                return [
                    S3Object("result.json", 10),
                    S3Object("reward.txt", 4),
                    S3Object("verifier/result.json", 10),
                ]
            return [
                S3Object("result.json", 10),
                S3Object("reward.txt", 4),
                S3Object("agent/transcript.txt", 10),
                S3Object("output/index.html", 10),
                S3Object("verifier/result.json", 10),
                S3Object("verifier/runwave-output/state/output/agent-step-001/response.json", 10),
                S3Object("agent/state/output/debug.json", 10),
            ]

        passed, details = validate_s3_trace_structure(_trace_urls(), lister=lister)

        self.assertTrue(passed, details)

    def test_trace_structure_rejects_missing_root_output_payload(self) -> None:
        def lister(url: str) -> list[S3Object]:
            if url.endswith("/nop"):
                return [
                    S3Object("result.json", 10),
                    S3Object("reward.txt", 4),
                    S3Object("verifier/result.json", 10),
                ]
            return [
                S3Object("result.json", 10),
                S3Object("reward.txt", 4),
                S3Object("agent/transcript.txt", 10),
                S3Object("agent/state/output/debug.json", 10),
                S3Object("verifier/result.json", 10),
                S3Object("verifier/runwave-output/state/output/response.json", 10),
            ]

        passed, details = validate_s3_trace_structure(_trace_urls(), lister=lister)

        self.assertFalse(passed)
        self.assertIn("agent_1", details["trace_errors"])
        self.assertIn(
            "missing root output/ or artifacts/output/ payload or explicit missing-delivery evidence",
            details["trace_errors"]["agent_1"][0],
        )

    def test_trace_structure_accepts_explicit_solver_missing_delivery(self) -> None:
        def lister(url: str) -> list[S3Object]:
            objects = [
                S3Object("result.json", 10),
                S3Object("reward.txt", 4),
                S3Object("verifier/result.json", 10),
            ]
            if url.endswith("/oracle"):
                objects.append(S3Object("output/output.svg", 80))
            elif not url.endswith("/nop"):
                objects.extend(
                    [
                        S3Object("agent/transcript.txt", 10),
                        S3Object("artifacts/output/missing_output.json", 80),
                    ]
                )
            return objects

        passed, details = validate_s3_trace_structure(_trace_urls(), lister=lister)

        self.assertTrue(passed, details)
        summary = details["summaries"]["agent_3"]
        self.assertEqual(summary["output_file_count"], 0)
        self.assertTrue(summary["missing_output_evidence"])
        self.assertIn("missing_output", summary["evidence_signature"])
        self.assertNotIn("output", summary["evidence_signature"])

    def test_trace_structure_rejects_oracle_missing_delivery_marker(self) -> None:
        def lister(url: str) -> list[S3Object]:
            objects = [
                S3Object("result.json", 10),
                S3Object("reward.txt", 4),
                S3Object("verifier/result.json", 10),
            ]
            if not url.endswith("/nop"):
                objects.append(S3Object("artifacts/output/missing_output.json", 80))
            if "/agent_" in url:
                objects.append(S3Object("agent/transcript.txt", 10))
            return objects

        passed, details = validate_s3_trace_structure(_trace_urls(), lister=lister)

        self.assertFalse(passed)
        self.assertEqual(
            details["trace_errors"]["oracle"],
            ["missing root output/ or artifacts/output/ payload"],
        )

    def test_trace_structure_rejects_conflicting_output_evidence(self) -> None:
        def lister(url: str) -> list[S3Object]:
            objects = [
                S3Object("result.json", 10),
                S3Object("reward.txt", 4),
                S3Object("verifier/result.json", 10),
            ]
            if not url.endswith("/nop"):
                objects.append(S3Object("output/output.svg", 80))
            if "/agent_" in url:
                objects.extend(
                    [
                        S3Object("agent/transcript.txt", 10),
                        S3Object("artifacts/output/missing_output.json", 80),
                    ]
                )
            return objects

        passed, details = validate_s3_trace_structure(_trace_urls(), lister=lister)

        self.assertFalse(passed)
        self.assertIn(
            "trace contains both submitted output and missing-delivery evidence",
            details["trace_errors"]["agent_1"],
        )

    def test_pr_shape_checks_accept_single_task_with_allowed_docs(self) -> None:
        context = _pr_context(
            [
                "tasks/alpha/task.toml",
                "tasks/alpha/instruction.md",
                "README.md",
                "docs/review.md",
            ]
        )

        self.assertTrue(_pr_single_task(context)[0])
        self.assertTrue(_pr_changed_files_inside_task(context)[0])
        self.assertTrue(_pr_no_leftover_changed_files(context)[0])

    def test_pr_shape_checks_reject_multiple_task_dirs(self) -> None:
        context = _pr_context(["tasks/alpha/task.toml", "tasks/beta/task.toml"])

        passed, details = _pr_single_task(context)

        self.assertFalse(passed)
        self.assertEqual(details["changed_task_dirs"], ["tasks/alpha", "tasks/beta"])

    def test_pr_shape_checks_reject_zero_task_dirs(self) -> None:
        context = _pr_context(["README.md"])

        self.assertFalse(_pr_task_dirs_found(context)[0])
        self.assertFalse(_pr_single_task(context)[0])

    def test_pr_shape_checks_fail_when_changed_files_are_unavailable(self) -> None:
        context = _pr_context(None)

        self.assertFalse(_pr_changed_files_available(context)[0])

    def test_pr_shape_checks_reject_files_outside_checked_task(self) -> None:
        context = _pr_context(["tasks/alpha/task.toml", "pipelines/debug.txt"])

        passed, details = _pr_changed_files_inside_task(context)

        self.assertFalse(passed)
        self.assertEqual(details["outside"], ["pipelines/debug.txt"])

    def test_pr_shape_checks_reject_leftover_files(self) -> None:
        context = _pr_context(["tasks/alpha/__pycache__/helper.pyc"])

        passed, details = _pr_no_leftover_changed_files(context)

        self.assertFalse(passed)
        self.assertEqual(details["leftovers"], ["tasks/alpha/__pycache__/helper.pyc"])

    def test_pipeline_declaration_accepts_description_or_comment(self) -> None:
        context = _pr_context(["tasks/alpha/task.toml"])
        context.pr_context["parts"] = [
            {"source": "pr.body", "text": "Source-Pipeline: delivery-10"},
            {"source": "comment[0]", "text": "Source-Pipeline: delivery-10"},
        ]

        passed, details = _pr_pipeline_declared(context)

        self.assertTrue(passed, details)
        self.assertEqual(details["pipeline_names"], ["delivery-10"])

    def test_pipeline_declaration_rejects_conflicting_names(self) -> None:
        context = _pr_context(["tasks/alpha/task.toml"])
        context.pr_context["parts"] = [
            {"source": "pr.body", "text": "Source-Pipeline: delivery-10"},
            {"source": "comment[0]", "text": "Source-Pipeline: web-game"},
        ]

        passed, details = _pr_pipeline_declared(context)

        self.assertFalse(passed)
        self.assertEqual(details["reason"], "conflicting_declarations")

    def test_reward_file_check_matches_ruby_simple_contract(self) -> None:
        self.assertTrue(_text_writes_reward('echo "$reward" > /logs/verifier/reward.txt'))
        self.assertTrue(_text_writes_reward('Path(VERIFIER_LOGS) / "reward.txt"'))
        self.assertFalse(_text_writes_reward('echo "$reward"'))

    def test_downloaded_trace_roles_and_scores_pass(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            context = _trace_context(Path(tmp), [0.2, 0.4, 0.6])

            self.assertTrue(_trace_download_manifest(context)[0])
            self.assertTrue(_trace_roles(context)[0])
            oracle_passed, oracle_details = _trace_oracle_nop(context)
            self.assertTrue(oracle_passed, oracle_details)
            self.assertEqual(oracle_details["oracle_reward"], 0.85)
            self.assertEqual(oracle_details["oracle_minimum"], 0.85)
            passed, details = _trace_pass_rate(context)
            self.assertTrue(passed, details)
            self.assertAlmostEqual(details["average_reward"], 0.4)

    def test_oracle_reward_below_085_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            context = _trace_context(Path(tmp), [0.2, 0.4, 0.6], oracle_reward=0.8499)

            passed, details = _trace_oracle_nop(context)

            self.assertFalse(passed)
            self.assertEqual(details["oracle_reward"], 0.8499)
            self.assertEqual(details["oracle_minimum"], 0.85)

    def test_listed_but_skipped_large_agent_trajectory_passes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            context = _trace_context(root, [0.2, 0.4, 0.6])
            source_root = root / "source-003"
            trajectory_rel = "agent/trajectory.json"
            (source_root / trajectory_rel).unlink()

            manifest_path = source_root / "trace_download_manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["downloaded_rels"].remove(trajectory_rel)
            manifest["skipped_large_rels"] = [trajectory_rel]
            manifest["downloaded_objects"] = len(manifest["downloaded_rels"])
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

            aggregate_path = root / "trace_sources_manifest.json"
            aggregate = json.loads(aggregate_path.read_text(encoding="utf-8"))
            aggregate["manifests"][2] = manifest
            aggregate_path.write_text(json.dumps(aggregate), encoding="utf-8")

            passed, details = _trace_download_manifest(context)

            self.assertTrue(passed, details)

    def test_agent_trajectory_missing_from_s3_manifest_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            context = _trace_context(root, [0.2, 0.4, 0.6])
            source_root = root / "source-003"
            trajectory_rel = "agent/trajectory.json"
            (source_root / trajectory_rel).unlink()

            manifest_path = source_root / "trace_download_manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["object_rels"].remove(trajectory_rel)
            manifest["downloaded_rels"].remove(trajectory_rel)
            manifest["total_objects"] = len(manifest["object_rels"])
            manifest["downloaded_objects"] = len(manifest["downloaded_rels"])
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

            aggregate_path = root / "trace_sources_manifest.json"
            aggregate = json.loads(aggregate_path.read_text(encoding="utf-8"))
            aggregate["manifests"][2] = manifest
            aggregate_path.write_text(json.dumps(aggregate), encoding="utf-8")

            passed, details = _trace_download_manifest(context)

            self.assertFalse(passed)
            agent_1 = next(item for item in details["invalid_sources"] if item["key"] == "agent_1")
            self.assertIn("missing_agent_trajectory_json", agent_1["problems"])

    def test_missing_per_source_download_manifest_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            context = _trace_context(Path(tmp), [0.2, 0.4, 0.6])
            (Path(tmp) / "source-003/trace_download_manifest.json").unlink()

            passed, details = _trace_download_manifest(context)

            self.assertFalse(passed)
            agent_1 = next(item for item in details["invalid_sources"] if item["key"] == "agent_1")
            self.assertIn("missing_trace_download_manifest", agent_1["problems"])

    def test_multiple_physically_downloaded_trace_roots_fail(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            context = _trace_context(Path(tmp), [0.2, 0.4, 0.6])
            extra = Path(tmp) / "source-003/other__trace/result.json"
            extra.parent.mkdir(parents=True)
            extra.write_text("{}", encoding="utf-8")

            passed, details = _trace_download_manifest(context)

            self.assertFalse(passed)
            agent_1 = next(item for item in details["invalid_sources"] if item["key"] == "agent_1")
            self.assertIn("source_must_point_to_exactly_one_trace", agent_1["problems"])

    def test_trace_structure_uses_manifest_object_rels_for_skipped_large_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            context = _trace_context(root, [0.2, 0.4, 0.6])
            source_root = root / "source-003"
            (source_root / "output/result.txt").unlink()

            manifest_path = source_root / "trace_download_manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["object_rels"] = [
                rel if rel != "output/result.txt" else "artifacts/output/big-game.wasm"
                for rel in manifest["object_rels"]
            ]
            manifest["downloaded_rels"] = [
                rel for rel in manifest["downloaded_rels"] if rel != "output/result.txt"
            ]
            manifest["skipped_large_rels"] = ["artifacts/output/big-game.wasm"]
            manifest["total_objects"] = len(manifest["object_rels"])
            manifest["downloaded_objects"] = len(manifest["downloaded_rels"])
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

            aggregate_path = root / "trace_sources_manifest.json"
            aggregate = json.loads(aggregate_path.read_text(encoding="utf-8"))
            aggregate["manifests"][2] = manifest
            aggregate_path.write_text(json.dumps(aggregate), encoding="utf-8")

            passed, details = _s3_trace_structure(context)

            self.assertTrue(passed, details)
            self.assertEqual(details["summaries"]["agent_1"]["output_file_count"], 1)

    def test_project_milestone_trace_structure_accepts_declared_step_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            context = _trace_context(
                Path(tmp),
                [0.2, 0.4, 0.6],
                detected_type="project-milestone",
                step_names=["milestone_1", "milestone_2", "milestone_3"],
                output_rel="steps/milestone_3/artifacts/output/project/project.godot",
            )

            passed, details = _s3_trace_structure(context)

            self.assertTrue(passed, details)
            self.assertEqual(details["summaries"]["oracle"]["output_file_count"], 1)
            self.assertEqual(details["summaries"]["agent_1"]["output_file_count"], 1)
            self.assertIn("output", details["summaries"]["agent_1"]["evidence_signature"])

    def test_project_milestone_trace_structure_rejects_undeclared_step_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            context = _trace_context(
                Path(tmp),
                [0.2, 0.4, 0.6],
                detected_type="project-milestone",
                step_names=["milestone_1", "milestone_2", "milestone_3"],
                output_rel="steps/milestone_4/artifacts/output/project/project.godot",
            )

            passed, details = _s3_trace_structure(context)

            self.assertFalse(passed)
            self.assertIn("oracle", details["trace_errors"])
            self.assertEqual(details["summaries"]["oracle"]["output_file_count"], 0)

    def test_web_game_agent_average_can_be_below_066(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            context = _trace_context(Path(tmp), [0.65, 0.65, 0.65], detected_type="web-game")

            passed, details = _trace_pass_rate(context)

            self.assertTrue(passed, details)
            self.assertEqual(details["average_reward"], 0.65)
            self.assertEqual(details["maximum_average"], 0.66)
            self.assertFalse(details["ratio_required"])

    def test_video_editing_agent_average_can_be_below_066(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            context = _trace_context(Path(tmp), [0.65, 0.65, 0.65], detected_type="video-editing")

            passed, details = _trace_pass_rate(context)

            self.assertTrue(passed, details)
            self.assertEqual(details["average_reward"], 0.65)
            self.assertEqual(details["maximum_average"], 0.66)
            self.assertFalse(details["ratio_required"])

    def test_web_game_agent_average_must_be_strictly_below_066(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            context = _trace_context(Path(tmp), [0.66, 0.66, 0.66], detected_type="web-game")

            passed, details = _trace_pass_rate(context)

            self.assertFalse(passed)
            self.assertEqual(details["average_reward"], 0.66)
            self.assertEqual(details["maximum_average"], 0.66)

    def test_general_agent_average_must_be_strictly_below_half(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            context = _trace_context(Path(tmp), [0.4, 0.5, 0.6], detected_type="general")

            passed, details = _trace_pass_rate(context)

            self.assertFalse(passed)
            self.assertEqual(details["average_reward"], 0.5)
            self.assertEqual(details["maximum_average"], 0.5)
            self.assertTrue(details["ratio_required"])
            self.assertAlmostEqual(details["max_to_average_ratio"], 1.2)
            self.assertEqual(details["warnings"], [])

    def test_all_non_relaxed_groups_use_strict_default_score_policy(self) -> None:
        strict_groups = VALID_GROUPS - {"video-editing", "web-game"}
        for group in sorted(strict_groups):
            with self.subTest(group=group), tempfile.TemporaryDirectory() as tmp:
                context = _trace_context(
                    Path(tmp),
                    [0.3, 0.4, 0.5],
                    detected_type=group,
                )

                passed, details = _trace_pass_rate(context)

                self.assertTrue(passed, details)
                self.assertEqual(details["maximum_average"], 0.5)
                self.assertTrue(details["ratio_required"])
                self.assertAlmostEqual(details["max_to_average_ratio"], 1.25)
                self.assertEqual(len(details["warnings"]), 1)

    def test_project_milestone_scores_fail_without_required_spread(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            context = _trace_context(
                Path(tmp),
                [0.3, 0.31, 0.32],
                detected_type="project-milestone",
            )

            passed, details = _trace_pass_rate(context)

            self.assertFalse(passed)
            self.assertEqual(details["maximum_average"], 0.5)
            self.assertTrue(details["ratio_required"])
            self.assertEqual(details["minimum_max_to_average_ratio"], 1.15)

    def test_general_agent_scores_need_max_to_average_spread(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            context = _trace_context(Path(tmp), [0.4, 0.41, 0.42], detected_type="general")

            passed, details = _trace_pass_rate(context)

            self.assertFalse(passed)
            self.assertAlmostEqual(details["average_reward"], 0.41)
            self.assertAlmostEqual(details["max_to_average_ratio"], 0.42 / 0.41)
            self.assertEqual(details["minimum_max_to_average_ratio"], 1.15)

    def test_default_score_ratio_must_be_strictly_above_115(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            context = _trace_context(Path(tmp), [0.37, 0.37, 0.46], detected_type="skills")

            passed, details = _trace_pass_rate(context)

            self.assertFalse(passed)
            self.assertAlmostEqual(details["average_reward"], 0.4)
            self.assertAlmostEqual(details["max_to_average_ratio"], 1.15)

    def test_general_agent_scores_pass_with_low_average_and_spread(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            context = _trace_context(Path(tmp), [0.2, 0.4, 0.6], detected_type="general")

            passed, details = _trace_pass_rate(context)

            self.assertTrue(passed, details)
            self.assertAlmostEqual(details["average_reward"], 0.4)
            self.assertAlmostEqual(details["max_to_average_ratio"], 1.5)
            self.assertEqual(details["target_max_to_average_ratio"], 1.3)
            self.assertEqual(details["warnings"], [])

    def test_general_agent_scores_warn_between_minimum_and_target_spread(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            context = _trace_context(Path(tmp), [0.3, 0.4, 0.5], detected_type="general")

            passed, details = _trace_pass_rate(context)

            self.assertTrue(passed, details)
            self.assertAlmostEqual(details["average_reward"], 0.4)
            self.assertAlmostEqual(details["max_to_average_ratio"], 1.25)
            self.assertEqual(details["minimum_max_to_average_ratio"], 1.15)
            self.assertEqual(details["target_max_to_average_ratio"], 1.3)
            self.assertEqual(len(details["warnings"]), 1)

    def test_general_zero_average_fails_spread_requirement(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            context = _trace_context(Path(tmp), [0.0, 0.0, 0.0], detected_type="general")

            passed, details = _trace_pass_rate(context)

            self.assertFalse(passed)
            self.assertEqual(details["average_reward"], 0.0)
            self.assertIsNone(details["max_to_average_ratio"])

    def test_agent_average_uses_all_five_declared_agents(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            context = _trace_context(Path(tmp), [0.1, 0.2, 0.3, 0.4, 0.49])

            passed, details = _trace_pass_rate(context)

            self.assertTrue(passed, details)
            self.assertEqual(list(details["rewards"]), ["agent_1", "agent_2", "agent_3", "agent_4", "agent_5"])


class ReportWarningTests(unittest.TestCase):
    def test_comment_markdown_surfaces_passing_gate_warnings(self) -> None:
        report = Report(Path("tasks/example"), "example", "general", "vishvkrit")
        report.add(
            "trace.pass_rate",
            True,
            "declared agent trace scores satisfy group thresholds",
            evidence={"warnings": ["Max/average reward ratio 1.25 is acceptable, but target is > 1.3."]},
        )

        body = comment_markdown(report)

        self.assertIn("**Warnings:** 1", body)
        self.assertIn("### Warnings", body)
        self.assertIn("Max/average reward ratio 1\\.25 is acceptable", body)


def _pr_context(changed_files: list[str] | None):
    repo_root = Path("/repo")
    return SimpleNamespace(
        repo_root=repo_root,
        pr_context={"files": changed_files, "parts": []},
        scan=SimpleNamespace(root=repo_root / "tasks" / "alpha"),
    )


def _trace_context(
    root: Path,
    agent_rewards: list[float],
    *,
    oracle_reward: float = 0.85,
    detected_type: str = "general",
    step_names: list[str] | None = None,
    output_rel: str = "output/result.txt",
):
    traces = _trace_urls()
    for index in range(4, len(agent_rewards) + 1):
        traces[f"agent_{index}"] = f"s3://vishvkrit/task/agent_{index}"
    names = {"oracle": "oracle", "nop": "nop", **{f"agent_{i}": "codex" for i in range(1, len(agent_rewards) + 1)}}
    rewards = {"oracle": oracle_reward, "nop": 0.0, **{f"agent_{i}": value for i, value in enumerate(agent_rewards, 1)}}
    manifests = []
    for index, key in enumerate(traces, 1):
        source_root = root / f"source-{index:03d}"
        source_root.mkdir(parents=True)
        result = {"verifier_result": {"rewards": {"reward": rewards[key]}}}
        if key.startswith("agent_"):
            result["agent_info"] = {"name": names[key]}
        (source_root / "result.json").write_text(
            json.dumps(result),
            encoding="utf-8",
        )
        object_rels = ["result.json", "reward.txt", "verifier/reward.txt"]
        if key != "nop":
            object_rels.append(output_rel)
        if key == "oracle":
            object_rels.append("agent/oracle.txt")
        if key.startswith("agent_"):
            object_rels.append("agent/trajectory.json")
        for rel in object_rels:
            if rel == "result.json":
                continue
            path = source_root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("{}" if path.suffix == ".json" else "evidence\n", encoding="utf-8")
        manifest = {
            "source": traces[key],
            "total_objects": len(object_rels),
            "downloaded_objects": len(object_rels),
            "object_rels": object_rels,
            "downloaded_rels": object_rels,
        }
        (source_root / "trace_download_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        manifests.append(manifest)
    (root / "trace_sources_manifest.json").write_text(
        json.dumps({"sources": list(traces.values()), "manifests": manifests}),
        encoding="utf-8",
    )
    toml: dict[str, object] = {"group": detected_type, "traces": traces}
    if step_names is not None:
        toml["steps"] = [{"name": name} for name in step_names]
    return SimpleNamespace(
        scan=SimpleNamespace(toml=toml),
        detected_type=detected_type,
        trace_dir=root,
    )


if __name__ == "__main__":
    unittest.main()

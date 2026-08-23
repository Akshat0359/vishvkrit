from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from .cli import build_parser
from .codex_runner import CodexReviewError
from .review import (
    FULL_MODE,
    POST_ROLLOUT_MODE,
    PRE_ROLLOUT_MODE,
    _post_rollout_acceptance,
    _pre_rollout_acceptance,
    _validate_static_verdict,
    run_review,
)


class VishvkritReviewTest(unittest.TestCase):
    def test_cli_defaults_to_full_and_accepts_individual_phase_flags(self) -> None:
        parser = build_parser()

        full = parser.parse_args([
            "review",
            "/tmp/task",
            "--pr-head-sha",
            "0123456789abcdef",
            "--ephemeral-source-root",
            "/tmp/checkout",
            "--output",
            "/tmp/result.json",
        ])
        pre = parser.parse_args([
            "review",
            "/tmp/task",
            "--pre-rollout",
            "--output",
            "/tmp/result.json",
        ])
        post = parser.parse_args([
            "review",
            "/tmp/task",
            "--post-rollout",
            "--trace-dir",
            "/tmp/traces",
            "--output",
            "/tmp/result.json",
        ])

        self.assertFalse(full.pre_rollout)
        self.assertFalse(full.post_rollout)
        self.assertEqual(full.pr_head_sha, "0123456789abcdef")
        self.assertEqual(full.ephemeral_source_root, "/tmp/checkout")
        self.assertTrue(pre.pre_rollout)
        self.assertFalse(pre.post_rollout)
        self.assertFalse(post.pre_rollout)
        self.assertTrue(post.post_rollout)

        with self.assertRaises(SystemExit):
            parser.parse_args([
                "review",
                "/tmp/task",
                "--pre-rollout",
                "--post-rollout",
                "--output",
                "/tmp/result.json",
            ])

    def test_pre_rollout_runs_only_static_audit_and_verification(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            task = _task_fixture(root)
            calls = []

            def fake_codex(prompt, *, workspace, schema_path, env):
                name = Path(schema_path).name
                calls.append(name)
                if name == "static_verdict.schema.json":
                    return _static_verdict("harbor/abc123-task", prompt_clarity=3)
                if name == "false_positive.schema.json":
                    return {
                        "task_name": "harbor/abc123-task",
                        "checks": [{
                            "finding_id": "dimension:prompt_clarity",
                            "verdict": "RETAIN",
                            "reason": "The objective remains ambiguous after reading the input.",
                        }],
                        "summary": "The prompt finding is supported.",
                    }
                self.fail(name)

            result = run_review(
                task,
                trace_dir=root / "trace-data-must-not-be-read",
                mode=PRE_ROLLOUT_MODE,
                materials_sha="abcdef1234567890",
                env={},
                codex_runner=fake_codex,
            )

            self.assertEqual(calls, [
                "static_verdict.schema.json",
                "false_positive.schema.json",
            ])
            self.assertEqual(result["status"], "complete")
            self.assertEqual(result["mode"], "pre-rollout")
            self.assertTrue(result["advisory"])
            self.assertIsNone(result["traces"])
            self.assertIsNone(result["post_rollout"])
            self.assertIn("Advisory reviewer guidance only", result["comment"])
            self.assertIn("Pre-Rollout", result["comment"])
            self.assertIn("### Actionable Task-Design Findings", result["comment"])
            self.assertIn("Task contract or solvability needs review", result["comment"])
            self.assertIn("**Evidence:**", result["comment"])
            self.assertIn("**Review:**", result["comment"])
            self.assertNotIn("### Solver Evidence", result["comment"])
            self.assertNotIn("Evaluator assessment", result["comment"])
            self.assertNotIn("dimension:prompt_clarity", result["comment"])

    def test_comment_separates_rejected_false_positives_from_actionable_findings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            task = _task_fixture(root)

            def fake_codex(prompt, *, workspace, schema_path, env):
                name = Path(schema_path).name
                if name == "static_verdict.schema.json":
                    return _static_verdict("harbor/abc123-task", prompt_clarity=3)
                if name == "false_positive.schema.json":
                    return {
                        "task_name": "harbor/abc123-task",
                        "checks": [{
                            "finding_id": "dimension:prompt_clarity",
                            "verdict": "FALSE_POSITIVE",
                            "reason": "The visible input resolves the apparent ambiguity.",
                        }],
                        "summary": "The first-pass concern was not supported.",
                    }
                self.fail(name)

            result = run_review(
                task,
                mode=PRE_ROLLOUT_MODE,
                env={},
                codex_runner=fake_codex,
            )

            self.assertIn("rejected 1 as false positives", result["comment"])
            self.assertIn("No first-pass concern survived independent verification", result["comment"])
            self.assertIn("Rejected first-pass concerns (1)", result["comment"])
            self.assertIn("The visible input resolves the apparent ambiguity", result["comment"])
            self.assertNotIn("#### 1. Needs human judgment", result["comment"])
            self.assertNotIn("dimension:prompt_clarity", result["comment"])

    def test_comment_explains_problematic_rubric_and_reviewer_action(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            task = _task_fixture(root)

            def fake_codex(prompt, *, workspace, schema_path, env):
                name = Path(schema_path).name
                if name == "static_verdict.schema.json":
                    verdict = _static_verdict("harbor/abc123-task", prompt_clarity=5)
                    verdict["problematic_rubrics"] = [{
                        "rubric_number": 1,
                        "criterion": "The result matches the source data.",
                        "issue": "inaccurate",
                        "rationale": "The expected value conflicts with the source.",
                    }]
                    verdict["rubric_quality_rationale"] = "One criterion may contradict A | B."
                    return verdict
                if name == "false_positive.schema.json":
                    return {
                        "task_name": "harbor/abc123-task",
                        "checks": [
                            {
                                "finding_id": "dimension:problematic_rubrics_tests",
                                "verdict": "RETAIN",
                                "reason": "The flagged rubric carries all rubric weight.",
                            },
                            {
                                "finding_id": "rubric:1:inaccurate",
                                "verdict": "RETAIN",
                                "reason": "The source file confirms the contradiction.",
                            },
                        ],
                        "summary": "Both concerns are supported.",
                    }
                self.fail(name)

            result = run_review(
                task,
                mode=PRE_ROLLOUT_MODE,
                env={},
                codex_runner=fake_codex,
            )

            self.assertIn(
                "Rubric 1 - criterion may contradict the task or source data",
                result["comment"],
            )
            self.assertIn("Criterion: The result matches the source data", result["comment"])
            self.assertIn("Compare it with the instruction and source data", result["comment"])
            self.assertNotIn("Evaluator assessment", result["comment"])
            self.assertNotIn("rubric:1:inaccurate", result["comment"])

    def test_bot_ephemeral_checkout_is_removed_before_codex_runs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkout = root / "checkout"
            task = _task_fixture(checkout)
            _write(task / "tests" / "reference.mp4", "hidden-reference")

            def fake_codex(prompt, *, workspace, schema_path, env):
                self.assertFalse(checkout.exists())
                staged = Path(workspace)
                self.assertFalse((staged / "tests").exists())
                batch = json.loads((staged / ".review" / "batch_000.json").read_text(encoding="utf-8"))[0]
                self.assertIn("tests/test_outputs.py", batch["test_code"])
                self.assertNotIn("hidden-reference", json.dumps(batch))
                return _static_verdict("harbor/abc123-task", prompt_clarity=5)

            result = run_review(
                task,
                mode=PRE_ROLLOUT_MODE,
                ephemeral_source_root=checkout,
                env={},
                codex_runner=fake_codex,
            )

            self.assertEqual(result["status"], "complete")

    def test_default_mode_runs_both_independent_phases(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            task = _task_fixture(root)
            traces = _trace_fixture(root)
            calls = []

            def fake_codex(prompt, *, workspace, schema_path, env):
                name = Path(schema_path).name
                calls.append(name)
                if name == "static_verdict.schema.json":
                    return _static_verdict("harbor/abc123-task", prompt_clarity=5)
                if name == "rca.schema.json":
                    return {
                        "task_id": "abc123-task",
                        "criteria_rca": [{
                            "criterion_key": "1",
                            "primary_issue": "GENUINE_FAILURE",
                            "evidence": "The visible contract and grader agree.",
                            "confidence": "low",
                            "needs_output_review": True,
                        }],
                        "task_level_assessment": "Review the outputs before acting.",
                    }
                self.fail(name)

            result = run_review(
                task,
                trace_dir=traces,
                materials_sha="abcdef1234567890",
                pr_head_sha="0123456789abcdef",
                env={},
                codex_runner=fake_codex,
            )

            self.assertEqual(calls, ["static_verdict.schema.json", "rca.schema.json"])
            self.assertEqual(result["status"], "complete")
            self.assertEqual(result["mode"], FULL_MODE)
            self.assertIsNotNone(result["static"])
            self.assertIsNotNone(result["traces"])
            self.assertIsNotNone(result["post_rollout"])
            self.assertIn("Vishvkrit Data Quality Review: Full", result["comment"])
            self.assertIn("Actionable Task-Design Findings", result["comment"])
            self.assertIn("Solver Evidence", result["comment"])
            self.assertIn("Client Thresholds", result["comment"])
            self.assertIn("0123456789ab", result["comment"])
            self.assertIn(
                "Post-rollout possible task/rubric/data/grader issues: `0/1`",
                result["comment"],
            )
            self.assertIn("Zero-pass criterion 1: visual_match", result["comment"])
            self.assertIn("> Does the result match?", result["comment"])
            self.assertIn("Likely genuine solver failure", result["comment"])
            self.assertIn("Use the solver trajectory URLs", result["comment"])
            self.assertEqual(result["acceptance"]["pre_rollout"]["status"], "pass")
            self.assertEqual(result["acceptance"]["post_rollout"]["rubric_issue_ratio"], 0.0)

    def test_full_mode_still_runs_post_rollout_when_static_audit_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            task = _task_fixture(root)
            traces = _trace_fixture(root)
            calls = []

            def fake_codex(prompt, *, workspace, schema_path, env):
                name = Path(schema_path).name
                calls.append(name)
                if name == "static_verdict.schema.json":
                    raise CodexReviewError("static model service unavailable")
                if name == "rca.schema.json":
                    return {
                        "task_id": "abc123-task",
                        "criteria_rca": [{
                            "criterion_key": "1",
                            "primary_issue": "GENUINE_FAILURE",
                            "evidence": "The trace metadata supports a solver failure.",
                            "confidence": "low",
                            "needs_output_review": True,
                        }],
                        "task_level_assessment": "Review the outputs before acting.",
                    }
                self.fail(name)

            result = run_review(
                task,
                trace_dir=traces,
                env={},
                codex_runner=fake_codex,
            )

            self.assertEqual(calls, ["static_verdict.schema.json", "rca.schema.json"])
            self.assertEqual(result["status"], "partial")
            self.assertEqual(result["static"]["status"], "error")
            self.assertEqual(result["post_rollout"]["status"], "complete")
            self.assertIn("static model service unavailable", result["comment"])
            self.assertIn("Solver Evidence", result["comment"])

    def test_static_transport_encodes_structured_finding_arrays_for_client_helper(self) -> None:
        schema = json.loads(
            (Path(__file__).parent / "schemas" / "static_verdict.schema.json").read_text(encoding="utf-8")
        )
        raw = _static_verdict("harbor/abc123-task", prompt_clarity=5)
        raw["problematic_rubrics"] = [{
            "rubric_number": 1,
            "criterion": "The result matches the visible reference.",
            "issue": "inaccurate",
            "rationale": "The reference contradicts this criterion.",
        }]
        raw["problematic_tests"] = [{
            "test_name": "test_output",
            "issue_type": "tautological",
            "rationale": "The assertion cannot fail.",
        }]

        verdict = _validate_static_verdict(raw, "harbor/abc123-task")

        self.assertEqual(schema["properties"]["problematic_rubrics"]["type"], "array")
        self.assertEqual(schema["properties"]["problematic_tests"]["type"], "array")
        self.assertEqual(json.loads(verdict["problematic_rubrics"]), raw["problematic_rubrics"])
        self.assertEqual(json.loads(verdict["problematic_tests"]), raw["problematic_tests"])

    def test_pre_rollout_acceptance_uses_exact_client_boundaries(self) -> None:
        row = {
            "prompt_clarity": 4,
            "criteria_completeness": 4,
            "score_distribution_reasonable": "yes",
            "problematic_rubrics": json.dumps([{
                "rubric_number": 1,
                "issue": "sign_error",
            }]),
            "is_self_contained": "yes",
            "input_adequacy": 4,
            "environment_adequacy": 4,
            "rubric_problematic_weight": 10,
            "rubric_absolute_weight": 100,
            "problematic_weight": 10,
            "total_absolute_weight": 130,
        }

        acceptance = _pre_rollout_acceptance({"first_pass": row})

        self.assertEqual(acceptance["status"], "fail")
        self.assertEqual(acceptance["rubric_problematic_ratio"], 0.1)
        self.assertEqual(acceptance["sign_error_count"], 1)
        checks = {check["name"]: check for check in acceptance["checks"]}
        self.assertEqual(checks["Problematic rubric weight ratio"]["status"], "fail")
        self.assertEqual(checks["Rubric sign errors"]["status"], "fail")

        row["problematic_rubrics"] = "[]"
        row["rubric_problematic_weight"] = 9.999
        acceptance = _pre_rollout_acceptance({"first_pass": row})
        self.assertEqual(acceptance["status"], "pass")

        row["error"] = "evaluator could not inspect the task inputs"
        acceptance = _pre_rollout_acceptance({"first_pass": row})
        self.assertEqual(acceptance["status"], "unavailable")
        self.assertIn("evaluator could not inspect", acceptance["reason"])

    def test_post_rollout_acceptance_uses_actionable_zero_pass_ratio(self) -> None:
        trace_result = {"status": "complete"}
        post_result = {
            "status": "complete",
            "summary": {"zero_pass_criteria": ["1", "2"]},
            "rca": {
                "criteria_rca": [
                    {"criterion_key": "1", "primary_issue": "GENUINE_FAILURE"},
                    {"criterion_key": "2", "primary_issue": "RUBRIC_DESIGN"},
                ]
            },
        }

        acceptance = _post_rollout_acceptance(trace_result, post_result)

        self.assertEqual(acceptance["rubric_issue_ratio"], 0.5)
        self.assertEqual(acceptance["status"], "fail")

        boundary_keys = [str(index) for index in range(1, 11)]
        boundary = _post_rollout_acceptance(
            trace_result,
            {
                "status": "complete",
                "summary": {"zero_pass_criteria": boundary_keys},
                "rca": {
                    "criteria_rca": [
                        {
                            "criterion_key": key,
                            "primary_issue": "RUBRIC_DESIGN" if key == "1" else "GENUINE_FAILURE",
                        }
                        for key in boundary_keys
                    ]
                },
            },
        )
        self.assertEqual(boundary["rubric_issue_ratio"], 0.1)
        self.assertEqual(boundary["status"], "fail")

        no_zero_pass = _post_rollout_acceptance(
            trace_result,
            {"status": "complete", "summary": {"zero_pass_criteria": []}, "rca": None},
        )
        self.assertEqual(no_zero_pass["rubric_issue_ratio"], 0.0)
        self.assertEqual(no_zero_pass["status"], "pass")

        incomplete = _post_rollout_acceptance(
            {"status": "partial"},
            post_result,
        )
        self.assertEqual(incomplete["status"], "unavailable")
        self.assertIsNone(incomplete["rubric_issue_ratio"])

        incomplete_rca = _post_rollout_acceptance(
            trace_result,
            {
                "status": "complete",
                "summary": {"zero_pass_criteria": ["1", "2"]},
                "rca": {
                    "criteria_rca": [
                        {"criterion_key": "1", "primary_issue": "GENUINE_FAILURE"},
                    ]
                },
            },
        )
        self.assertEqual(incomplete_rca["status"], "unavailable")
        self.assertIsNone(incomplete_rca["rubric_issue_ratio"])

    def test_post_rollout_runs_only_trace_statistics_and_rca(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            task = _task_fixture(root)
            traces = _trace_fixture(root)
            calls = []

            def fake_codex(prompt, *, workspace, schema_path, env):
                name = Path(schema_path).name
                calls.append(name)
                self.assertEqual(name, "rca.schema.json")
                self.assertTrue(
                    (Path(workspace) / ".review" / "trace_metadata" / "agent_1" / "verifier" / "result.json").is_file()
                )
                return {
                    "task_id": "abc123-task",
                    "criteria_rca": [{
                        "criterion_key": "1",
                        "primary_issue": "GENUINE_FAILURE",
                        "evidence": "The visible contract and grader agree.",
                        "confidence": "low",
                        "needs_output_review": True,
                    }],
                    "task_level_assessment": "Review the outputs before acting.",
                }

            result = run_review(
                task,
                trace_dir=traces,
                mode=POST_ROLLOUT_MODE,
                materials_sha="abcdef1234567890",
                env={},
                codex_runner=fake_codex,
            )

            self.assertEqual(calls, ["rca.schema.json"])
            self.assertEqual(result["status"], "complete")
            self.assertEqual(result["mode"], "post-rollout")
            self.assertIsNone(result["static"])
            self.assertEqual(result["post_rollout"]["zero_pass_label"], "cross-model")
            self.assertIn("Post-Rollout", result["comment"])
            self.assertIn("The bot did not inspect the submitted artifact", result["comment"])
            self.assertIn("Use the solver trajectory URLs", result["comment"])
            self.assertNotIn("Actionable Task-Design Findings", result["comment"])

    def test_static_codex_failure_marks_pre_rollout_partial(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            task = _task_fixture(root)

            def failed_codex(prompt, *, workspace, schema_path, env):
                raise CodexReviewError("model service unavailable")

            result = run_review(
                task,
                mode=PRE_ROLLOUT_MODE,
                env={},
                codex_runner=failed_codex,
            )

            self.assertEqual(result["status"], "partial")
            self.assertEqual(result["static"]["status"], "error")
            self.assertIsNone(result["post_rollout"])
            self.assertIn("model service unavailable", result["comment"])

    def test_failed_rca_marks_post_rollout_partial(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            task = _task_fixture(root)
            traces = _trace_fixture(root)

            def fake_codex(prompt, *, workspace, schema_path, env):
                name = Path(schema_path).name
                if name == "rca.schema.json":
                    raise CodexReviewError("RCA model service unavailable")
                self.fail(name)

            result = run_review(
                task,
                trace_dir=traces,
                mode=POST_ROLLOUT_MODE,
                env={},
                codex_runner=fake_codex,
            )

            self.assertEqual(result["status"], "partial")
            self.assertEqual(result["post_rollout"]["status"], "partial")
            self.assertTrue(any("RCA model service unavailable" in item for item in result["post_rollout"]["diagnostics"]))

    def test_post_rollout_without_breakdowns_is_partial_and_does_not_call_codex(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            task = _task_fixture(root)
            traces = _trace_fixture(root)
            for path in traces.glob("agent_*/verifier/result.json"):
                path.unlink()

            def unexpected_codex(prompt, *, workspace, schema_path, env):
                self.fail(f"Codex should not run without zero-pass criteria: {schema_path}")

            result = run_review(
                task,
                trace_dir=traces,
                mode=POST_ROLLOUT_MODE,
                env={},
                codex_runner=unexpected_codex,
            )

            self.assertEqual(result["status"], "partial")
            self.assertIsNone(result["post_rollout"]["rca"])
            self.assertIn("**Trace coverage was partial:**", result["comment"])
            self.assertIn("No complete zero-pass conclusion is available", result["comment"])
            self.assertIn("**Post-rollout unavailable:**", result["comment"])
            self.assertNotIn("Configured evaluator", result["comment"])


def _task_fixture(root: Path) -> Path:
    task = root / "task"
    _write(task / "instruction.md", "Create a polished output from the supplied input.\n")
    _write(task / "task.toml", 'group = "general"\n[task]\nname = "harbor/abc123-task"\n')
    rubrics = [{
        "group": "quality",
        "guidance": "Inspect the visible result.",
        "items": [{"name": "visual_match", "predicate": "Does the result match?", "weight": 5}],
    }]
    _write(task / "tests" / "rubrics.json", json.dumps(rubrics))
    _write(task / "rubrics" / "rubrics.json", json.dumps(rubrics))
    _write(task / "tests" / "test.sh", "python3 test_outputs.py\n")
    _write(task / "tests" / "test_outputs.py", "def test_output():\n    assert True\n")
    _write(task / "data" / "input.txt", "input\n")
    _write(task / "solution" / "answer.txt", "answer\n")
    return task


def _trace_fixture(root: Path, passed: bool = False) -> Path:
    traces = root / "traces"
    entries = []
    for role, reward in (("oracle", 1.0), ("nop", 0.0)):
        trace = traces / role
        _write(trace / "result.json", json.dumps({
            "task_name": "harbor/abc123-task",
            "agent_info": {"model_info": {"name": role}},
            "verifier_result": {"rewards": {"reward": reward}},
        }))
        entries.append({
            "role": role,
            "source": f"s3://vishvkrit/{role}",
            "directory": role,
            "downloaded_files": ["result.json"],
        })
    for index, model in ((1, "gpt-5.6-sol"), (2, "claude-sonnet"), (3, "gpt-5.5")):
        role = f"agent_{index}"
        trace = traces / role
        _write(trace / "result.json", json.dumps({
            "task_name": "harbor/abc123-task",
            "agent_info": {"model_info": {"name": model}},
            "verifier_result": {"rewards": {"reward": 0.2 + index / 10}},
        }))
        _write(trace / "verifier" / "result.json", json.dumps({
            "rubric_scores": [{"name": "visual_match", "weight": 5, "passed": passed}]
        }))
        entries.append({
            "role": role,
            "source": f"s3://vishvkrit/{role}",
            "directory": role,
            "downloaded_files": ["result.json", "verifier/result.json"],
        })
    _write(traces / "manifest.json", json.dumps({
        "declared_roles": [entry["role"] for entry in entries],
        "traces": entries,
    }))
    return traces


def _static_verdict(task_name: str, prompt_clarity: int) -> dict[str, object]:
    return {
        "task_name": task_name,
        "prompt_clarity": prompt_clarity,
        "is_agentic": "yes",
        "prompt_quality_rationale": "The objective has one unresolved ambiguity.",
        "problematic_rubrics": "[]",
        "rubric_quality_rationale": "The rubric is evaluable.",
        "problematic_tests": "[]",
        "test_quality_rationale": "The test is coherent.",
        "criteria_completeness": 5,
        "uncovered_requirements": "",
        "has_redundancies": "no",
        "score_distribution_reasonable": "yes",
        "coverage_and_balance_rationale": "Coverage is complete.",
        "is_self_contained": "yes",
        "input_adequacy": 5,
        "environment_adequacy": 5,
        "missing_data": "",
        "missing_tools": "",
        "task_adequacy_rationale": "The task can be completed.",
        "error": "",
    }


def _write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


if __name__ == "__main__":
    unittest.main()

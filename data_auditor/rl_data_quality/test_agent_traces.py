from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from .agent_traces import normalize_trace_bundle, stage_trace_metadata


class VishvkritTraceAdapterTest(unittest.TestCase):
    def setUp(self) -> None:
        self.task = {
            "task_id": "abc123-task",
            "task_name": "harbor/abc123-task",
            "rubrics": [
                {"number": 1, "name": "visual_match", "predicate": "Does it match?", "points": 5},
                {"number": 2, "name": "missing_audio", "predicate": "Is audio missing?", "points": -10},
                {"number": 3, "name": "timing", "predicate": "Is timing correct?", "points": 4},
            ],
        }

    def test_supports_observed_breakdown_shapes_and_excludes_oracle_from_rollouts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            entries = []
            self._write_trace(root, entries, "oracle", 1, "oracle", {
                "rubric_scores": [{"name": "visual_match", "weight": 5, "passed": True}]
            })
            self._write_trace(root, entries, "nop", 0, "nop", {
                "rubric_scores": [{"name": "visual_match", "weight": 5, "passed": False}]
            })
            self._write_trace(root, entries, "agent_1", 0.3, "gpt-5.6-sol", {
                "rubric_scores": [
                    {"name": "visual_match", "weight": 5, "passed": False, "reasons": ["not visible"]},
                    {"name": "missing_audio", "weight": -10, "passed": False},
                    {"name": "timing", "weight": 4, "passed": True},
                ]
            })
            self._write_trace(root, entries, "agent_2", 0.4, "claude-sonnet", {
                "rubric": {"details": [
                    {"name": "visual_match", "weight": 5, "passed": False},
                    {"name": "missing_audio", "weight": -10, "passed": True},
                    {"name": "timing", "weight": 4, "passed": True},
                ]}
            })
            self._write_trace(root, entries, "agent_3", 0.35, "gpt-5.5", {
                "rubric_scores": [
                    {"name": "visual_match", "weight": 5, "passed": False},
                    {"name": "missing_audio", "weight": -10, "passed": False},
                    {"name": "timing", "weight": 4, "passed": True},
                ]
            })
            (root / "manifest.json").write_text(json.dumps({
                "declared_roles": [entry["role"] for entry in entries],
                "traces": entries,
            }), encoding="utf-8")

            normalized = normalize_trace_bundle(self.task, root)

            self.assertEqual(normalized["status"], "complete")
            self.assertEqual(
                [row["role"] for row in normalized["rollout_rows"]],
                ["agent_1", "agent_2", "agent_3"],
            )
            self.assertEqual(normalized["common_criteria"], ["1", "2", "3"])
            self.assertEqual(normalized["rollout_rows"][0]["per_criterion"], {"1": 0.0, "2": 1.0, "3": 1.0})
            self.assertEqual(normalized["rollout_rows"][1]["per_criterion"]["2"], 0.0)
            self.assertEqual(normalized["oracle"]["reward"], 1.0)
            self.assertEqual(normalized["coverage"]["status"], "complete")

    def test_missing_expected_criteria_is_partial_and_descriptive(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            entries = []
            self._write_trace(root, entries, "oracle", 1.0, "oracle", None)
            self._write_trace(root, entries, "nop", 0.0, "nop", None)
            for index in range(1, 4):
                self._write_trace(root, entries, f"agent_{index}", 0.2, "gpt", {
                    "rubric_scores": [{"name": "visual_match", "weight": 5, "passed": False}]
                })
            (root / "manifest.json").write_text(json.dumps({
                "declared_roles": [entry["role"] for entry in entries],
                "traces": entries,
            }), encoding="utf-8")

            normalized = normalize_trace_bundle(self.task, root)

            self.assertEqual(normalized["status"], "partial")
            self.assertEqual(normalized["coverage"]["missing_common_criteria"], ["2", "3"])
            self.assertTrue(any("1/3" in item for item in normalized["diagnostics"]))

    def test_supports_nested_rubrics_and_json_prefix_per_criterion(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            entries = []
            self._write_trace(root, entries, "agent_1", 0.5, "gpt-5.6-sol", {
                "artifact_judge": {"rubrics": {
                    "visual_match": {"passed": True, "weight": 5, "evidence": "visible"},
                    "missing_audio": {"passed": False, "weight": -10},
                    "timing": {"passed": False, "weight": 4},
                }}
            })
            stdout = root / "agent_1" / "verifier" / "test-stdout.txt"
            stdout.write_text('{"per_criterion":{"visual_match":"5/5","timing":"0/4"}}\n0.5\n', encoding="utf-8")
            (root / "manifest.json").write_text(json.dumps({"traces": entries}), encoding="utf-8")

            normalized = normalize_trace_bundle(self.task, root)

            self.assertEqual(normalized["rollout_rows"][0]["per_criterion"], {"1": 1.0, "2": 1.0, "3": 0.0})
            evidence = normalized["criterion_evidence"]["1"]["trials"][0]["evidence"]
            self.assertIn("evidence", evidence)

    def test_missing_breakdown_makes_zero_pass_analysis_partial(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            entries = []
            self._write_trace(root, entries, "agent_1", 0.2, "gpt", None)
            self._write_trace(root, entries, "agent_2", 0.3, "gpt", {
                "rubric_scores": [{"name": "visual_match", "weight": 5, "passed": False}]
            })
            (root / "manifest.json").write_text(json.dumps({"traces": entries}), encoding="utf-8")

            normalized = normalize_trace_bundle(self.task, root)

            self.assertEqual(normalized["status"], "partial")
            self.assertEqual(normalized["common_criteria"], [])
            self.assertTrue(all(not row["per_criterion"] for row in normalized["rollout_rows"]))
            self.assertTrue(any("agent_1" in item for item in normalized["diagnostics"]))
            self.assertTrue(any("at least 3" in item for item in normalized["diagnostics"]))

    def test_missing_agent_reward_disables_zero_pass_input_and_marks_partial(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            entries = []
            self._write_trace(root, entries, "oracle", 1.0, "oracle", {
                "rubric_scores": [{"name": "visual_match", "weight": 5, "passed": True}]
            })
            self._write_trace(root, entries, "nop", 0.0, "nop", {
                "rubric_scores": [{"name": "visual_match", "weight": 5, "passed": False}]
            })
            self._write_trace(root, entries, "agent_1", 0.2, "gpt", {
                "rubric_scores": [{"name": "visual_match", "weight": 5, "passed": False}]
            })
            self._write_trace(root, entries, "agent_2", None, "gpt", {
                "rubric_scores": [{"name": "visual_match", "weight": 5, "passed": False}]
            })
            (root / "manifest.json").write_text(json.dumps({"traces": entries}), encoding="utf-8")

            normalized = normalize_trace_bundle(self.task, root)

            self.assertEqual(normalized["status"], "partial")
            self.assertEqual(normalized["common_criteria"], ["1"])
            self.assertTrue(all(not row["per_criterion"] for row in normalized["rollout_rows"]))
            self.assertTrue(any("agent_2" in item and "reward" in item for item in normalized["diagnostics"]))

    def test_rejects_a_trace_with_a_different_task_identity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            entries = []
            self._write_trace(root, entries, "agent_1", 0.4, "gpt", {
                "rubric_scores": [{"name": "visual_match", "weight": 5, "passed": False}]
            })
            result_path = root / "agent_1" / "result.json"
            result = json.loads(result_path.read_text(encoding="utf-8"))
            result["task_name"] = "harbor/a-different-task"
            result_path.write_text(json.dumps(result), encoding="utf-8")
            (root / "manifest.json").write_text(json.dumps({"traces": entries}), encoding="utf-8")

            normalized = normalize_trace_bundle(self.task, root)

            agent = normalized["agents"][0]
            self.assertFalse(agent["identity_valid"])
            self.assertIsNone(agent["reward"])
            self.assertFalse(agent["breakdown_supported"])
            self.assertTrue(any("identity mismatch" in item for item in agent["diagnostics"]))

    def test_missing_legacy_task_identity_is_only_a_warning(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            entries = []
            self._write_trace(root, entries, "agent_1", 0.4, "gpt", {
                "rubric_scores": [{"name": "visual_match", "weight": 5, "passed": False}]
            })
            result_path = root / "agent_1" / "result.json"
            result = json.loads(result_path.read_text(encoding="utf-8"))
            result.pop("task_name")
            result_path.write_text(json.dumps(result), encoding="utf-8")
            (root / "manifest.json").write_text(json.dumps({"traces": entries}), encoding="utf-8")

            normalized = normalize_trace_bundle(self.task, root)

            agent = normalized["agents"][0]
            self.assertTrue(agent["identity_valid"])
            self.assertEqual(agent["reward"], 0.4)
            self.assertTrue(any("could not be validated" in item for item in agent["diagnostics"]))

    def test_overall_reward_uses_only_root_result_or_reward_text(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            entries = []
            self._write_trace(root, entries, "agent_1", None, "gpt", {
                "score": 0.99,
                "rubric_scores": [{"name": "visual_match", "weight": 5, "passed": False}],
            })
            (root / "manifest.json").write_text(json.dumps({"traces": entries}), encoding="utf-8")

            normalized = normalize_trace_bundle(self.task, root)
            self.assertIsNone(normalized["agents"][0]["reward"])

            (root / "agent_1" / "verifier" / "reward.txt").write_text("0.42\n", encoding="utf-8")
            normalized = normalize_trace_bundle(self.task, root)
            self.assertEqual(normalized["agents"][0]["reward"], 0.42)

    def test_disagreeing_final_reward_sources_make_reward_unavailable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            entries = []
            self._write_trace(root, entries, "agent_1", 0.4, "gpt", {
                "rubric_scores": [{"name": "visual_match", "weight": 5, "passed": False}]
            })
            (root / "agent_1" / "verifier" / "reward.txt").write_text("0.8\n", encoding="utf-8")
            (root / "manifest.json").write_text(json.dumps({"traces": entries}), encoding="utf-8")

            normalized = normalize_trace_bundle(self.task, root)

            agent = normalized["agents"][0]
            self.assertIsNone(agent["reward"])
            self.assertTrue(any("reward disagreement" in item.lower() for item in agent["diagnostics"]))

    def test_out_of_range_overall_reward_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            entries = []
            self._write_trace(root, entries, "agent_1", 1.2, "gpt", {
                "rubric_scores": [{"name": "visual_match", "weight": 5, "passed": False}]
            })
            (root / "manifest.json").write_text(json.dumps({"traces": entries}), encoding="utf-8")

            normalized = normalize_trace_bundle(self.task, root)

            agent = normalized["agents"][0]
            self.assertIsNone(agent["reward"])
            self.assertTrue(any("out-of-range" in item for item in agent["diagnostics"]))

    def test_stages_only_manifest_declared_allowlisted_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            traces = root / "traces"
            _write = lambda path, text: (path.parent.mkdir(parents=True, exist_ok=True), path.write_text(text, encoding="utf-8"))
            _write(traces / "agent_1" / "result.json", "{}")
            _write(traces / "agent_1" / "verifier" / "result.json", '{"rubric_scores": []}')
            _write(traces / "agent_1" / "output" / "artifact.txt", "do not copy")
            _write(traces / "manifest.json", json.dumps({
                "declared_roles": ["oracle", "nop", "agent_1", "agent_2", "agent_3"],
                "traces": [{
                    "role": "agent_1",
                    "directory": "agent_1",
                    "downloaded_files": ["result.json", "verifier/result.json", "output/artifact.txt"],
                }],
            }))

            diagnostics = stage_trace_metadata(traces, root / "staged")

            self.assertEqual(diagnostics, [])
            self.assertTrue((root / "staged" / "agent_1" / "result.json").is_file())
            self.assertTrue((root / "staged" / "agent_1" / "verifier" / "result.json").is_file())
            self.assertFalse((root / "staged" / "agent_1" / "output").exists())
            staged_manifest = json.loads((root / "staged" / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(
                staged_manifest["declared_roles"],
                ["oracle", "nop", "agent_1", "agent_2", "agent_3"],
            )

    def _write_trace(self, root, entries, role, reward, model, detail) -> None:
        trace = root / role
        (trace / "verifier").mkdir(parents=True)
        (trace / "result.json").write_text(json.dumps({
            "task_name": self.task["task_name"],
            "agent_info": {"model_info": {"name": model}},
            "verifier_result": {"rewards": {"reward": reward}},
        }), encoding="utf-8")
        downloaded = ["result.json"]
        if detail is not None:
            (trace / "verifier" / "result.json").write_text(json.dumps(detail), encoding="utf-8")
            downloaded.append("verifier/result.json")
        entries.append({
            "role": role,
            "source": f"s3://vishvkrit/{role}",
            "directory": role,
            "downloaded_files": downloaded,
        })


if __name__ == "__main__":
    unittest.main()

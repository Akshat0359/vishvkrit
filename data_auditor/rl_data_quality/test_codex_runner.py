from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from .codex_runner import CodexReviewError, _command_error_details, run_codex_json


class CodexRunnerTest(unittest.TestCase):
    def test_uses_global_approval_flag_and_isolated_shell_environment(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            schema = root / "schema.json"
            schema.write_text('{"type":"object"}\n', encoding="utf-8")
            captured: list[str] = []

            def fake_run(command, **kwargs):
                captured.extend(command)
                output_path = Path(command[command.index("--output-last-message") + 1])
                output_path.write_text(json.dumps({"ok": True}), encoding="utf-8")
                return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

            with mock.patch("review_checks.rl_data_quality.codex_runner.shutil.which", return_value="/usr/bin/codx"), mock.patch(
                "review_checks.rl_data_quality.codex_runner.subprocess.run", side_effect=fake_run
            ):
                result = run_codex_json(
                    "Review this task.",
                    workspace=root,
                    schema_path=schema,
                    env={"PATH": "/usr/bin"},
                )

            self.assertEqual(result, {"ok": True})
            self.assertEqual(captured[:4], ["/usr/bin/codx", "--ask-for-approval", "never", "exec"])
            self.assertIn("--ignore-user-config", captured)
            self.assertEqual(captured[captured.index("--model") + 1], "gpt-5.6-sol")
            self.assertIn('shell_environment_policy.inherit="core"', captured)
            self.assertIn("mcp_servers={}", captured)

    def test_process_start_failure_is_reportable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            schema = root / "schema.json"
            schema.write_text('{"type":"object"}\n', encoding="utf-8")
            with mock.patch("review_checks.rl_data_quality.codex_runner.shutil.which", return_value="/missing/codx"), mock.patch(
                "review_checks.rl_data_quality.codex_runner.subprocess.run",
                side_effect=OSError("not executable"),
            ):
                with self.assertRaisesRegex(CodexReviewError, "could not start: not executable"):
                    run_codex_json(
                        "Review this task.",
                        workspace=root,
                        schema_path=schema,
                        env={"PATH": "/usr/bin"},
                    )

    def test_command_error_details_keeps_structured_error_message(self) -> None:
        details = _command_error_details(
            'user\nlarge echoed prompt\nERROR: {\n  "code": "invalid_json_schema",\n'
            '  "message": "schema root must be an object"\n}\n'
        )

        self.assertIn("invalid_json_schema", details)
        self.assertIn("schema root must be an object", details)
        self.assertNotIn("large echoed prompt", details)


if __name__ == "__main__":
    unittest.main()

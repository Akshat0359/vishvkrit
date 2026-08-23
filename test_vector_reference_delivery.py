from __future__ import annotations

import ast
import asyncio
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from test_inkscape_vector_pipeline import TASK_ROOT, custom_gates


TEMPLATE_DIR = TASK_ROOT


def load_viewer_launcher():
    server_path = (
        TEMPLATE_DIR / "environment" / "computer-mcp" / "server.py"
    )
    tree = ast.parse(server_path.read_text())
    launcher = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "launch_reference_viewer"
    )
    namespace = {
        "REFERENCE_LOGO_PATH": Path("/root-only/input.png"),
        "REFERENCE_VIEWER_TITLE": "Reference Image",
        "REFERENCE_VIEWER_USER": "referenceviewer",
        "REFERENCE_VIEWER_HOME": Path("/var/lib/reference-viewer"),
        "DISPLAY": ":1",
        "subprocess": subprocess,
        "time": SimpleNamespace(sleep=lambda _seconds: None),
    }
    exec(
        compile(
            ast.Module(body=[launcher], type_ignores=[]),
            filename=str(server_path),
            mode="exec",
        ),
        namespace,
    )
    return namespace


class FakeProcess:
    def __init__(self, *, live: bool = True):
        self.live = live
        self.terminated = False

    def poll(self):
        return None if self.live else 1

    def terminate(self):
        self.terminated = True
        self.live = False

    def wait(self, timeout=None):
        return 0

    def kill(self):
        self.live = False


class PipelineTemplateTests(unittest.TestCase):
    def test_reference_is_split_between_gui_sidecar_and_verifier_only_tests(self):
        gui_reference = (
            TEMPLATE_DIR / "environment" / "resources" / "data" / "input.png"
        )
        verifier_reference = TEMPLATE_DIR / "tests" / "reference" / "input.png"

        self.assertTrue(gui_reference.is_file())
        self.assertTrue(verifier_reference.is_file())
        self.assertEqual(gui_reference.read_bytes(), verifier_reference.read_bytes())

        reference_copies = {
            path.relative_to(TEMPLATE_DIR).as_posix()
            for path in TEMPLATE_DIR.rglob("*")
            if path.is_file() and path.read_bytes() == gui_reference.read_bytes()
        }
        self.assertEqual(
            reference_copies,
            {
                "environment/resources/data/input.png",
                "tests/reference/input.png",
            },
        )

    def test_solver_image_does_not_contain_or_mount_the_reference(self):
        main_dockerfile = (
            TEMPLATE_DIR / "environment" / "main.Dockerfile"
        ).read_text()
        compose = (
            TEMPLATE_DIR / "environment" / "docker-compose.yaml"
        ).read_text()
        main_service = compose.split("\n  computer-mcp:", 1)[0]

        for forbidden in ("resources/data", "/reference-data", "input.png"):
            self.assertNotIn(forbidden, main_dockerfile)
        self.assertNotIn("resources/data", main_service)
        self.assertNotIn("mcp-screenshots", main_service)

    def test_verifier_stages_and_removes_reference_only_after_agent_phase(self):
        test_script = (TEMPLATE_DIR / "tests" / "test.sh").read_text()

        self.assertIn(
            "cp /tests/reference/input.png /workspace/input.png",
            test_script,
        )
        self.assertIn("trap 'rm -f /workspace/input.png' EXIT", test_script)
        self.assertNotIn("/reference-data", test_script)
        self.assertNotIn("/tmp/mcp-screenshots", test_script)

    def test_gui_reference_is_viewer_only_and_inkscape_runs_unprivileged(self):
        computer_dockerfile = (
            TEMPLATE_DIR / "environment" / "computer-mcp.Dockerfile"
        ).read_text()
        image_setup = (
            TEMPLATE_DIR / "environment" / "computer-mcp" / "image-setup.sh"
        ).read_text()
        server = (
            TEMPLATE_DIR / "environment" / "computer-mcp" / "server.py"
        ).read_text()

        self.assertIn("referenceviewer", image_setup)
        self.assertIn("0550 /var/lib/reference-viewer", image_setup)
        self.assertIn("root:referenceviewer", computer_dockerfile)
        self.assertIn("chmod 750", computer_dockerfile)
        self.assertIn("chmod 640", computer_dockerfile)
        self.assertIn('"runuser"', server)
        self.assertIn("REFERENCE_VIEWER_USER", server)
        self.assertIn("REFERENCE_VIEWER_HOME", server)
        self.assertIn("INKSCAPE_USER", server)

    def test_transient_screenshot_is_private_and_removed(self):
        server = (
            TEMPLATE_DIR / "environment" / "computer-mcp" / "server.py"
        ).read_text()
        screenshot_function = server.split("def screenshot_bytes()", 1)[1].split(
            "\ndef public_workspace_files()", 1
        )[0]

        self.assertIn(
            'SCREENSHOT_RUNTIME_DIR = Path("/root/.computer-private")',
            server,
        )
        self.assertIn(
            "SCREENSHOT_RUNTIME_DIR.mkdir(parents=True, exist_ok=True, mode=0o700)",
            screenshot_function,
        )
        self.assertIn(
            "SCREENSHOT_RUNTIME_DIR.chmod(0o700)",
            screenshot_function,
        )
        self.assertIn(
            "SCREENSHOT_PATH.chmod(0o600)",
            screenshot_function,
        )
        self.assertIn(
            "SCREENSHOT_PATH.unlink(missing_ok=True)",
            screenshot_function,
        )

    def test_reference_viewer_startup_is_supervised(self):
        server = (
            TEMPLATE_DIR / "environment" / "computer-mcp" / "server.py"
        ).read_text()
        bootstrap = server.split("def bootstrap_desktop()", 1)[1].split(
            "\ndef screenshot_bytes()", 1
        )[0]

        for required in (
            'REFERENCE_VIEWER_TITLE = "Reference Image"',
            "for _ in range(3):",
            "except OSError:",
            "process.poll()",
            "Reference Image viewer did not become visible after 3 attempts",
            "Reference Image viewer disappeared during desktop setup",
        ):
            self.assertIn(required, server)
        self.assertLess(
            bootstrap.index("close_startup_windows()"),
            bootstrap.index("launch_reference_viewer()"),
        )

    def test_reference_viewer_retries_process_creation_errors(self):
        namespace = load_viewer_launcher()
        process = FakeProcess()
        attempts = 0

        def start_background(_command, **_kwargs):
            nonlocal attempts
            attempts += 1
            if attempts < 3:
                raise OSError("transient process creation failure")
            return process

        namespace["start_background"] = start_background
        namespace["wait_for_window_title"] = (
            lambda _title, timeout: ["visible-window"]
        )

        launched_process, window = namespace["launch_reference_viewer"]()

        self.assertIs(launched_process, process)
        self.assertEqual(window, "visible-window")
        self.assertEqual(attempts, 3)

    def test_reference_viewer_requires_live_process_and_visible_window(self):
        namespace = load_viewer_launcher()
        dead_processes = [FakeProcess(live=False) for _ in range(3)]
        namespace["start_background"] = (
            lambda _command, **_kwargs: dead_processes.pop(0)
        )
        namespace["wait_for_window_title"] = (
            lambda _title, timeout: ["stale-window"]
        )

        with self.assertRaisesRegex(
            RuntimeError,
            "Reference Image viewer did not become visible after 3 attempts",
        ):
            namespace["launch_reference_viewer"]()

        namespace = load_viewer_launcher()
        invisible_processes = [FakeProcess() for _ in range(3)]
        launched = []

        def start_invisible(_command, **_kwargs):
            process = invisible_processes.pop(0)
            launched.append(process)
            return process

        namespace["start_background"] = start_invisible
        namespace["wait_for_window_title"] = lambda _title, timeout: []

        with self.assertRaisesRegex(
            RuntimeError,
            "Reference Image viewer did not become visible after 3 attempts",
        ):
            namespace["launch_reference_viewer"]()
        self.assertTrue(all(process.terminated for process in launched))

    def test_reference_viewer_uses_private_unwritable_working_directory(self):
        namespace = load_viewer_launcher()
        process = FakeProcess()
        launch = {}

        def start_background(command, **kwargs):
            launch["command"] = command
            launch["kwargs"] = kwargs
            return process

        namespace["start_background"] = start_background
        namespace["wait_for_window_title"] = (
            lambda _title, timeout: ["visible-window"]
        )

        namespace["launch_reference_viewer"]()

        self.assertEqual(
            launch["kwargs"]["cwd"],
            Path("/var/lib/reference-viewer"),
        )
        self.assertEqual(
            launch["command"][:4],
            ["runuser", "-u", "referenceviewer", "--"],
        )


class ScopeGateTests(unittest.TestCase):
    def run_gate(self, task_dir: Path) -> tuple[bool, str | None]:
        return asyncio.run(
            custom_gates.validate_vector_task_scope(
                SimpleNamespace(task_dir=task_dir, logger=None),
                {},
            )
        )

    def test_example_task_passes_scope_gate(self):
        self.assertEqual(self.run_gate(TEMPLATE_DIR), (True, None))

    def test_gate_rejects_reference_copy_in_task_root_data(self):
        with tempfile.TemporaryDirectory() as temporary:
            task_dir = Path(temporary) / "generated-task"
            shutil.copytree(TEMPLATE_DIR, task_dir)
            root_reference = task_dir / "data" / "input.png"
            root_reference.parent.mkdir()
            shutil.copy2(
                task_dir / "environment" / "resources" / "data" / "input.png",
                root_reference,
            )

            ok, message = self.run_gate(task_dir)

        self.assertFalse(ok)
        self.assertIn("solver-visible reference copy", message or "")

    def test_gate_rejects_unsynchronized_verifier_reference(self):
        with tempfile.TemporaryDirectory() as temporary:
            task_dir = Path(temporary) / "generated-task"
            shutil.copytree(TEMPLATE_DIR, task_dir)
            verifier_reference = task_dir / "tests" / "reference" / "input.png"
            verifier_reference.write_bytes(verifier_reference.read_bytes() + b"changed")

            ok, message = self.run_gate(task_dir)

        self.assertFalse(ok)
        self.assertIn("must be byte-identical", message or "")


if __name__ == "__main__":
    unittest.main()

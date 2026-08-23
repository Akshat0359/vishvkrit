from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any


DEFAULT_MODEL = "gpt-5.6-sol"
DEFAULT_REASONING = "xhigh"
DEFAULT_TIMEOUT_SEC = 1200


class CodexReviewError(RuntimeError):
    pass


def run_codex_json(
    prompt: str,
    *,
    workspace: str | Path,
    schema_path: str | Path,
    env: dict[str, str] | None = None,
    timeout_sec: int | None = None,
) -> Any:
    run_env = dict(os.environ if env is None else env)
    executable = run_env.get("VISHVAKRIT_REVIEW_CODEX_BIN") or shutil.which("codx", path=run_env.get("PATH"))
    executable = executable or shutil.which("codex", path=run_env.get("PATH"))
    if not executable:
        raise CodexReviewError("codx/codex CLI was not found on PATH")

    model = run_env.get("VISHVAKRIT_REVIEW_CODEX_MODEL", DEFAULT_MODEL)
    reasoning = run_env.get("VISHVAKRIT_REVIEW_CODEX_REASONING", DEFAULT_REASONING)
    if reasoning != DEFAULT_REASONING:
        raise CodexReviewError(
            f"VISHVAKRIT_REVIEW_CODEX_REASONING must remain {DEFAULT_REASONING!r} for this command"
        )
    timeout = _timeout(run_env, timeout_sec)
    workspace_path = Path(workspace).resolve()
    schema = Path(schema_path).resolve()
    if not workspace_path.is_dir():
        raise CodexReviewError(f"Codex review workspace does not exist: {workspace_path}")
    if not schema.is_file():
        raise CodexReviewError(f"Codex output schema does not exist: {schema}")

    with tempfile.TemporaryDirectory(prefix="vishvkrit-review-codex-") as tmp:
        output_path = Path(tmp) / "last-message.json"
        command = [
            executable,
            "--ask-for-approval",
            "never",
            "exec",
            "--ephemeral",
            "--skip-git-repo-check",
            "--ignore-user-config",
            "--ignore-rules",
            "--sandbox",
            "read-only",
            "--cd",
            str(workspace_path),
            "--model",
            model,
            "-c",
            f'model_reasoning_effort="{reasoning}"',
            "-c",
            'shell_environment_policy.inherit="core"',
            "-c",
            "mcp_servers={}",
            "--output-schema",
            str(schema),
            "--output-last-message",
            str(output_path),
            "-",
        ]
        try:
            result = subprocess.run(
                command,
                cwd=workspace_path,
                env=run_env,
                input=prompt,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise CodexReviewError(f"Codex review timed out after {exc.timeout} seconds") from exc
        except OSError as exc:
            raise CodexReviewError(f"Codex review process could not start: {exc}") from exc
        if result.returncode != 0:
            details = _command_error_details(result.stderr or result.stdout or "")
            raise CodexReviewError(
                f"codx/codex exited {result.returncode}" + (f": {details}" if details else "")
            )
        content = ""
        if output_path.is_file():
            content = output_path.read_text(encoding="utf-8", errors="replace")
        if not content.strip():
            content = result.stdout
        try:
            return json.loads(_strip_fence(content))
        except json.JSONDecodeError as exc:
            raise CodexReviewError("Codex returned output that was not valid JSON") from exc


def model_metadata(env: dict[str, str] | None = None) -> dict[str, str]:
    run_env = os.environ if env is None else env
    return {
        "model": run_env.get("VISHVAKRIT_REVIEW_CODEX_MODEL", DEFAULT_MODEL),
        "reasoning": run_env.get("VISHVAKRIT_REVIEW_CODEX_REASONING", DEFAULT_REASONING),
    }


def _timeout(env: dict[str, str], explicit: int | None) -> int:
    if explicit is not None:
        return max(60, min(int(explicit), 3600))
    raw = env.get("VISHVAKRIT_REVIEW_CODEX_TIMEOUT_SEC")
    try:
        value = int(raw) if raw else DEFAULT_TIMEOUT_SEC
    except ValueError:
        value = DEFAULT_TIMEOUT_SEC
    return max(60, min(value, 3600))


def _strip_fence(content: str) -> str:
    stripped = content.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        return "\n".join(lines).strip()
    return stripped


def _command_error_details(content: str) -> str:
    text = content.strip()
    if not text:
        return ""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    errors = [
        line
        for line in lines
        if (
            "error" in line.lower()
            or "fatal" in line.lower()
            or "timed out" in line.lower()
            or '"message"' in line.lower()
            or '"code"' in line.lower()
        )
    ]
    selected = errors[-8:] if errors else lines[-20:]
    return "\n".join(selected)[-4000:]

from __future__ import annotations

from pathlib import Path

from .gates import CheckContext, build_gates
from .models import Report
from .scanner import scan_task
from .task_detect import detect_task_type


def run_check(
    task_dir: str | Path,
    *,
    llm: bool = True,
    check_traces: bool = False,
    pr_context: dict | None = None,
    trace_dir: str | Path | None = None,
) -> Report:
    scan = scan_task(task_dir)
    detected_type = detect_task_type(scan)
    repo_root = _find_git_root(scan.root)
    context = CheckContext(
        scan=scan,
        detected_type=detected_type,
        policy="vishvkrit",
        llm_enabled=llm,
        traces_enabled=check_traces,
        repo_root=repo_root,
        pr_context=pr_context,
        trace_dir=Path(trace_dir).resolve() if trace_dir else None,
    )
    report = Report(
        task_dir=scan.root,
        task_id=scan.root.name,
        detected_type=detected_type,
        policy="vishvkrit",
    )
    for gate in build_gates(context):
        report.checks.extend(gate.check(context).values())
    return report


def _find_git_root(path: Path) -> Path | None:
    current = path.resolve()
    for candidate in (current, *current.parents):
        if (candidate / ".git").exists():
            return candidate
    return None

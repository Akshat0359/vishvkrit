from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .reports import markdown, write_comment, write_json, write_markdown
from .runner import run_check


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="vishvkrit_format_checker")
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("check", help="check a Vishvkrit task directory")
    check.add_argument("task_dir")
    check.add_argument("--json", dest="json_path")
    check.add_argument("--markdown", dest="markdown_path")
    check.add_argument("--comment", dest="comment_path")
    check.add_argument("--no-llm", action="store_true", help="disable required LLM fuzzy checks")
    check.add_argument("--check-traces", action="store_true", help="enable trace URL and S3 bundle structure checks")
    check.add_argument("--pr-context-json", help="JSON file containing PR changed files and discussion")
    check.add_argument("--trace-dir", help="downloaded trace directory and manifests")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command != "check":
        raise AssertionError(args.command)
    pr_context = None
    if args.pr_context_json:
        pr_context = json.loads(Path(args.pr_context_json).read_text(encoding="utf-8"))
        if not isinstance(pr_context, dict):
            raise SystemExit("--pr-context-json must contain a JSON object")

    report = run_check(
        args.task_dir,
        llm=not args.no_llm,
        check_traces=args.check_traces,
        pr_context=pr_context,
        trace_dir=args.trace_dir,
    )
    if args.json_path:
        write_json(report, args.json_path)
    if args.markdown_path:
        write_markdown(report, args.markdown_path)
    if args.comment_path:
        write_comment(report, args.comment_path)
    if not args.json_path and not args.markdown_path and not args.comment_path:
        sys.stdout.write(markdown(report))
    return 1 if report.has_failures else 0

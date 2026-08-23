from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .review import FULL_MODE, POST_ROLLOUT_MODE, PRE_ROLLOUT_MODE, run_review


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="vishvkrit_rl_data_quality_review")
    sub = parser.add_subparsers(dest="command", required=True)
    review = sub.add_parser("review", help="run the advisory Vishvkrit data-quality review")
    review.add_argument("task_dir")
    review.add_argument("--trace-dir")
    modes = review.add_mutually_exclusive_group()
    modes.add_argument(
        "--pre-rollout",
        action="store_true",
        help="run only the static pre-rollout audit",
    )
    modes.add_argument(
        "--post-rollout",
        action="store_true",
        help="run only trace statistics and post-rollout RCA",
    )
    review.add_argument("--materials-sha", default="unknown")
    review.add_argument("--pr-head-sha", default="unknown")
    review.add_argument("--ephemeral-source-root", help=argparse.SUPPRESS)
    review.add_argument("--output", required=True)
    review.add_argument("--comment")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command != "review":
        raise AssertionError(args.command)
    mode = (
        PRE_ROLLOUT_MODE
        if args.pre_rollout
        else POST_ROLLOUT_MODE
        if args.post_rollout
        else FULL_MODE
    )
    output_path = Path(args.output)
    try:
        result = run_review(
            args.task_dir,
            trace_dir=args.trace_dir,
            mode=mode,
            materials_sha=args.materials_sha,
            pr_head_sha=args.pr_head_sha,
            ephemeral_source_root=args.ephemeral_source_root,
        )
    except Exception as exc:  # noqa: BLE001 - emit a machine-readable terminal failure
        result = {
            "status": "error",
            "advisory": True,
            "mode": mode,
            "pr_head_sha": args.pr_head_sha,
            "error": str(exc),
            "comment": (
                "## Vishvkrit Data Quality Review\n\n"
                "> Advisory reviewer guidance only.\n\n"
                f"The review could not be initialized: `{str(exc).replace(chr(10), ' ')}`"
            ),
        }
        exit_code = 1
    else:
        exit_code = 0
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.comment:
        comment_path = Path(args.comment)
        comment_path.parent.mkdir(parents=True, exist_ok=True)
        comment_path.write_text(str(result.get("comment") or ""), encoding="utf-8")
    if not args.comment:
        sys.stdout.write(str(result.get("comment") or "") + "\n")
    return exit_code

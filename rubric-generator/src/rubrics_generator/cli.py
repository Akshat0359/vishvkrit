from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from .io_utils import read_flat_yaml_scalar
from .models import RunConfig, TaskManifest
from .pipeline import run_pipeline
from .s3_materialize import materialize_explicit_s3_manifest


def openrouter_key(args: argparse.Namespace) -> str:
    if getattr(args, "openrouter_key_file", None):
        return Path(args.openrouter_key_file).expanduser().read_text(
            encoding="utf-8"
        ).strip()
    if getattr(args, "credentials_yaml", None):
        return read_flat_yaml_scalar(
            Path(args.credentials_yaml).expanduser().resolve(),
            "openrouter_api_key",
        )
    value = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if value:
        return value
    raise SystemExit(
        "Provide --credentials-yaml, --openrouter-key-file, or OPENROUTER_API_KEY"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="videoediting-rubrics-generator-4",
        description=(
            "Generate at least 15 fair, oracle-safe, training-discriminative video-editing rubrics"
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate = subparsers.add_parser(
        "validate-manifest",
        help="Validate explicit oracle/training/holdout classifications",
    )
    validate.add_argument("--manifest", required=True)

    materialize = subparsers.add_parser(
        "materialize-s3",
        help="Download videos from an explicitly classified S3 manifest",
    )
    materialize.add_argument("--manifest", required=True)
    materialize.add_argument("--output-dir", required=True)
    materialize.add_argument("--credentials-yaml")

    run = subparsers.add_parser(
        "run",
        help="Run rubric generation, clean holdout evaluation, and discrimination gates",
    )
    run.add_argument("--manifest", required=True)
    run.add_argument("--config")
    run.add_argument("--output-dir", required=True)
    run.add_argument("--credentials-yaml")
    run.add_argument("--openrouter-key-file")
    run.add_argument(
        "--require-pass",
        action="store_true",
        help="Exit 2 when the final oracle/holdout thresholds do not pass",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "validate-manifest":
        manifest = TaskManifest.load(Path(args.manifest))
        print(
            json.dumps(
                {
                    "task_id": manifest.task_id,
                    "video_count": len(manifest.videos),
                    "roles": {
                        role: [video.video_id for video in manifest.by_role(role)]
                        for role in ("oracle", "training_solver", "holdout_solver")
                    },
                },
                indent=2,
            )
        )
        return 0

    if args.command == "materialize-s3":
        result = materialize_explicit_s3_manifest(
            Path(args.manifest),
            Path(args.output_dir),
            credentials_yaml=(
                Path(args.credentials_yaml) if args.credentials_yaml else None
            ),
        )
        print(result)
        return 0

    manifest = TaskManifest.load(Path(args.manifest))
    config = RunConfig.load(Path(args.config) if args.config else None)
    report = run_pipeline(
        manifest=manifest,
        config=config,
        output_dir=Path(args.output_dir),
        api_key=openrouter_key(args),
    )
    summary = report["summary"]
    print(json.dumps(summary, indent=2, sort_keys=True))
    if args.require_pass and not summary["overall_passed"]:
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())

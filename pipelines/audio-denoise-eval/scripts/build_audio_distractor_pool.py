#!/usr/bin/env python3
"""Copy a metadata-free audio pool for per-candidate distractor sampling."""

from __future__ import annotations

import argparse
import random
import secrets
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

from distractor_pool import discover_audio_pool  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source_root", type=Path)
    parser.add_argument("output_root", type=Path)
    parser.add_argument("--count", type=int, default=50)
    parser.add_argument("--seed")
    args = parser.parse_args()
    if args.count <= 0:
        raise SystemExit("--count must be positive")
    if args.output_root.exists():
        raise SystemExit(f"refusing to overwrite existing pool: {args.output_root}")
    files = discover_audio_pool(args.source_root)
    if len(files) < args.count:
        raise SystemExit(f"found {len(files)} audio files, need {args.count}")
    seed = args.seed or secrets.token_hex(16)
    chosen = random.Random(seed).sample(list(files), args.count)
    args.output_root.mkdir(parents=True)
    for index, source in enumerate(sorted(chosen, key=lambda path: path.as_posix().casefold()), 1):
        bundle = source.parent.parent.name
        destination = args.output_root / f"{index:02d}__{bundle}__{source.name}"
        shutil.copy2(source, destination)
    print(f"created={args.output_root}")
    print(f"audio_files={args.count}")
    print(f"seed={seed}")


if __name__ == "__main__":
    main()

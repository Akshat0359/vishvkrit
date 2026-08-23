#!/usr/bin/env bash
set -euo pipefail

mkdir -p /logs/verifier
pip install --quiet --disable-pip-version-check \
    httpx==0.28.1 \
    numpy==2.2.6 \
    soundfile==0.13.1
python3 /tests/test_outputs.py
chmod -R a+rwX /logs/verifier 2>/dev/null || true

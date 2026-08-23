#!/usr/bin/env bash
set -euo pipefail

mkdir -p /logs/verifier
python3 /tests/test_outputs.py
chmod -R a+rwX /logs/verifier 2>/dev/null || true

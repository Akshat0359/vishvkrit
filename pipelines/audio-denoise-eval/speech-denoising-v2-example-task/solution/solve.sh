#!/usr/bin/env bash
set -euo pipefail
mkdir -p /app/output
cp /solution/reference_clean.wav /app/output/denoised.wav
echo "oracle: copied clean reference to denoised.wav"

#!/usr/bin/env bash
set +e

mkdir -p /logs/verifier /logs/artifacts/output
rm -rf /logs/artifacts/judge
cp /tests/reference/input.png /workspace/input.png
trap 'rm -f /workspace/input.png' EXIT

python3 /tests/validators/validate.py \
    > /logs/verifier/validator.log \
    2> /logs/verifier/validator.stderr.log
status=$?
cat /logs/verifier/validator.stderr.log
cat /logs/verifier/validator.log

python3 /tests/harness/grade.py "$status"

exit 0

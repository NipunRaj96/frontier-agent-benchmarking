#!/usr/bin/env bash
mkdir -p /logs/verifier

RUNNER="/tests/run_tests.py"
if [ ! -f "$RUNNER" ]; then
    RUNNER="$(dirname "$0")/run_tests.py"
fi

python3 "$RUNNER"

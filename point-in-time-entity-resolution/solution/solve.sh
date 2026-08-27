#!/bin/bash
set -euo pipefail

# Harbor mounts solution/ at /solution/ and runs this script.
# Outputs are written to /app/output/ as specified in instruction.md.

python3 /solution/solve.py

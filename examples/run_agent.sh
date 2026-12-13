#!/usr/bin/env bash
# Run from the repository root after installing the simulator and policy client.
set -euo pipefail
python benchmarks/physvarbench/evaluate_policy.py --policy physguide \
  --case ale61-com-002-17e9680b --run-dir runs/beam "$@"

#!/usr/bin/env bash
# GPU smoke test for a new pod type: exercises every GPU-only path on
# Pythia-160M, then prints a pass/fail summary. ~4 min. Results stay in smoke/ (gitignored).
# Usage (on the pod, after setup.sh):  bash smoke/run.sh [--force]
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/pod_env.sh
python -m common.sweep smoke/configs/smoke.yaml "$@" || true
python -m common.sweep smoke/configs/nsys_smoke.yaml "$@" || true
python -m smoke.check

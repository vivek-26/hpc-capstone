#!/usr/bin/env bash
# E1 precision. Pod: 1x RTX 4090 (any PCIe link). ~35 min of GPU time (drift runs dominate).
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/pod_env.sh   # dataset, pod ID, calibration, threads (setup.sh must have run)
python -m common.sweep E1_precision/configs/memory_speed.yaml "$@"
python -m common.sweep E1_precision/configs/correctness.yaml "$@"
python -m common.sweep E1_precision/configs/drift.yaml "$@"
python -m common.sweep E1_precision/configs/profile.yaml "$@"        # evidence only (traces), not timing

#!/usr/bin/env bash
# E0 baseline. Pod: 1x RTX 4090 (any PCIe link). ~10 min of GPU time.
# Usage (on the pod, after `bash setup.sh && source /root/hpc_env.sh`):
#   bash E0_baseline/run.sh [extra sweep args, e.g. --dry-run]
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/pod_env.sh   # dataset, pod ID, calibration, threads (setup.sh must have run)
python -m common.sweep E0_baseline/configs/ladder.yaml "$@"
python -m common.sweep E0_baseline/configs/evidence.yaml "$@"

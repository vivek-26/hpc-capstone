#!/usr/bin/env bash
# E2 activation checkpointing. Pod: 1x RTX 4090 (any PCIe link). ~45-50 min of GPU time:
#   correctness ~3 min, sweep ~12 min, max-batch search ~15 min, profile ~2 min, nsys ~4 min,
#   validation ~12 min (two 1,500-step runs).
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/pod_env.sh   # dataset, pod ID, calibration, threads (setup.sh must have run)
python -m common.sweep E2_checkpointing/configs/correctness.yaml "$@"
python -m common.sweep E2_checkpointing/configs/sweep.yaml "$@"
python -m common.sweep E2_checkpointing/configs/maxbatch.yaml "$@"
python -m common.sweep E2_checkpointing/configs/profile.yaml "$@"     # evidence only (traces), not timing
python -m common.sweep E2_checkpointing/configs/nsys.yaml "$@"        # Nsight Systems timelines + stats CSVs
# Short-run validation (~12 min of GPU time): long runs of two sweep.yaml configs. Needs the
# sweep's none_mb1 / full_mb1 results for comparison; run once per pod type.
python -m common.sweep E2_checkpointing/configs/validation.yaml "$@"

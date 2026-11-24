#!/usr/bin/env bash
# E3 gradient accumulation. Pod: 1x RTX 4090 (any PCIe link). ~20-25 min of GPU time:
#   E2 open check ~1 min, correctness ~2 min, sweep ~12 min (2 of its 8 runs predicted OOM),
#   no-accumulation control ~4 min, profile ~2 min.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/pod_env.sh   # dataset, pod ID, calibration, threads (setup.sh must have run)
# E2's open check (E2 README): every2 @ mb 4 with expandable_segments -> E2 results/extra/
python -m common.sweep E2_checkpointing/configs/frag_check.yaml "$@"
python -m common.sweep E3_grad_accumulation/configs/correctness.yaml "$@"
python -m common.sweep E3_grad_accumulation/configs/sweep.yaml "$@"
python -m common.sweep E3_grad_accumulation/configs/noaccum.yaml "$@"   # same micro-batches, no accumulation
python -m common.sweep E3_grad_accumulation/configs/profile.yaml "$@"   # evidence only (traces), not timing

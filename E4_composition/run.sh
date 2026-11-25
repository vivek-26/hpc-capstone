#!/usr/bin/env bash
# E4 composition. Pod: 1x RTX 4090 (any PCIe link). Measured: ~31 min of run time
# (~50 min of pod time with setup, ~$0.75): bitsandbytes check ~10 s, correctness 5.4 min,
# pareto (no accumulation, 36 runs, 12 expected OOM) 6.5 min, throughput (global batch 24,
# 19 runs, 1 expected OOM) 15.0 min, maxbatch (3 searches + benchmarks) 3.3 min, profile 0.7 min.
# Every run uses expandable_segments (alloc_conf in each YAML, verified by the harness).
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/pod_env.sh   # dataset, pod ID, calibration, threads (setup.sh must have run)
if [[ " $* " != *" --dry-run "* ]]; then
  python scripts/check_bnb.py   # 8-bit AdamW has never run on a GPU here: fail in seconds, not mid-sweep
fi
python -m common.sweep E4_composition/configs/correctness.yaml "$@"
python -m common.sweep E4_composition/configs/pareto.yaml "$@"
python -m common.sweep E4_composition/configs/throughput.yaml "$@"
python -m common.sweep E4_composition/configs/maxbatch.yaml "$@"
python -m common.sweep E4_composition/configs/profile.yaml "$@"        # evidence only (traces), not timing

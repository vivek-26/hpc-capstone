#!/usr/bin/env bash
# E5 sharding + scaling study. Pod: 4x RTX 4090 (2x if 4x is out of stock), Secure Cloud, set up with
#   bash setup.sh --require multigpu,offload --min-ram-gb 45
# (rejects pods without PCIe Gen 4 x16 + >= 20 GB/s pinned H2D on every GPU, or with too little RAM
# for the offload runs: 1.4B offload pins ~23 GB of host RAM in total, plus ~3-5 GB per process).
# First multi-GPU session: also run `bash smoke/run.sh` once (FlashAttention, CPU starvation).
#
# Usage:  NPROCS="1 2 4" bash E5_sharding_scaling/run.sh      # on a 4-GPU pod: 104 runs, ~2-2.5 h
#         NPROCS="1 2" bash E5_sharding_scaling/run.sh        # on a 2-GPU pod: 74 runs, ~1.5 h
#         ... run.sh --dry-run                                # list every run, execute nothing
#         ... run.sh --only 'corr_*'                          # any common.sweep option is passed on
#
# Order: collective benchmark (+ NCCL transport log) -> correctness (doubles as the multi-GPU
# debug run) -> memory -> strong / weak scaling -> profiles -> nsys -> long-run validation.
# A sweep with a failed run does NOT stop the session (the multi-GPU paths are new on the GPU);
# failures are listed at the end and the exit code is 1. Sweeps are resumable: re-running skips
# finished runs.
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/pod_env.sh   # dataset, pod ID, calibration, threads (setup.sh must have run)
NPROCS="${NPROCS:-1 2}"
MAXP=$(echo "$NPROCS" | tr ' ' '\n' | sort -n | tail -1)
HW="hardware/${HPC_POD_TYPE:-local}/${RUNPOD_POD_ID:-local}"
DRY=0
for a in "$@"; do [[ "$a" == "--dry-run" ]] && DRY=1; done
FAILED=()

sweep() {  # sweep <yaml> [args...]: run one sweep, remember failures, never abort the session
  python -m common.sweep "$@" || FAILED+=("$*")
}

# Collective bandwidth on this pod (alpha-beta model), and which transport NCCL picked
# (NCCL_DEBUG=INFO; on 4090s P2P is usually unavailable, traffic goes via the host).
if [[ $DRY -eq 1 ]]; then
  echo "[E5] dry run: would capture nvidia-smi topo -m and run comm_bench for p in {$NPROCS} > 1"
else
  mkdir -p "$HW"
  nvidia-smi topo -m > "$HW/topo_session.txt" 2>&1
  for p in $NPROCS; do
    if [[ "$p" -gt 1 ]]; then
      NCCL_DEBUG=INFO torchrun --standalone --nproc_per_node "$p" -m common.comm_bench \
        --out "$HW/comm_p$p.json" > "$HW/comm_p$p.log" 2>&1 || FAILED+=("comm_bench p=$p")
      grep -E "via (P2P|SHM|NET)|Channel 00" "$HW/comm_p$p.log" | head -4 || true
    fi
  done
fi

sweep E5_sharding_scaling/configs/correctness.yaml --nproc "$MAXP" "$@"
for p in $NPROCS; do
  if [[ "$p" -gt 1 ]]; then
    sweep E5_sharding_scaling/configs/memory.yaml --nproc "$p" "$@"
  fi
  sweep E5_sharding_scaling/configs/scaling_strong.yaml --nproc "$p" "$@"
  sweep E5_sharding_scaling/configs/scaling_weak.yaml --nproc "$p" "$@"
done
sweep E5_sharding_scaling/configs/profile.yaml --nproc "$MAXP" "$@"
sweep E5_sharding_scaling/configs/nsys.yaml --nproc 2 "$@"        # Nsight Systems, DDP vs FSDP
sweep E5_sharding_scaling/configs/validation.yaml --nproc 2 "$@"  # ~5 min long run vs short runs

if [[ ${#FAILED[@]} -gt 0 ]]; then
  echo "[E5] finished with problems in ${#FAILED[@]} step(s):"
  printf '  - %s\n' "${FAILED[@]}"
  exit 1
fi
echo "[E5] finished: every sweep completed (expected OOMs count as completed)"

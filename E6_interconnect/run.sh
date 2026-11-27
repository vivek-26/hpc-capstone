#!/usr/bin/env bash
# E6 interconnect: E5's sharding + scaling study, unchanged, on 4x A100 SXM 80 GB (NVLink), so the
# 4090 side of the comparison is E5's measurements. Pod: Secure Cloud, set up with
#   bash setup.sh --require multigpu,nvlink,offload --min-ram-gb 45
# (rejects pods without NVLink between every GPU pair, PCIe Gen 4 x16 + >= 20 GB/s pinned H2D on every
# GPU, or RAM for the offload runs). First A100 pod: also run `bash smoke/run.sh` once (FlashAttention
# on sm80 with head dim 256, CPU starvation). Every run caps the caching allocator at 24.6 GB per
# process (memory_cap_gb), what a 4090's allocator can reach.
#
# Usage:  NPROCS="1 2 4" bash E6_interconnect/run.sh      # 4-GPU pod: 104 runs, ~1 h (estimate)
#         ... run.sh --dry-run                            # list every run, execute nothing
#         ... run.sh --only 'corr_*'                      # any common.sweep option is passed on
#
# Order: topology check -> collective benchmark (+ NCCL transport log) -> correctness (doubles as the
# multi-GPU debug run) -> memory -> strong / weak scaling -> profiles -> nsys -> long-run validation.
# A sweep with a failed run does NOT stop the session; failures are listed at the end and the exit
# code is 1. Sweeps are resumable: re-running skips finished runs.
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/pod_env.sh   # dataset, pod ID, calibration, threads (setup.sh must have run)
NPROCS="${NPROCS:-1 2 4}"
MAXP=$(echo "$NPROCS" | tr ' ' '\n' | sort -n | tail -1)
HW="hardware/${HPC_POD_TYPE:-local}/${RUNPOD_POD_ID:-local}"
DRY=0
for a in "$@"; do [[ "$a" == "--dry-run" ]] && DRY=1; done
FAILED=()

sweep() {  # sweep <yaml> [args...]: run one sweep, remember failures, never abort the session
  python -m common.sweep "$@" || FAILED+=("$*")
}

if [[ $DRY -eq 1 ]]; then
  echo "[E6] dry run: would check NVLink in nvidia-smi topo -m and run comm_bench for p in {$NPROCS} > 1"
else
  mkdir -p "$HW"
  nvidia-smi topo -m > "$HW/topo_session.txt" 2>&1
  # E6 is about the interconnect: refuse to spend the session on a pod whose GPUs are not NVLinked
  # (setup.sh --require ...,nvlink checks the same; this guards a skipped or different setup).
  if ! python -c "
import sys
from common.calibrate import gpu_links
links = gpu_links(open('$HW/topo_session.txt').read())
bad = {k: v for k, v in links.items() if not v.startswith('NV')}
print('[E6] GPU links:', ', '.join(f'{k} {v}' for k, v in links.items()))
sys.exit(1 if (bad or not links) else 0)
"; then
    if [[ "${HPC_ALLOW_NO_NVLINK:-0}" != "1" ]]; then
      echo "[E6] ERROR: not every GPU pair is NVLinked (see $HW/topo_session.txt). Terminate the pod," >&2
      echo "     or set HPC_ALLOW_NO_NVLINK=1 to run anyway." >&2
      exit 2
    fi
    echo "[E6] WARNING: no NVLink between every pair; continuing (HPC_ALLOW_NO_NVLINK=1)"
  fi
  # Collective bandwidth on this pod (alpha-beta model) and which transport NCCL picked
  # (expected: P2P over NVLink, "via P2P/CUMEM" or "via P2P/IPC"; E5's 4090s used SHM).
  for p in $NPROCS; do
    if [[ "$p" -gt 1 ]]; then
      NCCL_DEBUG=INFO torchrun --standalone --nproc_per_node "$p" -m common.comm_bench \
        --out "$HW/comm_p$p.json" > "$HW/comm_p$p.log" 2>&1 || FAILED+=("comm_bench p=$p")
      grep -E "via (P2P|SHM|NET)|Channel 00" "$HW/comm_p$p.log" | head -4 || true
    fi
  done
fi

sweep E6_interconnect/configs/correctness.yaml --nproc "$MAXP" "$@"
for p in $NPROCS; do
  if [[ "$p" -gt 1 ]]; then
    sweep E6_interconnect/configs/memory.yaml --nproc "$p" "$@"
  fi
  sweep E6_interconnect/configs/scaling_strong.yaml --nproc "$p" "$@"
  sweep E6_interconnect/configs/scaling_weak.yaml --nproc "$p" "$@"
done
sweep E6_interconnect/configs/profile.yaml --nproc "$MAXP" "$@"
sweep E6_interconnect/configs/nsys.yaml --nproc 2 "$@"        # Nsight Systems, DDP vs FSDP
sweep E6_interconnect/configs/validation.yaml --nproc 2 "$@"  # ~2-3 min long run vs short runs

if [[ ${#FAILED[@]} -gt 0 ]]; then
  echo "[E6] finished with problems in ${#FAILED[@]} step(s):"
  printf '  - %s\n' "${FAILED[@]}"
  exit 1
fi
echo "[E6] finished: every sweep completed (expected OOMs count as completed)"

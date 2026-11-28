#!/usr/bin/env bash
# E7 largest model: BF16 + full checkpointing + sharding (+ CPU offload), every GPU capped at 24.6 GB of
# allocator memory (memory_cap_gb, what an RTX 4090 reaches; as E6), on the E6 pod type. Pod: Secure Cloud
# 4x A100 SXM 80 GB, set up with
#   bash setup.sh --require multigpu,nvlink,offload --min-ram-gb 250
# (250 GB: CPU offload of Pythia-12B keeps 16 B/param = 190 GB of weights, gradients and Adam state in
# pinned host RAM, plus ~5 GB per process; E6's pod had 471 GB). NVLink only makes the multi-GPU runs fast
# (E6: a 1B step at p = 4 takes 0.3 s, vs 5-13 s on host-routed 4090s); memory does not depend on it.
#
# Usage:  NPROCS="1 2 4" bash E7_max_model/run.sh      # 4-GPU pod: 7 + 22 + 2 runs, ~35-45 min (estimate)
#         ... run.sh --dry-run                        # list every run, execute nothing
#         ... run.sh --only 'fsdp_offload*'           # any common.sweep option is passed on
#
# Order: topology + host RAM check -> correctness (pure BF16 under FSDP, offload at 2.8B: the two paths not
# yet run on a GPU) -> the ladder at each p (largest predicted fit + first predicted OOM per configuration)
# -> profiles of the two ways to train 6.9B (p = 4 only). Expected OOMs count as completed (status oom; a
# run the kernel kills for lack of host RAM is host_oom). A sweep with a failed run does NOT stop the
# session; failures are listed at the end and the exit code is 1. Sweeps are resumable.
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/pod_env.sh   # dataset, pod ID, calibration, threads (setup.sh must have run)
NPROCS="${NPROCS:-1 2 4}"
MAXP=$(echo "$NPROCS" | tr ' ' '\n' | sort -n | tail -1)
MIN_RAM_GB="${MIN_RAM_GB:-250}"
HW="hardware/${HPC_POD_TYPE:-local}/${RUNPOD_POD_ID:-local}"
DRY=0
for a in "$@"; do [[ "$a" == "--dry-run" ]] && DRY=1; done
FAILED=()

sweep() {  # sweep <yaml> [args...]: run one sweep, remember failures, never abort the session
  python -m common.sweep "$@" || FAILED+=("$*")
}

if [[ $DRY -eq 1 ]]; then
  echo "[E7] dry run: would record nvidia-smi topo -m and check host RAM >= ${MIN_RAM_GB} GB"
else
  mkdir -p "$HW"
  nvidia-smi topo -m > "$HW/topo_session.txt" 2>&1 || true
  python -c "
from common.calibrate import gpu_links
links = gpu_links(open('$HW/topo_session.txt').read())
print('[E7] GPU links:', ', '.join(f'{k} {v}' for k, v in links.items()) or 'none')
if any(not v.startswith('NV') for v in links.values()):
    print('[E7] WARNING: not every GPU pair is NVLinked: memory results are unaffected, multi-GPU steps are slower')
" || true
  # CPU offload of 12B needs ~200 GB of host RAM; a smaller pod would end in host_oom (kernel OOM kill),
  # which the sweep records, but it may also take other processes with it. Refuse unless overridden.
  if ! python -c "
import sys
from common import hostmem
lim = hostmem.cgroup_limit_bytes()
print(f'[E7] host RAM limit (cgroup): {lim / 1e9:.0f} GB' if lim else '[E7] host RAM limit: none found')
sys.exit(0 if (lim is None or lim / 1e9 >= $MIN_RAM_GB) else 1)
"; then
    if [[ "${HPC_ALLOW_LOW_RAM:-0}" != "1" ]]; then
      echo "[E7] ERROR: host RAM below ${MIN_RAM_GB} GB: the 12B offload runs would not fit. Terminate the pod," >&2
      echo "     or run without them: HPC_ALLOW_LOW_RAM=1 bash E7_max_model/run.sh (expect host_oom there)." >&2
      exit 2
    fi
    echo "[E7] WARNING: host RAM below ${MIN_RAM_GB} GB; continuing (HPC_ALLOW_LOW_RAM=1)"
  fi
fi

sweep E7_max_model/configs/correctness.yaml --nproc "$MAXP" "$@"
for p in $NPROCS; do
  sweep E7_max_model/configs/ladder.yaml --nproc "$p" "$@"
done
if [[ "$MAXP" -ge 4 ]]; then
  sweep E7_max_model/configs/profile.yaml --nproc 4 "$@"   # 6.9B: pure BF16 FSDP vs CPU offload
else
  echo "[E7] profiles skipped: they need p = 4 (6.9B fits without offload only at p = 4)"
fi

if [[ ${#FAILED[@]} -gt 0 ]]; then
  echo "[E7] finished with problems in ${#FAILED[@]} step(s):"
  printf '  - %s\n' "${FAILED[@]}"
  exit 1
fi
echo "[E7] finished: every sweep completed (expected OOMs count as completed)"

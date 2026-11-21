#!/usr/bin/env bash
# Capture the pod's hardware and software description.
# Usage: bash scripts/capture_hardware.sh hardware/<pod-type>/<pod-id>
set -uo pipefail
OUT="${1:?output directory}"
mkdir -p "$OUT"

nvidia-smi -q                > "$OUT/nvidia-smi-q.txt" 2>&1
nvidia-smi topo -m           > "$OUT/nvidia-smi-topo.txt" 2>&1   # NVLink (NV#) vs PCIe (PHB/SYS) paths
nvidia-smi                   > "$OUT/nvidia-smi.txt" 2>&1
lscpu                        > "$OUT/lscpu.txt" 2>&1
free -h                      > "$OUT/free.txt" 2>&1
df -h / /workspace /dev/shm  > "$OUT/df.txt" 2>&1
mount | grep -E ' / | /workspace ' > "$OUT/mounts.txt" 2>&1

# Runpod allocation (no secrets: only the specific variables below are recorded)
for v in RUNPOD_POD_ID RUNPOD_GPU_COUNT RUNPOD_GPU_NAME RUNPOD_CPU_COUNT RUNPOD_MEM_GB; do
  echo "$v=${!v:-}"
done > "$OUT/runpod_env.txt"

{
  echo "image=${HPC_IMAGE:-unknown}"
  python --version 2>&1
  python - <<'EOF'
import torch
print("torch", torch.__version__, "cuda", torch.version.cuda, "cudnn", torch.backends.cudnn.version(),
      "nccl", ".".join(map(str, torch.cuda.nccl.version())))
try:
    import transformers, bitsandbytes
    print("transformers", transformers.__version__, "bitsandbytes", bitsandbytes.__version__)
except Exception as e:  # noqa: BLE001
    print("extras:", e)
EOF
  nvcc --version 2>/dev/null | tail -1
  nsys --version 2>/dev/null
} > "$OUT/software.txt" 2>&1

{
  echo "cgroup filesystem: $(stat -fc %T /sys/fs/cgroup 2>/dev/null)"
  for f in /sys/fs/cgroup/cpu.max /sys/fs/cgroup/memory.max \
           /sys/fs/cgroup/cpu,cpuacct/cpu.cfs_quota_us /sys/fs/cgroup/cpu,cpuacct/cpu.cfs_period_us \
           /sys/fs/cgroup/memory/memory.limit_in_bytes; do
    [[ -e "$f" ]] && echo "$f = $(cat "$f")"
  done
  python -m common.threads
} > "$OUT/cpu_allocation.txt" 2>&1

echo "hardware description -> $OUT"
ls "$OUT"

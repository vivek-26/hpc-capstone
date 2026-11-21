#!/usr/bin/env bash
# Pod bootstrap. Target: pod doing useful work within 5 minutes.
#
# Run from the repo checkout on the pod's LOCAL disk (not on the /workspace volume):
#   cd /root/hpc-capstone && bash setup.sh                       # single-GPU sessions (E0-E4)
#   bash setup.sh --require offload --min-ram-gb 45              # sessions with CPU offload
#   bash setup.sh --require multigpu                             # multi-GPU 4090 sessions
#   bash setup.sh --require multigpu,offload --min-ram-gb 45     # E5: multi-GPU + CPU offload
#   bash setup.sh --require multigpu,nvlink,offload --min-ram-gb 45   # E6: A100 SXM, NVLink between every GPU pair
# Then:  source /root/hpc_env.sh   (also added to ~/.bashrc)
#
# Exit code 2 = the pod failed the acceptance check (common/calibrate.py): terminate it and redeploy.
# The check always includes CPU speed (slow hosts make every throughput number wrong); set
# HPC_ALLOW_SLOW_CPU=1 only for a memory-only session.
set -euo pipefail

T0=$(date +%s)
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VOL="${HPC_VOLUME:-/workspace}"                 # Runpod global volume (hpc_data)
LOCAL_DATA="${HPC_LOCAL_DATA:-/root/data}"      # dataset copy on local disk
ENV_FILE=/root/hpc_env.sh
EXPECTED_TORCH="2.9.1+cu128"
IMAGE="runpod/pytorch:2.1.0-cu1281-torch291-ubuntu2404"
NSYS_PKG="nsight-systems-2025.6.3"
REQUIRE=none
MIN_RAM=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --require) REQUIRE="$2"; shift 2 ;;
    --min-ram-gb) MIN_RAM="$2"; shift 2 ;;
    *) echo "unknown argument: $1" >&2; exit 1 ;;
  esac
done

step() { printf '\n==> [%3ss] %s\n' "$(( $(date +%s) - T0 ))" "$*"; }

# Runpod sets RUNPOD_POD_ID, RUNPOD_CPU_COUNT, RUNPOD_MEM_GB, ... for the container's main
# process and writes them to /etc/rp_environment, but only *interactive* shells source that file
# (via ~/.bashrc). Commands run over `ssh host cmd` would otherwise see none of them.
RP_ENV=/etc/rp_environment
if [[ -z "${RUNPOD_POD_ID:-}" && -f "$RP_ENV" ]]; then
  # shellcheck disable=SC1090
  set +u; source "$RP_ENV"; set -u
fi
# ...but that file also points the pip / uv / virtualenv / Hugging Face caches at /workspace, the
# global volume, where every small cache write is a billed request (nothing busy on the
# volume). Keep all caches on the pod's local disk.
CACHE_ENV='export PIP_CACHE_DIR=/root/.cache/pip UV_CACHE_DIR=/root/.cache/uv VIRTUALENV_OVERRIDE_APP_DATA=/root/.cache/virtualenv HF_HOME=/root/hf'
eval "$CACHE_ENV"
cd "$REPO"

# ------------------------------------------------------------------------------------------
step "1/7 image and PyTorch check"
TORCH_VERSION=$(python -c 'import torch; print(torch.__version__)')
python --version
echo "torch ${TORCH_VERSION} (expected ${EXPECTED_TORCH})"
if [[ "$TORCH_VERSION" != "$EXPECTED_TORCH" ]]; then
  echo "WARNING: unexpected torch version; was the pod started from ${IMAGE}?"
fi

# ------------------------------------------------------------------------------------------
step "2/7 Python packages (local disk; torch from the image is kept)"
# The image's Python carries Debian's PEP 668 guard (EXTERNALLY-MANAGED), which refuses any
# system-wide pip install. The image's own torch lives in /usr/local/lib/python3.12/dist-packages
# (pip-managed, not apt), so installing beside it is safe in this throwaway container; the
# check below still aborts if pip ever replaces torch.
python -m pip install -q --disable-pip-version-check --root-user-action=ignore --break-system-packages \
  -r requirements-pod.txt
AFTER=$(python -c 'import torch; print(torch.__version__)')
if [[ "$AFTER" != "$TORCH_VERSION" ]]; then
  echo "ERROR: pip replaced torch ($TORCH_VERSION -> $AFTER). Fix requirements-pod.txt." >&2
  exit 1
fi

# ------------------------------------------------------------------------------------------
step "3/7 dataset -> local disk"
mkdir -p "$LOCAL_DATA"
DATA_FILE=""
if compgen -G "$VOL/data/*.bin" > /dev/null; then
  for f in "$VOL"/data/*.bin "$VOL"/data/*.json; do
    [[ -e "$f" ]] && cp -u "$f" "$LOCAL_DATA/"
  done
  DATA_FILE=$(ls "$LOCAL_DATA"/*.bin | head -1)
  echo "data: $DATA_FILE ($(du -h "$DATA_FILE" | cut -f1))"
else
  echo "WARNING: no $VOL/data/*.bin; runs fall back to synthetic tokens (fine for memory/speed)"
fi

# ------------------------------------------------------------------------------------------
step "4/7 Nsight Systems (unpacked, never apt-installed)"
# NEVER `apt-get install nsight-systems` (Ubuntu's 2022 package; its dependencies pull NVIDIA
# driver packages) and NEVER `apt -f install` (tries to install driver packages inside the
# container). Download NVIDIA's package and unpack it instead (verified on pod 2: 18 s).
if command -v nsys > /dev/null && nsys --version | grep -q 2025; then
  echo "nsys already present: $(nsys --version)"
else
  mkdir -p /root/nsysdl /opt/nsys
  (cd /root/nsysdl && apt-get update -qq > /dev/null 2>&1 || true
   apt-get download "$NSYS_PKG" > /dev/null 2>&1
   dpkg -x "${NSYS_PKG}"_*.deb /opt/nsys && rm -f "${NSYS_PKG}"_*.deb)
  ln -sf "/opt/nsys/opt/nvidia/nsight-systems/${NSYS_PKG#nsight-systems-}/bin/nsys" /usr/local/bin/nsys
  nsys --version
fi

# ------------------------------------------------------------------------------------------
step "5/7 CPU threads from the pod's real allocation"
POD_TYPE=$(python -c 'from common.env import pod_type; print(pod_type())')
POD_ID="${RUNPOD_POD_ID:-local}"
HW_DIR="$REPO/hardware/$POD_TYPE/$POD_ID"
python -m common.threads
{
  echo "# written by setup.sh at $(date -u +%FT%TZ) on pod $POD_ID ($POD_TYPE)"
  echo "[[ -z \"\${RUNPOD_POD_ID:-}\" && -f $RP_ENV ]] && source $RP_ENV  # Runpod vars for non-interactive shells"
  python -m common.threads --export
  echo "export PYTHONPATH=$REPO"
  echo "$CACHE_ENV  # caches on local disk, never the volume"
  echo "export HPC_IMAGE=$IMAGE"
  echo "export HPC_POD_TYPE=$POD_TYPE"
  echo "export HPC_CALIBRATION=$HW_DIR/calibration.json"
  [[ -n "$DATA_FILE" ]] && echo "export HPC_DATA=$DATA_FILE"
  echo "export TORCH_NCCL_ASYNC_ERROR_HANDLING=1"
} > "$ENV_FILE"
grep -q "source $ENV_FILE" ~/.bashrc 2>/dev/null || echo "source $ENV_FILE" >> ~/.bashrc
# shellcheck disable=SC1090
source "$ENV_FILE"
cat "$ENV_FILE"

# ------------------------------------------------------------------------------------------
step "6/7 hardware capture -> $HW_DIR"
bash scripts/capture_hardware.sh "$HW_DIR"

# ------------------------------------------------------------------------------------------
step "7/7 calibration + acceptance check (--require $REQUIRE)"
set +e
python -m common.calibrate --require "$REQUIRE" --min-ram-gb "$MIN_RAM" --out "$HW_DIR/calibration.json"
CAL=$?
set -e

ELAPSED=$(( $(date +%s) - T0 ))
echo
echo "setup finished in ${ELAPSED}s (target < 300s). Run: source $ENV_FILE"
if [[ $CAL -eq 2 ]]; then
  echo "POD REJECTED for '$REQUIRE' work: terminate it and redeploy." >&2
  exit 2
fi
exit $CAL

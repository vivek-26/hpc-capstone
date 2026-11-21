# Sourced by every E*/run.sh and scripts/stop_pod.sh (not run directly).
#
# Loads the environment setup.sh wrote (/root/hpc_env.sh): dataset path ($HPC_DATA), pod ID and
# Runpod variables, calibration file, CPU threads, cache locations. Without it a run started as
# `ssh pod "bash E0_baseline/run.sh"` would silently train on synthetic tokens, record no pod ID
# and report no calibrated MFU, because non-interactive shells never read ~/.bashrc.
#
# On a Runpod pod it refuses to continue if setup.sh has not run, or if the dataset is missing.
# Set ALLOW_SYNTHETIC=1 to run on synthetic tokens on purpose (memory/speed are unaffected; loss
# values and correctness comparisons then mean nothing).

if [[ -f /root/hpc_env.sh ]]; then
  set +u
  # shellcheck disable=SC1091
  source /root/hpc_env.sh
  set -u
fi

# On the Mac (dry runs, local CPU tests): run.sh calls `python`, which only exists inside the
# uv environment. Use the repo's .venv if no `python` is on PATH.
if [[ ! -f /etc/rp_environment ]] && ! command -v python >/dev/null 2>&1; then
  _repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
  if [[ -x "$_repo/.venv/bin/python" ]]; then
    export PATH="$_repo/.venv/bin:$PATH"
  else
    echo "ERROR: no python on PATH and no .venv: run 'uv sync' first." >&2
    exit 1
  fi
  unset _repo
fi

if [[ -f /etc/rp_environment ]]; then  # we are on a Runpod pod
  if [[ ! -f /root/hpc_env.sh ]]; then
    echo "ERROR: /root/hpc_env.sh missing: run 'bash setup.sh' on this pod first." >&2
    exit 1
  fi
  if [[ -z "${HPC_DATA:-}" && "${ALLOW_SYNTHETIC:-0}" != "1" ]]; then
    echo "ERROR: no dataset (HPC_DATA unset): upload data/*.bin to /workspace/data/ and re-run setup.sh," >&2
    echo "       or set ALLOW_SYNTHETIC=1 to run on synthetic tokens on purpose." >&2
    exit 1
  fi
  echo "[pod_env] pod ${RUNPOD_POD_ID:-?} (${HPC_POD_TYPE:-?}), data ${HPC_DATA:-synthetic}, threads ${HPC_CPU_THREADS:-?}"
fi

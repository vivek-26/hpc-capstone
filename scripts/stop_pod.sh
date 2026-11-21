#!/usr/bin/env bash
# End-of-session: sync outputs to the volume, then stop (default) or terminate this pod.
# Run it at the end of a sweep, e.g.:  bash E2_checkpointing/run.sh && bash scripts/stop_pod.sh
#
# Usage (on the pod):  bash scripts/stop_pod.sh [--terminate]
# Needs runpodctl and an API key inside the pod (RUNPOD_API_KEY). If either is missing, the
# script syncs and prints a reminder instead: stop the pod from the console.
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# Non-interactive shells (ssh pod "bash scripts/stop_pod.sh") do not have RUNPOD_POD_ID or
# RUNPOD_API_KEY unless the Runpod environment file is loaded. runpodctl is in the image.
if [[ -z "${RUNPOD_POD_ID:-}" && -f /etc/rp_environment ]]; then
  set +u; source /etc/rp_environment; set -u
fi
bash "$REPO/scripts/sync_to_volume.sh"

POD="${RUNPOD_POD_ID:-}"
if [[ -z "$POD" ]]; then
  echo "RUNPOD_POD_ID not set; not on a Runpod pod?"; exit 1
fi
if ! command -v runpodctl > /dev/null || [[ -z "${RUNPOD_API_KEY:-}" ]]; then
  echo "runpodctl or RUNPOD_API_KEY unavailable in the pod: STOP POD $POD FROM THE CONSOLE NOW."
  exit 1
fi
if [[ "${1:-}" == "--terminate" ]]; then
  runpodctl pod delete "$POD"
else
  runpodctl pod stop "$POD"
fi

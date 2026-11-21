#!/usr/bin/env bash
# Pull results, small profiles and hardware descriptions from a pod back to the Mac.
# Bulky raw output (profiles/raw/) is skipped; it stays on the global volume.
#
# Usage (from the Mac, repo root):  bash scripts/pull_from_pod.sh <pod-ip> <ssh-port> [--raw]
set -euo pipefail
IP="${1:?pod public IP}"
PORT="${2:?pod SSH port}"
RAW="${3:-}"
SRC="${HPC_POD_REPO:-/root/hpc-capstone}"
KEY="${HPC_SSH_KEY:-$HOME/.runpod/ssh/runpodctl-ssh-key}"
SSH="ssh -p $PORT -o StrictHostKeyChecking=accept-new"
[[ -f "$KEY" ]] && SSH="$SSH -i $KEY"

EXCLUDE=(--exclude 'profiles/raw/')
[[ "$RAW" == "--raw" ]] && EXCLUDE=()

# ${arr[@]+...}: macOS bash 3.2 treats an empty array as unset under `set -u`
rsync -az -e "$SSH" ${EXCLUDE[@]+"${EXCLUDE[@]}"} \
  --include 'E*/' --include 'E*/results/***' --include 'E*/profiles/***' \
  --include 'hardware/***' --exclude '*' \
  "root@$IP:$SRC/" ./
echo "pulled results from root@$IP:$SRC"

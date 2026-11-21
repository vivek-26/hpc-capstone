#!/usr/bin/env bash
# Copy the working tree (committed or not) from the Mac to a pod's local disk.
#
# Usage (from the Mac, repo root):  bash scripts/push_to_pod.sh <pod-ip> <ssh-port>
# The IP and port are the pod's *direct TCP* SSH details (Runpod console -> Connect, or
# RUNPOD_PUBLIC_IP / RUNPOD_TCP_PORT_22 inside the pod). The ssh.runpod.io proxy does not
# support rsync/scp, so the direct connection is required.
set -euo pipefail
IP="${1:?pod public IP}"
PORT="${2:?pod SSH port}"
DEST="${3:-/root/hpc-capstone}"
KEY="${HPC_SSH_KEY:-$HOME/.runpod/ssh/runpodctl-ssh-key}"
SSH="ssh -p $PORT -o StrictHostKeyChecking=accept-new"
[[ -f "$KEY" ]] && SSH="$SSH -i $KEY"

rsync -az --delete -e "$SSH" \
  --exclude .git --exclude .venv --exclude data/ --exclude scratch/ \
  --exclude lecture_notes/ --exclude transcripts/ --exclude '*.png' --exclude '*.docx' \
  --exclude '**/results/' --exclude '**/profiles/' --exclude 'hardware/' \
  ./ "root@$IP:$DEST/"
# keep git metadata out but record the commit for result provenance
echo "$(git rev-parse HEAD 2>/dev/null)$(git diff --quiet 2>/dev/null || echo '-dirty')" | \
  $SSH "root@$IP" "cat > $DEST/.git_commit"
echo "pushed to root@$IP:$DEST"

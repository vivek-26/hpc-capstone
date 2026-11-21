#!/usr/bin/env bash
# Copy this session's outputs from local disk to the Runpod global volume.
# Run on the pod at the end of every sweep / session. Writes are batched into one rsync, so
# request charges stay negligible and nothing is written to the volume mid-run.
#
# Usage (on the pod):  bash scripts/sync_to_volume.sh
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VOL="${HPC_VOLUME:-/workspace}"
DEST="$VOL/hpc-capstone"
mkdir -p "$DEST"
cd "$REPO"
# The global volume (geesefs, object-backed) refuses chown, setting file times, and rsync's
# temp-file-then-rename (verified on the first pod): -a fails with exit 23. So: recursive only,
# write in place, and decide what changed by checksum (reads are cheap; writes cost more).
rsync -r --inplace --checksum --include 'E*/' --include 'E*/results/***' --include 'E*/profiles/***' \
  --include 'hardware/***' --exclude '*' ./ "$DEST/"
du -sh "$DEST" 2>/dev/null || true
echo "synced outputs -> $DEST"

#!/bin/bash
# Deployment step 1: package the final model into work/deploy/bundle (CPU only; ~15-25 min, ~16 GB RAM).
# Run inside an SCC desktop/interactive session (not the login node):
#   bash jobs/export_bundle.sh            # add OVERWRITE=1 to replace an existing bundle
set -euo pipefail
export HQP_CODE="${HQP_CODE:-/projectnb/cs599bg/manaswi/CleanCue}"
source "$HQP_CODE/jobs/env.sh"
cd "$HQP_CODE"
export CUDA_VISIBLE_DEVICES=""          # CPU only, even in a GPU session
mkdir -p "$HQP_ROOT/logs"
LOG="$HQP_ROOT/logs/export_bundle_$(date +%Y%m%d_%H%M%S).log"
echo "free space before (project quota):"; pquota -u cs599bg 2>/dev/null | sed -n 4p || true
python -m deploy.export_bundle ${OVERWRITE:+--overwrite} 2>&1 | tee "$LOG"
du -sh "$HQP_ROOT/deploy/bundle"
echo "log: $LOG"

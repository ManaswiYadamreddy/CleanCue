#!/bin/bash
# USER APPROVAL REQUIRED: do not run this script until the user has approved it.
# Proposal 2: D3DFR sanity checks on val GT (needs jobs/prefetch_d3dfr.sh first) -> $HQP_ROOT/checks/d3dfr_check.json
# and checks/d3dfr_crops.png. Exit 1 if a check fails: loss(GT,GT)=0, or loss rising with jaw-warp strength, or the
# template not matching the .mat. Also reports (no threshold) fixed-crop vs per-image FAN-aligned D3DFR crop
# agreement, coefficient norms, predicted pose, and the loss's time/memory at batch 2.
# Run inside an already-allocated GPU session:  bash jobs/check_d3dfr.sh [ARGS]   (ARGS are passed through, e.g. --n 128)
# Optional qsub headers below are inert under bash. No GPU type is named: add
# '-l gpu_type=...' at submit time yourself. Under qsub export HQP_CODE first, because
# BASH_SOURCE points at the spool directory.
#$ -P cs599bg
#$ -l h_rt=0:30:00
#$ -l gpus=1
#$ -pe omp 4
#$ -j y
set -euo pipefail
HQP_CODE="${HQP_CODE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export HQP_CODE
source "$HQP_CODE/jobs/env.sh"
exec > >(tee -a "$HQP_ROOT/logs/check_d3dfr_$(date +%Y%m%d_%H%M%S).log") 2>&1
cd "$HQP_CODE"
nvidia-smi
python -m hqprompt.structure_loss --check "$@"

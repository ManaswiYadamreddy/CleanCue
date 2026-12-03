#!/bin/bash
# USER APPROVAL REQUIRED: do not run this script until the user has approved it.
# Decoder-independent version of check C1: how much each code map (LQ/HQ codebook, on degraded/clean input)
# says about the clean face, read by identical small decoders trained from scratch.
# Writes only work/checks/code_info/lq_<mode>/{summary.json,per_face.csv,grid.png}. Reads c1.json for the HQ input mode.
# Run inside an already-allocated GPU session:  bash jobs/code_info.sh [ARGS]   (ARGS are passed through,
# e.g. --lq_input_mode single). Optional qsub headers below are inert under bash. No GPU type is named.
# Under qsub export HQP_CODE first, because BASH_SOURCE points at the spool directory.
#$ -P cs599bg
#$ -l h_rt=1:30:00
#$ -l gpus=1
#$ -pe omp 4
#$ -j y
set -euo pipefail
HQP_CODE="${HQP_CODE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export HQP_CODE
source "$HQP_CODE/jobs/env.sh"
exec > >(tee -a "$HQP_ROOT/logs/code_info_$(date +%Y%m%d_%H%M%S).log") 2>&1
cd "$HQP_CODE"
nvidia-smi
python -m hqprompt.code_info "$@"

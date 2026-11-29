#!/bin/bash
# USER APPROVAL REQUIRED: do not run this script until the user has approved it.
# Proposal 2: measure r = ||grad structure|| / ||grad rest|| on the first N training batches (no training, no run dir).
# Share at weight L = L * r; plan.md: pick L where the share is ~10-50%. Output:
#   $HQP_ROOT/checks/structure_ratio/{PROMPT}_s{SEED}_{init | <run>_step<k>}.json
# Env: PROMPT (default lq), SEED (default 0), N (default 20), RATIO_CKPT (optional: a checkpoint dir of the same
#   PROMPT, e.g. work/runs/lq_l3d0_s0/ckpt/step_010000, to measure on trained weights as well as at init).
# Run inside an already-allocated GPU session:  bash jobs/structure_ratio.sh [ARGS]   (ARGS are passed through)
# Optional qsub headers below are inert under bash. No GPU type is named: add
# '-l gpu_type=...' at submit time yourself. Under qsub export HQP_CODE first, because
# BASH_SOURCE points at the spool directory.
#$ -P cs599bg
#$ -l h_rt=0:45:00
#$ -l gpus=1
#$ -pe omp 4
#$ -j y
set -euo pipefail
HQP_CODE="${HQP_CODE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export HQP_CODE
source "$HQP_CODE/jobs/env.sh"
exec > >(tee -a "$HQP_ROOT/logs/structure_ratio_$(date +%Y%m%d_%H%M%S).log") 2>&1
cd "$HQP_CODE"
nvidia-smi
python -m hqprompt.finetune --prompt "${PROMPT:-lq}" --seed "${SEED:-0}" --measure_grad_ratio "${N:-20}" \
    ${RATIO_CKPT:+--ratio_ckpt "$RATIO_CKPT"} "$@"

#!/bin/bash
# USER APPROVAL REQUIRED: do not run this script until the user has approved it.
# Step 3: 200-step fine-tune smoke test. Env: PROMPT (default lq), SEED (default 0). LAMBDA_3D (default 0 = Proposal 1; >0 = Proposal 2 structure loss).
# Run inside an already-allocated session:  bash jobs/smoke.sh [ARGS]   (ARGS are passed through)
# Optional qsub headers below are inert under bash. No GPU type is named: add
# '-l gpu_type=...' at submit time yourself. Under qsub export HQP_CODE first, because
# BASH_SOURCE points at the spool directory.
#$ -P cs599bg
#$ -l h_rt=2:00:00
#$ -l gpus=1
#$ -pe omp 4
#$ -j y
set -euo pipefail
HQP_CODE="${HQP_CODE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export HQP_CODE
source "$HQP_CODE/jobs/env.sh"
exec > >(tee -a "$HQP_ROOT/logs/smoke_$(date +%Y%m%d_%H%M%S).log") 2>&1
cd "$HQP_CODE"
nvidia-smi
python -m hqprompt.finetune --smoke --prompt "${PROMPT:-lq}" --seed "${SEED:-0}" --lambda_3d "${LAMBDA_3D:-0}" \
  ${TOKEN_GAIN:+--token_gain "$TOKEN_GAIN"} ${TOKEN_NORM:+--token_norm} \
  ${PROMPT_LR:+--prompt_lr "$PROMPT_LR"} ${W_ANCHOR:+--w_anchor "$W_ANCHOR"} ${RUN_NAME:+--run_name "$RUN_NAME"} "$@"

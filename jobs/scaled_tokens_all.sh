#!/bin/bash
# USER APPROVAL REQUIRED: do not run this script until the user has approved it.
# Scaled-token experiment end to end, in ONE GPU job:
#   1. smoke test (lq, 200 steps)            -> stops everything if it fails
#   2. fine-tune lq      (10k steps)          -> work/runs/lq_l3d0_tg{G}_wa{W}_plr{LR}_s{SEED}
#   3. fine-tune hq_true (10k steps)          -> work/runs/hq_true_l3d0_tg{G}_wa{W}_plr{LR}_s{SEED}
#   4. jobs/scaled_tokens_eval.sh             -> work/eval/scaled_tokens/tg{G}_wa{W}_plr{LR}/
# Env (defaults): TOKEN_GAIN=3 PROMPT_LR=1e-3 W_ANCHOR=0.3 SEED=0.
# Rerun-safe: finished steps are skipped; an interrupted fine-tune resumes from its latest checkpoint.
# Time: ~3.5 h on an L40S, ~5.5 h on an A40 (both fine-tunes run on the same GPU, as the comparison needs).
# Submit:  qsub -l gpus=1 -l gpu_c=8.0 [-l gpu_type=...] -v HQP_CODE=/projectnb/cs599bg/manaswi/CleanCue jobs/scaled_tokens_all.sh
#$ -P cs599bg
#$ -l h_rt=12:00:00
#$ -l gpus=1
#$ -pe omp 4
#$ -j y
set -euo pipefail
HQP_CODE="${HQP_CODE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export HQP_CODE
source "$HQP_CODE/jobs/env.sh"
exec > >(tee -a "$HQP_ROOT/logs/scaled_tokens_all_$(date +%Y%m%d_%H%M%S).log") 2>&1
cd "$HQP_CODE"
nvidia-smi

G=${TOKEN_GAIN:-3}; LR=${PROMPT_LR:-1e-3}; W=${W_ANCHOR:-0.3}; SEED=${SEED:-0}
FLAGS=(--token_gain "$G" --prompt_lr "$LR" --w_anchor "$W" --seed "$SEED")
TAG=$(python -c "print(f'tg{float(\"$G\"):g}_wa{float(\"$W\"):g}_plr{float(\"$LR\"):g}')")
R=$HQP_ROOT/runs
say() { echo "[$(date '+%F %H:%M:%S')] $*"; }
say "settings: token_gain=$G prompt_lr=$LR w_anchor=$W seed=$SEED tag=$TAG"

# ---- 1. smoke
SMOKE=$R/smoke_lq_${TAG}_s$SEED
if [ -f "$SMOKE/smoke_report.json" ] && python -c "import json,sys; sys.exit(0 if json.load(open('$SMOKE/smoke_report.json'))['passed'] else 1)"; then
  say "skip smoke (already passed): $SMOKE"
elif [ -d "$SMOKE" ]; then
  say "STOP: $SMOKE exists but did not pass. Look at it, then delete it to retry."; exit 1
else
  say "START smoke"
  python -m hqprompt.finetune --smoke --prompt lq "${FLAGS[@]}" || { say "STOP: smoke FAILED"; exit 1; }
  say "OK smoke"
fi

# ---- 2/3. fine-tunes
train() {  # train PROMPT
  local run=$R/${1}_l3d0_${TAG}_s$SEED
  if [ -d "$run/ckpt/step_010000" ]; then say "skip train $1 (finished): $run"; return 0; fi
  local last=""
  [ -d "$run/ckpt" ] && last=$(ls -d "$run"/ckpt/step_[0-9]* 2>/dev/null | grep -v '\.tmp$' | sort | tail -n 1 || true)
  if [ -n "$last" ]; then
    say "RESUME train $1 from $last"
    python -m hqprompt.finetune --prompt "$1" "${FLAGS[@]}" --resume "$last"
  elif [ -d "$run" ]; then
    say "STOP: $run exists with no checkpoint. Look at it, then delete it to retry."; return 1
  else
    say "START train $1"
    python -m hqprompt.finetune --prompt "$1" "${FLAGS[@]}"
  fi
  say "OK train $1"
}
train lq
train hq_true

# ---- 4. evaluation
say "START eval"
LQ_RUN=$R/lq_l3d0_${TAG}_s$SEED HQ_RUN=$R/hq_true_l3d0_${TAG}_s$SEED TAG=$TAG bash "$HQP_CODE/jobs/scaled_tokens_eval.sh"
say "ALL DONE. Results: $HQP_ROOT/eval/scaled_tokens/$TAG/ (start with gate_hq_vs_lq.md)"

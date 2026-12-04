#!/bin/bash
# USER APPROVAL REQUIRED: do not run this script until the user has approved it.
# Scaled-token experiment: evaluate one LQ-codes run and one HQ-codes (oracle) run trained with the same settings.
# Env: LQ_RUN, HQ_RUN (run dirs under $HQP_ROOT/runs), TAG (eval name, e.g. tg3_wa0.3_plr0.001).
# For each run: infer val with its own codes, and with codes swapped between faces (--swap_codes);
# score; then
#   gate   HQ vs LQ (the original rule; the LQ run is passed as both comparators, so "joint wins" = wins vs LQ)
#   compare HQ vs LQ, each vs row 2 and vs the anchor-free rows (context)
#   diff   own codes vs swapped codes per run ("does the prompt matter?" goal >= 0.01 LPIPS), and LQ vs HQ outputs
# Resumable: every step is skipped if its output exists. Failures are logged and counted, not fatal; exit 1 if any.
# Run inside an already-allocated GPU session:  bash jobs/scaled_tokens_eval.sh
# Optional qsub headers below are inert under bash. No GPU type is named: add
# '-l gpu_type=...' at submit time yourself. Under qsub export HQP_CODE first.
#$ -P cs599bg
#$ -l h_rt=6:00:00
#$ -l gpus=1
#$ -pe omp 4
#$ -j y
set -uo pipefail
HQP_CODE="${HQP_CODE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export HQP_CODE
source "$HQP_CODE/jobs/env.sh"
exec > >(tee -a "$HQP_ROOT/logs/scaled_tokens_eval_$(date +%Y%m%d_%H%M%S).log") 2>&1
cd "$HQP_CODE"
nvidia-smi

: "${LQ_RUN:?set LQ_RUN=run dir of the lq run}" "${HQ_RUN:?set HQ_RUN=run dir of the hq_true run}" "${TAG:?set TAG}"
PY=python
E=$HQP_ROOT/eval; ST=$E/scaled_tokens/$TAG
M="lpips dists deg lmd musiq"
STEP=10000
FAILS=()
mkdir -p "$ST"

say() { echo "[$(date +%H:%M:%S)] $*"; }
step() { local name=$1; shift; say "START $name"; if "$@"; then say "OK    $name"; else say "FAIL  $name"; FAILS+=("$name"); fi; }
infer() {  # infer RUN CODES [--swap_codes]
  local sub=$2; [ "${3:-}" = "--swap_codes" ] && sub=${2}_swap
  [ -f "$1/outputs/step_$STEP/$sub/val/meta.json" ] && { say "skip infer $1 $sub"; return 0; }
  $PY -m hqprompt.infer --run_dir "$1" --codes "$2" --split val --step $STEP ${3:-}
}
score() { [ -f "$2/summary.json" ] && { say "skip score $2"; return 0; }
  $PY -m hqprompt.evaluate score --restored_dir "$1" --split val --metrics $M --out_dir "$2"; }
cmp() { [ -f "$3" ] && { say "skip compare $3"; return 0; }
  [ -f "$2/summary.json" ] || { say "missing $2 (not run?)"; return 1; }
  $PY -m hqprompt.evaluate compare --a "$1" --b "$2" --out "$3"; }
diffo() { [ -f "$3" ] && { say "skip diff $3"; return 0; }
  $PY -m hqprompt.evaluate diff --a "$1" --b "$2" --out "$3"; }

for x in "$LQ_RUN lq" "$HQ_RUN hq_true"; do
  set -- $x; RUN=$1; C=$2
  [ -d "$RUN/ckpt/step_$(printf %06d $STEP)" ] || { say "FAIL: $RUN has no step $STEP checkpoint"; FAILS+=("ckpt $RUN"); continue; }
  step "infer $C" infer "$RUN" $C
  step "infer $C swap" infer "$RUN" $C --swap_codes
  step "score $C" score "$RUN/outputs/step_$STEP/$C/val" "$ST/$C"
  step "diff $C own vs swapped" diffo "$RUN/outputs/step_$STEP/$C/val" "$RUN/outputs/step_$STEP/${C}_swap/val" "$ST/diff_${C}_vs_swap.json"
done

step "gate hq vs lq" $PY -m hqprompt.evaluate gate --row4 "$ST/hq_true" --row2 "$ST/lq" --row3 "$ST/lq" \
  --n_boot 10000 --seed 0 --out "$ST/gate_hq_vs_lq.json" --md "$ST/gate_hq_vs_lq.md"
step "cmp hq vs lq" cmp "$ST/hq_true" "$ST/lq" "$ST/cmp_hq_vs_lq.json"
step "diff lq vs hq outputs" diffo "$LQ_RUN/outputs/step_$STEP/lq/val" "$HQ_RUN/outputs/step_$STEP/hq_true/val" "$ST/diff_lq_vs_hq.json"
step "cmp lq vs row2" cmp "$ST/lq" "$E/row2" "$ST/cmp_lq_vs_row2.json"
step "cmp hq vs row4" cmp "$ST/hq_true" "$E/row4" "$ST/cmp_hq_vs_row4.json"
step "cmp lq vs row2 noanchor" cmp "$ST/lq" "$E/row2_noanchor" "$ST/cmp_lq_vs_row2_noanchor.json"

say "results in $ST (gate_hq_vs_lq.md, cmp_*.json, diff_*.json); train logs: $LQ_RUN/train_log.jsonl, $HQ_RUN/train_log.jsonl"
[ -f "$ST/gate_hq_vs_lq.md" ] && cat "$ST/gate_hq_vs_lq.md"
if [ ${#FAILS[@]} -gt 0 ]; then say "FAILED steps (${#FAILS[@]}): ${FAILS[*]}"; exit 1; fi
say "all steps OK"

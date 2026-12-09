#!/bin/bash
# USER APPROVAL REQUIRED: do not run this script until the user has approved it.
# Transfer check of the adaptive-timestep rule (inference + scoring only, no training), in ONE GPU job:
#   fit     (CPU, seconds) fit the rule once on ALL FFHQ val rows of the official model (no folds) and freeze it as
#           work/eval/transfer_t/rule_${OBJECTIVE}.json; always runs first if that file is missing.
#           In-sample reference rows (official, FFHQ clean/sev0/sev1) are applied from existing scores.
#   celeba  official OSDFace on CelebA HQ fed in as input (clean), CelebA HQ degraded at the FFHQ sweep's sev1 and
#           sev2 settings (hqprompt.degrade --hq_dir), and the self-generated CelebA LQ set (heavy; t=399 reused
#           from final_all.sh section B). Metrics lpips dists deg musiq + FID vs CelebA HQ.     (~3.4 h A40)
#   lfw     official OSDFace on LFW (real, no GT): musiq clipiqa + FID vs FFHQ 70k; t=399 reused.  (~15 min)
#   row2    row 2 (work/runs/lq_l3d0_s0) on FFHQ val clean, sev0, sev1 with the official-fitted rule; t=399
#           outputs/scores reused from final_all.sh A and overnight.sh.                          (~12 min)
#   report  work/eval/transfer_t/report.md (+ report.json)
# Inference runs at every timestep the frozen rule can output (read from the rule JSON, not hard-coded).
# Runtime estimate on an A40: ~4 h in total (basis: work/logs/final_all_20261207_143413.log on an A40: official
# inference 3000 CelebA faces 23.5 min, 1711 LFW faces 13.5 min, 500 FFHQ faces ~4 min; row-2 inference 500 faces
# ~3 min; scoring lpips/dists/deg/musiq ~33 s per 500 faces; FID ~25 s with cached reference statistics).
# With a rule that outputs {299, 399}: 7 CelebA inference passes (~165 min) + 1 LFW pass + 3 row-2 passes + scoring.
# Rerun-safe: every step is skipped when its output exists. A failed step is logged and the script moves on;
# failures are listed at the end; exit 1 if any.
# Env (optional): SECTIONS="celeba lfw row2 report" (subset; drop row2 to skip the second model),
#                 OBJECTIVE=lpips (objective the frozen rule is fitted for: lpips or deg).
# Run directly in a GPU session from the repo root:  bash jobs/transfer_t.sh
# Submit (no GPU type named; add -l gpu_type=... yourself; needs sm_80..sm_90, not Blackwell):
#   qsub -l gpus=1 -l gpu_c=8.0 -v HQP_CODE=/projectnb/cs599bg/manaswi/CleanCue jobs/transfer_t.sh
#$ -P cs599bg
#$ -l h_rt=12:00:00
#$ -l gpus=1
#$ -pe omp 4
#$ -j y
set -uo pipefail
HQP_CODE="${HQP_CODE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export HQP_CODE
source "$HQP_CODE/jobs/env.sh"
LOG="$HQP_ROOT/logs/transfer_t_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1
cd "$HQP_CODE"
nvidia-smi

python -c "
import sys, torch
cap = torch.cuda.get_device_capability(); arch = f'sm_{cap[0]}{cap[1]}'
built = [tuple(map(int, (a[3:-1], a[-1]))) for a in torch.cuda.get_arch_list() if a.startswith('sm_')]
ok = any(M == cap[0] and m <= cap[1] for M, m in built) and cap[0] >= 8
print(f'GPU {torch.cuda.get_device_name()} {arch}: {\"supported\" if ok else \"NOT supported\"} (torch {torch.__version__})')
sys.exit(0 if ok else 1)" || { echo "STOP: GPU not supported (needs bf16 and sm_80..sm_90: L40S/A40/A6000/A100/H100)."; exit 1; }

PY=python
SECTIONS=${SECTIONS:-"celeba lfw row2 report"}
OBJECTIVE=${OBJECTIVE:-lpips}
R=$HQP_ROOT/runs; E=$HQP_ROOT/eval; O=$HQP_ROOT/outputs/official; SW=$HQP_ROOT/sweep; BM=$E/benchmark
CEL_LQ=$HQP_CELEBA_LQ; CEL_HQ=$HQP_CELEBA_HQ; LFW=$HQP_LFW_LQ; FFHQ=$HQP_FFHQ_HQ
SWC=$HQP_ROOT/sweep_celeba                 # CelebA HQ degraded at the FFHQ sweep settings
TT=$E/transfer_t
RULE=$TT/rule_${OBJECTIVE}.json
ROW2=$R/lq_l3d0_s0
M_T="lpips dists deg musiq"                 # sets with GT (same as the FFHQ timestep sweep)
M_NR="musiq clipiqa"                        # LFW (no GT)
FAILS=()
T0=$(date +%s)
say() { echo "[$(date '+%F %H:%M:%S') +$(( ($(date +%s) - T0) / 60 ))m] $*"; }
step() { local name=$1; shift; say "START $name"; if "$@"; then say "OK    $name"; else say "FAIL  $name"; FAILS+=("$name"); fi; }
want() { [[ " $SECTIONS " == *" $1 "* ]]; }

score_val() {  # score_val IMG_DIR OUT_DIR "METRICS"   (FFHQ val names, GT from the FFHQ HQ folder)
  [ -f "$2/summary.json" ] && { say "skip score $2"; return 0; }
  $PY -m hqprompt.evaluate score --restored_dir "$1" --split val --metrics $3 --out_dir "$2"
}
score_dir() {  # score_dir IMG_DIR OUT_DIR "METRICS" [HQ_DIR]
  [ -f "$2/summary.json" ] && { say "skip score $2"; return 0; }
  $PY -m hqprompt.evaluate score --restored_dir "$1" --names_from_dir --metrics $3 --out_dir "$2" ${4:+--hq_dir "$4"}
}
fid() {  # fid IMG_DIR OUT_DIR REF_DIR   (adds FID to OUT_DIR/summary.json)
  [ -f "$2/summary.json" ] || { say "no $2/summary.json for FID"; return 1; }
  $PY -c "import json,sys; sys.exit(0 if 'fid' in json.load(open('$2/summary.json')) else 1)" && { say "skip fid $2"; return 0; }
  $PY -m hqprompt.evaluate fid --restored_dir "$1" --fid_ref "$3" --out_dir "$2"
}
infer_off() {  # infer_off OUT_DIR ARGS...   (official OSDFace, normal prompt)
  local out=$1; shift
  [ -f "$out/meta.json" ] && { say "skip infer $out"; return 0; }
  $PY -m hqprompt.infer_official --batch_size 4 --overwrite --prompt_variant normal "$@"
}
OFF() { if [ "$2" = 399 ]; then echo "$O/$1_normal"; else echo "$O/$1_normal_t$2"; fi; }   # OFF DATASET T
TARG() { [ "$1" = 399 ] || echo "--timestep $1"; }                                         # TARG T
infer_row2() {  # infer_row2 DATASET INPUT_DIR T
  local ds=$1 in=$2 t=$3 sfx=""; [ "$t" = 399 ] || sfx=_t$t
  [ -f "$ROW2/outputs/step_10000/lq/$ds$sfx/meta.json" ] && { say "skip infer row2 $ds$sfx"; return 0; }
  $PY -m hqprompt.infer --run_dir "$ROW2" --step 10000 --codes lq --input_dir "$in" --dataset_name "$ds" $(TARG $t)
}
apply_rule() {  # apply_rule OUT_DIR LABEL ARGS...
  local out=$1 label=$2; shift 2
  [ -f "$out/summary.json" ] && { say "skip apply $out"; return 0; }
  $PY -m hqprompt.transfer_t apply --rule "$RULE" --out_dir "$out" --label "$label" "$@"
}

# official model on one set: infer + score (+ FID) at every rule timestep, then apply the rule
off_set() {  # off_set KEY DATASET INPUT_DIR INPUT_SCORES "METRICS" HQ_DIR|- FID_REF|- [T399_SCORE_DIR]
  local key=$1 ds=$2 in=$3 insc=$4 mets=$5 hq=$6 ref=$7 reuse=${8:-}
  local S=$TT/off_$key args=() t out sc
  [ -d "$in" ] || { say "no input dir $in"; FAILS+=("$key input"); return; }
  [ "$insc" = "$S/input" ] && step "$key input musiq" score_dir "$in" "$S/input" "musiq"
  for t in $TS; do
    out=$(OFF $ds $t); sc=$S/t$t
    [ "$t" = 399 ] && [ -n "$reuse" ] && sc=$reuse
    step "$key infer t$t" infer_off "$out" --input_dir "$in" --dataset_name "$ds" $(TARG $t)
    if [ "$hq" = - ]; then step "$key score t$t" score_dir "$out" "$sc" "$mets"
    else step "$key score t$t" score_dir "$out" "$sc" "$mets" "$hq"; fi
    [ "$ref" = - ] || step "$key fid t$t" fid "$out" "$sc" "$ref"
    args+=(--result "$t=$sc" --images "$t=$out/images")
  done
  step "$key apply" apply_rule "$S/rule" "official, $key" --input_scores "$insc" --metrics $mets "${args[@]}"
  [ "$ref" = - ] || step "$key fid rule" fid "$S/rule" "$S/rule" "$ref"
}

# ======================================================================== fit (CPU)
mkdir -p "$TT"
[ -f "$RULE" ] || step "fit rule ($OBJECTIVE)" $PY -m hqprompt.transfer_t fit --objective "$OBJECTIVE" --out "$RULE"
if [ ! -f "$RULE" ]; then
  say "STOP: no frozen rule $RULE"; FAILS+=("rule missing")
  for f in "${FAILS[@]}"; do echo "  FAILED: $f"; done; echo "Log: $LOG"; exit 1
fi
TS=$($PY -m hqprompt.transfer_t ts --rule "$RULE") || { say "STOP: cannot read $RULE"; exit 1; }
say "frozen rule $RULE; timesteps needed: $TS"
for L in clean sev0 sev1; do   # in-sample reference (official, FFHQ: the rule was fitted on these rows)
  step "ffhq $L apply (in-sample)" apply_rule $TT/off_ffhq_$L "official, FFHQ $L (in-sample)" --ffhq_level $L --metrics $M_T
done

# ======================================================================== celeba
if want celeba; then
  say "===== CelebA (official)"
  if [ -f "$SWC/levels.json" ]; then say "skip degrade $SWC"
  else step "celeba degrade sev1 sev2" $PY -m hqprompt.degrade --hq_dir "$CEL_HQ" --name sweep_celeba --levels 1 2; fi
  off_set celeba_clean celeba_clean "$CEL_HQ" "$TT/off_celeba_clean/input" "$M_T" "$CEL_HQ" "$CEL_HQ"
  for k in 1 2; do
    off_set celeba_sev$k celeba_sev$k "$SWC/lq/sev$k" "$TT/off_celeba_sev$k/input" "$M_T" "$CEL_HQ" "$CEL_HQ"
  done
  # heavy = the self-generated CelebA LQ set; t=399 outputs ($O/celeba_normal), scores and input MUSIQ from section B
  off_set celeba_heavy celeba "$CEL_LQ" "$BM/celeba/lq_input" "$M_T" "$CEL_HQ" "$CEL_HQ" "$BM/celeba/official"
fi

# ======================================================================== lfw
if want lfw; then
  say "===== LFW (official)"
  off_set lfw lfw "$LFW" "$BM/lfw/lq_input" "$M_NR" - "$FFHQ" "$BM/lfw/official"
fi

# ======================================================================== row2
if want row2; then
  say "===== row 2 (lq_l3d0_s0) on FFHQ val, official-fitted rule"
  for L in clean sev0 sev1; do
    if [ $L = clean ]; then IN=$SW/hq_val; DS=clean_val; INSC=$E/tsev/clean/input; S399=$E/fixedpoint/row2_clean_it1
    else IN=$SW/lq/$L; DS=sweep_$L; INSC=$E/sweep/$L/lq_input; S399=$E/sweep/$L/row2; fi
    S=$TT/row2_ffhq_$L; args=()
    for t in $TS; do
      sfx=""; [ "$t" = 399 ] || sfx=_t$t
      sc=$S/t$t; [ "$t" = 399 ] && sc=$S399
      step "row2 $L infer t$t" infer_row2 $DS "$IN" $t
      step "row2 $L score t$t" score_val "$ROW2/outputs/step_10000/lq/$DS$sfx" "$sc" "$M_T"
      args+=(--result "$t=$sc")
    done
    step "row2 $L apply" apply_rule "$S/rule" "row 2, FFHQ $L" --input_scores "$INSC" --metrics $M_T "${args[@]}"
  done
fi

# ======================================================================== report
if want report; then
  SETS=()
  for L in clean sev0 sev1; do SETS+=(--set "official FFHQ $L (in-sample: the rule was fitted on these rows)=$TT/off_ffhq_$L"); done
  for x in "celeba_clean CelebA HQ as input (clean)" "celeba_sev1 CelebA HQ degraded at sev1" \
           "celeba_sev2 CelebA HQ degraded at sev2" "celeba_heavy CelebA self-generated LQ (heavy)" "lfw LFW (real, no GT)"; do
    set -- $x; k=$1; shift; SETS+=(--set "official, $*=$TT/off_$k/rule")
  done
  if want row2; then for L in clean sev0 sev1; do SETS+=(--set "row 2, FFHQ $L=$TT/row2_ffhq_$L/rule"); done; fi
  step "report" $PY -m hqprompt.transfer_t report --rule "$RULE" "${SETS[@]}" --out "$TT/report.md" --notes \
    "Run $(date '+%F %H:%M') on $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1); the reused t=399 outputs came from final_all.sh (A40) and overnight.sh." \
    "CelebA sev1/sev2 use the FFHQ sweep degradation (hqprompt/degrade.py LEVELS) applied to CelebA HQ; the CelebA heavy LQ set is self-generated, not the official one." \
    "FID: CelebA sets vs CelebA HQ (3000); LFW vs FFHQ 70k. FID has no CI. Input MUSIQ is computed on the 512 px input, as on FFHQ." \
    "Row 2 t=399 scores: FFHQ clean from eval/fixedpoint/row2_clean_it1, sev0/sev1 from eval/sweep/sev*/row2."
  say "report: $TT/report.md"
fi

say "=== DONE in $(( ($(date +%s) - T0) / 60 )) min. Failures: ${#FAILS[@]}"
for f in "${FAILS[@]}"; do echo "  FAILED: $f"; done
echo "Log: $LOG"
[ ${#FAILS[@]} -eq 0 ]

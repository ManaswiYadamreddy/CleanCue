#!/bin/bash
# USER APPROVAL REQUIRED: do not run this script until the user has approved it.
# Overnight analyses (GPU session, ~5-6 h on an A40; no training). Every step is skipped if its output already
# exists, so rerunning after a disconnect continues where it stopped. A failed step is logged and the script
# moves on to the next one; the list of failures is printed at the end.
#   0  prep (CPU): degraded val sets (work/sweep/lq/sev0..5) and row2<->row6 interpolated checkpoints
#   1  VAE ceiling: HQ -> VAE -> HQ, scored                                   (~5 min)
#   2  severity sweep: official {normal, shuffled, zero_embed} + rows 2/3/4/6 at sev0..5, scored,
#      plus output-difference (diff) and paired-bootstrap (compare) checks  (~3.5 h)
#   (6 runs right after 2, before 3: anchor-free fine-tunes, see below)
#   3  interpolation: seed-1 pair alpha 0..2, seed-0 pair alpha 0..2, scored on val, plus sanity diffs  (~50 min)
#   4  timestep probe: official model at t in {99..799}, normal and zero_embed prompts, scored  (~1 h)
#   5  report: work/eval/overnight_report/{report.md,*.csv,*.png}
#   6  anchor-free fine-tunes (--w_anchor 0) of row 2 (lq) and row 4 (hq_true), seed 0, then infer/score/compare.
#      Each training (~1.5-2 h) starts only if the elapsed time + 140 min < BUDGET_MIN (default 570 = 9.5 h).
#      Tests whether rows 2/3/4 looked identical only because the anchor loss holds them near the official model.
# Run inside an already-allocated GPU session:  bash jobs/overnight.sh
#$ -P cs599bg
#$ -l h_rt=12:00:00
#$ -l gpus=1
#$ -pe omp 4
#$ -j y
set -uo pipefail
HQP_CODE="${HQP_CODE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export HQP_CODE
source "$HQP_CODE/jobs/env.sh"
LOG="$HQP_ROOT/logs/overnight_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1
cd "$HQP_CODE"
nvidia-smi
PY=python
R=$HQP_ROOT/runs; E=$HQP_ROOT/eval; O=$HQP_ROOT/outputs/official; SW=$HQP_ROOT/sweep
M="lpips dists deg lmd musiq"
FAILS=()
T0=$(date +%s)
say() { echo "[$(date +%H:%M:%S) +$(( ($(date +%s) - T0) / 60 ))m] $*"; }
step() {  # step NAME CMD...   (runs CMD; records failure, never exits)
  local name=$1; shift
  say "START $name"
  if "$@"; then say "OK    $name"; else say "FAIL  $name"; FAILS+=("$name"); fi
}
score() {  # score IMG_DIR OUT_DIR
  [ -f "$2/summary.json" ] && { say "skip score $2"; return 0; }
  $PY -m hqprompt.evaluate score --restored_dir "$1" --split val --metrics $M --out_dir "$2"
}
diffo() {  # diffo A_DIR B_DIR OUT_JSON
  [ -f "$3" ] && { say "skip diff $3"; return 0; }
  $PY -m hqprompt.evaluate diff --a "$1" --b "$2" --out "$3"
}
cmp() {  # cmp A_EVAL B_EVAL OUT_JSON
  [ -f "$3" ] && { say "skip compare $3"; return 0; }
  $PY -m hqprompt.evaluate compare --a "$1" --b "$2" --out "$3" > /dev/null
}
infer_ft() {  # infer_ft RUN_DIR CODES DATASET INPUT_DIR [extra args]
  local run=$1 codes=$2 ds=$3 in=$4; shift 4
  [ -f "$run/outputs/step_10000/$codes/$ds/meta.json" ] && { say "skip infer $run $ds"; return 0; }
  $PY -m hqprompt.infer --run_dir "$run" --codes "$codes" --input_dir "$in" --dataset_name "$ds" "$@"
}
infer_off() {  # infer_off OUT_DIR ARGS...
  local out=$1; shift
  [ -f "$out/meta.json" ] && { say "skip infer $out"; return 0; }
  $PY -m hqprompt.infer_official --batch_size 4 --overwrite "$@"
}

# ---------------------------------------------------------------- 0. prep (CPU)
step "prep degrade" $PY -m hqprompt.degrade
step "prep interp s1" $PY -m hqprompt.lora_interp --run_a $R/lq_l3d0_s1 --run_b $R/lq_l3d0.3_s1 \
  --name interp_s1 --alphas 0 0.25 0.5 0.75 1 1.5 2
step "prep interp s0" $PY -m hqprompt.lora_interp --run_a $R/lq_l3d0_s0 --run_b $R/lq_l3d0.3_s0 \
  --name interp_s0 --alphas 0 0.5 1 1.5 2
if [ ! -f "$SW/levels.json" ]; then say "degraded sets missing: cannot run the sweep"; fi

# ---------------------------------------------------------------- 1. VAE ceiling
step "vae infer" bash -c "[ -f $HQP_ROOT/outputs/vae_bound/ffhq_val/meta.json ] || $PY -m hqprompt.vae_bound"
step "vae score" score $HQP_ROOT/outputs/vae_bound/ffhq_val $E/vae_bound

# ---------------------------------------------------------------- 2. severity sweep
for k in 0 1 2 3 4 5; do
  IN=$SW/lq/sev$k; DS=sweep_sev$k; EV=$E/sweep/sev$k
  [ -d "$IN" ] || { say "no $IN"; FAILS+=("sweep sev$k input"); continue; }
  step "sev$k lq_input score" score $IN $EV/lq_input
  for v in normal shuffled zero_embed; do
    step "sev$k off_$v" infer_off $O/${DS}_$v --input_dir $IN --dataset_name $DS --prompt_variant $v
    step "sev$k off_$v score" score $O/${DS}_$v $EV/off_$v
  done
  for x in "row2 lq_l3d0_s0 lq" "row3 null_l3d0_s0 null" "row4 hq_true_l3d0_s0 hq_true" "row6 lq_l3d0.3_s0 lq"; do
    set -- $x; ROW=$1; RUN=$R/$2; C=$3
    EXTRA=(); [ "$C" = hq_true ] && EXTRA=(--hq_dir $SW/hq_val)
    step "sev$k $ROW" infer_ft $RUN $C $DS $IN "${EXTRA[@]}"
    step "sev$k $ROW score" score $RUN/outputs/step_10000/$C/$DS $EV/$ROW
  done
  OUTS() { case $1 in off_*) echo $O/${DS}_${1#off_};; row2) echo $R/lq_l3d0_s0/outputs/step_10000/lq/$DS;;
           row3) echo $R/null_l3d0_s0/outputs/step_10000/null/$DS;; row4) echo $R/hq_true_l3d0_s0/outputs/step_10000/hq_true/$DS;;
           row6) echo $R/lq_l3d0.3_s0/outputs/step_10000/lq/$DS;; esac; }
  for p in "off_normal off_shuffled" "off_normal off_zero_embed" "row2 row3" "row2 row4" "row2 row6"; do
    set -- $p
    step "sev$k diff $1-$2" diffo "$(OUTS $1)" "$(OUTS $2)" $EV/diff_${1}_vs_${2}.json
  done
  for p in "row4 row2" "row3 row2" "row6 row2" "off_shuffled off_normal"; do
    set -- $p
    step "sev$k cmp $1-$2" cmp $EV/$1 $EV/$2 $EV/cmp_${1}_vs_${2}.json
  done
done
# sanity: sev0 through the --input_dir path should match the cached --split val outputs of row 2
step "sanity sev0 row2 vs val" diffo $R/lq_l3d0_s0/outputs/step_10000/lq/sweep_sev0 \
  $R/lq_l3d0_s0/outputs/step_10000/lq/val $E/sweep/sanity_sev0_row2_vs_val.json

step "report (after sweep)" $PY -m hqprompt.overnight_report

# ---------------------------------------------------------------- 6. anchor-free fine-tunes
BUDGET_MIN=${BUDGET_MIN:-570}
for x in "hq_true row4" "lq row2"; do
  set -- $x; P=$1; ROW=$2; N=${P}_noanchor_s0; RUN=$R/$N
  if [ -d $RUN/ckpt/step_010000 ]; then say "skip train $N"
  elif [ -d $RUN ]; then say "STOP: $RUN exists but is unfinished; not touching it"; FAILS+=("train $N unfinished"); continue
  elif [ $(( ($(date +%s) - T0) / 60 + 140 )) -ge $BUDGET_MIN ]; then say "not enough time left for $N"; FAILS+=("train $N (no time)"); continue
  else step "train $N" $PY -m hqprompt.finetune --prompt $P --seed 0 --w_anchor 0 --run_name $N; fi
  [ -d $RUN/ckpt/step_010000 ] || continue
  step "$N infer" bash -c "[ -f $RUN/outputs/step_10000/$P/val/meta.json ] || $PY -m hqprompt.infer --run_dir $RUN --codes $P --split val"
  step "$N score" score $RUN/outputs/step_10000/$P/val $E/${ROW}_noanchor
done
step "cmp row4na-row2na" cmp $E/row4_noanchor $E/row2_noanchor $E/row4_noanchor_vs_row2_noanchor.json
step "cmp row2na-row2" cmp $E/row2_noanchor $E/row2 $E/row2_noanchor_vs_row2.json
step "diff row2na-row4na" diffo $R/lq_noanchor_s0/outputs/step_10000/lq/val $R/hq_true_noanchor_s0/outputs/step_10000/hq_true/val $E/diff_row2na_vs_row4na.json

# ---------------------------------------------------------------- 3. interpolation
for a in 0 0.25 0.5 0.75 1 1.5 2; do
  RUN=$R/interp_s1_a$a
  step "interp s1 a$a" bash -c "[ -f $RUN/outputs/step_10000/lq/val/meta.json ] || $PY -m hqprompt.infer --run_dir $RUN --codes lq --split val"
  step "interp s1 a$a score" score $RUN/outputs/step_10000/lq/val $E/interp/s1_a$a
done
for a in 0 0.5 1 1.5 2; do
  RUN=$R/interp_s0_a$a
  step "interp s0 a$a" bash -c "[ -f $RUN/outputs/step_10000/lq/val/meta.json ] || $PY -m hqprompt.infer --run_dir $RUN --codes lq --split val"
  step "interp s0 a$a score" score $RUN/outputs/step_10000/lq/val $E/interp/s0_a$a
done
step "sanity interp s1 a0" diffo $R/interp_s1_a0/outputs/step_10000/lq/val $R/lq_l3d0_s1/outputs/step_10000/lq/val $E/interp/sanity_s1_a0_vs_row2.json
step "sanity interp s1 a1" diffo $R/interp_s1_a1/outputs/step_10000/lq/val $R/lq_l3d0.3_s1/outputs/step_10000/lq/val $E/interp/sanity_s1_a1_vs_row6.json

# ---------------------------------------------------------------- 4. timestep probe (official)
for t in 99 199 299 399 499 599 799; do
  for v in normal zero_embed; do
    if [ $t = 399 ]; then OUT=$O/ffhq_val_$v; else OUT=$O/ffhq_val_${v}_t$t; fi
    step "t$t $v" infer_off $OUT --split val --prompt_variant $v --timestep $t
    step "t$t $v score" score $OUT $E/tsweep/t${t}_$v
  done
  A=$O/ffhq_val_normal; B=$O/ffhq_val_zero_embed
  [ $t != 399 ] && { A=${A}_t$t; B=${B}_t$t; }
  step "t$t diff" diffo $A $B $E/tsweep/diff_t$t.json
done

# ---------------------------------------------------------------- 5. final report
step "report" $PY -m hqprompt.overnight_report

say "=== OVERNIGHT DONE in $(( ($(date +%s) - T0) / 60 )) min. Failures: ${#FAILS[@]}"
for f in "${FAILS[@]}"; do echo "  FAILED: $f"; done
echo "Report: $E/overnight_report/report.md   Log: $LOG"

#!/bin/bash
# USER APPROVAL REQUIRED: do not run this script until the user has approved it.
# Our own photos (classmates, professor) through the whole pipeline, for the presentation figures (~20-30 min on
# an A40; almost all of it is loading models, there are only a handful of faces):
#   1 align   work/class_faces/raw/*.jpg -> work/class_faces/hq/*.png (512x512, FFHQ-style crop)
#   2 degrade the sweep's severity levels 1-3 -> work/class_faces/lq/sev{1,2,3}
#   3 official OSDFace: clean face at t = 399 / 299 / 199 / 99, clean face fed back 2 and 3 times (t = 399),
#             each damage level at t = 399 / 299 / 199
#   4 our fine-tunes at each damage level and on the clean face: baseline (row 2), + 3D loss (row 6),
#             + identity prompt (oracle: identity from the clean photo)
#   5 score   every output against the clean photo (lpips dists deg musiq) -> work/eval/class_faces/*
#   6 figures work/class_faces/figures/*.png + table.md
# Rerun-safe (a step is skipped when its output exists); failures are listed at the end, exit 1 if any.
# Put the photos in work/class_faces/raw first (one face per photo; the file name becomes the label).
# Run directly in a GPU session from the repo root:  bash jobs/class_faces.sh
# Submit (no GPU type named; add -l gpu_type=... yourself; needs sm_80..sm_90, not Blackwell):
#   qsub -l gpus=1 -l gpu_c=8.0 -v HQP_CODE=/projectnb/cs599bg/manaswi/CleanCue jobs/class_faces.sh
#$ -P cs599bg
#$ -l h_rt=02:00:00
#$ -l gpus=1
#$ -pe omp 4
#$ -j y
set -uo pipefail
HQP_CODE="${HQP_CODE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export HQP_CODE
source "$HQP_CODE/jobs/env.sh"
LOG="$HQP_ROOT/logs/class_faces_$(date +%Y%m%d_%H%M%S).log"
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
CF=$HQP_ROOT/class_faces; HQ=$CF/hq; FIG=$CF/figures
R=$HQP_ROOT/runs; E=$HQP_ROOT/eval/class_faces; O=$HQP_ROOT/outputs/official
ROW2=$R/lq_l3d0_s0; ROW6=$R/lq_l3d0.3_s0; IDHQ=$R/lq_l3d0_idhq4_wa0_plr0.001_s0
LEVELS="1 2 3"
M="lpips dists deg musiq"
FAILS=()
T0=$(date +%s)
say() { echo "[$(date '+%F %H:%M:%S') +$(( ($(date +%s) - T0) / 60 ))m] $*"; }
step() { local name=$1; shift; say "START $name"; if "$@"; then say "OK    $name"; else say "FAIL  $name"; FAILS+=("$name"); fi; }

infer_off() {  # infer_off OUT_DIR ARGS...   (official OSDFace, normal prompt)
  local out=$1; shift
  [ -f "$out/meta.json" ] && { say "skip infer $out"; return 0; }
  $PY -m hqprompt.infer_official --batch_size 4 --overwrite --prompt_variant normal "$@"
}
FT() { echo "$1/outputs/step_10000/lq/$2"; }   # FT RUN_DIR DATASET -> fine-tune output dir
infer_ft() {  # infer_ft RUN_DIR DATASET INPUT_DIR [extra args]
  local run=$1 ds=$2 in=$3; shift 3
  [ -d "$run" ] || { say "missing run $run"; return 1; }
  [ -f "$(FT $run $ds)/meta.json" ] && { say "skip infer $run $ds"; return 0; }
  $PY -m hqprompt.infer --run_dir "$run" --codes lq --input_dir "$in" --dataset_name "$ds" "$@"
}
score() {  # score IMG_DIR TAG   (against the clean photos)
  [ -f "$E/$2/summary.json" ] && { say "skip score $2"; return 0; }
  $PY -m hqprompt.evaluate score --restored_dir "$1" --names_from_dir --metrics $M --out_dir "$E/$2" --hq_dir "$HQ"
}
grid() {  # grid NAME --col ... (figure NAME.png)
  local name=$1; shift
  $PY -m hqprompt.class_faces grid --out "$FIG/$name.png" --caption deg musiq "$@"
}

[ -n "$(ls "$CF/raw" 2>/dev/null)" ] || { echo "STOP: no photos in $CF/raw"; exit 1; }

# 1-2. align, degrade (the clean photos are scored against themselves once, for their MUSIQ)
if [ -f "$HQ/align.json" ]; then say "skip align"; else step "align" $PY -m hqprompt.class_faces align; fi
[ -f "$HQ/align.json" ] || { echo "STOP: alignment failed"; exit 1; }
if [ -f "$CF/levels.json" ]; then say "skip degrade"; else step "degrade" $PY -m hqprompt.degrade --hq_dir "$HQ" --name class_faces --levels $LEVELS; fi
step "score clean photos" score "$HQ" input_clean
for k in $LEVELS; do step "score input sev$k" score "$CF/lq/sev$k" input_sev$k; done

# 3. official OSDFace
step "off clean t399" infer_off $O/cf_clean_normal --input_dir "$HQ" --dataset_name cf_clean
step "off clean pass2" infer_off $O/cf_clean_it2_normal --input_dir $O/cf_clean_normal/images --dataset_name cf_clean_it2
step "off clean pass3" infer_off $O/cf_clean_it3_normal --input_dir $O/cf_clean_it2_normal/images --dataset_name cf_clean_it3
for t in 299 199 99; do
  step "off clean t$t" infer_off $O/cf_clean_normal_t$t --input_dir "$HQ" --dataset_name cf_clean --timestep $t
done
for k in $LEVELS; do
  step "off sev$k t399" infer_off $O/cf_sev${k}_normal --input_dir "$CF/lq/sev$k" --dataset_name cf_sev$k
  for t in 299 199; do
    step "off sev$k t$t" infer_off $O/cf_sev${k}_normal_t$t --input_dir "$CF/lq/sev$k" --dataset_name cf_sev$k --timestep $t
  done
done
for x in clean clean_it2 clean_it3 sev1 sev2 sev3; do step "score off $x" score $O/cf_${x}_normal off_${x}_t399; done
for t in 299 199 99; do step "score off clean t$t" score $O/cf_clean_normal_t$t off_clean_t$t; done
for k in $LEVELS; do for t in 299 199; do step "score off sev$k t$t" score $O/cf_sev${k}_normal_t$t off_sev${k}_t$t; done; done

# 4. our fine-tunes (the identity prompt takes its identity from the clean photo: an oracle / reference photo)
for L in clean sev1 sev2 sev3; do
  if [ $L = clean ]; then IN=$HQ; else IN=$CF/lq/$L; fi
  step "row2 $L" infer_ft $ROW2 cf_$L "$IN";  step "score row2 $L" score "$(FT $ROW2 cf_$L)" row2_$L
  step "row6 $L" infer_ft $ROW6 cf_$L "$IN";  step "score row6 $L" score "$(FT $ROW6 cf_$L)" row6_$L
  step "idhq $L" infer_ft $IDHQ cf_$L "$IN" --hq_dir "$HQ";  step "score idhq $L" score "$(FT $IDHQ cf_$L)" idhq_$L
done

# 6. figures (Deg = identity angle to the clean photo, lower is better; MUSIQ = quality score, higher is better)
c() { echo "$1=$2:$E/$3"; }   # c LABEL IMG_DIR EVAL_TAG
step "fig drift" grid drift --col "Original photo=$HQ" \
  --col "$(c 'OSDFace, pass 1' $O/cf_clean_normal off_clean_t399)" \
  --col "$(c 'pass 2' $O/cf_clean_it2_normal off_clean_it2_t399)" \
  --col "$(c 'pass 3' $O/cf_clean_it3_normal off_clean_it3_t399)"
step "fig timestep clean" grid timestep_clean --col "Original photo=$HQ" \
  --col "$(c 't = 399 (OSDFace)' $O/cf_clean_normal off_clean_t399)" \
  --col "$(c 't = 299' $O/cf_clean_normal_t299 off_clean_t299)" \
  --col "$(c 't = 199' $O/cf_clean_normal_t199 off_clean_t199)" \
  --col "$(c 't = 99' $O/cf_clean_normal_t99 off_clean_t99)"
for k in $LEVELS; do
  step "fig timestep sev$k" grid timestep_sev$k --col "Original photo=$HQ" \
    --col "$(c 'Damaged input' $CF/lq/sev$k input_sev$k)" \
    --col "$(c 't = 399 (OSDFace)' $O/cf_sev${k}_normal off_sev${k}_t399)" \
    --col "$(c 't = 299' $O/cf_sev${k}_normal_t299 off_sev${k}_t299)" \
    --col "$(c 't = 199' $O/cf_sev${k}_normal_t199 off_sev${k}_t199)"
  step "fig models sev$k" grid models_sev$k --col "Original photo=$HQ" \
    --col "$(c 'Damaged input' $CF/lq/sev$k input_sev$k)" \
    --col "$(c 'OSDFace' $O/cf_sev${k}_normal off_sev${k}_t399)" \
    --col "$(c 'Our baseline' "$(FT $ROW2 cf_sev$k)" row2_sev$k)" \
    --col "$(c '+ 3D loss' "$(FT $ROW6 cf_sev$k)" row6_sev$k)" \
    --col "$(c '+ identity prompt' "$(FT $IDHQ cf_sev$k)" idhq_sev$k)"
done
step "fig levels" grid levels --col "Original photo=$HQ" \
  --col "$(c 'Damage level 1' $CF/lq/sev1 input_sev1)" --col "$(c 'Level 2' $CF/lq/sev2 input_sev2)" \
  --col "$(c 'Level 3' $CF/lq/sev3 input_sev3)"

# table of every scored run (means over the photos)
a=(); for d in $E/*/; do [ -f "$d/per_image.csv" ] && a+=(--run "$(basename $d)=${d%/}"); done
mk_table() { $PY -m hqprompt.evaluate table "${a[@]}" --out "$E/table" > /dev/null; }
[ ${#a[@]} -gt 0 ] && step "table" mk_table

say "figures: $FIG"
say "=== DONE in $(( ($(date +%s) - T0) / 60 )) min. Failures: ${#FAILS[@]}"
for f in "${FAILS[@]:-}"; do [ -n "$f" ] && echo "  FAILED: $f"; done
echo "Log: $LOG"
[ ${#FAILS[@]} -eq 0 ]

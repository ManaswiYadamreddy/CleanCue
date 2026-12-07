#!/bin/bash
# USER APPROVAL REQUIRED: do not run this script until the user has approved it.
# Final-project experiments, in ONE GPU job, in this order:
#   A  idea 2  clean-input / idempotence test + timestep sweep and adaptive-timestep rule   (~2-2.5 h L40S)
#   B  idea 3  benchmark on CelebA-Test (self-generated LQ, has GT) and LFW (real, no GT), with FID  (~2.5-3 h)
#   C  idea 1  identity prompt: smoke, then 2 fine-tunes (oracle id from the clean face; control id from the LQ
#              face), both --w_anchor 0 --prompt_lr 1e-3, then val + CelebA eval with an id-swap test   (~3.5 h)
#   D  report  -> work/eval/final_report/report.md (concatenates the section reports)
# Rerun-safe: every step is skipped when its output exists; an interrupted fine-tune resumes from its latest
# checkpoint. A failed step is logged and the script moves on (except a failed smoke, which skips section C's
# training). Failures are listed at the end; exit 1 if any.
# Env (optional): SECTIONS="A B C D" (subset to run), T_LIST="99 199 299 499" (extra timesteps for section A).
# Submit (no GPU type named; add -l gpu_type=... yourself; needs sm_80..sm_90, not Blackwell):
#   qsub -l gpus=1 -l gpu_c=8.0 -v HQP_CODE=/projectnb/cs599bg/manaswi/CleanCue jobs/final_all.sh
#$ -P cs599bg
#$ -l h_rt=24:00:00
#$ -l gpus=1
#$ -pe omp 4
#$ -j y
set -uo pipefail
HQP_CODE="${HQP_CODE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export HQP_CODE
source "$HQP_CODE/jobs/env.sh"
LOG="$HQP_ROOT/logs/final_all_$(date +%Y%m%d_%H%M%S).log"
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
SECTIONS=${SECTIONS:-"A B C D"}
T_LIST=${T_LIST:-"99 199 299 499"}
R=$HQP_ROOT/runs; E=$HQP_ROOT/eval; O=$HQP_ROOT/outputs/official; SW=$HQP_ROOT/sweep
CEL_LQ=$HQP_CELEBA_LQ; CEL_HQ=$HQP_CELEBA_HQ; LFW=$HQP_LFW_LQ; FFHQ=$HQP_FFHQ_HQ
M_FULL="lpips dists deg lmd musiq id3d"     # val / CelebA (have GT)
M_FAST="lpips dists deg musiq id3d"         # fixed-point tables (no LMD: slow and not needed)
M_T="lpips dists deg musiq"                 # timestep sweep (matches the overnight sweep columns)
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
diffo() { [ -f "$3" ] && { say "skip diff $3"; return 0; }; $PY -m hqprompt.evaluate diff --a "$1" --b "$2" --out "$3"; }
cmp() { [ -f "$3" ] && { say "skip compare $3"; return 0; }
  for d in "$1" "$2"; do [ -f "$d/per_image.csv" ] || { say "missing $d"; return 1; }; done
  $PY -m hqprompt.evaluate compare --a "$1" --b "$2" --out "$3" > /dev/null; }
table() { local out=$1; shift; local a=(); for x in "$@"; do [ -f "${x#*=}/per_image.csv" ] && a+=(--run "$x"); done
  [ ${#a[@]} -gt 0 ] || return 1; $PY -m hqprompt.evaluate table "${a[@]}" --out "$out" > /dev/null; }
infer_off() {  # infer_off OUT_DIR ARGS...   (official OSDFace, normal prompt)
  local out=$1; shift
  [ -f "$out/meta.json" ] && { say "skip infer $out"; return 0; }
  $PY -m hqprompt.infer_official --batch_size 4 --overwrite --prompt_variant normal "$@"
}
infer_ft() {  # infer_ft RUN_DIR DATASET INPUT_DIR [extra args]   (codes lq)
  local run=$1 ds=$2 in=$3; shift 3
  [ -f "$run/outputs/step_10000/lq/$ds/meta.json" ] && { say "skip infer $run $ds"; return 0; }
  $PY -m hqprompt.infer --run_dir "$run" --codes lq --input_dir "$in" --dataset_name "$ds" "$@"
}
FT() { echo "$R/$1/outputs/step_10000/lq/$2"; }   # FT RUN DATASET -> fine-tune output dir

# ======================================================================== A. idea 2
if want A; then
  say "===== A: clean-input / idempotence + adaptive timestep"
  [ -f "$SW/levels.json" ] || step "A prep degrade" $PY -m hqprompt.degrade
  FP=$E/fixedpoint
  # A1. official: clean input, then outputs fed back in (2nd and 3rd pass); same for the LQ val outputs
  step "A off clean it1" infer_off $O/clean_val_normal --input_dir $SW/hq_val --dataset_name clean_val
  step "A off clean it2" infer_off $O/clean_val_it2_normal --input_dir $O/clean_val_normal/images --dataset_name clean_val_it2
  step "A off clean it3" infer_off $O/clean_val_it3_normal --input_dir $O/clean_val_it2_normal/images --dataset_name clean_val_it3
  step "A off lq it2" infer_off $O/lq_val_it2_normal --input_dir $O/ffhq_val_normal/images --dataset_name lq_val_it2
  step "A off lq it3" infer_off $O/lq_val_it3_normal --input_dir $O/lq_val_it2_normal/images --dataset_name lq_val_it3
  # row 2 on the clean face (one pass and two passes)
  step "A row2 clean it1" infer_ft $R/lq_l3d0_s0 clean_val $SW/hq_val
  step "A row2 clean it2" infer_ft $R/lq_l3d0_s0 clean_val_it2 "$(FT lq_l3d0_s0 clean_val)/images"
  for x in "vae $HQP_ROOT/outputs/vae_bound/ffhq_val" \
           "off_clean_it1 $O/clean_val_normal" "off_clean_it2 $O/clean_val_it2_normal" "off_clean_it3 $O/clean_val_it3_normal" \
           "off_lq_it1 $O/ffhq_val_normal" "off_lq_it2 $O/lq_val_it2_normal" "off_lq_it3 $O/lq_val_it3_normal" \
           "row2_clean_it1 $(FT lq_l3d0_s0 clean_val)" "row2_clean_it2 $(FT lq_l3d0_s0 clean_val_it2)" \
           "row2_lq_it1 $(FT lq_l3d0_s0 val)"; do
    set -- $x; step "A score $1" score_val $2 $FP/$1 "$M_FAST"
  done
  step "A diff off clean it1-it2" diffo $O/clean_val_normal $O/clean_val_it2_normal $FP/diff_off_clean_it1_vs_it2.json
  step "A diff off clean it2-it3" diffo $O/clean_val_it2_normal $O/clean_val_it3_normal $FP/diff_off_clean_it2_vs_it3.json
  step "A diff off lq it1-it2" diffo $O/ffhq_val_normal $O/lq_val_it2_normal $FP/diff_off_lq_it1_vs_it2.json
  step "A diff off lq it2-it3" diffo $O/lq_val_it2_normal $O/lq_val_it3_normal $FP/diff_off_lq_it2_vs_it3.json
  step "A cmp off clean vs vae" cmp $FP/off_clean_it1 $FP/vae $FP/cmp_off_clean_vs_vae.json
  step "A cmp row2 clean vs off clean" cmp $FP/row2_clean_it1 $FP/off_clean_it1 $FP/cmp_row2_clean_vs_off_clean.json
  step "A table fixedpoint" table $FP/table vae=$FP/vae off_clean_it1=$FP/off_clean_it1 off_clean_it2=$FP/off_clean_it2 \
    off_clean_it3=$FP/off_clean_it3 off_lq_it1=$FP/off_lq_it1 off_lq_it2=$FP/off_lq_it2 off_lq_it3=$FP/off_lq_it3 \
    row2_clean_it1=$FP/row2_clean_it1 row2_clean_it2=$FP/row2_clean_it2 row2_lq_it1=$FP/row2_lq_it1

  # A2. timestep sweep: clean and sev1..5 (sev0 = the overnight tsweep; t=399 of sev1..5 = the overnight sweep)
  step "A clean input musiq" score_val $SW/hq_val $E/tsev/clean/input "musiq"
  step "A clean t399 score" score_val $O/clean_val_normal $E/tsev/clean/t399 "$M_T"
  for L in clean sev1 sev2 sev3 sev4 sev5; do
    if [ $L = clean ]; then IN=$SW/hq_val; DS=clean_val; else IN=$SW/lq/$L; DS=sweep_$L; fi
    for t in $T_LIST; do
      step "A $L t$t" infer_off $O/${DS}_normal_t$t --input_dir $IN --dataset_name $DS --timestep $t
      step "A $L t$t score" score_val $O/${DS}_normal_t$t $E/tsev/$L/t$t "$M_T"
    done
  done
  step "A adaptive_t" $PY -m hqprompt.adaptive_t --ts $(echo "$T_LIST 399" | tr ' ' '\n' | sort -n | uniq | tr '\n' ' ')
fi

# ======================================================================== B. idea 3
BM=$E/benchmark
if want B; then
  say "===== B: benchmark (CelebA-Test self-generated LQ + LFW real)"
  step "B off celeba" infer_off $O/celeba_normal --input_dir $CEL_LQ --dataset_name celeba
  step "B off lfw" infer_off $O/lfw_normal --input_dir $LFW --dataset_name lfw
  for x in "row2 lq_l3d0_s0" "row6 lq_l3d0.3_s0" "row2_noanchor lq_noanchor_s0"; do
    set -- $x
    step "B $1 celeba" infer_ft $R/$2 celeba $CEL_LQ
    step "B $1 lfw" infer_ft $R/$2 lfw $LFW
  done
  # CelebA: full-reference + identity + FID against the CelebA HQ set
  for x in "lq_input $CEL_LQ" "official $O/celeba_normal" "row2 $(FT lq_l3d0_s0 celeba)" \
           "row6 $(FT lq_l3d0.3_s0 celeba)" "row2_noanchor $(FT lq_noanchor_s0 celeba)"; do
    set -- $x
    step "B score celeba $1" score_dir $2 $BM/celeba/$1 "$M_FULL" $CEL_HQ
    step "B fid celeba $1" fid $2 $BM/celeba/$1 $CEL_HQ
  done
  # LFW: no-reference + FID against FFHQ (70k; reference statistics are cached after the first call)
  for x in "lq_input $LFW" "official $O/lfw_normal" "row2 $(FT lq_l3d0_s0 lfw)" \
           "row6 $(FT lq_l3d0.3_s0 lfw)" "row2_noanchor $(FT lq_noanchor_s0 lfw)"; do
    set -- $x
    step "B score lfw $1" score_dir $2 $BM/lfw/$1 "$M_NR"
    step "B fid lfw $1" fid $2 $BM/lfw/$1 $FFHQ
  done
  for ds in celeba lfw; do
    for r in row2 row6 row2_noanchor; do
      step "B cmp $ds $r vs official" cmp $BM/$ds/$r $BM/$ds/official $BM/$ds/cmp_${r}_vs_official.json
    done
  done
fi

# ======================================================================== C. idea 1
IDF=(--prompt lq --w_anchor 0 --prompt_lr 1e-3 --seed 0)
ID_HQ=$R/lq_l3d0_idhq4_wa0_plr0.001_s0
ID_LQ=$R/lq_l3d0_idlq4_wa0_plr0.001_s0
IDE=$E/idprompt
train_id() {  # train_id hq|lq
  local run=$R/lq_l3d0_id${1}4_wa0_plr0.001_s0
  if [ -d "$run/ckpt/step_010000" ]; then say "skip train id$1 (finished)"; return 0; fi
  local last=""
  [ -d "$run/ckpt" ] && last=$(ls -d "$run"/ckpt/step_[0-9]* 2>/dev/null | grep -v '\.tmp$' | sort | tail -n 1 || true)
  if [ -n "$last" ]; then say "RESUME id$1 from $last"; $PY -m hqprompt.finetune "${IDF[@]}" --id_prompt $1 --resume "$last"
  elif [ -d "$run" ]; then say "STOP: $run exists with no checkpoint; look at it, delete it to retry"; return 1
  else $PY -m hqprompt.finetune "${IDF[@]}" --id_prompt $1; fi
}
infer_id() {  # infer_id RUN [--id_swap]   (val)
  local sub=lq; [ "${2:-}" = "--id_swap" ] && sub=lq_idswap
  [ -f "$1/outputs/step_10000/$sub/val/meta.json" ] && { say "skip infer $1 $sub"; return 0; }
  $PY -m hqprompt.infer --run_dir "$1" --codes lq --split val ${2:-}
}
if want C; then
  say "===== C: identity prompt"
  SMOKE=$R/smoke_lq_idhq4_wa0_plr0.001_s0
  SMOKE_OK=0
  if [ -f "$SMOKE/smoke_report.json" ] && $PY -c "import json,sys; sys.exit(0 if json.load(open('$SMOKE/smoke_report.json'))['passed'] else 1)"; then
    SMOKE_OK=1; say "skip smoke (passed)"
  elif [ -d "$SMOKE" ]; then say "smoke dir exists but did not pass: $SMOKE (look, delete to retry)"; FAILS+=("C smoke")
  else
    say "START C smoke"
    if $PY -m hqprompt.finetune --smoke "${IDF[@]}" --id_prompt hq; then SMOKE_OK=1; say "OK smoke"; else FAILS+=("C smoke"); say "FAIL smoke: skipping C training"; fi
  fi
  if [ $SMOKE_OK = 1 ]; then
    step "C train idhq" train_id hq
    step "C train idlq" train_id lq
  fi
  for x in "idhq $ID_HQ" "idlq $ID_LQ"; do
    set -- $x; N=$1; RUN=$2
    [ -d "$RUN/ckpt/step_010000" ] || { say "no finished $RUN"; continue; }
    step "C $N infer val" infer_id $RUN
    step "C $N infer val idswap" infer_id $RUN --id_swap
    step "C $N score" score_val $RUN/outputs/step_10000/lq/val $IDE/$N "$M_FULL"
    step "C $N score idswap" score_val $RUN/outputs/step_10000/lq_idswap/val $IDE/${N}_idswap "$M_FULL"
    step "C $N diff own vs idswap" diffo $RUN/outputs/step_10000/lq/val $RUN/outputs/step_10000/lq_idswap/val $IDE/diff_${N}_vs_idswap.json
    step "C $N celeba" infer_ft $RUN celeba $CEL_LQ --hq_dir $CEL_HQ
    step "C $N celeba score" score_dir $(FT ${RUN##*/} celeba) $BM/celeba/$N "$M_FULL" $CEL_HQ
    step "C $N celeba fid" fid $(FT ${RUN##*/} celeba) $BM/celeba/$N $CEL_HQ
  done
  step "C score row2_noanchor" score_val $(FT lq_noanchor_s0 val) $IDE/row2_noanchor "$M_FULL"
  step "C score official" score_val $O/ffhq_val_normal $IDE/official "$M_FULL"
  step "C cmp idhq vs idlq" cmp $IDE/idhq $IDE/idlq $IDE/cmp_idhq_vs_idlq.json
  step "C cmp idhq vs row2na" cmp $IDE/idhq $IDE/row2_noanchor $IDE/cmp_idhq_vs_row2_noanchor.json
  step "C cmp idlq vs row2na" cmp $IDE/idlq $IDE/row2_noanchor $IDE/cmp_idlq_vs_row2_noanchor.json
  step "C cmp idhq vs idhq_swap" cmp $IDE/idhq $IDE/idhq_idswap $IDE/cmp_idhq_vs_idhq_idswap.json
  step "C cmp idlq vs idlq_swap" cmp $IDE/idlq $IDE/idlq_idswap $IDE/cmp_idlq_vs_idlq_idswap.json
  step "C cmp celeba idhq vs idlq" cmp $BM/celeba/idhq $BM/celeba/idlq $BM/celeba/cmp_idhq_vs_idlq.json
  step "C table" table $IDE/table official=$IDE/official row2_noanchor=$IDE/row2_noanchor idlq=$IDE/idlq idhq=$IDE/idhq \
    idlq_idswap=$IDE/idlq_idswap idhq_idswap=$IDE/idhq_idswap
fi

# ======================================================================== D. report
if want D; then
  B=$BM
  step "D table celeba" table $B/celeba_table lq_input=$B/celeba/lq_input official=$B/celeba/official row2=$B/celeba/row2 \
    row6=$B/celeba/row6 row2_noanchor=$B/celeba/row2_noanchor idlq_control=$B/celeba/idlq idhq_oracle=$B/celeba/idhq
  step "D table lfw" table $B/lfw_table lq_input=$B/lfw/lq_input official=$B/lfw/official row2=$B/lfw/row2 \
    row6=$B/lfw/row6 row2_noanchor=$B/lfw/row2_noanchor
  RP=$E/final_report; mkdir -p $RP
  {
    echo "# Final-project experiments ($(date '+%F %H:%M'), $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1))"
    echo; echo "## A. Clean input / idempotence (FFHQ val, 500 faces; scored against the clean face)"; echo
    echo "it1 = one pass; it2/it3 = the output fed back in. vae = encode/decode of the clean face (the ceiling)."; echo
    cat $E/fixedpoint/table.md 2>/dev/null || echo "(missing)"
    for f in $E/fixedpoint/diff_*.json; do [ -f "$f" ] && $PY -c "import json; d=json.load(open('$f')); print(f\"- {'$f'.split('/')[-1]}: mean LPIPS between passes {d['lpips']['mean']:.4f}\")"; done
    echo; cat $E/adaptive_t/report.md 2>/dev/null | sed 's/^# /## A2. /' || echo "(adaptive_t missing)"
    echo; echo "## B. Benchmark: CelebA-Test (self-generated LQ, 3000) — FID vs CelebA HQ"; echo
    cat $B/celeba_table.md 2>/dev/null || echo "(missing)"
    echo; echo "## B. Benchmark: LFW (real, 1711, no GT) — FID vs FFHQ 70k"; echo
    cat $B/lfw_table.md 2>/dev/null || echo "(missing)"
    for f in $B/*/cmp_*.json $E/idprompt/cmp_*.json; do [ -f "$f" ] || continue
      $PY -c "
import json; d=json.load(open('$f'))
print('- $f'.replace('$E/','') + ': ' + '; '.join(f\"{m} {r['mean_diff']:+.4f} [{r['lo']:+.4f},{r['hi']:+.4f}]{'*' if r.get('a_significantly_better') else ''}\" for m,r in d['metrics'].items()))"
    done
    echo; echo "## C. Identity prompt (FFHQ val). idhq = oracle (ArcFace of the clean face), idlq = control (ArcFace of the LQ face); _idswap = identity of another face"; echo
    cat $E/idprompt/table.md 2>/dev/null || echo "(missing)"
    for f in $E/idprompt/diff_*.json; do [ -f "$f" ] && $PY -c "import json; d=json.load(open('$f')); print(f\"- {'$f'.split('/')[-1]}: mean LPIPS own vs swapped identity {d['lpips']['mean']:.4f}\")"; done
    for r in $ID_HQ $ID_LQ; do [ -f $r/train_log.jsonl ] && $PY -c "
import json; L=[json.loads(l) for l in open('$r/train_log.jsonl')]
print(f\"- {'$r'.split('/')[-1]}: id_gain {L[0].get('id_gain'):.3f} -> {L[-1].get('id_gain'):.3f}, it/s {L[-1]['it_s']:.2f}\")"; done
    echo; echo "* in comparisons = a significantly better than b (95% paired bootstrap). Deg uses the same ArcFace that the idhq/idlq"
    echo "runs are fed and trained with; id3d (D3DFR shape coefficients) is the independent identity check. The CelebA LQ set is self-generated."
    echo "row2_noanchor was trained on an A40; check the GPU of the id runs in their config.json (GPU/seed noise: MUSIQ ~0.05)."
  } > $RP/report.md
  say "report: $RP/report.md"
fi

say "=== DONE in $(( ($(date +%s) - T0) / 60 )) min. Failures: ${#FAILS[@]}"
for f in "${FAILS[@]}"; do echo "  FAILED: $f"; done
echo "Log: $LOG"
[ ${#FAILS[@]} -eq 0 ]

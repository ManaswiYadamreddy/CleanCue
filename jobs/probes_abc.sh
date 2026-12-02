#!/bin/bash
# USER APPROVAL REQUIRED: do not run this script until the user has approved it.
# Ideas A / C / B (dgm_project_ideas.md section 3, Tier 1): mechanism probes, no training, weights frozen.
# Every step is skipped if its summary.json already exists (B: only when it says "complete": true), so a rerun
# after a disconnect continues where it stopped (B also resumes per face). A failed step is logged and the
# script moves on; the list of failures is printed at the end.
#   A  attn_probe : token norms, per-layer attn2 entropy / output-vs-residual, exact attn2 ablations, prompt gain
#                   sweep (official + row 2)                                           -> work/probes/attn   (~15 min)
#   C  eps_probe  : eps_t = unet(z_lq, t, c) for official / row 2 / base SD-2.1, t-ignorant x0, compared with
#                   eval/tsweep (read only)                                            -> work/probes/eps    (~25 min)
#   B  invert     : per-face prompt / latent / simplex inversion + one universal prompt -> work/probes/invert (~1-1.5 h)
# Sizes (env vars, defaults in brackets): N_FACES_A [100], GAINS ["1 3 10 30"], N_FACES_C [100],
#   N_FACES_B [32], STEPS_B [100], UNIV_N [400], UNIV_STEPS [200], CHUNK_B [3] (methods per sub-batch; lower it
#   if out of memory), B_MAX_MIN [120] (B stops cleanly between faces after this; rerun to continue),
#   ROW2 [$HQP_ROOT/runs/lq_l3d0_s0]
# Run inside an already-allocated GPU session:  bash jobs/probes_abc.sh
#$ -P cs599bg
#$ -l h_rt=05:00:00
#$ -l gpus=1
#$ -pe omp 4
#$ -j y
set -uo pipefail
HQP_CODE="${HQP_CODE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export HQP_CODE
source "$HQP_CODE/jobs/env.sh"
LOG="$HQP_ROOT/logs/probes_abc_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1
cd "$HQP_CODE"
nvidia-smi
PY=python
P=$HQP_ROOT/probes
ROW2=${ROW2:-$HQP_ROOT/runs/lq_l3d0_s0}
N_FACES_A=${N_FACES_A:-100}; GAINS=${GAINS:-"1 3 10 30"}; N_FACES_C=${N_FACES_C:-100}
N_FACES_B=${N_FACES_B:-32}; STEPS_B=${STEPS_B:-100}; UNIV_N=${UNIV_N:-400}; UNIV_STEPS=${UNIV_STEPS:-200}
CHUNK_B=${CHUNK_B:-3}; B_MAX_MIN=${B_MAX_MIN:-120}
FAILS=()
T0=$(date +%s)
say() { echo "[$(date +%H:%M:%S) +$(( ($(date +%s) - T0) / 60 ))m] $*"; }
step() {  # step NAME CMD...   (runs CMD; records failure, never exits)
  local name=$1; shift
  say "START $name"
  if "$@"; then say "OK    $name"; else say "FAIL  $name"; FAILS+=("$name"); fi
}
RUNARG=()
if [ -d "$ROW2/ckpt" ]; then RUNARG=(--run_dir "$ROW2"); else say "no row-2 run at $ROW2: probing without it"; FAILS+=("row 2 missing"); fi

# ---------------------------------------------------------------- A. attention probes
if [ -f "$P/attn/summary.json" ]; then say "skip A ($P/attn/summary.json exists)"
else step "A attn_probe" $PY -m hqprompt.attn_probe --n_faces "$N_FACES_A" --gains $GAINS "${RUNARG[@]}"; fi

# ---------------------------------------------------------------- C. eps_t probe
if [ -f "$P/eps/summary.json" ]; then say "skip C ($P/eps/summary.json exists)"
else step "C eps_probe" $PY -m hqprompt.eps_probe --n_faces "$N_FACES_C" "${RUNARG[@]}"; fi

# ---------------------------------------------------------------- B. inversion (longest; resumable per face)
if grep -q '"complete": true' "$P/invert/summary.json" 2>/dev/null; then say "skip B (complete)"
else step "B invert" $PY -m hqprompt.invert --n_faces "$N_FACES_B" --steps "$STEPS_B" --univ_n "$UNIV_N" \
  --univ_steps "$UNIV_STEPS" --chunk "$CHUNK_B" --max_minutes "$B_MAX_MIN"
  grep -q '"complete": true' "$P/invert/summary.json" 2>/dev/null || { say "B not complete yet: rerun this script to continue"; FAILS+=("B incomplete"); }
fi

say "=== PROBES DONE in $(( ($(date +%s) - T0) / 60 )) min. Failures: ${#FAILS[@]}"
for f in "${FAILS[@]}"; do echo "  FAILED: $f"; done
echo "Outputs: $P/{attn,eps,invert}/summary.json   Log: $LOG"

#!/bin/bash
# USER APPROVAL REQUIRED: do not run this script until the user has approved it.
# Image panels of val restorations (CPU only, ~1-2 min each) -> $HQP_ROOT/panels/{p1,p2}/*.png + index.json.
# Columns: HQ | LQ | Official OSDFace | fine-tuned rows | |A-B|x8 diff map. Groups: 12 random faces, plus the 6 faces
# where the proposal row beats row 2 most and the 6 where it does worst (so the panel is not cherry-picked).
# Env: PANEL=p1 (Proposal 1: rows 2/3/4, selected by LPIPS row 4 vs row 2) or p2 (Proposal 2: row 6 L=0.1/0.3,
#   selected by Deg row 6 L=0.3 vs row 2). Extra ARGS are passed through to hqprompt.panels.
# Run inside any session (no GPU needed):  PANEL=p1 bash jobs/panels.sh
#$ -P cs599bg
#$ -l h_rt=0:30:00
#$ -pe omp 1
#$ -j y
set -euo pipefail
HQP_CODE="${HQP_CODE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export HQP_CODE
source "$HQP_CODE/jobs/env.sh"
exec > >(tee -a "$HQP_ROOT/logs/panels_$(date +%Y%m%d_%H%M%S).log") 2>&1
cd "$HQP_CODE"
R=$HQP_ROOT/runs; E=$HQP_ROOT/eval
OFF="Official=$HQP_ROOT/outputs/official/ffhq_val_normal"
ROW2="Row2 base (LQ prompt)=$R/lq_l3d0_s0/outputs/step_10000/lq/val:$E/row2"
case "${PANEL:?set PANEL=p1|p2}" in
  p1)
    python -m hqprompt.panels --name p1 --col "$OFF" --col "$ROW2" \
      --col "Row3 (no prompt)=$R/null_l3d0_s0/outputs/step_10000/null/val:$E/row3" \
      --col "Row4 (true HQ codes)=$R/hq_true_l3d0_s0/outputs/step_10000/hq_true/val:$E/row4" \
      --diff "Row4 (true HQ codes),Row2 base (LQ prompt)" \
      --select_by lpips --a "Row4 (true HQ codes)" --b "Row2 base (LQ prompt)" "$@" ;;
  p2)
    B2="Row2 base (no 3D loss)"; S1="Row6 +3D loss L=0.1"; S3="Row6 +3D loss L=0.3"
    python -m hqprompt.panels --name p2 --col "$OFF" \
      --col "$B2=$R/lq_l3d0_s0/outputs/step_10000/lq/val:$E/row2" \
      --col "$S1=$R/lq_l3d0.1_s0/outputs/step_10000/lq/val:$E/row6_l3d0.1" \
      --col "$S3=$R/lq_l3d0.3_s0/outputs/step_10000/lq/val:$E/row6_l3d0.3" \
      --diff "$S3,$B2" --select_by deg --a "$S3" --b "$B2" "$@" ;;
  *) echo "unknown PANEL=$PANEL (p1|p2)"; exit 1 ;;
esac

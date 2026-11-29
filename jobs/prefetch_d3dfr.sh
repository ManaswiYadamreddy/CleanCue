#!/bin/bash
# USER APPROVAL REQUIRED: do not run this script until the user has approved it.
# Proposal 2: fetch the D3DFR (Deep3DFaceRecon_pytorch) files into $HQP_D3DFR_DIR (default $HQP_ROOT/model_cache/d3dfr).
# Needs internet. No GPU: download + sha256 + a CPU strict-load of the state dict (~1 min).
# Run:  bash jobs/prefetch_d3dfr.sh
#
# Files (only these two; the Basel Face Model is NOT needed, because the loss compares coefficients and never renders):
#   epoch_20.pth               D3DFR regressor, = Deep3DFaceRecon_pytorch checkpoints/face_recon/epoch_20.pth (289 MB).
#                              Official source is a Google Drive folder linked from the Deep3DFaceRecon_pytorch README,
#                              which needs a browser. Default URL here is the byte-identical copy SadTalker redistributes
#                              on Hugging Face; sha256 is checked either way. To use the official copy instead, download it
#                              on the Mac, scp it to $HQP_D3DFR_DIR/epoch_20.pth, and run this script (it skips present files).
#   similarity_Lm3D_all.mat    68-point 3-D template from the repo's BFM/ folder (public, 994 B). Only --check uses it,
#                              to confirm the 5-point template hard-coded in hqprompt/structure_loss.py.
# License: Deep3DFaceRecon_pytorch's coefficients are in the BFM09 basis, and the model is meant for non-commercial
#   research, like the BFM. Course research use fits that. The user should read the repo README/LICENSE once. No form is needed
#   because the BFM .mat files themselves are not downloaded.
# Optional qsub headers below are inert under bash.
#$ -P cs599bg
#$ -l h_rt=0:30:00
#$ -pe omp 1
#$ -j y
set -euo pipefail
HQP_CODE="${HQP_CODE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export HQP_CODE
source "$HQP_CODE/jobs/env.sh"
exec > >(tee -a "$HQP_ROOT/logs/prefetch_d3dfr_$(date +%Y%m%d_%H%M%S).log") 2>&1
cd "$HQP_CODE"
D="${HQP_D3DFR_DIR:-$HQP_MODEL_CACHE/d3dfr}"
case "$(realpath -m "$D")/" in "$(realpath -m "$HQP_ROOT")"/*) ;; *) echo "refusing: $D is outside $HQP_ROOT"; exit 1;; esac
mkdir -p "$D"
CKPT_URL="${D3DFR_CKPT_URL:-https://huggingface.co/vinthony/SadTalker/resolve/main/epoch_20.pth}"
LM3D_URL="${D3DFR_LM3D_URL:-https://github.com/sicxu/Deep3DFaceRecon_pytorch/raw/master/BFM/similarity_Lm3D_all.mat}"
CKPT_SHA=6d17a6b23457b521801baae583cb6a58f7238fe6721fc3d65d76407460e9149b
LM3D_SHA=53b83ce6e35c50ddc3e97603650cef4970320c157e75c241c844f29c1dcba65a

fetch() {  # url dest sha
  if [ ! -s "$2" ]; then
    curl -fL --retry 3 -o "$2.part" "$1"
    mv "$2.part" "$2"
  fi
  got=$(sha256sum "$2" | cut -d' ' -f1)
  if [ "$got" != "$3" ]; then
    echo "FAIL: sha256 of $2 is $got, expected $3"
    echo "(A different copy of epoch_20.pth may still be valid. Do not edit the hash without verifying the new copy first.)"
    exit 1
  fi
  echo "ok $2 sha256 $got"
}
fetch "$CKPT_URL" "$D/epoch_20.pth" "$CKPT_SHA"
fetch "$LM3D_URL" "$D/similarity_Lm3D_all.mat" "$LM3D_SHA"
chmod a-w "$D/epoch_20.pth" "$D/similarity_Lm3D_all.mat"

HQP_D3DFR_DIR="$D" python - <<'PY'
import numpy as np, scipy.io as sio
from hqprompt import structure_loss as S
from hqprompt.paths import get_paths
p = get_paths()
m = S.load_regressor(p, "cpu")          # strict load of 'net_recon' into ResNet-50 + 7 heads
d = float(np.abs(S.lm3d_5p_from_68(sio.loadmat(p.d3dfr_lm3d)["lm"]) - S.LM3D_5P).max())
assert d < 1e-6, f"5-point template differs from the hard-coded one by {d}"
print("ok D3DFR regressor strict-loaded;", sum(x.numel() for x in m.parameters()), "params; template diff", d, flush=True)
PY

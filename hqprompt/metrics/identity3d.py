"""'id3d': 1 - cos between the D3DFR identity (BFM shape) coefficients of the restored and HQ face.

A second identity measure that does not use ArcFace. The identity-prompt runs (finetune --id_prompt) are fed the
ArcFace embedding and trained with an ArcFace loss, so ArcFace-based Deg alone would grade them with their own
input. Same frozen regressor and fixed FFHQ-512 crop as the Proposal 2 structure loss (structure_loss.py), so it
needs 512x512 FFHQ-aligned faces. Note: rows 6/7 are trained on this distance (plus exp), so for them it is
not independent.
"""
from __future__ import annotations

import numpy as np
import torch

from hqprompt import structure_loss
from hqprompt.paths import Paths


class Identity3DDistance:
    def __init__(self, paths: Paths, device="cuda", regressor=None):
        self.device = torch.device(device)
        reg = regressor if regressor is not None else structure_loss.load_regressor(paths, self.device)
        self.loss = structure_loss.StructureLoss(reg).to(self.device).eval()

    @torch.no_grad()
    def compute(self, restored_01: torch.Tensor, hq_01: torch.Tensor) -> np.ndarray:
        x = restored_01.to(self.device).float().clamp(0, 1)
        h = hq_01.to(self.device).float().clamp(0, 1)
        return self.loss.terms(x, h)["id"].double().cpu().numpy()

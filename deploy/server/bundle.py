"""The model bundle: one folder holding every weight the server needs. Written by deploy/export_bundle.py,
read by deploy/server/pipeline.py. Both import the names below, so the two cannot drift apart.

bundle/
  manifest.json             sizes + sha256 of every file, sources, export time
  NOTICE.md                 what each component is and its license
  unet/                     SD 2.1 UNet with the official OSDFace LoRA merged in (fp32, diffusers format)
  vae/                      SD 2.1 VAE (fp32, diffusers format)
  scheduler/                SD 2.1 scheduler config (only alphas_cumprod is used)
  vq_lq.safetensors         LQ branch of OSDFace's codebook encoder (encoder + quant_conv + codebook), fp32
  vq_lq.json                its architecture config
  official_prompt.safetensors  OSDFace's prompt projection (embedding_change), fp32
  faithful/trainable.safetensors  row 6: our LoRA ("lora." keys) + prompt projection/positions ("prompt." keys)
  faithful/config.json      how row 6 was trained and must be run (rank, alpha, targets, t, amp, ...)
  realistic/config.json     how official OSDFace was run in the evaluation (t, fp32, VAE sample, seed)
  realistic/rule.json       the per-image timestep rule (input MUSIQ bins -> t), fitted on FFHQ
  weights/musiq_koniq_ckpt-e95806b9.pth   MUSIQ (KonIQ) weights for the rule
  torch/hub/checkpoints/    face_alignment weights (S3FD detector, 2DFAN4 landmarks); TORCH_HOME points here
  reference/reference.json  a few inputs with the outputs saved by the evaluated runs (for the deploy check)
  reference/{inputs,outputs}/...
"""
from __future__ import annotations

import hashlib
import json
import os

UNET_DIR = "unet"
VAE_DIR = "vae"
SCHEDULER_DIR = "scheduler"
VQ_WEIGHTS = "vq_lq.safetensors"
VQ_CONFIG = "vq_lq.json"
OFFICIAL_PROMPT = "official_prompt.safetensors"
FAITHFUL_TRAINABLE = "faithful/trainable.safetensors"
FAITHFUL_CONFIG = "faithful/config.json"
REALISTIC_CONFIG = "realistic/config.json"
RULE = "realistic/rule.json"
MUSIQ_WEIGHTS = "weights/musiq_koniq_ckpt-e95806b9.pth"
TORCH_HOME = "torch"
FAN_FILES = ("s3fd-619a316812.pth", "2DFAN4-11f355bf06.pth.tar")
REFERENCE_JSON = "reference/reference.json"
MANIFEST = "manifest.json"
NOTICE = "NOTICE.md"

MODES = ("faithful", "realistic")
FORMAT_VERSION = 1


def sha256_file(path: str, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                return h.hexdigest()
            h.update(b)


def list_files(root: str) -> list[str]:
    out = []
    for d, _, files in os.walk(root):
        for f in files:
            rel = os.path.relpath(os.path.join(d, f), root)
            if rel != MANIFEST:
                out.append(rel)
    return sorted(out)


def write_manifest(root: str, extra: dict) -> dict:
    files = {rel: {"bytes": os.path.getsize(os.path.join(root, rel)), "sha256": sha256_file(os.path.join(root, rel))}
             for rel in list_files(root)}
    man = {"format_version": FORMAT_VERSION, "files": files,
           "total_gb": round(sum(f["bytes"] for f in files.values()) / 1e9, 3), **extra}
    with open(os.path.join(root, MANIFEST), "w") as f:
        json.dump(man, f, indent=2, sort_keys=True)
    return man


def verify_manifest(root: str, check_hash: bool = True) -> list[str]:
    """Problems found (empty list = the bundle is complete and unchanged)."""
    with open(os.path.join(root, MANIFEST)) as f:
        man = json.load(f)
    problems = []
    if man.get("format_version") != FORMAT_VERSION:
        problems.append(f"format_version {man.get('format_version')} != {FORMAT_VERSION}")
    for rel, info in man["files"].items():
        p = os.path.join(root, rel)
        if not os.path.isfile(p):
            problems.append(f"missing: {rel}")
        elif os.path.getsize(p) != info["bytes"]:
            problems.append(f"size differs: {rel}")
        elif check_hash and sha256_file(p) != info["sha256"]:
            problems.append(f"sha256 differs: {rel}")
    extra = sorted(set(list_files(root)) - set(man["files"]))
    problems += [f"not in manifest: {rel}" for rel in extra]
    return problems

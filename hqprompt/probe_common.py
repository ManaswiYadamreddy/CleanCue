"""Shared setup for the ideas A/B/C probes (attn_probe, invert, eps_probe): data, models, metrics, provenance.

Inputs are the cached val latents `lat_lq` (posterior mean, fp16 -> fp32) and the cached official 77-token
prompt indices `lq_prompt77`, exactly what the fine-tuned rows were trained / scored on.
Model builders reuse finetune.load_models / add_lora / build_prompt_encoder / load_trainable (like infer.py).
A dry run uses the tiny models and finetune.prepare_dry_run's synthetic cache under an explicit --out_root.
"""
from __future__ import annotations

import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.transforms import ToPILImage

from hqprompt import _steps, data, finetune, osdface
from hqprompt.common import (code_fingerprint, env_info, get_device, require_bf16,
                             seed_everything, set_numerics)
from hqprompt.paths import Paths, assert_writable, weights_manifest

CLIP_CAPTIONS = ("", "a photo of a face", "a high quality portrait photograph of a person",
                 "a close-up photo of a man", "a close-up photo of a woman")


# --------------------------------------------------------------------------- setup
def common_setup(args) -> tuple[Paths, torch.device, torch.dtype | None]:
    """Paths (dry run: synthetic data under out_root), device, amp dtype; seeds and numerics."""
    paths = _steps.run_paths(args)
    device = get_device(args.dry_run)
    seed_everything(args.seed)
    set_numerics(deterministic=True, tf32=False)
    amp = torch.bfloat16 if getattr(args, "dtype", "fp32") == "bf16" and not args.dry_run else None
    if amp is not None:
        require_bf16(device)
    if args.dry_run:
        paths = finetune.prepare_dry_run(paths)
    return paths, device, amp


def out_dir(paths: Paths, override: str | None, default_sub: str) -> str:
    d = assert_writable(override or f"{paths.out_root}/probes/{default_sub}", paths)
    os.makedirs(d, exist_ok=True)
    return d


def provenance(args, paths: Paths, extra: dict | None = None) -> dict:
    out = {"args": vars(args), "env": env_info(), "code": code_fingerprint(),
           "weights": {} if args.dry_run else _safe_manifest(paths)}
    out.update(extra or {})
    return out


def _safe_manifest(paths: Paths) -> dict:
    try:
        return weights_manifest(paths)
    except Exception as e:  # provenance only
        return {"error": f"{type(e).__name__}: {e}"}


# --------------------------------------------------------------------------- data
def load_split(paths: Paths, split: str, n: int | None, items=("lat_lq", "lq_prompt77", "lq_idx"),
               seed: int | None = None) -> dict:
    """First n faces of a cache split (cache order = sorted ids), or a seeded random n if seed is given.
    -> {"ids": [int], "lat": fp32 (n,4,64,64), "idx77": int64 (n,77), "idx256": int64 (n,256)}."""
    splits = data.load_splits(paths.splits_json)
    rd = data.CacheReader(paths, split, list(items))
    if not np.array_equal(rd.ids, data.split_ids(splits, split)):
        raise ValueError(f"cache {split} ids differ from splits.json")
    total = len(rd.ids)
    n = total if n is None else min(n, total)
    rows = (np.arange(n) if seed is None
            else np.sort(np.random.default_rng(seed).permutation(total)[:n]))
    out = {"ids": [int(rd.ids[r]) for r in rows]}
    if "lat_lq" in items:
        out["lat"] = torch.from_numpy(np.array(rd.array("lat_lq")[rows], dtype=np.float32))
    if "lq_prompt77" in items:
        out["idx77"] = torch.from_numpy(np.array(rd.array("lq_prompt77")[rows], dtype=np.int64))
    if "lq_idx" in items:
        out["idx256"] = torch.from_numpy(np.array(rd.array("lq_idx")[rows], dtype=np.int64))
    return out


def all_val_prompt77(paths: Paths) -> torch.Tensor:
    rd = data.CacheReader(paths, "val", ["lq_prompt77"])
    return torch.from_numpy(np.array(rd.array("lq_prompt77"), dtype=np.int64))


def load_gt(paths: Paths, ids) -> torch.Tensor:
    """(n,3,512,512) fp32 in [0,1], the HQ targets used by evaluate.py --split val."""
    return torch.stack([data.load_image_01(data.ffhq_hq_path(paths, i)) for i in ids])


def derangement(n: int, seed: int) -> np.ndarray:
    from hqprompt.infer_official import derangement as _d
    return _d(n, seed)


def jaccard(a: torch.Tensor, b: torch.Tensor) -> float:
    sa, sb = set(int(x) for x in a.tolist() if x >= 0), set(int(x) for x in b.tolist() if x >= 0)
    return len(sa & sb) / max(1, len(sa | sb))


# --------------------------------------------------------------------------- models
def official_models(paths: Paths, device, dry_run: bool):
    """Merged official OSDFace UNet + VAE (+ the 'official' PromptEncoder)."""
    models, report = finetune.load_models(paths, device, dry_run)
    pe = finetune.build_prompt_encoder("official", paths, dry_run, device).eval()
    models.unet.requires_grad_(False).eval()
    return models, pe, report


def base_models(paths: Paths, device, dry_run: bool):
    """SD-2.1 UNet without any LoRA (and the same VAE)."""
    if dry_run:
        m = osdface.tiny_models(seed=0)
        m.unet.to(device), m.vae.to(device)
        return m, {"dry_run": True}
    return osdface.load_osdface(paths, device, merge_lora=False)


def run_models(run_dir: str, paths: Paths, device, dry_run: bool, step: int | None = None):
    """Rebuild a fine-tuned run exactly as infer.py does. -> (models, prompt_encoder, info)."""
    from hqprompt.infer import pick_step
    with open(f"{run_dir}/config.json") as f:
        targs = json.load(f)["args"]
    if bool(targs["dry_run"]) != dry_run:
        raise ValueError(f"run dry_run={targs['dry_run']} but probe dry_run={dry_run}")
    step = pick_step(run_dir, step)
    models, report = finetune.load_models(paths, device, dry_run)
    n_mod = finetune.add_lora(models.unet, targs["lora_rank"], targs["lora_alpha"], dry_run)
    pe = finetune.build_prompt_encoder(targs["prompt"], paths, dry_run, device)
    ckpt = f"{run_dir}/ckpt/step_{step:06d}"
    finetune.load_trainable(ckpt, models.unet, pe)
    models.unet.requires_grad_(False).eval()
    pe.requires_grad_(False).eval()
    return models, pe, {"run_dir": os.path.abspath(run_dir), "step": step, "prompt": targs["prompt"],
                        "n_lora_modules": n_mod, "merge_report": report, "checkpoint": ckpt}


def free() -> None:
    """Release cached GPU memory after the caller dropped its model references."""
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def clip_text_embeddings(paths: Paths, device, dry_run: bool, captions=CLIP_CAPTIONS) -> dict:
    """SD-2.1 text-encoder embeddings (last_hidden_state, as the diffusers SD-2.1 pipeline uses).
    -> {"emb": (n,77,1024) fp32, "eos_pos": [int], "captions": [...], "source": str}.
    Dry run: a tiny random CLIPTextModel with fake token ids (tests the code path only)."""
    from transformers import CLIPTextConfig, CLIPTextModel
    if dry_run:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            enc = CLIPTextModel(CLIPTextConfig(vocab_size=1000, hidden_size=1024, intermediate_size=64,
                                               num_hidden_layers=1, num_attention_heads=4,
                                               max_position_embeddings=77, projection_dim=64))
        g = torch.Generator().manual_seed(0)
        ids = torch.randint(2, 998, (len(captions), 77), generator=g)
        eos = [min(76, 1 + len(c.split())) for c in captions]
        ids[:, 0] = 0
        for k, e in enumerate(eos):
            ids[k, e] = 999
            ids[k, e + 1:] = 1
        source = "dry_run tiny random CLIPTextModel"
    else:
        from transformers import CLIPTokenizer
        tok = CLIPTokenizer.from_pretrained(paths.sd21, subfolder="tokenizer")
        enc = CLIPTextModel.from_pretrained(paths.sd21, subfolder="text_encoder", torch_dtype=torch.float32)
        ids = tok(list(captions), padding="max_length", max_length=tok.model_max_length, truncation=True,
                  return_tensors="pt").input_ids
        eos = [int((row == tok.eos_token_id).nonzero()[0]) for row in ids]
        source = f"{paths.sd21}/text_encoder"
    enc = enc.to(device).eval()
    with torch.no_grad():
        emb = enc(ids.to(device))[0].float()
    out = {"emb": emb, "eos_pos": eos, "captions": list(captions), "source": source}
    del enc
    return out


# --------------------------------------------------------------------------- forward helpers
def decode01(vae, x0, amp=None) -> torch.Tensor:
    return (osdface.vae_decode(vae, x0, amp_dtype=amp, clamp=True) * 0.5 + 0.5).clamp(0, 1)


def quantize01(x01: torch.Tensor) -> torch.Tensor:
    """Exactly what ToPILImage (x.mul(255).byte()) + PNG reload gives, so metrics match evaluate.py."""
    return x01.clamp(0, 1).mul(255).byte().float() / 255.0


def eps_at(unet, z, t: int, c, amp=None) -> torch.Tensor:
    ts = torch.full((z.shape[0],), t, device=z.device, dtype=torch.long)
    with torch.autocast(z.device.type, dtype=amp, enabled=amp is not None):
        return unet(z, ts, encoder_hidden_states=c).sample.float()


def k_of_t(alphas, t: int) -> float:
    a = alphas.double()[t]
    return float((1 - a).sqrt() / a.sqrt())


def save_png(img01: torch.Tensor, path: str, paths: Paths) -> None:
    rp = assert_writable(path, paths)
    os.makedirs(os.path.dirname(rp), exist_ok=True)
    ToPILImage()(img01.detach().clamp(0, 1).cpu()).save(rp)


def batches(n: int, bs: int):
    for s in range(0, n, bs):
        yield slice(s, min(s + bs, n))


# --------------------------------------------------------------------------- metrics
class StubLPIPS(nn.Module):
    """Dry-run stand-in for pyiqa LPIPS: per-sample L1 of 8x avg-pooled images (differentiable)."""

    def forward(self, x01, y01):
        return (F.avg_pool2d(x01.float(), 8) - F.avg_pool2d(y01.float(), 8)).abs().mean((1, 2, 3))


class Metrics:
    """Per-image full-reference metrics. Real path: pyiqa via metrics.iqa.IQAMetrics (as in evaluate.py),
    on uint8-quantised images. Dry run: StubLPIPS (and a stub 'dists' = same stub)."""

    def __init__(self, names, device, dry_run: bool):
        self.names, self.dry = list(names), dry_run
        if dry_run:
            self.stub = StubLPIPS().to(device)
            self.impl = "stub"
        else:
            from hqprompt.metrics.iqa import IQAMetrics
            self.iqa = IQAMetrics(self.names, device)
            self.impl = "pyiqa"

    @torch.no_grad()
    def __call__(self, x01, y01) -> dict[str, np.ndarray]:
        x, y = quantize01(x01), quantize01(y01)
        if self.dry:
            v = self.stub(x, y).double().cpu().numpy()
            return {n: v for n in self.names}
        return self.iqa.compute(x, y)


def lpips_loss_module(device, dry_run: bool) -> nn.Module:
    """Differentiable per-sample LPIPS (B,) for optimisation: pyiqa 'lpips' as_loss, reduction none."""
    if dry_run:
        return StubLPIPS().to(device)
    import pyiqa

    m = pyiqa.create_metric("lpips", as_loss=True, device=device, loss_reduction="none")
    for p in m.parameters():
        p.requires_grad_(False)
    m.eval()

    class _PerSample(nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, x01, y01):
            with torch.autocast(x01.device.type, enabled=False):
                v = self.inner(x01.float(), y01.float()).reshape(-1)
            if v.shape[0] != x01.shape[0]:
                raise RuntimeError(f"pyiqa lpips returned {tuple(v.shape)} values for batch {x01.shape[0]}")
            return v
    return _PerSample(m)


def mean_std(v) -> dict:
    v = np.asarray(v, dtype=np.float64)
    v = v[np.isfinite(v)]
    if not v.size:
        return {"mean": None, "std": None, "median": None, "n": 0}
    return {"mean": float(v.mean()), "std": float(v.std()), "median": float(np.median(v)), "n": int(v.size)}


def write_csv(path: str, rows: list[dict], paths: Paths) -> None:
    rp = assert_writable(path, paths)
    os.makedirs(os.path.dirname(rp), exist_ok=True)
    cols: list[str] = []
    for r in rows:
        cols += [k for k in r if k not in cols]
    lines = [",".join(cols)]
    for r in rows:
        lines.append(",".join("" if r.get(c) is None else (repr(r[c]) if isinstance(r[c], float) else str(r[c]))
                              for c in cols))
    tmp = rp + ".tmp"
    with open(tmp, "w") as f:
        f.write("\n".join(lines) + "\n")
    os.replace(tmp, rp)


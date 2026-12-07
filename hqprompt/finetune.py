"""Steps 3, 4, 6: fine-tune a new LoRA (plus the prompt projection / positions / null tokens) on top of the
merged official OSDFace UNet, one step at t=399, with gradients through the frozen VAE decoder. No GAN.

Everything the model sees as a prompt is built by `prompt.PromptEncoder`; this file only wires it up.
Proposal 2 (rows 6/7): `--lambda_3d L > 0` adds L * structure_loss.StructureLoss (frozen D3DFR). With
`--lambda_3d 0` (and no --measure_grad_ratio) no structure module is built and every code path is the
Proposal 1 one. `--measure_grad_ratio N` measures ||grad structure|| / ||grad rest|| to choose L, then exits.
Scaled-token runs: `--token_gain G [--token_norm]` puts a learnable gain on the prompt tokens (prompt.PromptEncoder),
`--prompt_lr` gives the prompt parameters their own lr; with all three unset the earlier rows are reproduced.
Identity-prompt runs (idea 1): `--id_prompt hq|lq` appends `--id_tokens K` tokens built from the ArcFace embedding
of the clean (hq, oracle) or degraded (lq, control) face (prompt.IdentityTokens). Without --id_prompt nothing changes.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import logging
import os
import shutil
import sys
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
from safetensors.torch import load_file, save_file
from torch.utils.data import DataLoader

from hqprompt import data, losses, osdface, prompt as prompt_lib, structure_loss, vre
from hqprompt.common import (atomic_write_json, code_fingerprint, env_info, get_device, seed_everything,
                             set_numerics)
from hqprompt.paths import (Paths, add_path_args, assert_writable, file_fingerprint, paths_from_args,
                            weights_manifest)

log = logging.getLogger(__name__)

LORA_TARGETS = ["to_q", "to_k", "to_v", "to_out.0"]
EXPECTED_LORA_MODULES = 128          # 16 transformer blocks x 2 attentions x 4 targets (real SD-2.1 UNet)
DRY_SIZES = {"pred_train": 4, "ft_train": 8, "val": 4, "spare": 2}
SMOKE_MAX_DIFF, SMOKE_MEAN_DIFF = 1e-2, 1e-3
PROBE_N = 4


# --------------------------------------------------------------------------- model construction
def dry_models() -> osdface.OSDFaceModels:
    """Tiny deterministic stand-in for the merged OSDFace models (a deterministic tiny LoRA is merged in)."""
    m = osdface.tiny_models(seed=0)
    merged, _ = osdface.merge_lora_state_dict(m.unet.state_dict(), osdface.tiny_lora_state_dict(m.unet, seed=0), 1.0)
    m.unet.load_state_dict(merged, strict=True)
    return m


def load_models(paths: Paths, device, dry_run: bool) -> tuple[osdface.OSDFaceModels, dict]:
    if dry_run:
        m = dry_models()
        m.unet.to(device), m.vae.to(device)
        return m, {"dry_run": True}
    return osdface.load_osdface(paths, device, merge_lora=True)


def load_codebook(kind: str, paths: Paths, dry_run: bool) -> torch.Tensor:
    if dry_run:
        return getattr(vre.random_vre(seed=0), kind).codebook.detach().clone()
    return vre.load_codebook(paths.associate_ckpt, kind, paths)


def load_ec(paths: Paths, dry_run: bool) -> dict:
    return prompt_lib.random_embedding_change_sd(0) if dry_run else prompt_lib.load_embedding_change(paths)


def build_prompt_encoder(mode: str, paths: Paths, dry_run: bool, device, token_gain: float | None = None,
                         token_norm: bool = False) -> prompt_lib.PromptEncoder:
    kind = prompt_lib.CODEBOOK_FOR_MODE[mode]
    cb = load_codebook(kind, paths, dry_run) if kind else None
    return prompt_lib.PromptEncoder(mode, cb, load_ec(paths, dry_run), trainable=True,
                                    token_gain=token_gain, token_norm=bool(token_norm)).to(device)


def prompt_encoder_for_run(targs: dict, paths: Paths, dry_run: bool, device) -> prompt_lib.PromptEncoder:
    """Rebuild a run's prompt encoder from its saved config args (older runs have no token_gain/token_norm)."""
    return build_prompt_encoder(targs["prompt"], paths, dry_run, device, targs.get("token_gain"),
                                bool(targs.get("token_norm")))


def count_attention(unet) -> int:
    from diffusers.models.attention_processor import Attention
    return sum(isinstance(m, Attention) for m in unet.modules())


def lora_param_names(unet) -> list[str]:
    return [n for n, _ in unet.named_parameters() if "lora_" in n]


def add_lora(unet, rank: int, alpha: int, dry_run: bool) -> int:
    """Add the new trainable LoRA; returns the number of wrapped modules (checked against the architecture)."""
    from peft import LoraConfig
    from peft.tuners.lora import LoraLayer

    unet.add_adapter(LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=0.0, init_lora_weights=True,
                                target_modules=LORA_TARGETS))
    n_mod = sum(isinstance(m, LoraLayer) for m in unet.modules())
    expected = count_attention(unet) * len(LORA_TARGETS)
    assert n_mod == expected, f"{n_mod} LoRA modules, expected {expected} (= Attention modules x 4)"
    if not dry_run:
        assert n_mod == EXPECTED_LORA_MODULES, f"{n_mod} LoRA modules, expected {EXPECTED_LORA_MODULES}"
    names = lora_param_names(unet)
    assert len(names) == 2 * n_mod, f"{len(names)} LoRA tensors for {n_mod} modules"
    for n, p in unet.named_parameters():
        p.requires_grad_("lora_" in n)
        assert not ("lora_" in n) or p.dtype == torch.float32, f"{n} is {p.dtype}"
    return n_mod


def lora_state_dict(unet) -> dict[str, torch.Tensor]:
    from peft.utils import get_peft_model_state_dict
    return {k: v.detach().clone() for k, v in get_peft_model_state_dict(unet).items()}


def load_lora_state_dict(unet, sd: dict) -> None:
    """Strict load: every LoRA tensor present, none unexpected, and the result reads back identical."""
    from peft.utils import set_peft_model_state_dict
    expected = set(lora_state_dict(unet))
    if set(sd) != expected:
        raise KeyError(f"LoRA keys differ: missing {sorted(expected - set(sd))[:5]}, "
                       f"unexpected {sorted(set(sd) - expected)[:5]}")
    set_peft_model_state_dict(unet, {k: v.clone() for k, v in sd.items()})
    back = lora_state_dict(unet)
    # Compare on the model's device: the checkpoint tensors come from safetensors on CPU.
    bad = [k for k in sd if not torch.equal(back[k], sd[k].to(device=back[k].device, dtype=back[k].dtype))]
    if bad:
        raise RuntimeError(f"LoRA load did not round-trip for {len(bad)} tensors, e.g. {bad[:3]}")


def load_trainable(ckpt_dir: str, unet, prompt_enc, id_tok=None) -> int:
    """Load trainable.safetensors strictly (lora., prompt. and, for identity-prompt runs, idtok.).
    Returns the step stored in state.json."""
    tensors = load_file(f"{ckpt_dir}/trainable.safetensors")
    prefixes = ("lora", "prompt") + (("idtok",) if id_tok is not None else ())
    split = {p: {k[len(p) + 1:]: v for k, v in tensors.items() if k.startswith(p + ".")} for p in prefixes}
    stray = [k for k in tensors if k.split(".", 1)[0] not in split]
    if stray:
        raise KeyError(f"unexpected keys in {ckpt_dir}/trainable.safetensors: {stray[:5]}")
    load_lora_state_dict(unet, split["lora"])
    prompt_enc.load_trainable_state_dict(split["prompt"], strict=True)
    if id_tok is not None:
        id_tok.load_trainable_state_dict(split["idtok"])
    with open(f"{ckpt_dir}/state.json") as f:
        return int(json.load(f)["step"])


# --------------------------------------------------------------------------- identity prompt (idea 1)
def build_id_embedder(paths: Paths, device, dry_run: bool) -> nn.Module:
    """The face-recognition net whose embedding feeds the identity tokens: the same ArcFace as the ID loss."""
    m = losses.StubID() if dry_run else losses.ArcFaceID(paths, device=device)
    return losses._freeze(m.to(device))


@torch.no_grad()
def id_embedding(embedder: nn.Module, img_pm1: torch.Tensor) -> torch.Tensor:
    return embedder.embed((img_pm1.float().clamp(-1, 1) + 1) / 2).float()


def id_embed_dim(embedder: nn.Module, device) -> int:
    return int(id_embedding(embedder, torch.zeros(1, 3, 112, 112, device=device)).shape[-1])


def build_id_tokens(targs: dict, embedder: nn.Module, device) -> prompt_lib.IdentityTokens | None:
    """Rebuild a run's identity tokens from its config args (None for runs without --id_prompt)."""
    if not targs.get("id_prompt"):
        return None
    return prompt_lib.IdentityTokens(id_embed_dim(embedder, device), targs["id_tokens"], targs["id_gain"],
                                     seed=targs.get("seed", 0)).to(device)


def full_prompt(prompt_enc, idx, batch_size: int, id_tok=None, id_emb=None) -> torch.Tensor:
    """Code/null tokens from prompt_enc, then (identity-prompt runs) the identity tokens appended."""
    p = prompt_enc(batch_size=batch_size) if prompt_enc.mode == "null" else prompt_enc(idx)
    if id_tok is None:
        return p
    if id_emb is None:
        raise ValueError("identity-prompt run needs id_emb")
    return torch.cat([p, id_tok(id_emb)], dim=1)


# --------------------------------------------------------------------------- losses
def compute_losses(out_pm1, x0, batch, loss_modules, weights, structure_fn: Callable | None = None) -> dict:
    """out_pm1: decoded image (unclamped, [-1,1] scale), x0: scaled latent. `structure_fn(out01, hq01, batch)`
    is the Proposal 2 term (weight weights["lambda_3d"]); finetune passes None when lambda_3d == 0."""
    hq_pm1 = batch["hq_pm1"]
    o01, h01 = (out_pm1.clamp(-1, 1) + 1) / 2, (hq_pm1 + 1) / 2
    parts = {"mse": nn.functional.mse_loss(out_pm1, hq_pm1),
             "dists": loss_modules["ea_dists"](o01, h01),
             "id": loss_modules["id"](o01, h01),
             "anchor": nn.functional.mse_loss(x0, batch["lat_teacher"])}
    total = (weights["w_mse"] * parts["mse"] + weights["w_dists"] * parts["dists"]
             + weights["w_id"] * parts["id"] + weights["w_anchor"] * parts["anchor"])
    if structure_fn is not None:
        parts["structure"] = structure_fn(o01, h01, batch)
        total = total + weights["lambda_3d"] * parts["structure"]
    parts["total"] = total
    return parts


@dataclass
class Setup:
    models: osdface.OSDFaceModels
    prompt_enc: prompt_lib.PromptEncoder
    loss_modules: dict
    weights: dict
    amp_dtype: torch.dtype | None
    device: torch.device
    opt: torch.optim.Optimizer
    sched: object
    groups: dict[str, list[tuple[str, torch.Tensor]]]
    n_lora_modules: int
    merge_report: dict
    structure_fn: structure_loss.StructureLoss | None = None    # None <=> Proposal 1 path
    id_tok: prompt_lib.IdentityTokens | None = None             # None <=> no identity prompt
    id_source: str | None = None                                # "hq" | "lq" (batch key hq_pm1 / lq_pm1)

    @property
    def trainable(self) -> list[torch.Tensor]:
        return [p for g in GROUPS for _, p in self.groups[g]]


GROUPS = ("lora", "proj", "pos", "gain", "idtok")


def forward_losses(s: Setup, batch: dict, structure_fn=None) -> dict:
    B = batch["lat_lq"].shape[0]
    id_emb = (id_embedding(s.loss_modules["id"], batch[f"{s.id_source}_pm1"]) if s.id_tok is not None else None)
    prompt = full_prompt(s.prompt_enc, batch.get("idx"), B, s.id_tok, id_emb)       # fp32, outside autocast
    x0 = osdface.one_step(s.models.unet, batch["lat_lq"], prompt, s.models.alphas_cumprod, amp_dtype=s.amp_dtype)
    out = osdface.vae_decode(s.models.vae, x0, amp_dtype=s.amp_dtype, clamp=False)  # grads flow through the decoder
    if torch.is_grad_enabled():
        assert out.requires_grad, "decoded image has no grad: the decoder path is detached (trap 3)"
    return compute_losses(out, x0, batch, s.loss_modules, s.weights, structure_fn)


def to_device(batch: dict, device) -> dict:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def grad_norms(s: Setup) -> dict:
    def total(ps):
        gs = [p.grad.detach().float().norm() ** 2 for _, p in ps if p.grad is not None]
        return float(torch.stack(gs).sum().sqrt()) if gs else 0.0
    out = {"grad_norm_lora": total(s.groups["lora"]), "grad_norm_proj": total(s.groups["proj"]),
           ("grad_norm_tokens" if s.prompt_enc.mode == "null" else "grad_norm_pos"): total(s.groups["pos"])}
    if s.groups["gain"]:
        out["grad_norm_gain"] = total(s.groups["gain"])
    if s.groups["idtok"]:
        out["grad_norm_idtok"] = total(s.groups["idtok"])
    return out


def per_tensor_grad_norms(s: Setup) -> dict[str, float]:
    return {n: float(p.grad.detach().float().norm()) if p.grad is not None else 0.0
            for g in GROUPS for n, p in s.groups[g]}


def hash_frozen(models: osdface.OSDFaceModels, prompt_enc, structure_fn=None) -> dict[str, str]:
    """sha256 of every non-trainable tensor (UNet base weights, VAE, codebook, D3DFR if used, ...)."""
    out = {}
    mods = [("unet", models.unet), ("vae", models.vae), ("prompt", prompt_enc)]
    if structure_fn is not None:
        mods.append(("structure", structure_fn))
    for prefix, mod in mods:
        for n, t in list(mod.named_parameters()) + list(mod.named_buffers()):
            if not t.requires_grad:
                out[f"{prefix}.{n}"] = hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
    out["alphas_cumprod"] = hashlib.sha256(models.alphas_cumprod.cpu().numpy().tobytes()).hexdigest()
    return out


def assert_no_dropout(*mods) -> None:
    for m in mods:
        for sub in m.modules():
            if isinstance(sub, nn.Dropout) and sub.p != 0:
                raise ValueError(f"cannot use train mode for checkpointing: dropout p={sub.p} in {type(sub).__name__}")


def build_setup(args, paths: Paths, device) -> Setup:
    models, report = load_models(paths, device, args.dry_run)
    if not args.dry_run:
        assert (report["n_pairs"], report["n_conv"]) == (278, 64), report
    n_mod = add_lora(models.unet, args.lora_rank, args.lora_alpha, args.dry_run)
    pe = build_prompt_encoder(args.prompt, paths, args.dry_run, device, args.token_gain, bool(args.token_norm))
    loss_modules = losses.build_losses(paths, device, args.dry_run)
    structure_fn = (structure_loss.build_structure_loss(paths, device, args.dry_run)
                    if args.lambda_3d > 0 or args.measure_grad_ratio else None)
    id_tok = build_id_tokens(vars(args), loss_modules["id"], device)

    if args.grad_ckpt_unet:
        assert_no_dropout(models.unet)
        models.unet.enable_gradient_checkpointing()
        models.unet.train()                  # diffusers only checkpoints in train mode
    if args.grad_ckpt_vae:
        assert_no_dropout(models.vae)
        models.vae.enable_gradient_checkpointing()
        models.vae.decoder.train()

    groups = {"lora": [(n, p) for n, p in models.unet.named_parameters() if p.requires_grad],
              "proj": [(n, p) for n, p in pe.named_parameters() if p.requires_grad and n.startswith("proj.")],
              "pos": [(n, p) for n, p in pe.named_parameters()
                      if p.requires_grad and not n.startswith("proj.") and n != "log_gain"],
              "gain": [(n, p) for n, p in pe.named_parameters() if p.requires_grad and n == "log_gain"],
              "idtok": [] if id_tok is None else [(f"idtok.{n}", p) for n, p in id_tok.named_parameters()]}
    assert all("lora_" in n for n, _ in groups["lora"]) and len(groups["lora"]) == 2 * n_mod
    expected_prompt = {"lq": {"proj", "pos"}, "hq_true": {"proj", "pos"}, "hq_pred": {"proj", "pos"},
                       "null": {"pos"}}[args.prompt] | ({"gain"} if args.token_gain is not None else set())
    assert {g for g in ("proj", "pos", "gain") if groups[g]} == expected_prompt, {g: len(v) for g, v in groups.items()}
    trainable = [p for g in groups.values() for _, p in g]
    assert all(p.dtype == torch.float32 for p in trainable), "trainable params must be fp32 (trap 5)"

    if args.prompt_lr is None:   # one group, exactly as in the earlier runs (keeps their resume state valid)
        param_groups = [{"params": trainable, "lr": args.lr}]
    else:                        # LoRA at --lr; prompt projection, positions and gain at --prompt_lr
        prompt_params = [p for g in ("proj", "pos", "gain", "idtok") for _, p in groups[g]]
        param_groups = [{"params": [p for _, p in groups["lora"]], "lr": args.lr},
                        {"params": prompt_params, "lr": args.prompt_lr}]
    opt = torch.optim.AdamW(param_groups, betas=(0.9, 0.999), weight_decay=args.weight_decay)
    all_req = {id(p) for mod in (models.unet, models.vae, pe, *loss_modules.values(),
                                 *([structure_fn] if structure_fn is not None else []),
                                 *([id_tok] if id_tok is not None else []))
               for p in mod.parameters() if p.requires_grad}
    assert {id(p) for p in trainable} == all_req == {id(p) for g in opt.param_groups for p in g["params"]}, \
        "optimizer params differ from the set of requires_grad params"
    from diffusers.optimization import get_cosine_schedule_with_warmup
    sched = get_cosine_schedule_with_warmup(opt, args.warmup, args.max_steps)

    amp_dtype = torch.bfloat16 if args.amp == "bf16" and not args.dry_run else None
    if amp_dtype is not None:
        from hqprompt.common import require_bf16
        require_bf16(device)
    weights = {"w_mse": args.w_mse, "w_dists": args.w_dists, "w_id": args.w_id, "w_anchor": args.w_anchor,
               "lambda_3d": args.lambda_3d}
    return Setup(models, pe, loss_modules, weights, amp_dtype, device, opt, sched, groups, n_mod, report,
                 structure_fn, id_tok, args.id_prompt)


# --------------------------------------------------------------------------- dry-run data
def prepare_dry_run(paths: Paths) -> Paths:
    """Synthetic images, splits and cache under out_root. lat_teacher is the real teacher of the tiny merged
    UNet (one_step with the official prompt from lq_prompt77), so the smoke iteration-0 check is meaningful.
    Idempotent. Returns paths whose ffhq dirs point at the synthetic images."""
    root = f"{paths.out_root}/dry_run"
    hq_dir, lq_dir = f"{root}/imgs/hq", f"{root}/imgs/lq"
    if not os.path.exists(paths.splits_json):
        splits = data.make_splits(n_total=sum(DRY_SIZES.values()), sizes=DRY_SIZES)
        data.write_synthetic_ffhq(f"{root}/imgs", n=splits["n_total"])
        data.write_splits(paths, splits, hq_dir, lq_dir, check_files=False)
    splits = data.load_splits(paths.splits_json)
    if not os.path.exists(f"{paths.cache_dir}/manifest.json"):
        data.write_synthetic_cache(paths, splits)
        m, pe = dry_models(), build_prompt_encoder("official", paths, True, "cpu")
        for split in ("ft_train", "val"):
            rd = data.CacheReader(paths, split, ["lat_lq", "lq_prompt77"])
            lat = torch.from_numpy(np.array(rd.array("lat_lq"), dtype=np.float32))
            idx = torch.from_numpy(np.array(rd.array("lq_prompt77"), dtype=np.int64))
            with torch.no_grad():
                x0 = osdface.one_step(m.unet, lat, pe(idx), m.alphas_cumprod)
            w = data.CacheWriter(paths, split, rd.ids, ["lat_teacher"], {"synthetic": True}, {}, splits["sha256"])
            w.write("lat_teacher", np.arange(len(rd.ids)), x0.numpy().astype(np.float16))
            w.finalize()
    return dataclasses.replace(paths, ffhq_hq=hq_dir, ffhq_lq=lq_dir)


# --------------------------------------------------------------------------- checkpoints
def save_checkpoint(run_dir: str, step: int, s: Setup, paths: Paths) -> str:
    final = assert_writable(f"{run_dir}/ckpt/step_{step:06d}", paths)
    tmp = final + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    tensors = {f"lora.{k}": v.contiguous().cpu() for k, v in lora_state_dict(s.models.unet).items()}
    tensors.update({f"prompt.{k}": v.contiguous().cpu() for k, v in s.prompt_enc.trainable_state_dict().items()})
    if s.id_tok is not None:
        tensors.update({f"idtok.{k}": v.contiguous().cpu() for k, v in s.id_tok.trainable_state_dict().items()})
    save_file(tensors, f"{tmp}/trainable.safetensors")
    torch.save(s.opt.state_dict(), f"{tmp}/optimizer.pt")
    torch.save(s.sched.state_dict(), f"{tmp}/scheduler.pt")
    rng = {"cpu": torch.get_rng_state()}
    if torch.cuda.is_available():
        rng["cuda"] = torch.cuda.get_rng_state_all()
    torch.save(rng, f"{tmp}/rng.pt")
    with open(f"{tmp}/state.json", "w") as f:
        json.dump({"step": step}, f)
    os.replace(tmp, final)
    return final


def resume_checkpoint(ckpt_dir: str, s: Setup) -> int:
    step = load_trainable(ckpt_dir, s.models.unet, s.prompt_enc, s.id_tok)
    s.opt.load_state_dict(torch.load(f"{ckpt_dir}/optimizer.pt", map_location=s.device, weights_only=True))
    s.sched.load_state_dict(torch.load(f"{ckpt_dir}/scheduler.pt", weights_only=True))
    rng = torch.load(f"{ckpt_dir}/rng.pt", weights_only=True)
    torch.set_rng_state(rng["cpu"])
    if "cuda" in rng and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(rng["cuda"])
    return step


# --------------------------------------------------------------------------- smoke checks
@torch.no_grad()
def smoke_iteration0(s: Setup, paths: Paths, args) -> dict:
    """Adapters off + official prompt + fp32 must reproduce the cached teacher latent."""
    ds = data.FinetuneDataset(paths, "val", "official")
    batch = to_device(torch.utils.data.default_collate([ds[k] for k in range(min(PROBE_N, len(ds)))]), s.device)
    pe = prompt_lib.PromptEncoder("official", load_codebook("lq", paths, args.dry_run), load_ec(paths, args.dry_run)).to(s.device)
    s.models.unet.disable_adapters()
    try:
        prompt = pe(batch["idx"])
        x0 = osdface.one_step(s.models.unet, batch["lat_lq"], prompt, s.models.alphas_cumprod)
        x0_amp = (osdface.one_step(s.models.unet, batch["lat_lq"], prompt, s.models.alphas_cumprod, amp_dtype=s.amp_dtype)
                  if s.amp_dtype is not None else None)
    finally:
        s.models.unet.enable_adapters()
    d = (x0 - batch["lat_teacher"]).abs()
    res = {"max_abs_diff": float(d.max()), "mean_abs_diff": float(d.mean()),
           "max_allowed": SMOKE_MAX_DIFF, "mean_allowed": SMOKE_MEAN_DIFF}
    if x0_amp is not None:
        da = (x0_amp - batch["lat_teacher"]).abs()
        res["bf16_max_abs_diff"], res["bf16_mean_abs_diff"] = float(da.max()), float(da.mean())
    res["pass"] = res["max_abs_diff"] <= SMOKE_MAX_DIFF and res["mean_abs_diff"] <= SMOKE_MEAN_DIFF
    return res


@torch.no_grad()
def probe_loss(s: Setup, batch: dict) -> float:
    return float(forward_losses(s, batch, s.structure_fn)["total"])


# --------------------------------------------------------------------------- Proposal 2: gradient share
def _norm(gs) -> float:
    gs = [g.detach().float().norm() ** 2 for g in gs if g is not None]
    return float(torch.stack(gs).sum().sqrt()) if gs else 0.0


def structure_grad_ratio(s: Setup, batch: dict) -> dict:
    """Unweighted ratio r = ||d structure/d theta|| / ||d rest/d theta|| over all trainable params (pre-clip),
    where rest = the Proposal 1 loss. The structure share at weight L is L * r. Leaves .grad untouched."""
    parts = forward_losses(s, batch, s.structure_fn)
    rest = parts["total"] - s.weights["lambda_3d"] * parts["structure"]
    g_s = torch.autograd.grad(parts["structure"], s.trainable, retain_graph=True, allow_unused=True)
    g_r = torch.autograd.grad(rest, s.trainable, allow_unused=True)
    n_s, n_r = _norm(g_s), _norm(g_r)
    return {"structure": float(parts["structure"]), "rest": float(rest), **s.structure_fn.last,
            "grad_norm_structure": n_s, "grad_norm_rest": n_r, "ratio": n_s / n_r if n_r > 0 else float("inf")}


def run_measure_grad_ratio(args, s: Setup, ds, paths: Paths) -> dict:
    """First N training batches (same order as a real run with this seed). Writes
    {checks_dir}/structure_ratio/{prompt}_s{seed}_{tag}.json and returns it."""
    tag = "init"
    if args.ratio_ckpt:
        step = load_trainable(args.ratio_ckpt, s.models.unet, s.prompt_enc, s.id_tok)
        tag = f"{os.path.basename(os.path.dirname(os.path.dirname(os.path.realpath(args.ratio_ckpt))))}_step{step}"
    order = data.step_order(len(ds), args.measure_grad_ratio, args.batch_size, args.seed)
    rows = []
    for k, r in enumerate(order):
        batch = to_device(torch.utils.data.default_collate([ds[int(i)] for i in r]), s.device)
        rows.append({"batch": k, **structure_grad_ratio(s, batch)})
        log.info("grad ratio %s", rows[-1])
    ratios = np.array([r["ratio"] for r in rows])
    med = float(np.median(ratios))
    res = {"prompt": args.prompt, "seed": args.seed, "ratio_ckpt": args.ratio_ckpt, "tag": tag, "n_batches": len(rows),
           "ratio_median": med, "ratio_p10": float(np.percentile(ratios, 10)), "ratio_p90": float(np.percentile(ratios, 90)),
           "structure_median": float(np.median([r["structure"] for r in rows])),
           "share_by_lambda": {f"{L:g}": L * med for L in args.ratio_lambdas},
           "suggested_lambda_range_10_50pct": [0.1 / med, 0.5 / med] if med > 0 else None,
           "rows": rows,
           "note": "share = lambda * ||grad structure|| / ||grad rest|| (pre-clip, all trainable params). "
                   "plan.md: start where the share is ~10-50%."}
    atomic_write_json(f"{paths.checks_dir}/structure_ratio/{args.prompt}_s{args.seed}_{tag}.json", res, paths)
    return res


def check_grads(grads0: dict, grads10: dict) -> dict:
    zero0 = [n for n, v in grads0.items() if ("lora_B" in n or "lora_" not in n) and not v > 0]
    zero10 = [n for n, v in grads10.items() if "lora_A" in n and not v > 0]
    return {"step0_zero_grad_tensors": zero0[:10], "step10_zero_lora_A_tensors": zero10[:10],
            "n_step0_tensors": sum(1 for n in grads0 if "lora_B" in n or "lora_" not in n),
            "n_step10_lora_A": sum(1 for n in grads10 if "lora_A" in n),
            "pass": not zero0 and not zero10}


# --------------------------------------------------------------------------- main
def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prompt", required=True, choices=["lq", "null", "hq_true", "hq_pred"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lambda_3d", type=float, default=0.0, help="Proposal 2 structure-loss weight (0 = Proposal 1)")
    ap.add_argument("--struct_ratio_every", type=int, default=None,
                    help="lambda_3d > 0: log the structure gradient share every K steps (default 100; multiple of --log_every)")
    ap.add_argument("--measure_grad_ratio", type=int, default=None, metavar="N",
                    help="measure the structure/rest gradient-norm ratio on N training batches, write a JSON to "
                         "checks/structure_ratio/ and exit (no run dir, no training)")
    ap.add_argument("--ratio_ckpt", default=None, help="with --measure_grad_ratio: load trainable weights from this "
                                                         "checkpoint dir (same --prompt) instead of the init")
    ap.add_argument("--ratio_lambdas", type=float, nargs="+", default=None,
                    help="with --measure_grad_ratio: lambdas to report the share for (default 0.01 0.03 0.1 0.3 1 3)")
    ap.add_argument("--hq_pred_run", default=None, help="predictor run dir (required for hq_pred)")
    ap.add_argument("--run_name", default=None)
    ap.add_argument("--max_steps", type=int, default=None, help="default 10000 (200 with --smoke)")
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--warmup", type=int, default=None, help="default 200 (20 with --smoke so the lr actually moves)")
    ap.add_argument("--weight_decay", type=float, default=0.0)
    ap.add_argument("--prompt_lr", type=float, default=None,
                    help="separate lr for the prompt projection / positions / gain (default: same as --lr, one group)")
    ap.add_argument("--token_gain", type=float, default=None,
                    help="scaled-token runs: learnable scalar gain on the prompt tokens, initialised to this value "
                         "(lq/hq_true/hq_pred only)")
    ap.add_argument("--token_norm", action="store_true", default=None,
                    help="with --token_gain: rms-normalise each token first, so every token has rms = gain")
    ap.add_argument("--id_prompt", choices=prompt_lib.ID_SOURCES, default=None,
                    help="identity-prompt runs: append identity tokens from the ArcFace embedding of the clean face "
                         "(hq, oracle) or of the degraded input (lq, control)")
    ap.add_argument("--id_tokens", type=int, default=None, help="with --id_prompt: number of identity tokens (default 4)")
    ap.add_argument("--id_gain", type=float, default=None,
                    help="with --id_prompt: initial rms of each identity token (learnable; default 0.1)")
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--save_every", type=int, default=2500)
    ap.add_argument("--log_every", type=int, default=10)
    ap.add_argument("--lora_rank", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=16)
    ap.add_argument("--w_mse", type=float, default=1.0)
    ap.add_argument("--w_dists", type=float, default=1.0)
    ap.add_argument("--w_id", type=float, default=0.1)
    ap.add_argument("--w_anchor", type=float, default=1.0)
    ap.add_argument("--amp", choices=["bf16", "none"], default=None, help="default bf16 (none for --dry_run)")
    ap.add_argument("--grad_ckpt_unet", action="store_true")
    ap.add_argument("--grad_ckpt_vae", action="store_true")
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", default=None, help="checkpoint dir inside this run's ckpt/")
    ap.add_argument("--dry_run", action="store_true")
    add_path_args(ap)
    args = ap.parse_args(argv)
    if args.lambda_3d < 0:
        ap.error("--lambda_3d must be >= 0")
    if args.lambda_3d == 0 and args.struct_ratio_every is not None:
        ap.error("--struct_ratio_every only applies with --lambda_3d > 0")
    if args.lambda_3d > 0:
        args.struct_ratio_every = args.struct_ratio_every or 100
        if args.struct_ratio_every % args.log_every:
            ap.error("--struct_ratio_every must be a multiple of --log_every")
    if args.measure_grad_ratio is not None:
        if args.measure_grad_ratio < 1:
            ap.error("--measure_grad_ratio needs N >= 1")
        if args.smoke or args.resume:
            ap.error("--measure_grad_ratio cannot be combined with --smoke or --resume")
        args.ratio_lambdas = args.ratio_lambdas or [0.01, 0.03, 0.1, 0.3, 1.0, 3.0]
    elif args.ratio_ckpt or args.ratio_lambdas:
        ap.error("--ratio_ckpt / --ratio_lambdas only apply with --measure_grad_ratio")
    if args.token_gain is not None and (not np.isfinite(args.token_gain) or args.token_gain <= 0):
        ap.error("--token_gain must be > 0")
    if (args.token_gain is not None or args.token_norm) and args.prompt not in prompt_lib.GAIN_MODES:
        ap.error(f"--token_gain/--token_norm only apply to --prompt {'/'.join(prompt_lib.GAIN_MODES)}")
    if args.token_norm and args.token_gain is None:
        ap.error("--token_norm needs --token_gain")
    if args.id_prompt is None and (args.id_tokens is not None or args.id_gain is not None):
        ap.error("--id_tokens / --id_gain need --id_prompt")
    if args.id_prompt is not None:
        args.id_tokens = 4 if args.id_tokens is None else args.id_tokens
        args.id_gain = 0.1 if args.id_gain is None else args.id_gain
        if args.id_tokens < 1:
            ap.error("--id_tokens must be >= 1")
        if not (np.isfinite(args.id_gain) and args.id_gain > 0):
            ap.error("--id_gain must be > 0")
    if args.prompt_lr is not None and args.prompt_lr <= 0:
        ap.error("--prompt_lr must be > 0")
    if args.prompt == "hq_pred" and not args.hq_pred_run:
        ap.error("--hq_pred_run is required for --prompt hq_pred")
    if args.prompt != "hq_pred" and args.hq_pred_run:
        ap.error("--hq_pred_run only applies to --prompt hq_pred")
    args.max_steps = args.max_steps or (200 if args.smoke else 10000)
    args.warmup = args.warmup if args.warmup is not None else (20 if args.smoke else 200)
    args.amp = args.amp or ("none" if args.dry_run else "bf16")
    smoke_name = (f"smoke_{args.prompt}_s{args.seed}" if args.lambda_3d == 0     # Proposal 1 name unchanged
                  else f"smoke_{args.prompt}_l3d{args.lambda_3d:g}_s{args.seed}")
    # Scaled-token / anchor / prompt-lr settings go into the default name, so these runs never collide with
    # rows 2-6 (whose names, with all three at their defaults, are unchanged).
    tag = ((f"_id{args.id_prompt}{args.id_tokens}" if args.id_prompt else "")
           + (f"_tg{args.token_gain:g}{'n' if args.token_norm else ''}" if args.token_gain is not None else "")
           + (f"_wa{args.w_anchor:g}" if args.token_gain is not None or args.w_anchor != 1.0 else "")
           + (f"_plr{args.prompt_lr:g}" if args.prompt_lr is not None else ""))
    if args.smoke:
        smoke_name = smoke_name[:-len(f"_s{args.seed}")] + f"{tag}_s{args.seed}"
    args.run_name = args.run_name or (smoke_name if args.smoke
                                      else f"{args.prompt}_l3d{args.lambda_3d:g}{tag}_s{args.seed}")
    if args.dry_run:
        args.num_workers = 0
    if args.smoke and args.max_steps <= 10:
        ap.error("--smoke needs --max_steps > 10 (lora_A gradients are checked at step 10)")
    return args


def _hq_pred_file(args, splits: dict) -> str:
    meta = json.load(open(f"{args.hq_pred_run}/meta.json"))
    if meta.get("train_split") != "pred_train":
        raise ValueError(f"{args.hq_pred_run}/meta.json train_split={meta.get('train_split')!r}, expected 'pred_train'")
    ids = json.load(open(f"{args.hq_pred_run}/pred/ft_train.ids.json"))
    if ids != splits["splits"]["ft_train"]:
        raise ValueError("predictor ft_train ids differ from splits.json ft_train")
    return f"{args.hq_pred_run}/pred/ft_train.npy"


def _check_run_dir(args, run_dir: str, config: dict) -> None:
    exists = os.path.isdir(run_dir) and bool(os.listdir(run_dir))
    if not args.resume:
        if exists:
            raise FileExistsError(f"{run_dir} is not empty; pick another --run_name or pass --resume CKPT_DIR")
        return
    ckpt = os.path.realpath(args.resume)
    if os.path.dirname(ckpt) != os.path.realpath(f"{run_dir}/ckpt"):
        raise ValueError(f"--resume {args.resume} is not inside {run_dir}/ckpt")
    with open(f"{run_dir}/config.json") as f:
        old = json.load(f)["args"]
    new = {k: v for k, v in config["args"].items() if k != "resume"}
    diff = {k: (old.get(k), new.get(k)) for k in set(old) | set(new) if k != "resume" and old.get(k) != new.get(k)}
    if diff:
        raise ValueError(f"config differs from the original run (old, new): {diff}")


def main(argv=None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    paths = paths_from_args(args)
    if (args.lambda_3d > 0 or args.measure_grad_ratio) and not args.dry_run and not os.path.isfile(paths.d3dfr_ckpt):
        raise FileNotFoundError(structure_loss.missing_files_message(paths))   # before any model loads
    device = get_device(args.dry_run)
    run_dir = f"{paths.runs_dir}/{args.run_name}"
    assert_writable(run_dir, paths)
    if args.dry_run:
        paths = prepare_dry_run(paths)
    seed_everything(args.seed)
    set_numerics(deterministic=True, tf32=False)

    splits = data.load_splits(paths.splits_json)
    if splits["source"] != "ffhq":
        raise ValueError(f"finetune only trains on FFHQ splits, got source={splits['source']!r}")
    ds = data.FinetuneDataset(paths, "ft_train", args.prompt,
                              _hq_pred_file(args, splits) if args.prompt == "hq_pred" else None,
                              load_lq=args.id_prompt == "lq")
    if not np.array_equal(ds.ids, data.split_ids(splits, "ft_train")):
        raise ValueError("cache ft_train ids differ from splits.json")

    s = build_setup(args, paths, device)
    if args.measure_grad_ratio is not None:
        res = run_measure_grad_ratio(args, s, ds, paths)
        log.info("structure grad ratio: median %.4g, share by lambda %s, suggested lambda %s",
                 res["ratio_median"], res["share_by_lambda"], res["suggested_lambda_range_10_50pct"])
        return 0
    config = {"args": {k: v for k, v in vars(args).items()}, "n_lora_modules": s.n_lora_modules,
              "merge_report": s.merge_report, "splits_sha256": splits["sha256"],
              "cache_settings": ds.reader.settings, "env": env_info(), "code": code_fingerprint(),
              "weights": {} if args.dry_run else weights_manifest(paths)}
    if args.lambda_3d > 0:
        config["structure"] = {"crop": dataclasses.asdict(s.structure_fn.crop),
                               "coeffs": ["id", "exp"], "distance": "1 - cosine, summed over id and exp"}
        if not args.dry_run:
            config["weights"]["d3dfr"] = file_fingerprint(paths.d3dfr_ckpt)
    _check_run_dir(args, run_dir, config)
    os.makedirs(f"{run_dir}/ckpt", exist_ok=True)

    start = 0
    if args.resume:
        start = resume_checkpoint(args.resume, s)
        log_path = f"{run_dir}/train_log.jsonl"
        if os.path.exists(log_path):  # drop lines from the crashed tail after the checkpoint
            keep = [l for l in open(log_path) if json.loads(l)["step"] < start]
            with open(log_path, "w") as f:
                f.writelines(keep)
        log.info("resumed from %s at step %d", args.resume, start)
    else:
        atomic_write_json(f"{run_dir}/config.json", config, paths)

    smoke = {}
    probe = None
    if args.smoke:
        smoke["iteration0"] = smoke_iteration0(s, paths, args)
        probe = to_device(torch.utils.data.default_collate([ds[k] for k in range(min(PROBE_N, len(ds)))]), device)
        smoke["probe_loss_start"] = probe_loss(s, probe)
        hashes_before = hash_frozen(s.models, s.prompt_enc, s.structure_fn)

    order = data.step_order(len(ds), args.max_steps, args.batch_size, args.seed)
    loader = DataLoader(ds, batch_sampler=[list(map(int, r)) for r in order[start:]],
                        num_workers=args.num_workers, pin_memory=device.type == "cuda")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    log_f = open(f"{run_dir}/train_log.jsonl", "a")
    step_losses, grads0, grads10 = [], {}, {}
    t0, t_steps = time.time(), 0
    for step, batch in enumerate(loader, start=start):
        batch = to_device(batch, device)
        parts = forward_losses(s, batch, s.structure_fn)
        log_now = step % args.log_every == 0
        g_struct = None
        if s.structure_fn is not None and log_now and step % args.struct_ratio_every == 0:
            g_struct = torch.autograd.grad(s.weights["lambda_3d"] * parts["structure"], s.trainable,
                                           retain_graph=True, allow_unused=True)
        parts["total"].backward()
        if args.smoke and step in (0, 10):
            (grads0 if step == 0 else grads10).update(per_tensor_grad_norms(s))
        lr = s.sched.get_last_lr()[0]
        norms = grad_norms(s) if log_now else {}   # pre-clip
        if g_struct is not None:                   # share = ||L * grad structure|| / ||grad rest||, pre-clip
            n_s = _norm(g_struct)
            n_r = _norm([p.grad if g is None else (-g if p.grad is None else p.grad - g)
                         for p, g in zip(s.trainable, g_struct)])
            norms.update({"grad_norm_structure": n_s, "grad_share_structure": n_s / n_r if n_r > 0 else float("inf")})
        gn_total = float(torch.nn.utils.clip_grad_norm_(s.trainable, args.grad_clip))
        s.opt.step()
        s.sched.step()
        s.opt.zero_grad(set_to_none=True)
        t_steps += 1
        total = float(parts["total"])
        if not np.isfinite(total):
            raise FloatingPointError(f"non-finite loss at step {step}: { {k: float(v) for k, v in parts.items()} }")
        step_losses.append(total)
        if log_now:
            rec = {"step": step, "lr": lr, "loss": total, **{k: float(parts[k]) for k in ("mse", "dists", "id", "anchor")},
                   **({"structure": float(parts["structure"]), **s.structure_fn.last} if s.structure_fn is not None else {}),
                   **({"lr_prompt": s.sched.get_last_lr()[1]} if len(s.opt.param_groups) > 1 else {}),
                   **({"token_gain": s.prompt_enc.gain()} if s.prompt_enc.has_gain else {}),
                   **({"id_gain": s.id_tok.gain()} if s.id_tok is not None else {}),
                   "grad_norm_total": gn_total, **norms, "it_s": t_steps / (time.time() - t0),
                   "max_mem_gb": torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0.0}
            log_f.write(json.dumps(rec) + "\n")
            log_f.flush()
            log.info("%s", rec)
        done = step + 1
        if done % args.save_every == 0 or done == args.max_steps:
            save_checkpoint(run_dir, done, s, paths)
    log_f.close()
    with open(f"{run_dir}/DONE", "w") as f:
        f.write(f"{args.max_steps}\n")

    if not args.smoke:
        return 0
    smoke["gradients"] = check_grads(grads0, grads10)
    after = hash_frozen(s.models, s.prompt_enc, s.structure_fn)
    changed = sorted(k for k in hashes_before if hashes_before[k] != after.get(k)) + sorted(set(after) - set(hashes_before))
    smoke["frozen_weights"] = {"n_tensors": len(hashes_before), "changed": changed[:10], "pass": not changed}
    end = probe_loss(s, probe)
    w = min(50, args.max_steps // 4)
    smoke["loss"] = {"probe_start": smoke["probe_loss_start"], "probe_end": end,
                     "mean_first": float(np.mean(step_losses[:w])), "mean_last": float(np.mean(step_losses[-w:])),
                     "window": w, "pass": end < smoke["probe_loss_start"]}
    del smoke["probe_loss_start"]
    smoke["speed"] = {"it_s": t_steps / (time.time() - t0),
                      "peak_mem_gb": torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else None}
    smoke["passed"] = all(smoke[k]["pass"] for k in ("iteration0", "gradients", "frozen_weights", "loss"))
    atomic_write_json(f"{run_dir}/smoke_report.json", smoke, paths)
    log.info("smoke report: %s", json.dumps(smoke, indent=1))
    if not smoke["passed"]:
        log.error("SMOKE FAILED: %s", [k for k in ("iteration0", "gradients", "frozen_weights", "loss") if not smoke[k]["pass"]])
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Idea A: mechanism probes of OSDFace cross-attention (attn2). No training; weights frozen.

Inputs: the first --n_faces val faces from the cache (lat_lq fp32, official 77-token prompt from lq_prompt77;
row 2 uses its 256-token lq prompt from lq_idx). Models: the merged official UNet + 'official' PromptEncoder,
and optionally a fine-tuned run (--run_dir, e.g. row 2) rebuilt exactly as infer.py does.

Measured:
 1. Token norms: rms (per dimension) and L2 of real code tokens, the padding token (= proj(zero code)), the
    row-2 tokens, and SD-2.1 CLIP text-encoder tokens of a few neutral captions (BOS / content / EOS / padding
    separately). Also the rms of the attn2 keys W_k c per layer for each kind of token.
    A CLIP load failure is recorded in summary.json, not fatal.
 2. Per attn2 layer (ProbeAttnProcessor, explicit fp32 softmax, output equal to the stock processor):
    attention entropy averaged over batch/heads/queries vs log(n_keys) (no masks are used, so n_keys = 77
    for the official prompt), mean max-probability, std of the logits over keys, attention mass on padding
    tokens vs their share, and ||attn2 output|| / ||residual stream entering the block's norm2||.
 3. Exact attn2 ablations: attn2 output replaced by 0 ('ablate_zero') or by to_out bias only ('ablate_bias').
    to_k/to_v have no bias, so the zero_embed prompt gives uniform attention over zero values = bias only:
    zero_embed and ablate_bias must agree up to float error (reported as max |x0 diff|).
 4. Gain sweep: prompt * g for g in --gains, for the real and a shuffled prompt (derangement over the selected
    faces, as infer_official's 'shuffled'). LPIPS(real_g, shuffled_g), LPIPS/DISTS to GT, ratios vs g=1.
    Prediction ('scale collapse'): shuffled LPIPS grows > 5x before quality breaks (LPIPS-to-GT rises by more
    than --break_tol over g=1).
Outputs: {out_root}/probes/attn/{summary.json, per_layer.csv, per_face.csv, key_rms_per_layer.csv, samples/}.
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

from hqprompt import osdface, probe_common as pc
from hqprompt.common import atomic_write_json
from hqprompt.paths import add_path_args


# --------------------------------------------------------------------------- attention processor
def attention_entropy(probs: torch.Tensor) -> torch.Tensor:
    """Shannon entropy (nats) over the last dim of a probability tensor."""
    p = probs.float()
    return -(p * torch.log(p.clamp_min(1e-30))).sum(-1)


class Collector:
    """Shared state for all ProbeAttnProcessors of one UNet."""

    def __init__(self):
        self.enabled = False          # accumulate stats on the next forwards
        self.label = None             # condition name the stats are filed under
        self.ablate = None            # None | "zero" | "bias"
        self.pad_mask = None          # (B, n_keys) bool or None
        self.resid: dict[str, torch.Tensor] = {}
        self.stats = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))  # label -> layer -> key -> sum

    def add(self, layer: str, key: str, value: torch.Tensor) -> None:
        self.stats[self.label][layer][key] += float(value.double().sum())


class ProbeAttnProcessor:
    """AttnProcessor2_0 with an explicit fp32 softmax (so the attention map can be measured) and optional
    exact ablation of the whole attention output. Stats are computed only when collector.enabled."""

    def __init__(self, name: str, collector: Collector):
        self.name, self.c = name, collector

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, temb=None,
                 *args, **kwargs):
        c = self.c
        residual = hidden_states
        if attn.spatial_norm is not None:
            hidden_states = attn.spatial_norm(hidden_states, temb)
        input_ndim = hidden_states.ndim
        if input_ndim == 4:
            batch_size, channel, height, width = hidden_states.shape
            hidden_states = hidden_states.view(batch_size, channel, height * width).transpose(1, 2)
        batch_size, q_len, _ = hidden_states.shape

        if c.ablate is not None:
            if c.ablate == "zero":
                out = torch.zeros(batch_size, q_len, attn.to_out[0].weight.shape[0], device=hidden_states.device,
                                  dtype=hidden_states.dtype)
            elif c.ablate == "bias":   # to_out applied to a zero attention result = bias only (LoRA-safe)
                z = torch.zeros(batch_size, q_len, attn.inner_dim, device=hidden_states.device,
                                dtype=hidden_states.dtype)
                out = attn.to_out[1](attn.to_out[0](z))
            else:
                raise ValueError(f"unknown ablation {c.ablate!r}")
            return self._finish(attn, out, residual, input_ndim, hidden_states.shape)

        if attention_mask is not None:
            raise NotImplementedError("ProbeAttnProcessor does not support attention masks (SD UNet passes none)")
        if attn.group_norm is not None:
            hidden_states = attn.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)
        query = attn.to_q(hidden_states)
        if encoder_hidden_states is None:
            encoder_hidden_states = hidden_states
        elif attn.norm_cross:
            encoder_hidden_states = attn.norm_encoder_hidden_states(encoder_hidden_states)
        key = attn.to_k(encoder_hidden_states)
        value = attn.to_v(encoder_hidden_states)
        inner_dim = key.shape[-1]
        head_dim = inner_dim // attn.heads
        q = query.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        k = key.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        v = value.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)

        scores = torch.matmul(q.float(), k.float().transpose(-1, -2)) * attn.scale   # (B,h,Nq,Nk) fp32
        probs = scores.softmax(dim=-1)
        out = torch.matmul(probs.to(v.dtype), v)
        out = out.transpose(1, 2).reshape(batch_size, -1, attn.heads * head_dim).to(query.dtype)
        out = attn.to_out[0](out)
        out = attn.to_out[1](out)

        if c.enabled:
            n_keys = probs.shape[-1]
            c.add(self.name, "n", torch.tensor(float(batch_size)))
            c.add(self.name, "n_keys", torch.tensor(float(n_keys * batch_size)))
            c.add(self.name, "entropy", attention_entropy(probs).mean((1, 2)))
            c.add(self.name, "max_prob", probs.amax(-1).mean((1, 2)))
            c.add(self.name, "logit_std", scores.std(-1).mean((1, 2)))
            if c.pad_mask is not None:
                m = c.pad_mask.to(probs.device, probs.dtype)[:, None, None, :]
                c.add(self.name, "pad_mass", (probs * m).sum(-1).mean((1, 2)))
                c.add(self.name, "pad_share", c.pad_mask.float().mean(1))
            o = out.float().flatten(1).norm(dim=1)
            c.add(self.name, "out_rms", o / math.sqrt(out[0].numel()))
            r = c.resid.get(self.name)
            if r is not None and r.shape[0] == batch_size:
                rn = r.float().flatten(1).norm(dim=1)
                c.add(self.name, "resid_rms", rn / math.sqrt(r[0].numel()))
                c.add(self.name, "out_resid_ratio", o / rn.clamp_min(1e-12))
        return self._finish(attn, out, residual, input_ndim, None)

    @staticmethod
    def _finish(attn, out, residual, input_ndim, _shape):
        if input_ndim == 4:
            b, ch, h, w = residual.shape
            out = out.transpose(-1, -2).reshape(b, ch, h, w)
        if attn.residual_connection:
            out = out + residual
        return out / attn.rescale_output_factor


def attn2_blocks(unet) -> list[tuple[str, torch.nn.Module]]:
    """(name of the attn2 module, its BasicTransformerBlock) in module order."""
    from diffusers.models.attention import BasicTransformerBlock
    return [(f"{n}.attn2", m) for n, m in unet.named_modules()
            if isinstance(m, BasicTransformerBlock) and getattr(m, "attn2", None) is not None]


def install(unet, collector: Collector) -> list[str]:
    """Put a ProbeAttnProcessor on every attn2 and a pre-hook on each block's norm2 that records the residual
    stream entering cross-attention. Returns the attn2 names. attn1 keeps its stock processor."""
    names = []
    for name, blk in attn2_blocks(unet):
        blk.attn2.set_processor(ProbeAttnProcessor(name, collector))

        def hook(mod, inp, _name=name):
            if collector.enabled:
                collector.resid[_name] = inp[0].detach()
        blk.norm2.register_forward_pre_hook(hook)
        names.append(name)
    if not names:
        raise RuntimeError("no BasicTransformerBlock with attn2 found")
    return names


def layer_table(collector: Collector, model: str, layers: list[str]) -> list[dict]:
    rows = []
    for label, per_layer in collector.stats.items():
        for li, layer in enumerate(layers):
            s = per_layer.get(layer)
            if not s or not s.get("n"):
                continue
            n = s["n"]
            n_keys = s["n_keys"] / n
            row = {"model": model, "condition": label, "layer_index": li, "layer": layer, "n_samples": int(n),
                   "n_keys": n_keys, "log_n_keys": math.log(n_keys), "entropy": s["entropy"] / n,
                   "entropy_ratio": s["entropy"] / n / math.log(n_keys), "max_prob": s["max_prob"] / n,
                   "uniform_prob": 1.0 / n_keys, "logit_std": s["logit_std"] / n, "out_rms": s["out_rms"] / n}
            if "pad_mass" in s:
                row["pad_mass"], row["pad_share"] = s["pad_mass"] / n, s["pad_share"] / n
            if "resid_rms" in s:
                row["resid_rms"], row["out_resid_ratio"] = s["resid_rms"] / n, s["out_resid_ratio"] / n
            rows.append(row)
    return rows


def condition_summary(rows: list[dict], near_max: float) -> dict:
    by = defaultdict(list)
    for r in rows:
        by[(r["model"], r["condition"])].append(r)
    out = {}
    for (model, cond), rs in by.items():
        er = np.array([r["entropy_ratio"] for r in rs])
        d = {"n_layers": len(rs), "entropy_ratio_mean": float(er.mean()), "entropy_ratio_min": float(er.min()),
             f"n_layers_entropy_ratio_gt_{near_max}": int((er > near_max).sum()),
             "logit_std_mean": float(np.mean([r["logit_std"] for r in rs]))}
        if all("out_resid_ratio" in r for r in rs):
            d["out_resid_ratio_mean"] = float(np.mean([r["out_resid_ratio"] for r in rs]))
            d["out_resid_ratio_max"] = float(np.max([r["out_resid_ratio"] for r in rs]))
        if all("pad_mass" in r for r in rs):
            d["pad_mass_mean"] = float(np.mean([r["pad_mass"] for r in rs]))
            d["pad_share_mean"] = float(np.mean([r["pad_share"] for r in rs]))
        out.setdefault(model, {})[cond] = d
    return out


# --------------------------------------------------------------------------- token norms
def _rms(x: torch.Tensor) -> torch.Tensor:          # (..., D) -> (...)
    return x.float().pow(2).mean(-1).sqrt()


def token_norms(P0: torch.Tensor, idx77: torch.Tensor, pad_token: torch.Tensor, clip: dict | None,
                row2_tokens: torch.Tensor | None) -> dict:
    real = idx77 >= 0
    rt = P0[real]
    out = {"official": {
        "real_code_token_rms": pc.mean_std(_rms(rt).cpu().numpy()),
        "real_code_token_l2": pc.mean_std(rt.float().norm(dim=-1).cpu().numpy()),
        "pad_token_rms": float(_rms(pad_token)), "pad_token_l2": float(pad_token.float().norm()),
        "n_real_tokens_per_face": pc.mean_std(real.sum(1).cpu().numpy()),
        "prompt_rms_per_face": pc.mean_std(P0.float().pow(2).mean((1, 2)).sqrt().cpu().numpy()),
    }}
    if row2_tokens is not None:
        out["run"] = {"token_rms": pc.mean_std(_rms(row2_tokens).flatten().cpu().numpy()),
                      "token_l2": pc.mean_std(row2_tokens.float().norm(dim=-1).flatten().cpu().numpy())}
    if clip is not None:
        e = clip["emb"]
        groups = defaultdict(list)
        per_caption = []
        for k, cap in enumerate(clip["captions"]):
            eos = clip["eos_pos"][k]
            r = _rms(e[k]).cpu().numpy()
            pc_row = {"caption": cap, "bos_rms": float(r[0]), "content_rms": pc.mean_std(r[1:eos]),
                      "eos_rms": float(r[eos]), "after_eos_rms": pc.mean_std(r[eos + 1:]),
                      "non_bos_rms_mean": float(r[1:].mean())}
            per_caption.append(pc_row)
            groups["bos"].append(r[0])
            groups["content"] += list(r[1:eos])
            groups["eos"].append(r[eos])
            groups["after_eos"] += list(r[eos + 1:])
            groups["non_bos"] += list(r[1:])
        out["clip"] = {"source": clip["source"], "per_caption": per_caption,
                       **{f"{g}_rms": pc.mean_std(v) for g, v in groups.items()}}
        nb = np.mean(groups["non_bos"])
        out["ratio_clip_non_bos_rms_over_real_code_rms"] = float(nb / max(out["official"]["real_code_token_rms"]["mean"], 1e-12))
        out["ratio_clip_non_bos_rms_over_pad_rms"] = float(nb / max(out["official"]["pad_token_rms"], 1e-12))
    return out


@torch.no_grad()
def key_norms(unet, kinds: dict[str, torch.Tensor]) -> list[dict]:
    """rms of W_k c per attn2 layer for each token kind (tokens (n,1024))."""
    rows = []
    for li, (name, blk) in enumerate(attn2_blocks(unet)):
        row = {"layer_index": li, "layer": name}
        for kind, toks in kinds.items():
            w = blk.attn2.to_k
            row[f"key_rms_{kind}"] = float(_rms(w(toks.to(next(unet.parameters()).device)[None])[0]).mean())
        rows.append(row)
    return rows


# --------------------------------------------------------------------------- main probe
def probe_model(label, models, pe, idx_all, lat_all, gt_all, ids, args, amp, device, metrics, collector, layers,
                out, paths, clip_emb=None):
    """Run every condition for one model; returns per-face rows. Stats accumulate in `collector`."""
    n = len(ids)
    src = pc.derangement(n, args.seed)
    unet, vae, alphas = models.unet, models.vae, models.alphas_cumprod.to(device)
    pad_all = (idx_all < 0) if pe.mode == "official" else None
    rows = []
    gains = list(args.gains)

    def run(z, c, cond, pad=None, stats=True, ablate=None):
        collector.enabled, collector.label, collector.ablate = stats, cond, ablate
        collector.pad_mask = pad
        collector.resid = {}
        x0 = osdface.one_step(unet, z, c, alphas, amp_dtype=amp)
        collector.enabled, collector.ablate, collector.pad_mask = False, None, None
        return x0

    for sl in pc.batches(n, args.batch_size):
        z = lat_all[sl].to(device)
        gt = gt_all[sl].to(device)
        idx = idx_all[sl].to(device)
        idx_sh = idx_all[torch.from_numpy(src[sl])].to(device)
        pad = None if pad_all is None else pad_all[sl].to(device)
        pad_sh = None if pad_all is None else pad_all[torch.from_numpy(src[sl])].to(device)
        with torch.no_grad():
            P = pe(idx)
            Psh = pe(idx_sh)
            imgs, x0s = {}, {}
            for g in gains:
                x0s[f"real_g{g:g}"] = run(z, P * g, f"real_g{g:g}", pad)
                x0s[f"shuf_g{g:g}"] = run(z, Psh * g, f"shuf_g{g:g}", pad_sh)
            zero = torch.zeros(len(z), pe.n_tokens, P.shape[-1], device=device)
            x0s["zero_embed"] = run(z, zero, "zero_embed", None)
            x0s["ablate_zero"] = run(z, P, "ablate_zero", stats=False, ablate="zero")
            x0s["ablate_bias"] = run(z, P, "ablate_bias", stats=False, ablate="bias")
            if clip_emb is not None:
                for cname, ce in clip_emb.items():
                    x0s[cname] = run(z, ce[None].expand(len(z), -1, -1).to(device), cname, None)
            for k, x0 in x0s.items():
                imgs[k] = pc.decode01(vae, x0, amp)
            exact = (x0s["zero_embed"] - x0s["ablate_bias"]).abs().flatten(1).amax(1).cpu().numpy()

            def m(a, b):
                return metrics(imgs[a], imgs[b] if b != "gt" else gt)
            r1 = "real_g1"
            res = {}
            for g in gains:
                rg, sg = f"real_g{g:g}", f"shuf_g{g:g}"
                for key, (a, b) in {f"{rg}__gt": (rg, "gt"), f"{sg}__gt": (sg, "gt"),
                                    f"{rg}__{sg}": (rg, sg)}.items():
                    res[key] = m(a, b)
            for key, (a, b) in {"zero_embed__gt": ("zero_embed", "gt"), f"{r1}__zero_embed": (r1, "zero_embed"),
                                f"{r1}__ablate_zero": (r1, "ablate_zero"), f"{r1}__ablate_bias": (r1, "ablate_bias"),
                                "zero_embed__ablate_bias": ("zero_embed", "ablate_bias"),
                                "zero_embed__ablate_zero": ("zero_embed", "ablate_zero"),
                                "ablate_zero__gt": ("ablate_zero", "gt")}.items():
                res[key] = m(a, b)
            if clip_emb is not None:
                for cname in clip_emb:
                    res[f"{r1}__{cname}"] = m(r1, cname)
                    res[f"{cname}__gt"] = m(cname, "gt")

        for j, fid in enumerate(ids[sl]):
            row = {"model": label, "id": fid, "jaccard_real_shuf": pc.jaccard(idx[j], idx_sh[j]),
                   "x0_maxabs_zero_embed_vs_ablate_bias": float(exact[j])}
            for key, mv in res.items():
                for mname, vals in mv.items():
                    row[f"{mname}:{key}"] = float(vals[j])
            rows.append(row)
            if sl.start + j < args.n_samples:
                d = f"{out}/samples/{label}"
                pc.save_png(gt[j], f"{d}/{fid:05d}_gt.png", paths)
                for k, im in imgs.items():
                    pc.save_png(im[j], f"{d}/{fid:05d}_{k}.png", paths)
        print(f"[{label}] {sl.stop}/{n}", flush=True)
    return rows


def gain_table(rows: list[dict], label: str, gains, break_tol: float, ratio_thr: float) -> dict:
    rs = [r for r in rows if r["model"] == label]

    def mean(key):
        v = [r[key] for r in rs if key in r]
        return float(np.mean(v)) if v else None
    g1 = 1.0 if 1.0 in gains else gains[0]
    base_sh, base_gt = mean(f"lpips:real_g{g1:g}__shuf_g{g1:g}"), mean(f"lpips:real_g{g1:g}__gt")
    table, first_ratio, first_break = [], None, None
    for g in gains:
        sh, gt = mean(f"lpips:real_g{g:g}__shuf_g{g:g}"), mean(f"lpips:real_g{g:g}__gt")
        row = {"gain": g, "lpips_real_vs_shuf": sh, "lpips_real_to_gt": gt,
               "lpips_shuf_to_gt": mean(f"lpips:shuf_g{g:g}__gt"), "dists_real_to_gt": mean(f"dists:real_g{g:g}__gt"),
               "shuf_ratio_vs_g1": sh / base_sh if base_sh else None,
               "gt_delta_vs_g1": gt - base_gt if gt is not None and base_gt is not None else None}
        table.append(row)
        if first_ratio is None and row["shuf_ratio_vs_g1"] is not None and row["shuf_ratio_vs_g1"] > ratio_thr:
            first_ratio = g
        if first_break is None and row["gt_delta_vs_g1"] is not None and row["gt_delta_vs_g1"] > break_tol:
            first_break = g
    supported = first_ratio is not None and (first_break is None or first_ratio < first_break)
    return {"table": table, "first_gain_shuf_ratio_gt_thr": first_ratio, "first_gain_quality_break": first_break,
            "ratio_thr": ratio_thr, "break_tol": break_tol,
            "prediction_supported": supported,
            "prediction": f"shuffled LPIPS grows > {ratio_thr}x (vs g=1) at a smaller gain than the one where "
                          f"LPIPS-to-GT rises by > {break_tol}"}


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n_faces", type=int, default=100)
    ap.add_argument("--gains", type=float, nargs="+", default=[1, 3, 10, 30])
    ap.add_argument("--run_dir", default=None, help="also probe this fine-tuned run (e.g. runs/lq_l3d0_s0)")
    ap.add_argument("--step", type=int, default=None, help="checkpoint step of --run_dir (default latest)")
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--n_samples", type=int, default=4, help="faces whose images are saved")
    ap.add_argument("--dtype", choices=["fp32", "bf16"], default="fp32")
    ap.add_argument("--break_tol", type=float, default=0.02)
    ap.add_argument("--ratio_thr", type=float, default=5.0)
    ap.add_argument("--near_max", type=float, default=0.95, help="entropy ratio counted as 'near maximal'")
    ap.add_argument("--no_clip", action="store_true", help="skip the SD-2.1 text-encoder reference")
    ap.add_argument("--seed", type=int, default=114)
    ap.add_argument("--out_dir", default=None, help="default {out_root}/probes/attn")
    ap.add_argument("--dry_run", action="store_true")
    add_path_args(ap)
    args = ap.parse_args(argv)
    if 1.0 not in args.gains:
        ap.error("--gains must include 1")
    args.gains = sorted(set(args.gains))
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    t0 = time.time()
    paths, device, amp = pc.common_setup(args)
    out = pc.out_dir(paths, args.out_dir, "attn")
    d = pc.load_split(paths, "val", args.n_faces)
    ids, lat = d["ids"], d["lat"]
    gt = pc.load_gt(paths, ids)
    metrics = pc.Metrics(["lpips", "dists"], device, args.dry_run)
    summary = pc.provenance(args, paths, {"n_faces": len(ids), "ids": ids, "metric_impl": metrics.impl,
                                          "inputs": "cache val lat_lq (mean latent, fp16->fp32), lq_prompt77/lq_idx"})
    errors = {}

    clip = None
    if not args.no_clip:
        try:
            clip = pc.clip_text_embeddings(paths, device, args.dry_run)
        except Exception as e:   # recorded, not fatal
            errors["clip"] = f"{type(e).__name__}: {e}"
            print(f"CLIP text encoder failed: {errors['clip']}", flush=True)
    clip_emb = None if clip is None else {"clip_empty": clip["emb"][0], "clip_face": clip["emb"][1]}

    layer_rows, face_rows, gains = [], [], {}
    models, pe, report = pc.official_models(paths, device, args.dry_run)
    summary["merge_report"] = report
    col = Collector()
    layers = install(models.unet, col)
    summary["attn2_layers"] = layers
    with torch.no_grad():
        P0 = pe(d["idx77"].to(device))
        pad_tok = pe.proj(torch.zeros(1, 1, 512, device=device))[0, 0]
    row2_tokens, run_info = None, None
    face_rows += probe_model("official", models, pe, d["idx77"], lat, gt, ids, args, amp, device, metrics, col,
                             layers, out, paths, clip_emb)
    layer_rows += layer_table(col, "official", layers)
    kinds = {"real_code": P0[(d["idx77"] >= 0).to(device)][:512], "pad": pad_tok[None]}
    if clip is not None:
        kinds["clip_non_bos"] = torch.cat([clip["emb"][k, 1:] for k in range(len(clip["captions"]))])
        kinds["clip_bos"] = clip["emb"][:, 0]
    summary["key_rms_per_layer"] = {"official": key_norms(models.unet, kinds)}
    gains["official"] = gain_table(face_rows, "official", args.gains, args.break_tol, args.ratio_thr)
    del models, pe
    pc.free()

    if args.run_dir:
        rm, rpe, run_info = pc.run_models(args.run_dir, paths, device, args.dry_run, args.step)
        idx_run = d["idx256"] if rpe.mode != "official" else d["idx77"]
        if rpe.mode not in ("lq", "official"):
            raise ValueError(f"--run_dir prompt mode {rpe.mode!r}: only lq-code runs are supported here")
        col2 = Collector()
        install(rm.unet, col2)
        with torch.no_grad():
            row2_tokens = rpe(idx_run.to(device))
        face_rows += probe_model("run", rm, rpe, idx_run, lat, gt, ids, args, amp, device, metrics, col2,
                                 layers, out, paths, clip_emb)
        layer_rows += layer_table(col2, "run", layers)
        kinds_run = {"run_token": row2_tokens.reshape(-1, row2_tokens.shape[-1])[:512]}
        if clip is not None:
            kinds_run["clip_non_bos"] = kinds["clip_non_bos"]
        summary["key_rms_per_layer"]["run"] = key_norms(rm.unet, kinds_run)
        gains["run"] = gain_table(face_rows, "run", args.gains, args.break_tol, args.ratio_thr)
        summary["run"] = run_info
        del rm, rpe
        pc.free()

    summary["token_norms"] = token_norms(P0.cpu(), d["idx77"], pad_tok.cpu(), None if clip is None else
                                         {**clip, "emb": clip["emb"].cpu()},
                                         None if row2_tokens is None else row2_tokens.cpu())
    summary["layers"] = condition_summary(layer_rows, args.near_max)
    summary["gain_sweep"] = gains
    pf_means = {}
    for label in sorted({r["model"] for r in face_rows}):
        rs = [r for r in face_rows if r["model"] == label]
        keys = [k for k in rs[0] if k not in ("model", "id")]
        pf_means[label] = {k: pc.mean_std([r[k] for r in rs]) for k in keys}
    summary["per_face_means"] = pf_means
    summary["ablation_exactness"] = {
        label: pc.mean_std([r["x0_maxabs_zero_embed_vs_ablate_bias"] for r in face_rows if r["model"] == label])
        for label in pf_means}
    summary["errors"] = errors
    summary["minutes"] = (time.time() - t0) / 60
    pc.write_csv(f"{out}/per_layer.csv", layer_rows, paths)
    pc.write_csv(f"{out}/per_face.csv", face_rows, paths)
    pc.write_csv(f"{out}/key_rms_per_layer.csv",
                 [{"model": mdl, **r} for mdl, rs in summary["key_rms_per_layer"].items() for r in rs], paths)
    atomic_write_json(f"{out}/summary.json", summary, paths)
    print(f"wrote {out}/summary.json ({summary['minutes']:.1f} min)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

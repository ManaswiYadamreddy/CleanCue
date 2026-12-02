"""Idea C: is the timestep a dead input too? Measure the UNet's noise prediction eps_t = unet(z_lq, t, c) directly.

OSDFace feeds the clean LQ latent z_lq in as if it were z_399 (no noise). Here the same z_lq is fed at every t in
--timesteps (must include 399) for three models on the same --n_faces cached val faces (lat_lq, fp16 -> fp32):
  official : merged OSDFace UNet;  c = official 77-token prompt, null = zero embedding
  run      : a fine-tuned run (--run_dir, row 2 = runs/lq_l3d0_s0);  c = its 256-token lq prompt, null = zeros
  base     : SD-2.1 UNet without any LoRA. Two prompts: c = the official 77-token code prompt (what OSDFace's
             LoRA was trained with; out of distribution for base SD) and 'clip_empty' = the SD-2.1 text encoder
             embedding of "" (base SD's in-distribution unconditional prompt). null = zero embedding.
             If the text encoder fails to load, clip_empty is skipped and the failure is recorded.
Reported per t (relative to t=399):
  drift      ||eps_t - eps_399|| / ||eps_399||                                   (per face, then mean/median)
  prompt     rms(eps_t(c) - eps_t(null)) (raw), its relative size, and k(t) * raw = the x0-space effect,
             since x0 = z/sqrt(ab_t) - k(t) eps with k(t) = sqrt(1-ab_t)/sqrt(ab_t)
  t-ignorant x0_tig(t) = z/sqrt(ab_t) - k(t) * eps_399 (decoded): LPIPS(actual_t, GT), LPIPS(tig_t, GT),
             LPIPS(actual_t, tig_t); for the official model also LPIPS(c, null) actual and t-ignorant, which is
             what the overnight timestep probe (eval/tsweep) measured. If eval/tsweep exists it is READ
             (never written) and its per-image values on the same faces are put next to ours.
             Caveat: tsweep used a sampled VAE latent of the PNG input, we use the cached mean latent.
Decoded (--decode_models): every prompt except null; null only for the official model.
Outputs: {out_root}/probes/eps/{summary.json, per_t.csv, per_face.csv}.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np
import torch

from hqprompt import finetune, osdface, probe_common as pc
from hqprompt.common import atomic_write_json
from hqprompt.paths import add_path_args

T_REF = osdface.T_FIXED


def _flat_norm(x: torch.Tensor) -> torch.Tensor:
    return x.float().flatten(1).norm(dim=1)


def _rms(x: torch.Tensor) -> torch.Tensor:
    return x.float().flatten(1).pow(2).mean(1).sqrt()


def probe_model(label, models, conds: dict, null_key: str, decode_conds, lat, gt, ids, args, amp, device, metrics):
    """conds: name -> callable(slice) -> prompt tensor on device. Returns per-face rows."""
    unet, vae, alphas = models.unet, models.vae, models.alphas_cumprod.to(device)
    rows = []
    for sl in pc.batches(len(ids), args.batch_size):
        z = lat[sl].to(device)
        g = gt[sl].to(device)
        res = defaultdict(dict)                        # (t, cond) -> metric -> (B,) array
        with torch.no_grad():
            prompts = {name: fn(sl) for name, fn in conds.items()}
            eps = {(t, c): pc.eps_at(unet, z, t, p, amp) for t in args.timesteps for c, p in prompts.items()}
            for c in prompts:
                e_ref = eps[(T_REF, c)]
                for t in args.timesteps:
                    e = eps[(t, c)]
                    res[(t, c)]["eps_rms"] = _rms(e).cpu().numpy()
                    res[(t, c)]["drift"] = (_flat_norm(e - e_ref) / _flat_norm(e_ref).clamp_min(1e-12)).cpu().numpy()
                    if c != null_key:
                        d = e - eps[(t, null_key)]
                        kt = pc.k_of_t(alphas, t)
                        res[(t, c)]["prompt_eps_rms"] = _rms(d).cpu().numpy()
                        res[(t, c)]["prompt_eps_rel"] = (_flat_norm(d) / _flat_norm(e).clamp_min(1e-12)).cpu().numpy()
                        res[(t, c)]["prompt_x0_rms"] = (kt * _rms(d)).cpu().numpy()
            for t in args.timesteps:
                imgs = {}
                for c in decode_conds:
                    x_act = osdface.get_x0_from_noise(z, eps[(t, c)], alphas, t)
                    x_tig = osdface.get_x0_from_noise(z, eps[(T_REF, c)], alphas, t)
                    imgs[(c, "act")] = pc.decode01(vae, x_act, amp)
                    imgs[(c, "tig")] = pc.decode01(vae, x_tig, amp)
                    for name, v in {"act__gt": metrics(imgs[(c, "act")], g),
                                    "tig__gt": metrics(imgs[(c, "tig")], g),
                                    "act__tig": metrics(imgs[(c, "act")], imgs[(c, "tig")])}.items():
                        res[(t, c)][f"lpips_{name}"] = v["lpips"]
                main = [c for c in decode_conds if c != null_key]
                if null_key in decode_conds:
                    for c in main:
                        res[(t, c)]["lpips_c_vs_null_act"] = metrics(imgs[(c, "act")], imgs[(null_key, "act")])["lpips"]
                        res[(t, c)]["lpips_c_vs_null_tig"] = metrics(imgs[(c, "tig")], imgs[(null_key, "tig")])["lpips"]
        for j, fid in enumerate(ids[sl]):
            for (t, c), mv in res.items():
                rows.append({"model": label, "cond": c, "t": t, "id": fid, **{k: float(v[j]) for k, v in mv.items()}})
        print(f"[{label}] {sl.stop}/{len(ids)}", flush=True)
    return rows


def read_tsweep(eval_dir: str, timesteps, ids) -> dict:
    """{t: {"lpips_to_gt": {name: v}, "lpips_normal_vs_zero": {name: v}}} for the overnight probe, or {}."""
    out = {}
    names = {f"{i:05d}" for i in ids}
    for t in timesteps:
        d = {}
        f = f"{eval_dir}/tsweep/t{t}_normal/per_image.csv"
        if os.path.isfile(f):
            with open(f) as fh:
                d["lpips_to_gt"] = {r["name"]: float(r["lpips"]) for r in csv.DictReader(fh)
                                    if r["name"] in names and r.get("lpips")}
        f = f"{eval_dir}/tsweep/diff_t{t}.json"
        if os.path.isfile(f):
            with open(f) as fh:
                pi = json.load(fh).get("per_image", {})
            d["lpips_normal_vs_zero"] = {n: float(v["lpips"]) for n, v in pi.items() if n in names}
        if d:
            out[t] = d
    return out


def per_t_table(rows: list[dict], kts: dict, tsweep: dict) -> list[dict]:
    by = defaultdict(list)
    for r in rows:
        by[(r["model"], r["cond"], r["t"])].append(r)
    table = []
    for (model, cond, t), rs in sorted(by.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2])):
        row = {"model": model, "cond": cond, "t": t, "k_t": kts[t], "n": len(rs)}
        for key in rs[0]:
            if key in ("model", "cond", "t", "id"):
                continue
            v = np.array([r[key] for r in rs if key in r])
            row[f"{key}_mean"], row[f"{key}_median"] = float(v.mean()), float(np.median(v))
        if model == "official" and cond == "c" and t in tsweep:
            ids = [f"{r['id']:05d}" for r in rs]
            for key, ours in (("lpips_to_gt", "lpips_act__gt"), ("lpips_normal_vs_zero", "lpips_c_vs_null_act")):
                ref = tsweep[t].get(key, {})
                common = [k for k, n in enumerate(ids) if n in ref]
                if not common:
                    continue
                a = np.array([ref[ids[k]] for k in common])
                row[f"tsweep_{key}_mean"] = float(a.mean())
                row[f"tsweep_{key}_n"] = len(common)
                for which in ("act", "tig"):
                    k2 = ours.replace("_act", f"_{which}")
                    b = np.array([rs[k][k2] for k in common if k2 in rs[k]])
                    if len(b) == len(a) and len(a) > 1:
                        row[f"tsweep_{key}_corr_{which}"] = float(np.corrcoef(a, b)[0, 1])
        table.append(row)
    return table


def predictions(table: list[dict], window: int) -> dict:
    def get(model, cond, key):
        return {r["t"]: r.get(key) for r in table if r["model"] == model and r["cond"] == cond}
    out = {}
    for model, cond in {(r["model"], r["cond"]) for r in table}:
        drift = get(model, cond, "drift_mean")
        near = [v for t, v in drift.items() if t != T_REF and abs(t - T_REF) <= window and v is not None]
        d = {"max_drift_within_window": max(near) if near else None, "window": window,
             "drift_by_t": drift}
        pe_raw = get(model, cond, "prompt_eps_rms_mean")
        if any(v is not None for v in pe_raw.values()):
            v = np.array([x for x in pe_raw.values() if x is not None])
            d["prompt_eps_rms_by_t"] = pe_raw
            d["prompt_eps_rms_cv"] = float(v.std() / max(v.mean(), 1e-12))
            d["prompt_x0_rms_by_t"] = get(model, cond, "prompt_x0_rms_mean")
        tig = get(model, cond, "lpips_act__tig_mean")
        if any(v is not None for v in tig.values()):
            d["lpips_actual_vs_t_ignorant_by_t"] = tig
        out[f"{model}/{cond}"] = d
    o, b = out.get("official/c"), out.get("base/c")
    verdict = {"rule_a": f"official max drift (|t-399|<={window}) < 0.1 and base > 0.3"}
    if o and o["max_drift_within_window"] is not None:
        verdict["official_lt_0.1"] = o["max_drift_within_window"] < 0.1
    if b and b["max_drift_within_window"] is not None:
        verdict["base_gt_0.3"] = b["max_drift_within_window"] > 0.3
    out["verdict"] = verdict
    return out


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n_faces", type=int, default=100)
    ap.add_argument("--timesteps", type=int, nargs="+", default=[99, 199, 299, 399, 499, 599, 799])
    ap.add_argument("--run_dir", default=None, help="fine-tuned run to include (row 2: runs/lq_l3d0_s0)")
    ap.add_argument("--step", type=int, default=None)
    ap.add_argument("--models", nargs="+", default=["official", "run", "base"], choices=["official", "run", "base"])
    ap.add_argument("--decode_models", nargs="+", default=["official", "run", "base"],
                    help="models whose x0 (actual and t-ignorant) are decoded and scored")
    ap.add_argument("--window", type=int, default=200, help="|t-399| window for prediction (a)")
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--dtype", choices=["fp32", "bf16"], default="fp32")
    ap.add_argument("--seed", type=int, default=114)
    ap.add_argument("--out_dir", default=None, help="default {out_root}/probes/eps")
    ap.add_argument("--dry_run", action="store_true")
    add_path_args(ap)
    args = ap.parse_args(argv)
    if T_REF not in args.timesteps:
        ap.error(f"--timesteps must include {T_REF}")
    if any(not 0 <= t < 1000 for t in args.timesteps):
        ap.error("timesteps must lie in [0, 999]")
    args.timesteps = sorted(set(args.timesteps))
    if "run" in args.models and not args.run_dir:
        args.models = [m for m in args.models if m != "run"]
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    t0 = time.time()
    paths, device, amp = pc.common_setup(args)
    out = pc.out_dir(paths, args.out_dir, "eps")
    d = pc.load_split(paths, "val", args.n_faces)
    ids, lat = d["ids"], d["lat"]
    gt = pc.load_gt(paths, ids)
    metrics = pc.Metrics(["lpips"], device, args.dry_run)
    summary = pc.provenance(args, paths, {"n_faces": len(ids), "ids": ids, "metric_impl": metrics.impl,
                                          "inputs": "cache val lat_lq (mean latent, fp16->fp32) fed at every t"})
    errors, rows, infos = {}, [], {}
    idx77 = d["idx77"].to(device)
    zero = lambda sl: torch.zeros(sl.stop - sl.start, 77, 1024, device=device)  # noqa: E731

    # the official prompt tokens (frozen projection) are shared by the official and base models
    pe_off = finetune.build_prompt_encoder("official", paths, args.dry_run, device).eval()
    with torch.no_grad():
        P_off = pe_off(idx77)
    del pe_off

    def dec(label, conds):
        """Decoded conditions: every prompt except null; null only for the official model (the tsweep diff)."""
        if label not in args.decode_models:
            return []
        return [c for c in conds if c != "null" or label == "official"]

    kts = None
    for label in args.models:
        try:
            if label == "official":
                models, _, rep = pc.official_models(paths, device, args.dry_run)
                infos[label] = {"merge_report": rep}
                conds = {"c": lambda sl: P_off[sl], "null": zero}
            elif label == "run":
                models, rpe, infos[label] = pc.run_models(args.run_dir, paths, device, args.dry_run, args.step)
                if rpe.mode not in ("lq",):
                    raise ValueError(f"run prompt mode {rpe.mode!r}: only lq runs are supported")
                with torch.no_grad():
                    P_run = rpe(d["idx256"].to(device))
                conds = {"c": lambda sl, P=P_run: P[sl], "null": zero}
            else:
                models, rep = pc.base_models(paths, device, args.dry_run)
                infos[label] = {"note": "SD-2.1 UNet, no LoRA"}
                conds = {"c": lambda sl: P_off[sl], "null": zero}
                try:
                    clip = pc.clip_text_embeddings(paths, device, args.dry_run, captions=("",))
                    ce = clip["emb"][0]
                    conds["clip_empty"] = lambda sl, ce=ce: ce[None].expand(sl.stop - sl.start, -1, -1)
                    infos[label]["clip_source"] = clip["source"]
                except Exception as e:
                    errors["base_clip"] = f"{type(e).__name__}: {e}"
            if kts is None:
                kts = {t: pc.k_of_t(models.alphas_cumprod, t) for t in args.timesteps}
            rows += probe_model(label, models, conds, "null", dec(label, conds), lat, gt, ids, args, amp, device,
                                metrics)
            del models
            pc.free()
        except Exception as e:
            errors[label] = f"{type(e).__name__}: {e}"
            print(f"model {label} failed: {errors[label]}", flush=True)
            if args.dry_run:
                raise
    if not rows:
        raise RuntimeError(f"every model failed: {errors}")

    tsweep = read_tsweep(paths.eval_dir, args.timesteps, ids)
    table = per_t_table(rows, kts, tsweep)
    summary.update({"k_t": kts, "models": infos, "errors": errors, "predictions": predictions(table, args.window),
                    "tsweep_found": sorted(tsweep), "minutes": (time.time() - t0) / 60,
                    "base_prompt_note": "base SD: c = official code prompt through the frozen projection "
                                        "(OOD for base SD); clip_empty = text-encoder embedding of ''"})
    pc.write_csv(f"{out}/per_t.csv", table, paths)
    pc.write_csv(f"{out}/per_face.csv", rows, paths)
    atomic_write_json(f"{out}/summary.json", summary, paths)
    print(f"wrote {out}/summary.json ({summary['minutes']:.1f} min)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

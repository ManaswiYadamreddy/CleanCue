"""Idea B: prompt inversion vs latent inversion. What can the prompt channel carry?

All weights frozen (merged official OSDFace UNet, VAE, official TokenProjection). Target = the GT HQ face.
Loss per face = pyiqa LPIPS(decode(one_step(z, c)), GT) + w_mse * MSE (in [-1,1] pixel space), through the VAE
decoder, Adam, a fixed number of steps, constant lr. Inputs are the cached val latents (lat_lq fp16 -> fp32)
and the cached official 77-token prompt (lq_prompt77), so step 0 is exactly the official operating point.

Methods (all optimised jointly in one batch per face group; the loss is a sum of per-sample terms and Adam is
per-element, so the methods do not interact):
  prompt_free  (a)  the full 77x1024 prompt embedding, initialised at the official prompt P0, unconstrained.
  prompt_ball  (a') as (a), but after every step each token is projected onto the L2 ball of radius
                    R = max_i ||P0_i|| (the largest official token norm of that face): the prompt may change
                    direction freely but stays at the official token scale.
  latent_free  (b)  an offset dz on the input latent (z_lq + dz), dz initialised at 0, unconstrained.
  latent_ball  (b') as (b) with ||dz||_2 <= rho * ||z_lq||_2 per face (default rho 0.1), projected every step.
  simplex      (d)  77 tokens, each a softmax mixture over the codes the official prompts actually use on the
                    whole val split (computed from lq_prompt77; ~156) plus the zero code (= the padding token,
                    so the official prompt is representable), through the frozen TokenProjection. Logits start
                    one-hot at the official code with value --simplex_init.
  universal    (c)  ONE 77x1024 prompt optimised over --univ_n ft_train faces (init: the all-padding prompt =
                    the official 'zero_code' prompt), then evaluated (no further optimisation) on the val faces.

'Matched budget' between prompt and latent: identical optimiser (Adam, betas 0.9/0.999), number of steps,
ABSOLUTE per-element learning rate (default 1e-2 for both, so every element can move by about lr per step),
loss, and initialisation at the official operating point (P = P0, dz = 0). This favours the prompt (its
elements have rms ~0.02 vs ~1 for the latent), so 'prompt < latent' is a conservative finding. The two *_ball
variants additionally bound the size of the change: the prompt to the official token scale, the latent to
rho * ||z||. Realised relative changes (||P-P0||/||P0||, ||dz||/||z||) are reported for every method.

Reported per face: official LPIPS-to-GT at init (uint8-quantised, pyiqa, as evaluate.py), final LPIPS per method,
Delta = init - final, curves of the training loss every --log_every steps, and the controllability share
Delta_prompt / Delta_latent. Resumable: one JSON per face in per_face/ (a face group is recomputed if the run
stopped inside it); a config hash guards against mixing settings. --max_minutes stops cleanly between groups.
Outputs: {out_root}/probes/invert/{summary.json, per_face/*.json, curves.csv, universal/}.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from hqprompt import finetune, osdface, probe_common as pc
from hqprompt.common import atomic_write_json
from hqprompt.paths import add_path_args, assert_writable
from hqprompt.vre import _autocast_off

METHODS = ("prompt_free", "prompt_ball", "latent_free", "latent_ball", "simplex")
PROMPT_METHODS = ("prompt_free", "prompt_ball", "simplex")
LATENT_METHODS = ("latent_free", "latent_ball")
CFG_KEYS = ("steps", "lr_prompt", "lr_latent", "lr_simplex", "simplex_init", "rho", "w_mse", "dtype", "log_every",
            "methods", "seed")


# --------------------------------------------------------------------------- projections
def project_token_ball(P: torch.Tensor, radius: torch.Tensor) -> torch.Tensor:
    """Scale every token (last dim) of P (F,N,D) down to L2 norm <= radius (F,) (in place, returns P)."""
    n = P.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    P.mul_(torch.clamp(radius.view(-1, 1, 1) / n, max=1.0))
    return P


def project_l2_ball(D: torch.Tensor, budget: torch.Tensor) -> torch.Tensor:
    """Scale each sample of D (F,...) down to ||D_f||_2 <= budget_f (in place, returns D)."""
    n = D.flatten(1).norm(dim=1).clamp_min(1e-12)
    D.mul_(torch.clamp(budget / n, max=1.0).view(-1, *([1] * (D.ndim - 1))))
    return D


def simplex_atoms(codebook: torch.Tensor, val_idx77: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """-> (atoms (A,512) = used codes + one zero row, used code ids (A-1,), lut (1025,) code -> atom; lut[-1+1]
    i.e. lut[0] is the zero atom for padding (-1))."""
    used = torch.unique(val_idx77[val_idx77 >= 0]).long()
    atoms = torch.cat([codebook[used], torch.zeros(1, codebook.shape[1], device=codebook.device)])
    lut = torch.full((1025,), -1, dtype=torch.long)
    lut[0] = len(used)                       # code -1 (padding) -> zero atom
    lut[used.cpu() + 1] = torch.arange(len(used))
    return atoms, used, lut


def simplex_tokens(proj, logits: torch.Tensor, atoms: torch.Tensor) -> torch.Tensor:
    with _autocast_off():
        w = logits.float().softmax(-1)
        return proj(w @ atoms)


# --------------------------------------------------------------------------- forward / loss
def forward_loss(models, Z, C, gt, lpips_fn, w_mse, amp):
    """Per-sample loss (B,), lpips (B,), decoded image in [0,1] (B,3,H,W)."""
    x0 = osdface.one_step(models.unet, Z, C, models.alphas_cumprod, amp_dtype=amp)
    out = osdface.vae_decode(models.vae, x0, amp_dtype=amp, clamp=False)
    o01 = (out.clamp(-1, 1) + 1) / 2
    lp = lpips_fn(o01, gt)
    loss = lp
    if w_mse:
        loss = loss + w_mse * F.mse_loss(out, gt * 2 - 1, reduction="none").flatten(1).mean(1)
    return loss, lp, o01


class Group:
    """The trainable state of all methods for one group of faces."""

    def __init__(self, methods, P0, z, pe, atoms, lut, idx77, args):
        self.methods, self.P0, self.z, self.pe, self.atoms = methods, P0, z, pe, atoms
        self.params, groups = {}, []
        F_ = P0.shape[0]
        if "prompt_free" in methods:
            self.params["prompt_free"] = P0.clone().requires_grad_(True)
            groups.append({"params": [self.params["prompt_free"]], "lr": args.lr_prompt})
        if "prompt_ball" in methods:
            self.params["prompt_ball"] = P0.clone().requires_grad_(True)
            self.radius = P0.norm(dim=-1).amax(dim=1)
            groups.append({"params": [self.params["prompt_ball"]], "lr": args.lr_prompt})
        for m in LATENT_METHODS:
            if m in methods:
                self.params[m] = torch.zeros_like(z).requires_grad_(True)
                groups.append({"params": [self.params[m]], "lr": args.lr_latent})
        self.budget = args.rho * z.flatten(1).norm(dim=1)
        if "simplex" in methods:
            a = lut[(idx77 + 1).cpu()].to(P0.device)
            if (a < 0).any():
                raise ValueError("an official code is not in the simplex atom set")
            logits = torch.zeros(F_, idx77.shape[1], atoms.shape[0], device=P0.device)
            logits.scatter_(2, a[..., None], args.simplex_init)
            self.params["simplex"] = logits.requires_grad_(True)
            groups.append({"params": [self.params["simplex"]], "lr": args.lr_simplex})
        self.opt = torch.optim.Adam(groups, betas=(0.9, 0.999))

    def batch(self, methods=None):
        Cs, Zs = [], []
        for m in methods or self.methods:
            if m in ("prompt_free", "prompt_ball"):
                Cs.append(self.params[m]), Zs.append(self.z)
            elif m in LATENT_METHODS:
                Cs.append(self.P0), Zs.append(self.z + self.params[m])
            elif m == "simplex":
                Cs.append(simplex_tokens(self.pe.proj, self.params[m], self.atoms)), Zs.append(self.z)
        return torch.cat(Zs), torch.cat(Cs)

    @torch.no_grad()
    def project(self):
        if "prompt_ball" in self.params:
            project_token_ball(self.params["prompt_ball"], self.radius)
        if "latent_ball" in self.params:
            project_l2_ball(self.params["latent_ball"], self.budget)

    @torch.no_grad()
    def change_stats(self) -> dict[str, np.ndarray]:
        out = {}
        p0n = self.P0.flatten(1).norm(dim=1)
        zn = self.z.flatten(1).norm(dim=1)
        for m in self.methods:
            if m in ("prompt_free", "prompt_ball"):
                P = self.params[m]
                out[m] = {"rel_change": ((P - self.P0).flatten(1).norm(dim=1) / p0n).cpu().numpy(),
                          "token_rms_mean": P.pow(2).mean(-1).sqrt().mean(1).cpu().numpy(),
                          "token_l2_max": P.norm(dim=-1).amax(1).cpu().numpy()}
            elif m in LATENT_METHODS:
                D = self.params[m]
                out[m] = {"rel_change": (D.flatten(1).norm(dim=1) / zn).cpu().numpy()}
            elif m == "simplex":
                w = self.params[m].softmax(-1)
                P = simplex_tokens(self.pe.proj, self.params[m], self.atoms)
                out[m] = {"rel_change": ((P - self.P0).flatten(1).norm(dim=1) / p0n).cpu().numpy(),
                          "max_weight_mean": w.amax(-1).mean(1).cpu().numpy(),
                          "entropy_mean": (-(w * w.clamp_min(1e-30).log()).sum(-1)).mean(1).cpu().numpy()}
        return out


# --------------------------------------------------------------------------- universal prompt
def train_universal(models, pe, paths, args, amp, device, lpips_fn, out) -> dict:
    """Train (or load) one shared 77x1024 prompt over --univ_n ft_train faces. Returns info with 'prompt'."""
    udir = assert_writable(f"{out}/universal", paths)
    os.makedirs(udir, exist_ok=True)
    f_prompt, f_info = f"{udir}/prompt.safetensors", f"{udir}/info.json"
    if os.path.isfile(f_prompt) and os.path.isfile(f_info):
        info = json.load(open(f_info))
        if info.get("cfg") != _univ_cfg(args):
            raise ValueError(f"{udir} was trained with different settings {info.get('cfg')}; use another --out_dir")
        info["prompt"] = load_file(f_prompt)["prompt"].to(device)
        info["loaded"] = True
        return info
    d = pc.load_split(paths, "ft_train", args.univ_n, items=("lat_lq",), seed=args.seed)
    ids, lat = d["ids"], d["lat"]
    with torch.no_grad():
        U0 = pe(torch.full((1, 77), -1, dtype=torch.long, device=device))[0]
    U = U0.clone().requires_grad_(True)
    opt = torch.optim.Adam([U], lr=args.lr_prompt, betas=(0.9, 0.999))
    g = torch.Generator().manual_seed(args.seed)
    curve, t0 = [], time.time()
    for step in range(args.univ_steps):
        rows = torch.randperm(len(ids), generator=g)[:args.univ_batch]
        z = lat[rows].to(device)
        gt = pc.load_gt(paths, [ids[int(r)] for r in rows]).to(device)
        loss, lp, _ = forward_loss(models, z, U[None].expand(len(z), -1, -1), gt, lpips_fn, args.w_mse, amp)
        opt.zero_grad(set_to_none=True)
        loss.mean().backward()
        opt.step()
        if step % args.log_every == 0 or step == args.univ_steps - 1:
            curve.append({"step": step, "loss": float(loss.mean()), "lpips": float(lp.mean())})
            print(f"[universal] step {step} loss {float(loss.mean()):.4f}", flush=True)
    save_file({"prompt": U.detach().cpu().contiguous()}, f_prompt + ".tmp")
    os.replace(f_prompt + ".tmp", f_prompt)
    info = {"cfg": _univ_cfg(args), "train_ids": ids, "curve": curve, "minutes": (time.time() - t0) / 60,
            "init": "all-padding prompt (official zero_code)",
            "final_token_rms_mean": float(U.detach().pow(2).mean(-1).sqrt().mean()),
            "rel_change_from_init": float((U - U0).norm() / U0.norm())}
    atomic_write_json(f_info, info, paths)
    info["prompt"] = U.detach()
    info["loaded"] = False
    return info


def _univ_cfg(args) -> dict:
    return {"univ_n": args.univ_n, "univ_steps": args.univ_steps, "univ_batch": args.univ_batch,
            "lr_prompt": args.lr_prompt, "w_mse": args.w_mse, "dtype": args.dtype, "seed": args.seed}


# --------------------------------------------------------------------------- per-face optimisation
def run_group(models, pe, atoms, lut, z, gt, idx77, U, args, amp, metrics, lpips_fn) -> list[dict]:
    """Optimise all methods for one face group; returns one record per face."""
    Fn = z.shape[0]
    with torch.no_grad():
        P0 = pe(idx77)
        _, lp0, img0 = forward_loss(models, z, P0, gt, lpips_fn, args.w_mse, amp)
        init_eval = metrics(img0, gt)["lpips"]
        univ_eval = None
        if U is not None:
            _, _, imgu = forward_loss(models, z, U[None].expand(Fn, -1, -1), gt, lpips_fn, args.w_mse, amp)
            univ_eval = metrics(imgu, gt)["lpips"]
    methods = list(args.methods)
    grp = Group(methods, P0, z, pe, atoms, lut, idx77, args)
    # methods are run in sub-batches of --chunk methods (exact: per-sample losses are independent and the
    # gradients of every chunk are accumulated before the single optimiser step)
    chunk = args.chunk or len(methods)
    chunks = [methods[i:i + chunk] for i in range(0, len(methods), chunk)]
    curves = {m: [[] for _ in range(Fn)] for m in methods}
    first_loss, final_eval = {}, {}
    for step in range(args.steps + 1):
        final = step == args.steps          # final evaluation at the last parameters, no update
        if not final:
            grp.opt.zero_grad(set_to_none=True)
        lv, pv = {}, {}
        for ms in chunks:
            with torch.set_grad_enabled(not final):
                Z, C = grp.batch(ms)
                gt_rep = gt.repeat(len(ms), 1, 1, 1)
                loss, lp, img = forward_loss(models, Z, C, gt_rep, lpips_fn, args.w_mse, amp)
                if final:
                    fe = metrics(img, gt_rep)["lpips"]
                else:
                    loss.sum().backward()
            l_np, p_np = loss.detach().cpu().numpy(), lp.detach().cpu().numpy()
            for mi, m in enumerate(ms):
                lv[m], pv[m] = l_np[mi * Fn:(mi + 1) * Fn], p_np[mi * Fn:(mi + 1) * Fn]
                if final:
                    final_eval[m] = fe[mi * Fn:(mi + 1) * Fn]
            del loss, lp, img, Z, C
        if not final:
            grp.opt.step()
            grp.project()
        if step == 0:
            first_loss = dict(lv)
        if step % args.log_every == 0 or final:
            for m in methods:
                for f in range(Fn):
                    curves[m][f].append([step, float(lv[m][f]), float(pv[m][f])])
    stats = grp.change_stats()
    recs = []
    for f in range(Fn):
        rec = {"init": {"lpips_eval": float(init_eval[f]), "lpips_train": float(lp0[f])}, "methods": {}}
        if univ_eval is not None:
            rec["universal"] = {"lpips_eval": float(univ_eval[f]), "delta": float(init_eval[f] - univ_eval[f])}
        for m in methods:
            c = curves[m][f]
            rec["methods"][m] = {
                "init_loss": float(first_loss[m][f]), "final_loss": c[-1][1], "best_loss": min(x[1] for x in c),
                "final_lpips_eval": float(final_eval[m][f]), "delta": float(init_eval[f] - final_eval[m][f]),
                **{s: float(v[f]) for s, v in stats[m].items()}, "curve": c}
        recs.append(rec)
    del grp
    return recs


def _cfg(args) -> dict:
    return {k: getattr(args, k) for k in CFG_KEYS}


def _cfg_hash(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16]


def aggregate(recs: list[dict], methods) -> dict:
    out = {"n_faces": len(recs), "init_lpips": pc.mean_std([r["init"]["lpips_eval"] for r in recs])}
    for m in methods:
        rs = [r["methods"][m] for r in recs if m in r["methods"]]
        if not rs:
            continue
        out[m] = {k: pc.mean_std([x[k] for x in rs]) for k in rs[0] if k != "curve"}
    if all("universal" in r for r in recs) and recs:
        out["universal"] = {k: pc.mean_std([r["universal"][k] for r in recs]) for k in ("lpips_eval", "delta")}
    share = {}
    for p in PROMPT_METHODS + (("universal",) if "universal" in out else ()):
        for lat in LATENT_METHODS:
            if p not in out or lat not in out:
                continue
            dp = out[p]["delta"]["mean"]
            dl = out[lat]["delta"]["mean"]
            per = []
            for r in recs:
                a = (r["universal"]["delta"] if p == "universal" else r["methods"][p]["delta"])
                b = r["methods"][lat]["delta"]
                if b > 1e-6:
                    per.append(a / b)
            share[f"{p}/{lat}"] = {"ratio_of_means": dp / dl if dl and abs(dl) > 1e-12 else None,
                                   "per_face_median": float(np.median(per)) if per else None,
                                   "n_faces_used": len(per)}
    out["controllability_share"] = share
    if "prompt_free" in out:
        dpf = out["prompt_free"]["delta"]["mean"]
        v = {"prompt_free_delta_mean": dpf,
             "collapse (prompt_free delta < 0.01 and < latent_free delta)":
                 bool(dpf < 0.01 and ("latent_free" not in out or dpf < out["latent_free"]["delta"]["mean"])),
             "capable (prompt_free delta > 0.03)": bool(dpf > 0.03)}
        if "prompt_ball" in out:
            dpb = out["prompt_ball"]["delta"]["mean"]
            v["prompt_ball_delta_mean"] = dpb
            v["starved_by_scale (free > 0.03, ball < 0.01)"] = bool(dpf > 0.03 and dpb < 0.01)
        out["verdict"] = v
    return out


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n_faces", type=int, default=24)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--log_every", type=int, default=10)
    ap.add_argument("--methods", nargs="+", default=list(METHODS), choices=METHODS)
    ap.add_argument("--lr_prompt", type=float, default=1e-2)
    ap.add_argument("--lr_latent", type=float, default=1e-2)
    ap.add_argument("--lr_simplex", type=float, default=0.2)
    ap.add_argument("--simplex_init", type=float, default=10.0, help="initial logit of the official code")
    ap.add_argument("--rho", type=float, default=0.1, help="latent_ball budget: ||dz|| <= rho ||z||")
    ap.add_argument("--w_mse", type=float, default=0.0)
    ap.add_argument("--batch_faces", type=int, default=1, help="faces per group (batch = faces x methods)")
    ap.add_argument("--chunk", type=int, default=None,
                    help="methods per forward/backward sub-batch (default all; lower it to save GPU memory)")
    ap.add_argument("--univ_n", type=int, default=400)
    ap.add_argument("--univ_steps", type=int, default=200)
    ap.add_argument("--univ_batch", type=int, default=4)
    ap.add_argument("--no_universal", action="store_true")
    ap.add_argument("--dtype", choices=["fp32", "bf16"], default="bf16", help="autocast for UNet/VAE (dry run: fp32)")
    ap.add_argument("--grad_ckpt_vae", action="store_true", help="gradient checkpointing in the VAE decoder")
    ap.add_argument("--max_minutes", type=float, default=None, help="stop cleanly between groups after this")
    ap.add_argument("--seed", type=int, default=114)
    ap.add_argument("--out_dir", default=None, help="default {out_root}/probes/invert")
    ap.add_argument("--dry_run", action="store_true")
    add_path_args(ap)
    args = ap.parse_args(argv)
    if args.steps < 1 or args.log_every < 1:
        ap.error("--steps and --log_every must be >= 1")
    if args.dry_run:
        args.dtype = "fp32"
    args.methods = [m for m in METHODS if m in args.methods]
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    t0 = time.time()
    paths, device, amp = pc.common_setup(args)
    out = pc.out_dir(paths, args.out_dir, "invert")
    pf_dir = assert_writable(f"{out}/per_face", paths)
    os.makedirs(pf_dir, exist_ok=True)
    cfg = _cfg(args)
    cfg_hash = _cfg_hash(cfg)

    d = pc.load_split(paths, "val", args.n_faces)
    ids = d["ids"]
    models, pe, report = pc.official_models(paths, device, args.dry_run)
    pe.requires_grad_(False)
    if args.grad_ckpt_vae:
        finetune.assert_no_dropout(models.vae)
        models.vae.enable_gradient_checkpointing()
        models.vae.decoder.train()
    metrics = pc.Metrics(["lpips"], device, args.dry_run)
    lpips_fn = pc.lpips_loss_module(device, args.dry_run)
    atoms, used, lut = simplex_atoms(pe.codebook, pc.all_val_prompt77(paths).to(device))
    summary = pc.provenance(args, paths, {"cfg": cfg, "cfg_hash": cfg_hash, "metric_impl": metrics.impl,
                                          "merge_report": report, "n_simplex_codes": int(len(used)),
                                          "budget_note": __doc__.split("'Matched budget'")[1].split("Reported")[0]})
    errors = {}

    U = None
    if not args.no_universal:
        try:
            info = train_universal(models, pe, paths, args, amp, device, lpips_fn, out)
            U = info.pop("prompt")
            summary["universal_train"] = {k: v for k, v in info.items() if k != "train_ids"}
        except Exception as e:
            errors["universal"] = f"{type(e).__name__}: {e}"
            print(f"universal prompt failed: {errors['universal']}", flush=True)
            if args.dry_run:
                raise

    stopped = False
    for sl in pc.batches(len(ids), args.batch_faces):
        gids = ids[sl]
        files = [f"{pf_dir}/{i:05d}.json" for i in gids]
        done = [os.path.isfile(f) for f in files]
        for f, ok in zip(files, done):
            if ok and json.load(open(f)).get("cfg_hash") != cfg_hash:
                raise ValueError(f"{f} was written with different settings; use another --out_dir")
        if all(done):
            continue
        if args.max_minutes is not None and (time.time() - t0) / 60 > args.max_minutes:
            print(f"--max_minutes {args.max_minutes} reached; stopping before faces {gids}", flush=True)
            stopped = True
            break
        tg = time.time()
        z = d["lat"][sl].to(device)
        gt = pc.load_gt(paths, gids).to(device)
        recs = run_group(models, pe, atoms, lut, z, gt, d["idx77"][sl].to(device), U, args, amp, metrics, lpips_fn)
        for fid, f, rec in zip(gids, files, recs):
            rec.update({"id": fid, "cfg_hash": cfg_hash, "seconds_group": time.time() - tg})
            atomic_write_json(f, rec, paths)
        print(f"faces {sl.stop}/{len(ids)} ({time.time() - tg:.0f} s, total {(time.time() - t0) / 60:.1f} min)",
              flush=True)

    recs = []
    for i in ids:
        f = f"{pf_dir}/{i:05d}.json"
        if os.path.isfile(f):
            recs.append(json.load(open(f)))
    curve_rows = [{"id": r["id"], "method": m, "step": s, "loss": lo, "lpips_train": lp}
                  for r in recs for m, v in r["methods"].items() for s, lo, lp in v["curve"]]
    pc.write_csv(f"{out}/curves.csv", curve_rows, paths)
    summary.update({"ids": ids, "n_done": len(recs), "complete": len(recs) == len(ids) and not stopped,
                    "results": aggregate(recs, args.methods), "errors": errors,
                    "minutes_this_call": (time.time() - t0) / 60})
    atomic_write_json(f"{out}/summary.json", summary, paths)
    print(f"wrote {out}/summary.json ({len(recs)}/{len(ids)} faces, complete={summary['complete']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())

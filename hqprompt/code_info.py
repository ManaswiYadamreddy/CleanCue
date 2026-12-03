"""How much does each code map say about the clean face? A decoder-independent version of check C1.

C1 compared whole autoencoders: each codebook was read by its own decoder, and the LQ decoder was trained to
reproduce *degraded* faces, so part of its blur comes from the decoder, not from the codes. Feeding one
branch's codes to the other branch's decoder is not a fix either: the two codebooks are different spaces
(c2.json: no used code is shared between them).

Here every code map is read by the SAME kind of small decoder ("readout"), trained from scratch, with the same
data, steps, seed and batch order, to reconstruct the CLEAN face (downsampled to --size). Only the code map
changes, so differences measure the information about the clean face that each code map carries.

Code maps (16x16 = 256 indices per face; each branch's own input normalisation):
  lq_codes_of_lq      LQ encoder + LQ codebook on the degraded image   (what OSDFace's prompt is built from)
  hq_codes_of_lq      HQ encoder + HQ codebook on the degraded image   (clean-face codebook, test-time input)
  lq_codes_of_clean   LQ encoder + LQ codebook on the clean image
  hq_codes_of_clean   HQ encoder + HQ codebook on the clean image      (the clean-code oracle's prompt)
  no_codes            every index = 0                                   (floor: the readout learns a mean face)

Fair pairs (same input image, same readout, only the codebook differs):
  clean input:    hq_codes_of_clean - lq_codes_of_clean   (decoder-free version of C1)
  degraded input: hq_codes_of_lq    - lq_codes_of_lq
Also reported: hq_codes_of_clean - lq_codes_of_lq (oracle gap that Proposal 1 hoped to use) and each map vs
no_codes. Train faces come from ft_train, test faces are the 500 val faces. Read-only on all inputs; writes
only under {HQP_ROOT}/checks/code_info/lq_{mode}/.
"""
from __future__ import annotations

import argparse
import csv
import importlib
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from hqprompt import data, vre
from hqprompt.common import (atomic_write_json, code_fingerprint, env_info, get_device, seed_everything,
                             set_numerics)
from hqprompt.evaluate import paired_bootstrap
from hqprompt.paths import Paths, add_path_args, assert_writable, paths_from_args, weights_manifest

CONDITIONS = ("lq_codes_of_lq", "hq_codes_of_lq", "lq_codes_of_clean", "hq_codes_of_clean", "no_codes")
PAIRS = (("hq_codes_of_clean", "lq_codes_of_clean"), ("hq_codes_of_lq", "lq_codes_of_lq"),
         ("hq_codes_of_clean", "lq_codes_of_lq"),
         ("lq_codes_of_lq", "no_codes"), ("hq_codes_of_lq", "no_codes"),
         ("lq_codes_of_clean", "no_codes"), ("hq_codes_of_clean", "no_codes"))
DRY_SIZES = {"pred_train": 8, "ft_train": 6, "val": 3, "spare": 1}


# --------------------------------------------------------------------------- readout
class Readout(nn.Module):
    """Code indices (B,256) -> image (B,3,size,size) in [0,1]. Same architecture for every code map."""

    def __init__(self, n_codes: int = 1024, emb: int = 128, ch: int = 128, size: int = 128):
        super().__init__()
        n_up = int(round(np.log2(size / 16)))
        assert 16 * 2 ** n_up == size, f"--size must be 16 * 2^k, got {size}"
        self.emb = nn.Embedding(n_codes, emb)
        layers = [nn.Conv2d(emb, ch, 3, padding=1), nn.GroupNorm(8, ch), nn.SiLU()]
        c = ch
        for _ in range(n_up):
            nc = max(c // 2, 32)
            layers += [nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(c, nc, 3, padding=1),
                       nn.GroupNorm(8, nc), nn.SiLU(), nn.Conv2d(nc, nc, 3, padding=1), nn.GroupNorm(8, nc),
                       nn.SiLU()]
            c = nc
        layers += [nn.Conv2d(c, 3, 3, padding=1)]
        self.net = nn.Sequential(*layers)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        B, N = idx.shape
        w = int(round(N ** 0.5))
        z = self.emb(idx).permute(0, 2, 1).reshape(B, -1, w, w)  # raster order, as vre.decode_indices
        return torch.sigmoid(self.net(z))


# --------------------------------------------------------------------------- data
def setup_splits(paths: Paths, dry_run: bool) -> tuple[Paths, dict]:
    """Real: the existing splits.json (never created here). Dry: synthetic FFHQ in the scratch out_root."""
    import dataclasses
    if dry_run:
        root = assert_writable(f"{paths.out_root}/dry_data", paths)
        hq, lq = data.write_synthetic_ffhq(root, n=sum(DRY_SIZES.values()))
        paths = dataclasses.replace(paths, ffhq_hq=hq, ffhq_lq=lq)
        data.write_splits(paths, data.make_splits(n_total=sum(DRY_SIZES.values()), sizes=DRY_SIZES), hq, lq)
    elif not os.path.exists(paths.splits_json):
        raise SystemExit(f"{paths.splits_json} not found: run the earlier steps first")
    return paths, data.load_splits(paths.splits_json)


def load_pair(paths: Paths, ids) -> tuple[torch.Tensor, torch.Tensor]:
    hq = torch.stack([data.load_image_01(data.ffhq_hq_path(paths, i)) for i in ids])
    lq = torch.stack([data.load_image_01(data.ffhq_lq_path(paths, i)) for i in ids])
    return hq, lq


@torch.no_grad()
def collect(model: vre.VRE, paths: Paths, ids, hq_mode: str, lq_mode: str, size: int, batch_size: int,
            device) -> dict:
    """Code maps for all conditions (int64 (n,256)) and clean targets (uint8 (n,3,size,size))."""
    def lq_codes(x):
        return vre.nearest_codes(model.lq.encode_features(vre.prepare_input(x, lq_mode)), model.lq.codebook)[0]

    out = {k: [] for k in CONDITIONS if k != "no_codes"}
    out["target"] = []
    for k in range(0, len(ids), batch_size):
        hq01, lq01 = (x.to(device) for x in load_pair(paths, ids[k:k + batch_size]))
        out["lq_codes_of_lq"].append(lq_codes(lq01).cpu())
        out["hq_codes_of_lq"].append(model.hq_codes(lq01, hq_mode).cpu())
        out["lq_codes_of_clean"].append(lq_codes(hq01).cpu())
        out["hq_codes_of_clean"].append(model.hq_codes(hq01, hq_mode).cpu())
        t = F.interpolate(hq01, size=(size, size), mode="area")
        out["target"].append((t.clamp(0, 1) * 255).round().to(torch.uint8).cpu())
        print(f"  encoded {min(k + batch_size, len(ids))}/{len(ids)}", flush=True)
    res = {k: torch.cat(v) for k, v in out.items()}
    res["no_codes"] = torch.zeros_like(res["lq_codes_of_lq"])
    for k in CONDITIONS:
        assert res[k].dtype == torch.int64 and res[k].shape == (len(ids), 256), (k, res[k].shape)
    return res


# --------------------------------------------------------------------------- train / eval
def train_readout(codes: torch.Tensor, target: torch.Tensor, args, device) -> tuple[Readout, list]:
    seed_everything(args.seed)
    net = Readout(emb=args.emb, ch=args.ch, size=args.size).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)
    order = np.random.default_rng(args.seed).integers(0, len(codes), (args.steps, args.batch))  # same for all maps
    curve = []
    for step in range(args.steps):
        sel = torch.from_numpy(order[step])
        x = codes[sel].to(device)
        y = target[sel].to(device).float() / 255
        loss = F.l1_loss(net(x), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % max(1, args.steps // 20) == 0 or step == args.steps - 1:
            curve.append((step, float(loss)))
    return net, curve


@torch.no_grad()
def evaluate(net: Readout, codes: torch.Tensor, target: torch.Tensor, device, lpips, bs: int = 50) -> dict:
    net.eval()
    psnr, l1, lp, preds = [], [], [], []
    for k in range(0, len(codes), bs):
        p = net(codes[k:k + bs].to(device)).clamp(0, 1)
        y = target[k:k + bs].to(device).float() / 255
        mse = (p - y).pow(2).mean((1, 2, 3)).clamp_min(1e-10)
        psnr += (-10 * torch.log10(mse)).tolist()
        l1 += (p - y).abs().mean((1, 2, 3)).tolist()
        if lpips is not None:
            lp += lpips(p, y).flatten().tolist()
        preds.append(p.cpu())
    return {"psnr": psnr, "l1": l1, "lpips": lp or None, "pred": torch.cat(preds)}


def _lpips(device):
    try:
        pyiqa = importlib.import_module("pyiqa")
    except ImportError as e:
        return None, f"pyiqa not importable: {e}"
    return pyiqa.create_metric("lpips", device=device), None


def write_grid(target: torch.Tensor, preds: dict, path: str, paths: Paths, n: int = 6) -> None:
    cols = [target[:n].float() / 255] + [preds[k][:n] for k in CONDITIONS]
    rows = [torch.cat([c[i] for c in cols], dim=2) for i in range(min(n, len(target)))]
    img = (torch.cat(rows, dim=1).clamp(0, 1) * 255).round().byte().permute(1, 2, 0).numpy()
    rp = assert_writable(path, paths)
    os.makedirs(os.path.dirname(rp), exist_ok=True)
    Image.fromarray(img).save(rp)


# --------------------------------------------------------------------------- main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n_train", type=int, default=4000, help="faces from ft_train used to train each readout")
    ap.add_argument("--n_test", type=int, default=500, help="val faces used for the scores")
    ap.add_argument("--size", type=int, default=128, help="clean-face target resolution (16 * 2^k)")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--emb", type=int, default=128)
    ap.add_argument("--ch", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--encode_batch", type=int, default=8)
    ap.add_argument("--hq_input_mode", choices=("single", "double"), default=None,
                    help="default: recommended_hq_input_mode from checks/c1.json")
    ap.add_argument("--lq_input_mode", choices=("single", "double"), default=vre.LQ_INPUT_MODE,
                    help="default: the official OSDFace prompt path ('double'); C1 found 'single' reconstructs "
                         "slightly better for both branches")
    ap.add_argument("--dry_run", action="store_true")
    add_path_args(ap)
    args = ap.parse_args(argv)

    if args.dry_run and args.out_root is None:
        raise SystemExit("--dry_run needs an explicit --out_root (a scratch directory)")
    paths = paths_from_args(args)
    os.makedirs(assert_writable(paths.checks_dir, paths), exist_ok=True)
    device = get_device(args.dry_run)
    set_numerics(deterministic=True, tf32=False)
    paths, splits = setup_splits(paths, args.dry_run)

    if args.hq_input_mode is None:
        c1_path = f"{paths.checks_dir}/c1.json"
        if args.dry_run and not os.path.exists(c1_path):
            args.hq_input_mode = "single"
        else:
            args.hq_input_mode = json.load(open(c1_path))["recommended_hq_input_mode"]

    out_dir = assert_writable(f"{paths.checks_dir}/code_info/lq_{args.lq_input_mode}", paths)
    os.makedirs(out_dir, exist_ok=True)
    tr_all, te_all = data.split_ids(splits, "ft_train"), data.split_ids(splits, "val")
    n_tr, n_te = min(args.n_train, len(tr_all)), min(args.n_test, len(te_all))
    tr = np.sort(np.random.default_rng(0).choice(tr_all, n_tr, replace=False)).astype(int).tolist()
    te = np.sort(te_all)[:n_te].astype(int).tolist()

    if args.dry_run:
        model, weights = vre.random_vre().to(device), {}
    else:
        model, weights = vre.load_vre(paths, device=device), weights_manifest(paths)
    print(f"encoding {n_tr} train + {n_te} test faces (input modes: hq {args.hq_input_mode!r}, "
          f"lq {args.lq_input_mode!r})", flush=True)
    d_tr = collect(model, paths, tr, args.hq_input_mode, args.lq_input_mode, args.size, args.encode_batch, device)
    d_te = collect(model, paths, te, args.hq_input_mode, args.lq_input_mode, args.size, args.encode_batch, device)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    lpips, lpips_reason = _lpips(device)
    res, preds, curves = {}, {}, {}
    for cond in CONDITIONS:
        net, curves[cond] = train_readout(d_tr[cond], d_tr["target"], args, device)
        ev = evaluate(net, d_te[cond], d_te["target"], device, lpips)
        preds[cond] = ev.pop("pred")
        res[cond] = ev
        msg = f"{cond:18s} test PSNR {np.mean(ev['psnr']):.3f} dB"
        if ev["lpips"]:
            msg += f"  LPIPS {np.mean(ev['lpips']):.4f}"
        print(msg + f"  (final train L1 {curves[cond][-1][1]:.4f})", flush=True)

    metrics = ["psnr", "l1"] + (["lpips"] if lpips is not None else [])
    summary = {c: {m: float(np.mean(res[c][m])) for m in metrics} for c in CONDITIONS}
    pairs = {f"{a}__minus__{b}": {m: paired_bootstrap(res[a][m], res[b][m]) for m in metrics} for a, b in PAIRS}
    # share of the no_codes -> oracle PSNR gain that each map recovers (information relative to the oracle)
    floor, top = summary["no_codes"]["psnr"], summary["hq_codes_of_clean"]["psnr"]
    share = {c: (summary[c]["psnr"] - floor) / (top - floor) if top != floor else None for c in CONDITIONS}

    report = {"summary": summary, "pairs": pairs, "psnr_share_of_oracle_gain": share, "train_curves": curves,
              "n_train": n_tr, "n_test": n_te, "test_ids": te, "args": vars(args), "dry_run": args.dry_run,
              "lpips_available": lpips is not None, "lpips_unavailable_reason": lpips_reason,
              "code_usage": {c: int(torch.unique(d_te[c]).numel()) for c in CONDITIONS},
              "weights": weights, "env": env_info(), "code": code_fingerprint(), "splits_sha256": splits["sha256"]}
    atomic_write_json(f"{out_dir}/summary.json", report, paths)
    with open(assert_writable(f"{out_dir}/per_face.csv", paths), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id"] + [f"{c}:{m}" for c in CONDITIONS for m in metrics])
        for i, fid in enumerate(te):
            w.writerow([fid] + [f"{res[c][m][i]:.6f}" for c in CONDITIONS for m in metrics])
    write_grid(d_te["target"], preds, f"{out_dir}/grid.png", paths)

    print("\nPaired differences on test faces (mean, 95% CI):")
    for name, v in pairs.items():
        print(f"  {name:42s} " + "  ".join(f"{m} {v[m]['mean_diff']:+.4f} [{v[m]['lo']:+.4f}, {v[m]['hi']:+.4f}]"
                                           for m in metrics))
    print("PSNR share of the no_codes -> hq_codes_of_clean gain:",
          {c: None if s is None else round(s, 3) for c, s in share.items()})
    print(f"wrote {out_dir}/summary.json, per_face.csv, grid.png (columns: clean target, {', '.join(CONDITIONS)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())

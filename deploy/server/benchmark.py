"""Latency of the deployed pipeline on the reference faces (run on the deployment GPU).

    python -m deploy.server.benchmark --bundle /bundle [--n 30] [--out result.json]

Per mode: a few warm-up runs, then n timed runs cycling over the reference inputs. Reports median and p95 of
model time (codebook encoder + VAE encode + one UNet step + VAE decode [+ MUSIQ in realistic mode]) and total time
(+ face detection and paste-back when --align). One request at a time, batch 1, as the web app runs.

--breakdown K: after the timed runs, K more runs per mode with CUDA-synchronised timers around each stage
(codebook encoder, prompt, VAE encode, UNet step, VAE decode, MUSIQ). The timers are attached to this benchmark's
Restorer only (the server never has them); the extra syncs make these runs slightly slower than the p50 above.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np
import torch
from PIL import Image

from deploy.server import bundle as B

STAGES = (("codes", "_codes"), ("prompt", "pe_faithful"), ("prompt", "pe_official"), ("vae_enc", "_encode"),
          ("unet", "_step"), ("vae_dec", "_decode"), ("musiq", "musiq"))


def attach_stage_timers(r, acc: dict) -> None:
    """Wrap the Restorer's stages (instance attributes only) so each call adds its synchronised ms to acc[stage]."""
    cuda = r.device.type == "cuda"

    def wrap(stage, fn):
        def timed(*a, **k):
            if cuda:
                torch.cuda.synchronize(r.device)
            t0 = time.perf_counter()
            out = fn(*a, **k)
            if cuda:
                torch.cuda.synchronize(r.device)
            acc[stage] += (time.perf_counter() - t0) * 1000
            return out
        return timed
    for stage, attr in STAGES:
        setattr(r, attr, wrap(stage, getattr(r, attr)))


def breakdown(r, acc: dict, imgs, mode: str, k: int, align: bool) -> dict:
    """k runs of one mode; r must already have attach_stage_timers(r, acc)."""
    runs = []
    for i in range(k):
        acc.clear()
        info = r.restore(imgs[i % len(imgs)], mode, align=align).info
        runs.append({**acc, "model_ms": info["model_ms"]})
    keys = sorted({key for run in runs for key in run})
    return {f"{key}_p50": round(float(np.median([run.get(key, 0.0) for run in runs])), 1) for key in keys}


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bundle", default=os.environ.get("BUNDLE_DIR", "/bundle"))
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--align", action="store_true", help="also time face detection + paste-back")
    ap.add_argument("--out", default=None)
    ap.add_argument("--backend", choices=["pytorch", "tensorrt", "auto"], default="pytorch")
    ap.add_argument("--engine_root", default=os.environ.get("ENGINE_ROOT"))
    ap.add_argument("--trt_profile", choices=["exact", "fast"], default=None,
                    help="tensorrt: profile to run (default exact); auto: only consider this profile")
    ap.add_argument("--breakdown", type=int, default=0, help="extra runs per mode with per-stage timers")
    args = ap.parse_args(argv)
    from deploy.server.pipeline import Restorer
    r = Restorer(args.bundle, backend=args.backend, engine_root=args.engine_root, trt_profile=args.trt_profile)
    with open(os.path.join(args.bundle, B.REFERENCE_JSON)) as f:
        inputs = sorted({it["input"] for it in json.load(f)["items"]})
    imgs = [Image.open(os.path.join(args.bundle, p)).convert("RGB") for p in inputs]
    res = {"device": str(r.device), "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
           "torch": str(torch.__version__),     # plain str: the caller may not have torch installed
           "backend": args.backend, "backends": r.backends, "trt_profiles": r.trt_profiles,
           "precision": r.precisions, "n": args.n, "align": args.align, "modes": {}}
    for mode in ("faithful", "realistic"):
        for k in range(args.warmup):
            r.restore(imgs[k % len(imgs)], mode, align=args.align)
        model, total = [], []
        for k in range(args.n):
            info = r.restore(imgs[k % len(imgs)], mode, align=args.align).info
            model.append(info["model_ms"])
            total.append(info["total_ms"])
        res["modes"][mode] = {f"{name}_{q}": round(float(np.percentile(v, p)), 1)
                              for name, v in (("model_ms", model), ("total_ms", total))
                              for q, p in (("p50", 50), ("p95", 95))}
        print(mode, res["modes"][mode], flush=True)
    if args.breakdown:          # after all plain timed runs: the timers stay attached to r
        res["breakdown"] = {"n": args.breakdown}
        acc: dict = defaultdict(float)
        attach_stage_timers(r, acc)
        for mode in ("faithful", "realistic"):
            res["breakdown"][mode] = breakdown(r, acc, imgs, mode, args.breakdown, args.align)
            print("breakdown", mode, res["breakdown"][mode], flush=True)
    print(json.dumps(res, indent=2))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(res, f, indent=2)
    return res


if __name__ == "__main__":
    main()
    sys.exit(0)

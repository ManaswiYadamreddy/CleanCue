"""Deploy check: run the reference faces in the bundle through the server's pipeline and compare with the outputs the
evaluated runs saved. Not an experiment: it only confirms the deployed code + GPU reproduce the evaluated models.

    python -m deploy.server.check_reference --bundle /bundle [--device cuda]
    python -m deploy.server.check_reference --backend tensorrt --engine_root /vol/engines --write_status
        (TensorRT engines of this GPU type; --write_status records per mode whether they passed, and backend=auto
         in the server then uses TensorRT only for the modes that passed)

    python -m deploy.server.check_reference --backend tensorrt --profile fast --engine_root /vol/engines --write_status
        (the fp16 "fast" engines; gate: every face >= 35 dB (FAST_GATE_DB, never lower) and no NaN/Inf
         -> status_fast.json; backend=auto uses fast only for the modes that passed)

PASS when every face's PSNR to the saved output is >= --min_psnr (default 30 dB; different GPU and bf16 kernels give
small pixel differences, a wrong model or wrong preprocessing gives far lower values) and the output has no NaN/Inf.
Exit code 1 on any failure.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch
from PIL import Image

from deploy.server import bundle as B


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return float("inf") if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


def gate_threshold(profile: str, min_psnr: float) -> float:
    """exact: --min_psnr (default 30 dB). fast: at least FAST_GATE_DB; --min_psnr can only make it stricter."""
    if profile == "exact":
        return float(min_psnr)
    from deploy.trt import FAST_GATE_DB
    return float(max(min_psnr, FAST_GATE_DB))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bundle", default=os.environ.get("BUNDLE_DIR", "/bundle"))
    ap.add_argument("--device", default=None)
    ap.add_argument("--min_psnr", type=float, default=30.0)
    ap.add_argument("--backend", choices=["pytorch", "tensorrt"], default="pytorch")
    ap.add_argument("--engine_root", default=os.environ.get("ENGINE_ROOT"))
    ap.add_argument("--profile", choices=["exact", "fast"], default="exact",
                    help="tensorrt only: engine profile to check (fast: gate >= FAST_GATE_DB)")
    ap.add_argument("--write_status", action="store_true",
                    help="tensorrt only: write this profile's status file for this GPU type")
    args = ap.parse_args(argv)
    if args.profile != "exact" and args.backend != "tensorrt":
        raise SystemExit("--profile fast needs --backend tensorrt")
    thr = gate_threshold(args.profile, args.min_psnr)
    from deploy.server.pipeline import Restorer
    r = Restorer(args.bundle, device=args.device, verify_hashes=True, backend=args.backend,
                 engine_root=args.engine_root, trt_profile=args.profile if args.backend == "tensorrt" else None)
    with open(os.path.join(args.bundle, B.REFERENCE_JSON)) as f:
        items = json.load(f)["items"]
    rows, ok = [], True
    for it in items:
        img = Image.open(os.path.join(args.bundle, it["input"]))
        res = r.restore(img, mode=it["mode"], align=False, timestep=it["timestep"], seed=it["seed"])
        ref = np.asarray(Image.open(os.path.join(args.bundle, it["output"])).convert("RGB"))
        got = np.asarray(res.face_out)
        p = psnr(got, ref)
        mad = float(np.mean(np.abs(got.astype(np.int16) - ref.astype(np.int16))))
        finite = bool(res.info.get("finite", True))
        passed = bool(p >= thr) and finite
        ok &= passed
        rows.append((it["set"], it["stem"], p, mad, res.info["model_ms"], finite, passed))
        print(f"{it['set']:22s} {it['stem']}  PSNR {p:6.2f} dB  mean|diff| {mad:5.2f}/255  "
              f"model {res.info['model_ms']:7.1f} ms  {'' if finite else 'NaN/Inf  '}{'PASS' if passed else 'FAIL'}",
              flush=True)
    print(f"\n{'PASS' if ok else 'FAIL'}: {sum(r[-1] for r in rows)}/{len(rows)} faces at >= {thr} dB "
          f"(device {r.device}, backends {r.backends}, precision {r.precisions}, profile {r.trt_profiles})")
    if args.write_status:
        if args.backend != "tensorrt":
            raise SystemExit("--write_status needs --backend tensorrt")
        from deploy.trt.engines import write_status
        modes = {it["mode"] for it in items}
        per_mode = {}
        for m in sorted(modes):
            mrows = [row for it, row in zip(items, rows) if it["mode"] == m]
            per_mode[m] = {"passed": all(row[-1] for row in mrows), "min_psnr_db": round(min(row[2] for row in mrows), 2),
                           "threshold_db": thr, "n": len(mrows), "all_finite": all(row[5] for row in mrows),
                           "profile": args.profile, "precision": r.precisions[m],
                           "gpu": torch.cuda.get_device_name(r.device) if r.device.type == "cuda" else None}
        print("status written:", write_status(args.engine_root, per_mode, args.profile), per_mode)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

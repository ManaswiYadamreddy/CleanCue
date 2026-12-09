"""Deploy check: run the reference faces in the bundle through the server's pipeline and compare with the outputs the
evaluated runs saved. Not an experiment: it only confirms the deployed code + GPU reproduce the evaluated models.

    python -m deploy.server.check_reference --bundle /bundle [--device cuda]

PASS when every face's PSNR to the saved output is >= --min_psnr (default 30 dB; different GPU and bf16 kernels give
small pixel differences, a wrong model or wrong preprocessing gives far lower values). Exit code 1 on any failure.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
from PIL import Image

from deploy.server import bundle as B


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return float("inf") if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bundle", default=os.environ.get("BUNDLE_DIR", "/bundle"))
    ap.add_argument("--device", default=None)
    ap.add_argument("--min_psnr", type=float, default=30.0)
    args = ap.parse_args(argv)
    from deploy.server.pipeline import Restorer
    r = Restorer(args.bundle, device=args.device, verify_hashes=True)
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
        passed = p >= args.min_psnr
        ok &= passed
        rows.append((it["set"], it["stem"], p, mad, res.info["model_ms"], passed))
        print(f"{it['set']:22s} {it['stem']}  PSNR {p:6.2f} dB  mean|diff| {mad:5.2f}/255  "
              f"model {res.info['model_ms']:7.1f} ms  {'PASS' if passed else 'FAIL'}", flush=True)
    print(f"\n{'PASS' if ok else 'FAIL'}: {sum(r[-1] for r in rows)}/{len(rows)} faces at >= {args.min_psnr} dB "
          f"(device {r.device})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

"""Compare two backends/profiles on the page's example faces (evidence beyond the 9 reference faces, report only).

    python -m deploy.server.compare_profiles --bundle /bundle --engine_root /vol/engines --a exact --b fast \
        --out /vol/fast_vs_exact_L4.json

Each of --a/--b is `pytorch` or a TensorRT profile (`exact`, `fast`). The examples are 512x512 face crops
(static/examples/ffhq_*_l*.jpg, not the _thumb files), run with align=False and the defaults the site uses (timestep
rule, evaluated seed). Per mode: PSNR between the two outputs (min/mean), and whether both chose the same timestep.
Not a gate, except that a clearly broken result (NaN/Inf, or any face < BROKEN_DB) gives exit code 1.
"""
from __future__ import annotations

import argparse
import gc
import glob
import json
import os
import re
import sys

import numpy as np
from PIL import Image

from deploy.server.check_reference import psnr

BROKEN_DB = 25.0
EXAMPLES = os.path.join(os.path.dirname(__file__), "static", "examples")


def example_paths(folder: str = EXAMPLES) -> list[str]:
    return sorted(p for p in glob.glob(os.path.join(folder, "ffhq_*_l*.jpg"))
                  if re.fullmatch(r"ffhq_\d+_l\d\.jpg", os.path.basename(p)))


def run_all(r, paths) -> dict:
    """mode -> name -> (uint8 output, timestep, finite)."""
    out = {}
    for mode in ("faithful", "realistic"):
        out[mode] = {}
        for p in paths:
            res = r.restore(Image.open(p).convert("RGB"), mode, align=False)
            out[mode][os.path.basename(p)] = (np.asarray(res.face_out), res.info["timestep"],
                                              bool(res.info.get("finite", True)))
    return out


def summarize(a: dict, b: dict) -> dict:
    res = {}
    for mode in a:
        rows = {}
        for name, (ia, ta, fa) in a[mode].items():
            ib, tb, fb = b[mode][name]
            rows[name] = {"psnr_db": round(float(psnr(ia, ib)), 2), "t_a": int(ta), "t_b": int(tb),
                          "finite": bool(fa and fb)}
        vals = [v["psnr_db"] for v in rows.values()]
        fin = [v for v in vals if np.isfinite(v)]
        broken = bool((not all(v["finite"] for v in rows.values())) or min(vals) < BROKEN_DB)
        res[mode] = {"n": len(rows), "min_psnr_db": round(float(min(vals)), 2),
                     "mean_psnr_db": round(float(np.mean(fin)), 2) if fin else float("inf"),
                     "same_timestep": all(v["t_a"] == v["t_b"] for v in rows.values()),
                     "all_finite": all(v["finite"] for v in rows.values()), "broken": broken, "faces": rows}
    return res


def _restorer(spec: str, args):
    from deploy.server.pipeline import Restorer
    if spec == "pytorch":
        return Restorer(args.bundle, device=args.device, backend="pytorch")
    return Restorer(args.bundle, device=args.device, backend="tensorrt", engine_root=args.engine_root,
                    trt_profile=spec)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bundle", default=os.environ.get("BUNDLE_DIR", "/bundle"))
    ap.add_argument("--engine_root", default=os.environ.get("ENGINE_ROOT"))
    ap.add_argument("--device", default=None)
    ap.add_argument("--examples", default=EXAMPLES)
    ap.add_argument("--a", default="exact")
    ap.add_argument("--b", default="fast")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    paths = example_paths(args.examples)
    if not paths:
        raise SystemExit(f"no example faces in {args.examples}")
    outs, meta = {}, {}
    for spec in (args.a, args.b):       # one Restorer at a time (GPU memory)
        r = _restorer(spec, args)
        meta[spec] = {"backends": r.backends, "precision": r.precisions, "trt_profiles": r.trt_profiles}
        outs[spec] = run_all(r, paths)
        del r
        gc.collect()
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass
    res = {"a": args.a, "b": args.b, "meta": meta, "broken_below_db": BROKEN_DB,
           "examples": [os.path.basename(p) for p in paths], "modes": summarize(outs[args.a], outs[args.b])}
    for mode, m in res["modes"].items():
        print(f"{mode:10s} {args.b} vs {args.a}: PSNR min {m['min_psnr_db']} dB, mean {m['mean_psnr_db']} dB "
              f"(n={m['n']}), same timestep {m['same_timestep']}, finite {m['all_finite']}"
              f"{'  BROKEN' if m['broken'] else ''}", flush=True)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(res, f, indent=2)
    return 1 if any(m["broken"] for m in res["modes"].values()) else 0


if __name__ == "__main__":
    sys.exit(main())

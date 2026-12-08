"""Degradation-severity sweep inputs (CPU only): FFHQ val faces degraded at fixed severity levels.

Writes, under {out_root}/sweep/:
  hq_val/{id:05d}.png          symlinks to the 500 clean val faces (for --hq_dir and scoring)
  lq/sev0/{id:05d}.png         symlinks to the existing FFHQ LQ val faces (the training degradation)
  lq/sev{1..5}/{id:05d}.png    HQ -> Gaussian blur -> bicubic downsample -> Gaussian noise -> JPEG -> bicubic up to 512
  levels.json                  the parameters of every level

Each image uses its own RNG seed (level, id), so the sets are reproducible. Severity rises with the level.

Other face sets (`--hq_dir DIR --name NAME`): the same degradation of every image in DIR, written to
{out_root}/NAME/lq/sev{k}/{stem}.png (no hq_val / sev0 links), seed 1000*level + int(stem) for numeric stems
(as for FFHQ ids), else 1000*level + crc32(stem).
"""
from __future__ import annotations

import argparse
import io
import os
import sys
import zlib

import numpy as np
from PIL import Image, ImageFilter

from hqprompt import data
from hqprompt.common import atomic_write_json
from hqprompt.paths import add_path_args, assert_writable, paths_from_args

# sigma: blur std (px at 512); scale: downsample factor; noise: Gaussian std (0-255); jpeg: quality
LEVELS = {
    1: {"sigma": 1.0, "scale": 2, "noise": 3.0, "jpeg": 90},
    2: {"sigma": 2.0, "scale": 4, "noise": 8.0, "jpeg": 70},
    3: {"sigma": 4.0, "scale": 8, "noise": 12.0, "jpeg": 50},
    4: {"sigma": 6.0, "scale": 12, "noise": 18.0, "jpeg": 40},
    5: {"sigma": 8.0, "scale": 16, "noise": 25.0, "jpeg": 30},
}


def degrade(hq: Image.Image, p: dict, seed: int) -> Image.Image:
    rng = np.random.default_rng(seed)
    w, h = hq.size
    x = hq.convert("RGB").filter(ImageFilter.GaussianBlur(radius=p["sigma"]))
    x = x.resize((max(1, round(w / p["scale"])), max(1, round(h / p["scale"]))), Image.BICUBIC)
    a = np.asarray(x, dtype=np.float32) + rng.normal(0.0, p["noise"], size=(x.size[1], x.size[0], 3))
    x = Image.fromarray(np.clip(a, 0, 255).round().astype(np.uint8))
    buf = io.BytesIO()
    x.save(buf, format="JPEG", quality=int(p["jpeg"]))
    x = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    return x.resize((w, h), Image.BICUBIC)


def _link(src: str, dst: str) -> None:
    if os.path.lexists(dst):
        if os.path.realpath(dst) != os.path.realpath(src):
            raise FileExistsError(f"{dst} exists and does not point to {src}")
        return
    os.symlink(src, dst)


def stem_seed(stem: str, level: int) -> int:
    return 1000 * level + (int(stem) if stem.isdigit() else zlib.crc32(stem.encode()))


def degrade_dir(hq_dir: str, root: str, levels: list[int], paths) -> int:
    """Degrade every image of hq_dir at each level into {root}/lq/sev{k}/{stem}.png (skips existing files)."""
    files = data.list_images(hq_dir)
    if not files:
        raise FileNotFoundError(f"no images in {hq_dir}")
    for k in levels:
        p = LEVELS[k]
        d = assert_writable(f"{root}/lq/sev{k}", paths)
        os.makedirs(d, exist_ok=True)
        for f in files:
            stem = os.path.splitext(f)[0]
            out = f"{d}/{stem}.png"
            if os.path.isfile(out):
                continue
            img = degrade(Image.open(os.path.join(hq_dir, f)), p, seed=stem_seed(stem, k))
            tmp = out + ".tmp.png"
            img.save(tmp)
            os.replace(tmp, out)
        print(f"sev{k}: {len(files)} images {p}", flush=True)
    atomic_write_json(f"{root}/levels.json", {"levels": {str(k): LEVELS[k] for k in levels}, "hq_dir": hq_dir,
                                              "order": "blur -> bicubic down -> noise -> JPEG -> bicubic up",
                                              "seed": "1000*level + int(stem) (crc32(stem) if not numeric)",
                                              "n": len(files)}, paths)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--levels", type=int, nargs="+", default=sorted(LEVELS))
    ap.add_argument("--hq_dir", default=None, help="degrade this folder instead of the FFHQ val split (needs --name)")
    ap.add_argument("--name", default=None, help="output folder {out_root}/NAME for --hq_dir")
    add_path_args(ap)
    args = ap.parse_args(argv)
    paths = paths_from_args(args)
    if args.hq_dir or args.name:
        if not (args.hq_dir and args.name):
            ap.error("--hq_dir and --name go together")
        if args.name == "sweep":
            ap.error("--name sweep is the FFHQ val sweep; pick another name")
        return degrade_dir(args.hq_dir, assert_writable(f"{paths.out_root}/{args.name}", paths), args.levels, paths)
    root = assert_writable(f"{paths.out_root}/sweep", paths)
    ids = [int(i) for i in data.split_ids(data.load_splits(paths.splits_json), "val")]

    for sub in ["hq_val", "lq/sev0"] + [f"lq/sev{k}" for k in args.levels]:
        os.makedirs(assert_writable(f"{root}/{sub}", paths), exist_ok=True)
    for i in ids:
        hq, lq = data.ffhq_hq_path(paths, i), data.ffhq_lq_path(paths, i)
        for f in (hq, lq):
            if not os.path.isfile(f):
                raise FileNotFoundError(f)
        # check the folder, not the link: an existing link resolves to the read-only dataset
        _link(hq, os.path.join(assert_writable(f"{root}/hq_val", paths), f"{i:05d}.png"))
        _link(lq, os.path.join(assert_writable(f"{root}/lq/sev0", paths), f"{i:05d}.png"))
    for k in args.levels:
        p = LEVELS[k]
        for n, i in enumerate(ids):
            out = assert_writable(f"{root}/lq/sev{k}/{i:05d}.png", paths)
            if os.path.isfile(out):
                continue
            img = degrade(Image.open(data.ffhq_hq_path(paths, i)), p, seed=1000 * k + i)
            tmp = out + ".tmp.png"
            img.save(tmp)
            os.replace(tmp, out)
        print(f"sev{k}: {len(ids)} images {p}", flush=True)
    atomic_write_json(f"{root}/levels.json", {"levels": {str(k): LEVELS[k] for k in args.levels},
                                              "sev0": "existing FFHQ LQ val faces (training degradation)",
                                              "order": "blur -> bicubic down -> noise -> JPEG -> bicubic up",
                                              "seed": "1000*level + id", "n": len(ids)}, paths)
    return 0


if __name__ == "__main__":
    sys.exit(main())

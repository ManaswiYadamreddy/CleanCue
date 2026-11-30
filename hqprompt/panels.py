"""Side-by-side image panels for val restorations (CPU only, no models).

Each panel row is one val face: HQ (ground truth) | LQ (input) | one tile per --col | optional |A-B| diff maps.
Tiles of columns that have an eval dir are captioned with that image's metrics from `per_image.csv`.

Faces are chosen three ways, each written as its own PNG(s) under {out_root}/panels/{name}/:
  random_pNN.png      --n_random faces, fixed seed (an unbiased look)
  best_<m>_pNN.png    the --n_extreme faces where column --a beats column --b most on metric m
  worst_<m>_pNN.png   the --n_extreme faces where --a is worst vs --b (shown so the panel is not cherry-picked)
plus index.json with the names and metric values of every face shown.

Example:
  python -m hqprompt.panels --name p2 \
    --col "Official=$HQP_ROOT/outputs/official/ffhq_val_normal" \
    --col "Row2 base=$HQP_ROOT/runs/lq_l3d0_s0/outputs/step_10000/lq/val:$HQP_ROOT/eval/row2" \
    --col "Row6 L=0.3=$HQP_ROOT/runs/lq_l3d0.3_s0/outputs/step_10000/lq/val:$HQP_ROOT/eval/row6_l3d0.3" \
    --select_by deg --a "Row6 L=0.3" --b "Row2 base" --diff "Row6 L=0.3,Row2 base"
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from hqprompt import data
from hqprompt.common import atomic_write_json
from hqprompt.evaluate import DIRECTION, _image_dir, read_per_image
from hqprompt.paths import Paths, add_path_args, assert_writable, paths_from_args

CAPTION_METRICS = ("lpips", "deg", "lmd", "musiq")
DIFF_GAIN = 8.0   # |A-B| in [0,1] is multiplied by this before display (differences are small)


def parse_col(spec: str) -> tuple[str, str, str | None]:
    """'Label=IMG_DIR' or 'Label=IMG_DIR:EVAL_DIR' -> (label, img_dir, eval_dir|None)."""
    if "=" not in spec:
        raise ValueError(f"--col {spec!r}: expected LABEL=IMG_DIR[:EVAL_DIR]")
    label, rest = spec.rsplit("=", 1)
    img_dir, _, eval_dir = rest.partition(":")
    if not label or not img_dir:
        raise ValueError(f"--col {spec!r}: empty label or dir")
    return label, img_dir, (eval_dir or None)


def _index(d: str) -> dict[str, str]:
    d = _image_dir(d)
    if not os.path.isdir(d):
        raise FileNotFoundError(d)
    return {data.norm_stem(f): os.path.join(d, f) for f in data.list_images(d)}


def _font(size: int):
    try:
        return ImageFont.load_default(size=size)   # Pillow >= 10.1 (scalable)
    except TypeError:
        return ImageFont.load_default()


def _tile(path: str, size: int) -> Image.Image:
    return Image.open(path).convert("RGB").resize((size, size), Image.BICUBIC)


def _diff_tile(pa: str, pb: str, size: int) -> Image.Image:
    a = np.asarray(Image.open(pa).convert("RGB"), dtype=np.float32) / 255
    b = np.asarray(Image.open(pb).convert("RGB"), dtype=np.float32) / 255
    if a.shape != b.shape:
        raise ValueError(f"diff: shapes differ for {pa} and {pb}")
    d = np.clip(np.abs(a - b).mean(axis=2) * DIFF_GAIN, 0, 1)
    return Image.fromarray((d * 255).round().astype(np.uint8)).convert("RGB").resize((size, size), Image.BICUBIC)


def _caption(m: dict | None) -> str:
    if not m:
        return ""
    return "  ".join(f"{k} {m[k]:.3f}" if k == "lpips" else f"{k} {m[k]:.2f}"
                     for k in CAPTION_METRICS if k in m and np.isfinite(m[k]))


def render(rows: list[dict], headers: list[str], tile: int, title: str) -> Image.Image:
    """rows: [{'name': str, 'tiles': [Image], 'captions': [str]}]."""
    fh, fc = _font(max(12, tile // 14)), _font(max(10, tile // 20))
    head_h, cap_h, name_w, pad = tile // 6 + 8, tile // 9 + 4, tile // 3, 4
    W = name_w + len(headers) * (tile + pad)
    H = head_h + 24 + len(rows) * (tile + cap_h + pad)
    img = Image.new("RGB", (W, H), "white")
    dr = ImageDraw.Draw(img)
    dr.text((pad, pad), title, fill="black", font=fh)
    for j, h in enumerate(headers):
        dr.text((name_w + j * (tile + pad) + pad, 24 + pad), h, fill="black", font=fh)
    y = head_h + 24
    for r in rows:
        dr.text((pad, y + tile // 2), r["name"], fill="black", font=fc)
        for j, (t, c) in enumerate(zip(r["tiles"], r["captions"])):
            x = name_w + j * (tile + pad)
            img.paste(t, (x, y))
            if c:
                dr.text((x + 2, y + tile + 2), c, fill="black", font=fc)
        y += tile + cap_h + pad
    return img


def build(args, paths: Paths) -> dict:
    cols = [parse_col(c) for c in args.col]
    labels = [c[0] for c in cols]
    if len(set(labels)) != len(labels):
        raise ValueError(f"duplicate column labels: {labels}")
    idx = {lab: _index(d) for lab, d, _ in cols}
    evals = {lab: read_per_image(e) for lab, _, e in cols if e}

    splits = data.load_splits(paths.splits_json)
    val_ids = [int(i) for i in data.split_ids(splits, "val")]
    hq = {f"{i:05d}": data.ffhq_hq_path(paths, i) for i in val_ids}
    lq = {f"{i:05d}": data.ffhq_lq_path(paths, i) for i in val_ids}
    names = sorted(set(hq).intersection(*[set(v) for v in idx.values()]))
    if not names:
        raise ValueError("no val face is present in every column")
    missing = {lab: len(set(hq) - set(v)) for lab, v in idx.items() if set(hq) - set(v)}
    if missing:
        raise ValueError(f"columns are missing val faces: {missing}")

    diffs = []
    for spec in args.diff or []:
        a, _, b = spec.partition(",")
        if a not in idx or b not in idx:
            raise ValueError(f"--diff {spec!r}: both labels must be --col labels {labels}")
        diffs.append((a, b))

    groups: list[tuple[str, list[str]]] = []
    rng = np.random.default_rng(args.seed)
    groups.append(("random", sorted(rng.choice(names, size=min(args.n_random, len(names)), replace=False).tolist())))
    if args.select_by:
        m = args.select_by
        if args.a not in evals or args.b not in evals:
            raise ValueError("--select_by needs --a and --b to be columns that have an EVAL_DIR")
        d = {n: DIRECTION[m] * (evals[args.a][n][m] - evals[args.b][n][m]) for n in names
             if np.isfinite(evals[args.a][n].get(m, np.nan)) and np.isfinite(evals[args.b][n].get(m, np.nan))}
        order = sorted(d, key=d.get, reverse=True)     # positive = a better than b
        groups.append((f"best_{m}", order[:args.n_extreme]))
        groups.append((f"worst_{m}", order[::-1][:args.n_extreme]))

    out_dir = f"{paths.out_root}/panels/{args.name}"
    assert_writable(out_dir, paths)
    os.makedirs(out_dir, exist_ok=True)
    headers = ["HQ (GT)", "LQ (input)"] + labels + [f"|{a}-{b}|x{DIFF_GAIN:g}" for a, b in diffs]
    index = {"name": args.name, "columns": {lab: {"images": d, "eval": e} for lab, d, e in cols},
             "diff_gain": DIFF_GAIN, "groups": {}, "files": []}
    for gname, gnames in groups:
        index["groups"][gname] = {n: {lab: evals[lab][n] for lab in evals} for n in gnames}
        for p in range(0, len(gnames), args.per_page):
            rows = []
            for n in gnames[p:p + args.per_page]:
                tiles = [_tile(hq[n], args.tile), _tile(lq[n], args.tile)] + [_tile(idx[lab][n], args.tile) for lab in labels]
                caps = ["", ""] + [_caption(evals.get(lab, {}).get(n)) for lab in labels]
                for a, b in diffs:
                    tiles.append(_diff_tile(idx[a][n], idx[b][n], args.tile))
                    caps.append("")
                rows.append({"name": n, "tiles": tiles, "captions": caps})
            title = f"{args.name}: {gname}" + (f" ({args.a} vs {args.b})" if gname != "random" else "")
            f = f"{out_dir}/{gname}_p{p // args.per_page + 1:02d}.png"
            render(rows, headers, args.tile, title).save(assert_writable(f, paths))
            index["files"].append(f)
    atomic_write_json(f"{out_dir}/index.json", index, paths)
    return index


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="output folder: {out_root}/panels/NAME")
    ap.add_argument("--col", action="append", required=True, metavar="LABEL=IMG_DIR[:EVAL_DIR]")
    ap.add_argument("--diff", action="append", metavar="LABEL_A,LABEL_B", help="add an |A-B| map column")
    ap.add_argument("--select_by", choices=sorted(DIRECTION), default=None)
    ap.add_argument("--a", default=None)
    ap.add_argument("--b", default=None)
    ap.add_argument("--n_random", type=int, default=12)
    ap.add_argument("--n_extreme", type=int, default=6)
    ap.add_argument("--per_page", type=int, default=6)
    ap.add_argument("--tile", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    add_path_args(ap)
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    index = build(args, paths_from_args(args))
    print("\n".join(index["files"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

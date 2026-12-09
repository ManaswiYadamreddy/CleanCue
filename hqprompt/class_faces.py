"""Our own photos (classmates, professor): FFHQ-style alignment and figure grids.

  align   raw photos (any size, one face each) -> 512x512 PNGs cropped like FFHQ (68 FAN landmarks, the FFHQ
          recipe: eyes/mouth quad). Fails loudly when no face is found. Needs face_alignment (GPU or CPU).
  grid    one PNG: a row per face, a column per --col "Label=IMG_DIR[:EVAL_DIR]". With an eval dir, each tile is
          captioned with that image's metrics from per_image.csv (--caption). CPU only.

Everything else (degradation, restoration, scoring) uses the existing modules; see jobs/class_faces.sh.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from hqprompt import data
from hqprompt.common import atomic_write_json
from hqprompt.paths import add_path_args, assert_writable, paths_from_args

RAW_EXT = (".png", ".jpg", ".jpeg")
DETECT_MAX_SIDE = 1600      # landmarks are found on a copy no larger than this (phone photos are 4032 px)


# --------------------------------------------------------------------------- alignment
def ffhq_quad(lm: np.ndarray) -> np.ndarray:
    """The FFHQ crop quad (4x2: top-left, bottom-left, bottom-right, top-right) from 68 landmarks."""
    lm = np.asarray(lm, dtype=np.float64)
    if lm.shape != (68, 2):
        raise ValueError(f"expected (68, 2) landmarks, got {lm.shape}")
    eye_left, eye_right = lm[36:42].mean(0), lm[42:48].mean(0)
    eye_avg, eye_to_eye = (eye_left + eye_right) * 0.5, eye_right - eye_left
    mouth_avg = (lm[48] + lm[54]) * 0.5
    eye_to_mouth = mouth_avg - eye_avg
    x = eye_to_eye - np.flipud(eye_to_mouth) * [-1, 1]
    x /= np.hypot(*x)
    x *= max(np.hypot(*eye_to_eye) * 2.0, np.hypot(*eye_to_mouth) * 1.8)
    y = np.flipud(x) * [-1, 1]
    c = eye_avg + eye_to_mouth * 0.1
    return np.stack([c - x - y, c - x + y, c + x + y, c + x - y])


def crop_quad(img: Image.Image, quad: np.ndarray, size: int = 512) -> Image.Image:
    """Warp the quad to a size x size image. Parts of the quad outside the photo are filled by reflection."""
    quad = np.asarray(quad, dtype=np.float64)
    w, h = img.size
    pad = int(np.ceil(max(0.0, -quad.min(), quad[:, 0].max() - w, quad[:, 1].max() - h))) + 2
    pad = min(pad, min(w, h) - 1)          # np.pad(reflect) cannot pad more than the image size
    arr = np.pad(np.asarray(img.convert("RGB")), ((pad, pad), (pad, pad), (0, 0)), mode="reflect")
    big = Image.fromarray(arr)
    side = float(np.hypot(*(quad[1] - quad[0])))
    work = max(size, min(4 * size, int(2 ** np.ceil(np.log2(max(side, 1.0))))))   # warp near the source scale
    out = big.transform((work, work), Image.QUAD, tuple((quad + pad + 0.5).flatten()), Image.BILINEAR)
    return out.resize((size, size), Image.LANCZOS) if work != size else out


def largest_face(lms) -> np.ndarray | None:
    if lms is None or len(lms) == 0:
        return None
    areas = [np.ptp(lm[:, 0]) * np.ptp(lm[:, 1]) for lm in lms]
    return np.asarray(lms[int(np.argmax(areas))], dtype=np.float64)[:, :2]


def align_image(img: Image.Image, detect, size: int = 512) -> Image.Image:
    """detect(uint8 HxWx3) -> list of (68,2) arrays or None."""
    img = ImageOps.exif_transpose(img).convert("RGB")
    s = min(1.0, DETECT_MAX_SIDE / max(img.size))
    small = img.resize((round(img.width * s), round(img.height * s)), Image.LANCZOS) if s < 1 else img
    lm = largest_face(detect(np.asarray(small)))
    if lm is None:
        raise RuntimeError("no face found")
    return crop_quad(img, ffhq_quad(lm / s), size)


def cmd_align(args) -> int:
    paths = paths_from_args(args)
    raw = args.raw_dir or f"{paths.out_root}/class_faces/raw"
    out = assert_writable(args.out_dir or f"{paths.out_root}/class_faces/hq", paths)
    files = sorted(f for f in os.listdir(raw) if f.lower().endswith(RAW_EXT))
    if not files:
        raise FileNotFoundError(f"no {RAW_EXT} images in {raw}")
    stems = [os.path.splitext(f)[0] for f in files]
    if len(set(stems)) != len(stems):
        raise ValueError(f"two raw photos share a name: {files}")
    import face_alignment
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    fa = face_alignment.FaceAlignment(face_alignment.LandmarksType.TWO_D, device=dev, flip_input=False,
                                      compile=False)   # torch.compile fails with the SCC g++
    os.makedirs(out, exist_ok=True)
    for f, stem in zip(files, stems):
        try:
            face = align_image(Image.open(os.path.join(raw, f)), fa.get_landmarks_from_image, args.size)
        except RuntimeError as e:
            raise RuntimeError(f"{f}: {e}") from e
        tmp = f"{out}/{stem}.tmp.png"
        face.save(tmp)
        os.replace(tmp, f"{out}/{stem}.png")
        print(f"aligned {f} -> {out}/{stem}.png", flush=True)
    atomic_write_json(f"{out}/align.json", {"raw_dir": raw, "files": files, "size": args.size,
                                            "recipe": "FFHQ quad from 68 FAN landmarks, reflect padding"}, paths)
    return 0


# --------------------------------------------------------------------------- grids
CAPTION_FMT = {"lpips": "LPIPS {:.3f}", "dists": "DISTS {:.3f}", "deg": "Deg {:.1f}°", "musiq": "MUSIQ {:.1f}",
               "id3d": "id3d {:.3f}", "clipiqa": "CLIPIQA {:.2f}"}


def parse_col(spec: str) -> tuple[str, str, str | None]:
    """'Label=IMG_DIR' or 'Label=IMG_DIR:EVAL_DIR' -> (label, img_dir, eval_dir|None)."""
    if "=" not in spec:
        raise ValueError(f"--col {spec!r}: expected LABEL=IMG_DIR[:EVAL_DIR]")
    label, rest = spec.rsplit("=", 1)   # labels may contain "=" ("t = 399"); paths do not
    img_dir, _, eval_dir = rest.partition(":")
    if not label or not img_dir:
        raise ValueError(f"--col {spec!r}: empty label or dir")
    return label, img_dir, (eval_dir or None)


def _images(d: str) -> dict[str, str]:
    sub = os.path.join(d, "images")
    d = sub if os.path.isdir(sub) else d
    if not os.path.isdir(d):
        raise FileNotFoundError(d)
    return {data.norm_stem(f): os.path.join(d, f) for f in data.list_images(d)}


def _font(size: int):
    try:
        return ImageFont.load_default(size=size)   # Pillow >= 10.1 (scalable)
    except TypeError:
        return ImageFont.load_default()


def build_grid(cols: list[tuple[str, str, str | None]], names: list[str] | None, caption: list[str],
               tile: int = 256, row_labels: bool = False) -> tuple[Image.Image, dict]:
    from hqprompt.evaluate import read_per_image
    idx = [_images(d) for _, d, _ in cols]
    met = [read_per_image(e) if e else None for _, _, e in cols]
    if names is None:
        names = sorted(idx[0])
    for (label, d, _), ix in zip(cols, idx):
        missing = [n for n in names if n not in ix]
        if missing:
            raise FileNotFoundError(f"column {label!r} ({d}) lacks images for {missing}")
    for (label, _, e), m in zip(cols, met):
        if m is not None:
            missing = [n for n in names if n not in m]
            if missing:
                raise KeyError(f"column {label!r}: {e}/per_image.csv lacks rows for {missing}")
    gap, head, cap_h = 6, 30, (22 * len(caption) if any(m is not None for m in met) else 0)
    left = 110 if row_labels else 0
    f_head, f_cap = _font(18), _font(16)
    W = left + len(cols) * tile + (len(cols) + 1) * gap
    H = head + len(names) * (tile + cap_h + gap) + gap
    canvas = Image.new("RGB", (W, H), "white")
    dr = ImageDraw.Draw(canvas)
    shown = {}
    for c, (label, _, _) in enumerate(cols):
        x = left + gap + c * (tile + gap)
        dr.text((x + tile / 2, head / 2), label, fill="black", font=f_head, anchor="mm")
    for r, n in enumerate(names):
        y = head + r * (tile + cap_h + gap)
        if row_labels:
            dr.text((left / 2, y + tile / 2), n, fill="black", font=f_cap, anchor="mm")
        shown[n] = {}
        for c, (label, _, _) in enumerate(cols):
            x = left + gap + c * (tile + gap)
            with Image.open(idx[c][n]) as im:
                canvas.paste(im.convert("RGB").resize((tile, tile), Image.LANCZOS), (x, y))
            if met[c] is not None:
                vals = {k: met[c][n][k] for k in caption if k in met[c][n]}
                shown[n][label] = vals
                for i, (k, v) in enumerate(vals.items()):
                    dr.text((x + tile / 2, y + tile + 11 + 22 * i), CAPTION_FMT.get(k, k + " {:.3f}").format(v),
                            fill=(60, 60, 60), font=f_cap, anchor="mm")
    return canvas, shown


def cmd_grid(args) -> int:
    paths = paths_from_args(args)
    out = assert_writable(args.out, paths)
    img, shown = build_grid([parse_col(c) for c in args.col], args.names, args.caption, args.tile, args.row_labels)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = out + ".tmp.png"
    img.save(tmp)
    os.replace(tmp, out)
    atomic_write_json(os.path.splitext(out)[0] + ".json", {"cols": args.col, "caption": args.caption,
                                                            "faces": shown}, paths)
    print(f"wrote {out} ({img.size[0]}x{img.size[1]})")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("align")
    a.add_argument("--raw_dir", default=None, help="default {out_root}/class_faces/raw")
    a.add_argument("--out_dir", default=None, help="default {out_root}/class_faces/hq")
    a.add_argument("--size", type=int, default=512)
    add_path_args(a)
    g = sub.add_parser("grid")
    g.add_argument("--out", required=True, help="PNG path (inside the write area)")
    g.add_argument("--col", action="append", required=True, metavar="LABEL=IMG_DIR[:EVAL_DIR]")
    g.add_argument("--names", nargs="+", default=None, help="faces (rows), in order; default: all of the first column")
    g.add_argument("--caption", nargs="*", default=["deg"], help="metrics shown under tiles that have an eval dir")
    g.add_argument("--tile", type=int, default=256)
    g.add_argument("--row_labels", action="store_true", help="write the face name left of each row")
    add_path_args(g)
    args = ap.parse_args(argv)
    return cmd_align(args) if args.cmd == "align" else cmd_grid(args)


if __name__ == "__main__":
    sys.exit(main())

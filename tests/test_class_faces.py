"""class_faces: FFHQ-style alignment maths and the figure grid (no face detector, no GPU)."""
import json
import os

import numpy as np
import pytest
from PIL import Image

from hqprompt import class_faces as cf


def _landmarks(cx=300.0, cy=260.0, eye=60.0, mouth=70.0):
    lm = np.zeros((68, 2))
    lm[36:42] = [cx - eye / 2, cy]
    lm[42:48] = [cx + eye / 2, cy]
    lm[48] = [cx - 25, cy + mouth]
    lm[54] = [cx + 25, cy + mouth]
    return lm


def test_ffhq_quad_is_an_upright_square_around_the_face():
    q = cf.ffhq_quad(_landmarks())
    side = np.hypot(*(q[1] - q[0]))
    assert np.allclose([np.hypot(*(q[(i + 1) % 4] - q[i])) for i in range(4)], side)
    assert np.allclose(q.mean(0), [300.0, 260.0 + 7.0])            # centre = eye midpoint + 0.1 * eye-to-mouth
    assert np.isclose(side, 2 * max(60.0 * 2.0, 70.0 * 1.8))
    assert q[0][0] < q[3][0] and q[0][1] < q[1][1]                  # TL, BL, BR, TR
    with pytest.raises(ValueError):
        cf.ffhq_quad(np.zeros((5, 2)))


def test_align_image_crops_and_fails_without_a_face():
    rng = np.random.default_rng(0)
    img = Image.fromarray(rng.integers(0, 255, (480, 640, 3), dtype=np.uint8))
    out = cf.align_image(img, lambda a: [_landmarks()], size=128)   # quad reaches past the border: reflect pad
    assert out.size == (128, 128)
    two = cf.align_image(img, lambda a: [_landmarks(eye=10, mouth=10), _landmarks()], size=128)
    assert np.array_equal(np.asarray(two), np.asarray(out))         # the largest face wins
    with pytest.raises(RuntimeError):
        cf.align_image(img, lambda a: None)


def test_grid_captions_and_missing_images(hqp_root):
    root = hqp_root.out_root
    for d, shade in (("a", 50), ("b", 200)):
        os.makedirs(f"{root}/{d}/images")
        for n in ("x", "y"):
            Image.new("RGB", (64, 64), (shade,) * 3).save(f"{root}/{d}/images/{n}.png")
    os.makedirs(f"{root}/ev")
    with open(f"{root}/ev/per_image.csv", "w") as f:
        f.write("name,deg,musiq\nx,12.5,70\ny,20.25,60\n")
    out = f"{root}/figs/g.png"
    assert cf.main(["grid", "--out", out, "--col", f"A={root}/a", "--col", f"B={root}/b:{root}/ev",
                    "--caption", "deg", "--tile", "64", "--out_root", root]) == 0
    assert Image.open(out).size[0] > 2 * 64
    info = json.load(open(f"{root}/figs/g.json"))
    assert info["faces"]["x"]["B"] == {"deg": 12.5} and "A" not in info["faces"]["x"]
    os.remove(f"{root}/b/images/y.png")
    with pytest.raises(FileNotFoundError):
        cf.main(["grid", "--out", out, "--col", f"A={root}/a", "--col", f"B={root}/b", "--out_root", root])


def test_parse_col_label_may_contain_equals():
    assert cf.parse_col("t = 399 (OSDFace)=/a/b:/c/d") == ("t = 399 (OSDFace)", "/a/b", "/c/d")
    assert cf.parse_col("Original photo=/a/b") == ("Original photo", "/a/b", None)
    with pytest.raises(ValueError):
        cf.parse_col("no dir")

import json
import os

import numpy as np
import pytest
from PIL import Image

from hqprompt import data, panels
from hqprompt.paths import get_paths


def _setup(tmp_path, n=16, n_val=6):
    hq_dir, lq_dir = data.write_synthetic_ffhq(str(tmp_path / "ffhq"), n=n)
    out = tmp_path / "out"
    p = get_paths(out_root=str(out), ffhq_hq=hq_dir, ffhq_lq=lq_dir)
    sp = data.make_splits(n, sizes={"pred_train": n - n_val - 2, "ft_train": 1, "val": n_val, "spare": 1})
    data.write_splits(p, sp, hq_dir, lq_dir)
    val = [f"{i:05d}" for i in sp["splits"]["val"]]
    cols = {}
    for k, lab in enumerate(["A", "B"]):
        d = out / "imgs" / lab / "images"
        e = out / "eval" / lab
        d.mkdir(parents=True)
        e.mkdir(parents=True)
        rows = ["name,lpips,dists,deg,lmd,musiq,lmd_fail"]
        for j, n_ in enumerate(val):
            Image.open(f"{hq_dir}/{n_}.png").convert("RGB").save(d / f"{n_}.png")
            deg = 30.0 + j if lab == "A" else 30.0 + 2 * j      # A beats B more for larger j
            rows.append(f"{n_},0.2,0.1,{deg},3.0,70.0,")
        (e / "per_image.csv").write_text("\n".join(rows) + "\n")
        cols[lab] = (str(d.parent), str(e))
    return p, val, cols


def test_panels_writes_groups_and_index(tmp_path):
    p, val, cols = _setup(tmp_path)
    args = panels.parse_args(["--name", "t", "--out_root", p.out_root, "--ffhq_hq", p.ffhq_hq, "--ffhq_lq", p.ffhq_lq,
                              "--col", f"A={cols['A'][0]}:{cols['A'][1]}", "--col", f"B={cols['B'][0]}:{cols['B'][1]}",
                              "--diff", "A,B", "--select_by", "deg", "--a", "A", "--b", "B",
                              "--n_random", "4", "--n_extreme", "2", "--per_page", "3", "--tile", "64"])
    idx = panels.build(args, p)
    names = [os.path.basename(f) for f in idx["files"]]
    assert names == ["random_p01.png", "random_p02.png", "best_deg_p01.png", "worst_deg_p01.png"]
    # best = largest (B - A) on deg = last val face; worst = first
    assert list(idx["groups"]["best_deg"])[0] == val[-1]
    assert list(idx["groups"]["worst_deg"])[0] == val[0]
    im = Image.open(idx["files"][0])
    assert im.width >= 5 * 64    # HQ, LQ, A, B, diff
    assert json.load(open(f"{p.out_root}/panels/t/index.json"))["name"] == "t"


def test_panels_rejects_missing_faces(tmp_path):
    p, val, cols = _setup(tmp_path)
    os.remove(os.path.join(cols["B"][0], "images", f"{val[0]}.png"))
    args = panels.parse_args(["--name", "t", "--out_root", p.out_root, "--ffhq_hq", p.ffhq_hq, "--ffhq_lq", p.ffhq_lq,
                              "--col", f"A={cols['A'][0]}", "--col", f"B={cols['B'][0]}"])
    with pytest.raises(ValueError, match="missing val faces"):
        panels.build(args, p)


def test_parse_col():
    assert panels.parse_col("Row 6 L=0.3=/x/y:/e") == ("Row 6 L=0.3", "/x/y", "/e")
    assert panels.parse_col("Off=/x") == ("Off", "/x", None)
    with pytest.raises(ValueError):
        panels.parse_col("nodir")

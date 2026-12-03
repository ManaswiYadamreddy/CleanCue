import csv
import json
import os

import pytest
import torch

from hqprompt import code_info


def test_readout_shapes():
    net = code_info.Readout(size=64, ch=64)
    out = net(torch.randint(0, 1024, (2, 256)))
    assert out.shape == (2, 3, 64, 64) and float(out.min()) >= 0 and float(out.max()) <= 1
    with pytest.raises(AssertionError):
        code_info.Readout(size=100)


def test_dry_run_writes_everything(hqp_root):
    rc = code_info.main(["--dry_run", "--out_root", hqp_root.out_root, "--steps", "3", "--batch", "2",
                         "--size", "32", "--ch", "32", "--emb", "16", "--encode_batch", "2"])
    assert rc == 0
    d = f"{hqp_root.checks_dir}/code_info/lq_double"
    for f in ("summary.json", "per_face.csv", "grid.png"):
        assert os.path.exists(f"{d}/{f}"), f
    s = json.load(open(f"{d}/summary.json"))
    assert set(s["summary"]) == set(code_info.CONDITIONS)
    assert s["n_train"] == code_info.DRY_SIZES["ft_train"] and s["n_test"] == code_info.DRY_SIZES["val"]
    assert "hq_codes_of_clean__minus__lq_codes_of_clean" in s["pairs"]
    assert s["psnr_share_of_oracle_gain"]["no_codes"] in (0.0, None)
    assert s["code_usage"]["no_codes"] == 1
    rows = list(csv.reader(open(f"{d}/per_face.csv")))
    assert len(rows) == 1 + code_info.DRY_SIZES["val"]


def test_same_batch_order_for_every_map(hqp_root):
    """Every readout must see identical training batches, so only the code map differs."""
    import argparse
    args = argparse.Namespace(seed=0, emb=8, ch=32, size=32, lr=1e-3, steps=2, batch=2)
    codes = torch.randint(0, 1024, (5, 256))
    target = torch.randint(0, 255, (5, 3, 32, 32), dtype=torch.uint8)
    _, c1 = code_info.train_readout(codes, target, args, torch.device("cpu"))
    _, c2 = code_info.train_readout(codes, target, args, torch.device("cpu"))
    assert c1 == c2  # same seed + same order -> identical curves


def test_dry_run_needs_explicit_out_root():
    with pytest.raises(SystemExit):
        code_info.main(["--dry_run"])

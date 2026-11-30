import json
import os

import numpy as np
import pytest
import torch
from PIL import Image
from safetensors.torch import save_file

from hqprompt import data, degrade, lora_interp, overnight_report
from hqprompt.paths import get_paths


def test_degrade_deterministic_and_monotone(tmp_path):
    rng = np.random.default_rng(0)
    hq = Image.fromarray((rng.random((128, 128, 3)) * 255).astype(np.uint8)).filter(
        __import__("PIL.ImageFilter", fromlist=["x"]).GaussianBlur(2))
    a = np.asarray(degrade.degrade(hq, degrade.LEVELS[3], seed=7), dtype=np.float32)
    b = np.asarray(degrade.degrade(hq, degrade.LEVELS[3], seed=7), dtype=np.float32)
    assert a.shape == (128, 128, 3) and np.array_equal(a, b)
    ref = np.asarray(hq, dtype=np.float32)
    errs = [np.abs(np.asarray(degrade.degrade(hq, degrade.LEVELS[k], seed=1), dtype=np.float32) - ref).mean()
            for k in sorted(degrade.LEVELS)]
    assert errs[0] < errs[-1]


def test_degrade_main_writes_sets(tmp_path):
    n = 12
    hq_dir, lq_dir = data.write_synthetic_ffhq(str(tmp_path / "ffhq"), n=n)
    out = tmp_path / "out"
    p = get_paths(out_root=str(out), ffhq_hq=hq_dir, ffhq_lq=lq_dir)
    sp = data.make_splits(n, sizes={"pred_train": 6, "ft_train": 2, "val": 3, "spare": 1})
    data.write_splits(p, sp, hq_dir, lq_dir)
    args = ["--out_root", str(out), "--ffhq_hq", hq_dir, "--ffhq_lq", lq_dir, "--levels", "1", "5"]
    assert degrade.main(args) == 0
    assert degrade.main(args) == 0          # rerun is a no-op
    val = [f"{i:05d}.png" for i in sp["splits"]["val"]]
    for sub in ("hq_val", "lq/sev0", "lq/sev1", "lq/sev5"):
        assert sorted(os.listdir(out / "sweep" / sub)) == sorted(val)
    assert json.load(open(out / "sweep" / "levels.json"))["n"] == 3


def _peft_linear(rank, alpha, seed):
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(0)
    base = torch.nn.Sequential(torch.nn.Linear(8, 6))
    m = get_peft_model(base, LoraConfig(r=rank, lora_alpha=alpha, target_modules=["0"], init_lora_weights=True))
    torch.manual_seed(seed)
    with torch.no_grad():
        for n, p_ in m.named_parameters():
            if "lora_" in n:
                p_.normal_()
    return m


def test_interp_is_exact_on_peft_module():
    pytest.importorskip("peft")
    from peft.utils import get_peft_model_state_dict, set_peft_model_state_dict
    ma, mb = _peft_linear(4, 4, 1), _peft_linear(4, 4, 2)
    ta = {f"lora.{k}": v for k, v in get_peft_model_state_dict(ma).items()}
    tb = {f"lora.{k}": v for k, v in get_peft_model_state_dict(mb).items()}
    ta["prompt.pos"], tb["prompt.pos"] = torch.zeros(3), torch.ones(3)
    x = torch.randn(5, 8)
    base_out = ma.base_model.model[0].base_layer(x)
    ya, yb = ma(x) - base_out, mb(x) - base_out
    for alpha in (0.0, 0.3, 1.0, 1.5):
        t = lora_interp.interp_tensors(ta, tb, alpha)
        assert torch.allclose(t["prompt.pos"], torch.full((3,), alpha))
        mi = _peft_linear(8, 8, 3)       # doubled rank and alpha: same scaling
        set_peft_model_state_dict(mi, {k[5:]: v for k, v in t.items() if k.startswith("lora.")})
        got = mi(x) - mi.base_model.model[0].base_layer(x)
        assert torch.allclose(got, (1 - alpha) * ya + alpha * yb, atol=1e-5)


def test_interp_main_writes_runs(tmp_path):
    out = tmp_path / "out"
    p = get_paths(out_root=str(out))
    cfg = {"args": {"prompt": "lq", "lora_rank": 2, "lora_alpha": 2, "amp": "bf16", "dry_run": False},
           "code": {"_all": "x"}}
    for name, seed in (("a", 0), ("b", 1)):
        d = tmp_path / name / "ckpt" / "step_010000"
        d.mkdir(parents=True)
        g = torch.Generator().manual_seed(seed)
        save_file({"lora.m.lora_A.weight": torch.randn(2, 5, generator=g),
                   "lora.m.lora_B.weight": torch.randn(4, 2, generator=g),
                   "prompt.pos": torch.randn(3, generator=g)}, str(d / "trainable.safetensors"))
        json.dump(cfg, open(tmp_path / name / "config.json", "w"))
    assert lora_interp.main(["--run_a", str(tmp_path / "a"), "--run_b", str(tmp_path / "b"), "--name", "ip",
                             "--alphas", "0", "0.5", "--out_root", str(out)]) == 0
    c = json.load(open(f"{p.runs_dir}/ip_a0.5/config.json"))
    assert c["args"]["lora_rank"] == 4 and c["args"]["lora_alpha"] == 4 and c["interp"]["alpha"] == 0.5
    assert os.path.isfile(f"{p.runs_dir}/ip_a0/ckpt/step_010000/trainable.safetensors")


def test_report_handles_missing_results(tmp_path):
    out = tmp_path / "out"
    os.makedirs(out / "eval", exist_ok=True)
    assert overnight_report.main(["--out_root", str(out)]) == 0
    assert "Severity sweep" in open(out / "eval" / "overnight_report" / "report.md").read()

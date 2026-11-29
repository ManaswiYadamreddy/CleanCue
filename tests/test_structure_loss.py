"""Proposal 2: D3DFR structure loss (CPU, no real weights)."""
import os

import numpy as np
import pytest
import torch

from hqprompt import structure_loss as S
from hqprompt.paths import get_paths


def _imgs(seed=0, b=2):
    g = torch.Generator().manual_seed(seed)
    low = torch.rand(b, 3, 16, 16, generator=g)
    return torch.nn.functional.interpolate(low, size=(512, 512), mode="bilinear", align_corners=False)


def test_coeff_layout():
    assert S.N_COEFFS == 257
    assert S.COEFF_SLICES["id"] == slice(0, 80) and S.COEFF_SLICES["exp"] == slice(80, 144)


def test_ffhq512_crop_and_matches_pil():
    from PIL import Image
    cp = S.FFHQ512_CROP
    assert (cp.resize_h, cp.resize_w, cp.left, cp.up, cp.size) == (258, 258, 17, 36, 224)
    x = _imgs(1, 1)
    a = (x[0].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
    ref = Image.fromarray(a).resize((cp.resize_w, cp.resize_h), Image.BICUBIC).crop(
        (cp.left, cp.up, cp.left + cp.size, cp.up + cp.size))   # D3DFR resize_n_crop_img (PIL pads with 0)
    ref = torch.from_numpy(np.asarray(ref).copy()).permute(2, 0, 1).float() / 255
    out = S.apply_crop(torch.from_numpy(a.copy()).permute(2, 0, 1).float()[None] / 255, cp)[0]
    assert out.shape == (3, 224, 224)
    assert float((out - ref).abs().mean()) < 2e-3 and float((out - ref).abs().max()) < 2e-2
    # shifting the landmarks right by 20 px moves the crop window right by ~20*scale px
    sh = S.crop_params(S.FFHQ512_LM5 + [20, 0], 512, 512)
    assert sh.resize_w == cp.resize_w and abs((sh.left - cp.left) - 20 * cp.resize_w / 512) <= 1
    with pytest.raises(ValueError):
        S.apply_crop(torch.zeros(1, 3, 256, 256), cp)


def test_lm_helpers_consistent():
    lm68 = np.arange(68 * 3, dtype=np.float32).reshape(68, 3)
    assert np.allclose(S.lm3d_5p_from_68(lm68)[:, :2], S.lm5_from_68(lm68[:, :2]))


def test_identical_is_zero_and_grad_only_to_output():
    sl = S.StructureLoss(S.tiny_regressor(0))
    gt = _imgs(0).requires_grad_(True)
    assert float(sl(gt.detach(), gt.detach())) == pytest.approx(0.0, abs=1e-6)
    out = _imgs(1).requires_grad_(True)
    loss = sl(out, gt)
    assert loss.item() > 1e-4 and set(sl.last) == {"structure_id", "structure_exp"}
    loss.backward()
    assert out.grad is not None and out.grad.abs().sum() > 0
    assert gt.grad is None                                     # GT branch is no_grad
    assert all(p.grad is None and not p.requires_grad for p in sl.regressor.parameters())


def test_frozen_and_eval_mode_survive_train_and_steps():
    sl = S.StructureLoss(S.tiny_regressor(0))
    before = {k: v.clone() for k, v in sl.regressor.state_dict().items()}
    sl.train()
    assert not sl.regressor.training and not any(m.training for m in sl.regressor.modules())
    out = _imgs(1).requires_grad_(True)
    opt = torch.optim.SGD([out], lr=10.0)
    for _ in range(3):
        opt.zero_grad()
        sl(out, _imgs(0)).backward()
        opt.step()
    after = sl.regressor.state_dict()   # BatchNorm running stats too
    assert all(torch.equal(before[k], after[k]) for k in before)


def test_autocast_does_not_change_dtype_or_value():
    sl = S.StructureLoss(S.tiny_regressor(0))
    a, b = _imgs(1), _imgs(0)
    ref = sl(a, b)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        amp = sl(a.bfloat16(), b)
    assert amp.dtype == torch.float32
    assert float(amp) == pytest.approx(float(sl(a.bfloat16().float(), b)), abs=1e-6)
    assert torch.isfinite(ref)


def test_jaw_warp_raises_loss():
    sl = S.StructureLoss(S.tiny_regressor(0))
    gt = _imgs(0)
    assert torch.equal(S.jaw_warp(gt, 0.0), gt) or torch.allclose(S.jaw_warp(gt, 0.0), gt, atol=1e-5)
    assert float(sl(S.jaw_warp(gt, 0.16), gt)) > float(sl(gt, gt)) + 1e-6


def test_missing_checkpoint_message(tmp_path):
    p = get_paths(out_root=str(tmp_path / "out"), d3dfr_dir=str(tmp_path / "d3dfr"))
    with pytest.raises(FileNotFoundError) as e:
        S.load_regressor(p)
    msg = str(e.value)
    assert p.d3dfr_ckpt in msg and "prefetch_d3dfr.sh" in msg and "HQP_D3DFR_DIR" in msg


def test_d3dfr_dir_default_and_env(tmp_path, monkeypatch):
    monkeypatch.delenv("HQP_D3DFR_DIR", raising=False)
    monkeypatch.setenv("HQP_ROOT", str(tmp_path))
    monkeypatch.delenv("HQP_MODEL_CACHE", raising=False)
    assert get_paths().d3dfr_dir == str(tmp_path / "model_cache" / "d3dfr")
    monkeypatch.setenv("HQP_MODEL_CACHE", str(tmp_path / "mc"))
    assert get_paths().d3dfr_ckpt == str(tmp_path / "mc" / "d3dfr" / "epoch_20.pth")
    monkeypatch.setenv("HQP_D3DFR_DIR", str(tmp_path / "x"))
    assert get_paths().d3dfr_dir == str(tmp_path / "x")


def test_load_regressor_strict(tmp_path):
    pytest.importorskip("torchvision")
    p = get_paths(out_root=str(tmp_path / "out"), d3dfr_dir=str(tmp_path / "d3dfr"))
    os.makedirs(p.d3dfr_dir)
    ref = S.resnet50_regressor()
    sd = ref.state_dict()
    assert len(sd) == 332    # same count as the released epoch_20.pth 'net_recon'
    torch.save({"net_recon": sd, "epoch": 20}, p.d3dfr_ckpt)
    m = S.load_regressor(p)
    assert not m.training and not any(q.requires_grad for q in m.parameters())
    assert torch.equal(m.final_layers[1].weight, sd["final_layers.1.weight"])
    torch.save({"net_recon": {k: v for k, v in sd.items() if not k.startswith("final_layers.6")}}, p.d3dfr_ckpt)
    with pytest.raises(RuntimeError):
        S.load_regressor(p)
    torch.save({"state_dict": sd}, p.d3dfr_ckpt)
    with pytest.raises(KeyError, match="net_recon"):
        S.load_regressor(p)


def test_check_cli_dry_run(hqp_root):
    pytest.importorskip("diffusers")
    rc = S.main(["--check", "--dry_run", "--n", "4", "--timing_iters", "1", "--out_root", hqp_root.out_root])
    import json
    res = json.load(open(f"{hqp_root.checks_dir}/d3dfr_check.json"))
    assert rc == 0 and res["passed"] and res["identical"]["pass"]
    assert os.path.exists(res["crops_png"])

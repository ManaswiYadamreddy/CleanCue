"""Deployment code on tiny random models (CPU, no real weights): the bundle writer + the server's pipeline must give
exactly what the evaluation code (hqprompt) gives, and the web app must handle good and bad requests."""
from __future__ import annotations

import io
import json
import os
import zlib

import numpy as np
import pytest
import torch
from PIL import Image
from safetensors.torch import save_file

from deploy import export_bundle as EX
from deploy.server import bundle as B
from deploy.server import faces
from hqprompt import finetune, osdface, prompt as prompt_lib, vre
from hqprompt.class_faces import crop_quad

R = 4  # tiny LoRA rank


def _scheduler_dir(root):
    from diffusers import DDIMScheduler
    d = os.path.join(root, "sched_src")
    DDIMScheduler(num_train_timesteps=1000, beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear",
                  prediction_type="epsilon", clip_sample=False).save_pretrained(d)
    return d


def _trainable(root, base_unet, codebook, ec):
    """Random row-6-like weights: LoRA on the tiny UNet + lq prompt projection/positions."""
    import copy
    from peft import LoraConfig
    from peft.utils import get_peft_model_state_dict
    u = copy.deepcopy(base_unet)
    u.add_adapter(LoraConfig(r=R, lora_alpha=R, lora_dropout=0.0, init_lora_weights=True,
                             target_modules=EX.LORA_TARGETS))
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for n, p in u.named_parameters():
            if "lora_" in n:
                p.copy_(torch.randn(p.shape, generator=g) * 0.05)
    pe = prompt_lib.PromptEncoder("lq", codebook, ec, trainable=True)
    with torch.no_grad():
        pe.pos.copy_(torch.randn(pe.pos.shape, generator=g) * 0.02)
        pe.proj.conv1.weight.add_(torch.randn(pe.proj.conv1.weight.shape, generator=g) * 0.01)
    tensors = {f"lora.{k}": v.contiguous() for k, v in get_peft_model_state_dict(u).items()}
    tensors.update({f"prompt.{k}": v.contiguous() for k, v in pe.trainable_state_dict().items()})
    ck = os.path.join(root, "ckpt")
    os.makedirs(ck)
    save_file(tensors, os.path.join(ck, "trainable.safetensors"))
    with open(os.path.join(ck, "state.json"), "w") as f:
        json.dump({"step": 10000}, f)
    return ck


RULE = {"edges": [50.0], "t_per_bin": [399, 299], "objective": "lpips", "guard": 0.5, "t_fixed": 399}


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    root = str(tmp_path_factory.mktemp("bundle"))
    m = osdface.tiny_models(seed=0)
    v = vre.random_vre(seed=0)
    codebook = v.lq.codebook.detach().float().clone()
    ec = prompt_lib.random_embedding_change_sd(0)
    ck = _trainable(root, m.unet, codebook, ec)
    run_cfg = {"args": {"prompt": "lq", "lora_rank": R, "lora_alpha": R, "amp": "bf16", "run_name": "tiny",
                        "lambda_3d": 0.3, "w_anchor": 1.0, "seed": 0}, "cache_settings": {"t": 399}}
    tmp = os.path.join(root, "out.tmp")
    EX.write_core(tmp, m.unet, m.vae, _scheduler_dir(root), v.lq, vre.VREConfig(ch=32), ec,
                  os.path.join(ck, "trainable.safetensors"), EX.faithful_config(run_cfg, 10000), RULE)
    for rel in [B.MUSIQ_WEIGHTS] + [f"{B.TORCH_HOME}/hub/checkpoints/{n}" for n in B.FAN_FILES]:
        os.makedirs(os.path.dirname(os.path.join(tmp, rel)), exist_ok=True)
        open(os.path.join(tmp, rel), "wb").write(b"stub")
    os.makedirs(os.path.join(tmp, "reference"), exist_ok=True)
    with open(os.path.join(tmp, B.REFERENCE_JSON), "w") as f:
        json.dump({"items": []}, f)
    out = os.path.join(root, "bundle")
    EX.finish(tmp, out, {"test": True}, overwrite=False)
    return {"root": root, "bundle": out, "models": m, "vre": v, "codebook": codebook, "ec": ec, "ckpt": ck,
            "run_cfg": run_cfg}


def _restorer(tiny, musiq=60.0, detect=None):
    from deploy.server.pipeline import Restorer
    return Restorer(tiny["bundle"], device="cpu", musiq_fn=lambda x: musiq, detect_fn=detect or (lambda a: None),
                    verify_hashes=True)


def _face(seed=0, size=512):
    g = np.random.default_rng(seed)
    small = g.integers(0, 256, (16, 16, 3), dtype=np.uint8)
    return Image.fromarray(small).resize((size, size), Image.BILINEAR)


def _x01(img):
    return torch.from_numpy(np.asarray(img, dtype=np.uint8).copy()).permute(2, 0, 1).float()[None] / 255.0


def test_faithful_matches_evaluation_code(tiny):
    """Same numbers as hqprompt/infer.py --input_dir: unmerged peft LoRA, lq prompt, VAE mean, t=399."""
    import copy
    r = _restorer(tiny)
    img = _face(1)
    got, info = r.run_faithful(_x01(img))
    assert info["timestep"] == 399
    unet = copy.deepcopy(tiny["models"].unet)
    finetune.add_lora(unet, R, R, dry_run=True)
    pe = prompt_lib.PromptEncoder("lq", tiny["codebook"], tiny["ec"], trainable=True)
    finetune.load_trainable(tiny["ckpt"], unet, pe)
    with torch.no_grad():
        x = _x01(img)
        lat = osdface.vae_encode(tiny["models"].vae, x * 2 - 1, "mean")
        idx = tiny["vre"].lq_codes(x)[0]
        x0 = osdface.one_step(unet, lat, pe(idx), tiny["models"].alphas_cumprod, t=399)
        want = osdface.vae_decode(tiny["models"].vae, x0, clamp=True) * 0.5 + 0.5
    assert torch.allclose(got, want, atol=1e-5), float((got - want).abs().max())


def test_realistic_matches_official_code_and_disables_lora(tiny):
    """Same numbers as hqprompt/infer_official.py: base UNet (no adapter), 77-code prompt, VAE sample, fp32."""
    r = _restorer(tiny)
    img = _face(2)
    seed = 114 + zlib.crc32(b"00001")
    got, info = r.run_realistic(_x01(img), timestep=299, seed=seed)
    m = tiny["models"]
    pe = prompt_lib.PromptEncoder("official", tiny["codebook"], tiny["ec"])
    with torch.no_grad():
        x = _x01(img)
        idx77 = tiny["vre"].lq_official_prompt(x)
        z = osdface.vae_encode(m.vae, x * 2 - 1, "sample", generator=torch.Generator("cpu").manual_seed(seed))
        x0 = osdface.one_step(m.unet, z, pe(idx77), m.alphas_cumprod, t=299)
        want = osdface.vae_decode(m.vae, x0, clamp=True) * 0.5 + 0.5
    assert torch.allclose(got, want, atol=1e-5), float((got - want).abs().max())
    # and the adapter is back on afterwards: faithful output unchanged by a realistic call in between
    a, _ = r.run_faithful(_x01(img))
    r.run_realistic(_x01(img), timestep=399)
    b, _ = r.run_faithful(_x01(img))
    assert torch.equal(a, b)
    assert not torch.allclose(a, got, atol=1e-3)     # the two modes really differ


def test_rule_matches_transfer_t():
    from deploy.server.pipeline import choose_t
    from hqprompt.transfer_t import choose_t as ref
    for f in [0.0, 13.0, 49.99, 50.0, 50.01, 80.0]:
        assert choose_t(RULE, f) == int(ref(RULE, [f])[0])
    assert choose_t(RULE, 70.0) == 299 and choose_t(RULE, 20.0) == 399


def test_restore_uses_rule_and_records_it(tiny):
    hi = _restorer(tiny, musiq=70.0).restore(_face(3), "realistic", align=False)
    lo = _restorer(tiny, musiq=20.0).restore(_face(3), "realistic", align=False)
    assert (hi.info["timestep"], lo.info["timestep"]) == (299, 399)
    assert hi.info["input_musiq"] == 70.0 and hi.face_out.size == (512, 512) and hi.photo_out is None


def test_restore_rejects_bad_input(tiny):
    r = _restorer(tiny)
    with pytest.raises(ValueError):
        r.restore(_face(0).resize((512, 400)), "faithful", align=False)
    with pytest.raises(ValueError):
        r.restore(_face(0), "nope", align=False)
    with pytest.raises(ValueError):
        r.restore(_face(0), "faithful", align=False, timestep=299)
    with pytest.raises(faces.NoFaceError):
        r.restore(_face(0), "faithful", align=True)


def test_paste_back_inverts_crop():
    g = np.random.default_rng(0)
    photo = Image.fromarray(g.integers(0, 256, (24, 32, 3), dtype=np.uint8)).resize((960, 720), Image.BICUBIC)
    c, half, ang = np.array([500.0, 340.0]), 180.0, np.deg2rad(12)
    x = np.array([np.cos(ang), np.sin(ang)]) * half
    y = np.flipud(x) * [-1, 1]
    quad = np.stack([c - x - y, c - x + y, c + x + y, c + x - y])
    face = crop_quad(photo, quad, 512)
    back = np.asarray(faces.paste_back(photo, face, quad), dtype=np.float64)
    orig = np.asarray(photo, dtype=np.float64)
    inner = (slice(300, 380), slice(460, 540))          # well inside the face, away from the feathered edge
    assert np.abs(back[inner] - orig[inner]).mean() < 2.0
    assert np.array_equal(back[:20, :20], orig[:20, :20])   # outside the face: untouched


def test_manifest_detects_changes(tiny, tmp_path):
    import shutil
    d = str(tmp_path / "b")
    shutil.copytree(tiny["bundle"], d)
    assert B.verify_manifest(d) == []
    with open(os.path.join(d, B.RULE), "a") as f:
        f.write(" ")
    assert any("rule.json" in p for p in B.verify_manifest(d))
    os.remove(os.path.join(d, B.VQ_CONFIG))
    assert any("missing" in p for p in B.verify_manifest(d, check_hash=False))


def test_check_reference_passes_on_own_outputs(tiny, tmp_path):
    import shutil
    from deploy.server import check_reference
    from deploy.server import pipeline
    d = str(tmp_path / "b")
    shutil.copytree(tiny["bundle"], d)
    r = pipeline.Restorer(d, device="cpu", musiq_fn=lambda x: 0.0, detect_fn=lambda a: None)
    items = []
    for mode, t, seed in (("faithful", None, None), ("realistic", 299, 123)):
        img = _face(5)
        os.makedirs(os.path.join(d, "reference/inputs"), exist_ok=True)
        os.makedirs(os.path.join(d, "reference/outputs"), exist_ok=True)
        img.save(os.path.join(d, f"reference/inputs/{mode}.png"))
        r.restore(img, mode, align=False, timestep=t, seed=seed).face_out.save(
            os.path.join(d, f"reference/outputs/{mode}.png"))
        items.append({"set": mode, "mode": mode, "timestep": t, "seed": seed, "stem": "x",
                      "input": f"reference/inputs/{mode}.png", "output": f"reference/outputs/{mode}.png"})
    with open(os.path.join(d, B.REFERENCE_JSON), "w") as f:
        json.dump({"items": items}, f)
    B.write_manifest(d, {})
    orig = pipeline.Restorer.__init__

    def init(self, bundle_dir, device=None, **kw):     # the real MUSIQ/FAN weights are stubs in the tiny bundle
        orig(self, bundle_dir, device="cpu", musiq_fn=lambda x: 0.0, detect_fn=lambda a: None)
    pipeline.Restorer.__init__ = init
    try:
        assert check_reference.main(["--bundle", d]) == 0
        img = np.asarray(Image.open(os.path.join(d, "reference/outputs/faithful.png"))).copy()
        img[:, :256] = 255 - img[:, :256]
        Image.fromarray(img).save(os.path.join(d, "reference/outputs/faithful.png"))
        B.write_manifest(d, {})
        assert check_reference.main(["--bundle", d]) == 1
    finally:
        pipeline.Restorer.__init__ = orig


def test_web_app(tiny):
    from fastapi.testclient import TestClient
    from deploy.server import app as A

    def detect(arr):          # a fake face in the middle of the photo: 68 landmarks laid out like a face
        h, w = arr.shape[:2]
        lm = np.zeros((68, 2))
        lm[36:42] = [w * 0.40, h * 0.42]
        lm[42:48] = [w * 0.60, h * 0.42]
        lm[48] = [w * 0.43, h * 0.62]
        lm[54] = [w * 0.57, h * 0.62]
        lm[:, 0] += np.linspace(-1, 1, 68)       # non-zero spread for largest_face's area
        lm[:, 1] += np.linspace(-1, 1, 68)
        return [lm]

    A.state.clear()
    A.state["restorer"] = _restorer(tiny, musiq=70.0, detect=detect)

    def png(img):
        b = io.BytesIO()
        img.save(b, format="PNG")
        return b.getvalue()

    with TestClient(A.app) as c:
        assert c.get("/health").json()["status"] == "ok"
        assert "Faithful face restoration" in c.get("/").text
        r = c.post("/api/restore", files={"file": ("f.png", png(_face(7)), "image/png")},
                   data={"mode": "faithful", "align": "false"})
        assert r.status_code == 200, r.text
        j = r.json()
        assert j["face_out"].startswith("data:image/png;base64,") and j["photo_out"] is None
        assert j["info"]["timestep"] == 399
        photo = _face(8).resize((800, 600))
        r = c.post("/api/restore", files={"file": ("p.jpg", png(photo), "image/png")},
                   data={"mode": "realistic", "align": "true"})
        assert r.status_code == 200, r.text
        assert r.json()["photo_out"] is not None and r.json()["info"]["timestep"] == 299
        r = c.post("/api/restore.png", files={"file": ("f.png", png(_face(7)), "image/png")},
                   data={"mode": "faithful", "align": "false"})
        assert r.status_code == 200 and r.headers["content-type"] == "image/png"
        assert Image.open(io.BytesIO(r.content)).size == (512, 512)
        assert c.post("/api/restore", files={"file": ("x.png", b"not an image", "image/png")}).status_code == 400
        r = c.post("/api/restore", files={"file": ("f.png", png(photo), "image/png")},
                   data={"mode": "faithful", "align": "false"})
        assert r.status_code == 400                          # not square, no alignment
        A.state["restorer"]._detect_fn = lambda a: None
        r = c.post("/api/restore", files={"file": ("f.png", png(photo), "image/png")}, data={"align": "true"})
        assert r.status_code == 422
    A.state.clear()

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


def test_limits_per_visitor_and_per_day():
    from deploy.server.app import Limits
    lim = Limits(per_min=2, per_day=3)
    assert lim.check("a") is None and lim.check("a") is None
    assert "per minute" in lim.check("a")          # third request from the same visitor within a minute
    assert lim.check("b") is None                  # another visitor is fine ...
    assert "daily limit" in lim.check("c")         # ... until the day's total is used up


def test_web_app_while_loading_and_rate_limited(tiny, monkeypatch):
    import threading
    from fastapi.testclient import TestClient
    from deploy.server import app as A
    gate = threading.Event()

    def slow_build():
        gate.wait(10)
        return _restorer(tiny)
    monkeypatch.setattr(A, "build_restorer", slow_build)
    monkeypatch.setattr(A, "RATE_PER_MIN", 1)
    A.state.clear()
    b = io.BytesIO()
    _face(9).save(b, format="PNG")
    with TestClient(A.app) as c:
        assert c.get("/").status_code == 200                       # the page is served at once
        assert c.get("/health").json()["status"] == "loading"
        r = c.post("/api/restore", files={"file": ("f.png", b.getvalue(), "image/png")}, data={"align": "false"})
        assert r.status_code == 503
        gate.set()
        for _ in range(100):
            if c.get("/health").status_code == 200:
                break
            import time
            time.sleep(0.1)
        assert c.get("/health").json()["status"] == "ok"
        ok = c.post("/api/restore", files={"file": ("f.png", b.getvalue(), "image/png")}, data={"align": "false"})
        assert ok.status_code == 200, ok.text
        again = c.post("/api/restore", files={"file": ("f.png", b.getvalue(), "image/png")}, data={"align": "false"})
        assert again.status_code == 429
    A.state.clear()


def test_loadtest_token_bypasses_only_rate_limits(tiny, monkeypatch):
    import asyncio
    from fastapi.testclient import TestClient
    from deploy.server import app as A
    monkeypatch.setattr(A, "RATE_PER_MIN", 1)
    monkeypatch.setattr(A, "DAILY_LIMIT", 2)
    b = io.BytesIO()
    _face(10).save(b, format="PNG")
    data = b.getvalue()

    def post(c, token=None):
        h = {"X-Loadtest-Token": token} if token is not None else {}
        return c.post("/api/restore.png", files={"file": ("f.png", data, "image/png")}, data={"align": "false"},
                      headers=h).status_code

    # no token configured on the server: the header is ignored, limits apply as before
    monkeypatch.delenv("LOADTEST_TOKEN", raising=False)
    A.state.clear()
    A.state["restorer"] = _restorer(tiny)
    with TestClient(A.app) as c:
        assert post(c, "anything") == 200
        assert post(c, "anything") == 429
        assert post(c, "") == 429
    # token configured: a wrong or missing token is limited, the right one is not (per minute and per day)
    monkeypatch.setenv("LOADTEST_TOKEN", "s3cret-token")
    A.state.clear()
    A.state["restorer"] = _restorer(tiny)
    with TestClient(A.app) as c:
        assert post(c) == 200
        assert post(c) == 429
        assert post(c, "wrong") == 429
        assert post(c, "s3cret-token-x") == 429
        for _ in range(4):                                  # beyond 1/min and 2/day
            assert post(c, "s3cret-token") == 200
        # the queue limit still applies with the token
        A.state["slots"] = asyncio.Semaphore(0)             # locked() -> True: queue full
        assert post(c, "s3cret-token") == 503
        A.state["slots"] = asyncio.Semaphore(A.MAX_WAITING + 1)
        # and so does the upload size limit
        monkeypatch.setattr(A, "MAX_UPLOAD_MB", len(data) / 2e6)
        assert post(c, "s3cret-token") == 413
    A.state.clear()


def test_page_server_points_at_gpu_api_and_api_allows_it(tiny):
    from fastapi.testclient import TestClient
    from deploy.server import app as A
    from deploy.server.page import make_app
    html = TestClient(make_app("https://gpu.example/")).get("/").text
    assert 'const API = "https://gpu.example";' in html and "__API_BASE__" not in html
    A.state.clear()
    A.state["restorer"] = _restorer(tiny)
    with TestClient(A.app) as c:
        assert 'const API = "";' in c.get("/").text          # the GPU app serving the page itself
        r = c.get("/health", headers={"Origin": "https://page.example"})
        assert r.headers.get("access-control-allow-origin") in ("*", "https://page.example")
        pre = c.options("/api/restore", headers={"Origin": "https://page.example",
                                                 "Access-Control-Request-Method": "POST"})
        assert pre.status_code == 200
    A.state.clear()


# --------------------------------------------------------------------------- ONNX / TensorRT (CPU parts only)
def test_onnx_exports_match_pytorch(tiny, tmp_path, monkeypatch):
    """Tiny UNet/VAE export -> ONNX Runtime (CPU) output equals PyTorch; the merged faithful UNet equals the
    adapter UNet. The tiny UNet takes the same input shapes as the real one (64x64 latent, 1024-d tokens)."""
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from deploy.trt import export_onnx as X
    r = _restorer(tiny)
    root = str(tmp_path / "onnx")
    infos = {n: X.export_one(m, n, root, r.device) for n, m in (
        ("vae_enc", X.VAEEncWrap(r.vae).eval()), ("vae_dec", X.VAEDecWrap(r.vae).eval()))}
    merged, n = X.merged_faithful_unet(r.unet)
    assert n > 0
    feeds = X._inputs("unet_faithful", r.device, seed=3)
    with torch.no_grad():
        r.unet.enable_adapters()
        a = r.unet(*feeds.values(), return_dict=False)[0]
        b = merged(*feeds.values(), return_dict=False)[0]
    assert torch.allclose(a, b, atol=1e-5, rtol=1e-4)
    infos["unet_faithful"] = X.export_one(X.UNetWrap(merged), "unet_faithful", root, r.device)
    for name, info in infos.items():
        assert info["passed"] and info["ort_cpu_max_rel_diff"] < 1e-4, (name, info)
        assert os.path.isfile(os.path.join(root, info["onnx"]))
    # the VAE encoder export gives exactly the moments AutoencoderKL.encode uses
    from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution
    x = torch.rand(1, 3, 512, 512) * 2 - 1
    with torch.no_grad():
        want = r.vae.encode(x).latent_dist.mean
        got = DiagonalGaussianDistribution(X.VAEEncWrap(r.vae)(x)).mean
    assert torch.equal(want, got)


def test_backend_selection_without_gpu(tiny):
    r = _restorer(tiny)
    assert r.backends == {"faithful": "pytorch", "realistic": "pytorch"}
    from deploy.server.pipeline import Restorer
    auto = Restorer(tiny["bundle"], device="cpu", musiq_fn=lambda x: 0.0, detect_fn=lambda a: None,
                    backend="auto", engine_root="/nonexistent")
    assert auto.backends == {"faithful": "pytorch", "realistic": "pytorch"}   # auto falls back quietly
    with pytest.raises(Exception):
        Restorer(tiny["bundle"], device="cpu", backend="tensorrt", engine_root="/nonexistent")
    with pytest.raises(ValueError):
        Restorer(tiny["bundle"], device="cpu", backend="nope")


def test_example_images_are_served():
    from fastapi.testclient import TestClient
    from deploy.server.page import make_app
    c = TestClient(make_app("https://gpu.example"))
    html = c.get("/").text
    import re
    block = re.search(r"const EXAMPLES = (\[.*?\]);", html, re.S).group(1)
    ids = [f"{i}_l{lv}" for i, lv in re.findall(r'\["(\d+)", (\d)\]', block)]
    assert len(ids) == 10 and len({i.split("_")[0] for i in ids}) == 10
    for i in ids:
        for suffix in ("", "_thumb"):
            r = c.get(f"/examples/ffhq_{i}{suffix}.jpg")
            assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg", (i, suffix)
    big = Image.open(io.BytesIO(c.get(f"/examples/ffhq_{ids[0]}.jpg").content))
    assert big.size == (512, 512)


# --------------------------------------------------------------------------- fast (fp16) TensorRT profile
def test_trt_profiles_and_auto_selection():
    from deploy.trt import (ENGINES, FAST_GATE_DB, MODE_ENGINES, PRECISION, PROFILES, STATUS_FILES,
                            profile_engines, profiles_using, select_profiles)
    assert PROFILES["exact"] is MODE_ENGINES                      # exact profile = the evaluated precisions
    assert PRECISION == {"exact": {"faithful": "bf16", "realistic": "fp32"},
                         "fast": {"faithful": "fp16", "realistic": "fp16"}}
    assert all(ENGINES[e][1] == "fp16" for e in profile_engines("fast"))
    assert not set(profile_engines("fast")) & set(profile_engines("exact"))
    assert STATUS_FILES == {"exact": "status.json", "fast": "status_fast.json"}
    assert FAST_GATE_DB == 35.0
    assert profiles_using(["unet_faithful_fp16"]) == ["fast"]
    assert profiles_using(["vae_enc_fp32"]) == ["exact"]
    modes = ("faithful", "realistic")
    ok = {"passed": True}
    assert select_profiles({}, modes) == {}
    assert select_profiles({"exact": {"faithful": ok, "realistic": ok}}, modes) == {"faithful": "exact",
                                                                                    "realistic": "exact"}
    both = {"exact": {"faithful": ok, "realistic": ok}, "fast": {"faithful": ok, "realistic": {"passed": False}}}
    assert select_profiles(both, modes) == {"faithful": "fast", "realistic": "exact"}
    assert select_profiles(both, modes, order=("exact",)) == {"faithful": "exact", "realistic": "exact"}
    assert select_profiles({"fast": {"faithful": ok}}, modes) == {"faithful": "fast"}
    assert select_profiles({"fast": {"faithful": {"passed": "yes"}}}, modes) == {}     # only a real True counts


def test_engine_folder_guard_merge_and_status(tmp_path):
    from deploy.trt import engines as E
    d = tmp_path / "sm89_trt10.3.0"
    d.mkdir()
    assert E.guard_build_dir(str(d), "NVIDIA L4") is None                  # empty folder: fine
    old = {"gpu_tag": "sm89_trt10.3.0", "gpu": "NVIDIA L4",
           "engines": {"vae_enc_fp32": {"precision": "fp32"}, "unet_faithful_bf16": {"precision": "bf16"}}}
    (d / "build.json").write_text(json.dumps(old))
    assert E.guard_build_dir(str(d), "NVIDIA L4") == old
    with pytest.raises(RuntimeError, match="Refusing"):
        E.guard_build_dir(str(d), "NVIDIA A10")                             # A10 must never touch an A10G/L4 folder
    rec = E.merge_build_record(old, "sm89_trt10.3.0", "NVIDIA L4", {"unet_faithful_fp16": {"precision": "fp16"}})
    assert rec["gpu"] == "NVIDIA L4" and set(rec["engines"]) == {"vae_enc_fp32", "unet_faithful_bf16",
                                                                   "unet_faithful_fp16"}
    assert set(old["engines"]) == {"vae_enc_fp32", "unet_faithful_bf16"}  # input not modified
    # status files: per profile; rebuilding fp16 engines drops only the fast status
    root = str(tmp_path)
    E.write_status(root, {"faithful": {"passed": True}}, "exact", tag=d.name)
    E.write_status(root, {"faithful": {"passed": True}}, "fast", tag=d.name)
    assert (d / "status.json").exists() and (d / "status_fast.json").exists()
    assert E.read_status(root, "fast", tag=d.name) == {"faithful": {"passed": True}}
    assert E.drop_stale_status(str(d), ["vae_dec_fp16", "unet_official_fp16"]) == ["status_fast.json"]
    assert (d / "status.json").exists() and not (d / "status_fast.json").exists()
    assert E.read_status(root, "fast", tag=d.name) == {}
    assert E.drop_stale_status(str(d), ["vae_dec_bf16"]) == ["status.json"]


def test_restorer_profile_args_and_precision_labels(tiny):
    from deploy.server.pipeline import Restorer
    r = _restorer(tiny)
    assert r.trt_profiles == {} and r.precisions == {"faithful": "fp32", "realistic": "fp32"}   # CPU: no bf16
    res = r.restore(_face(2), "faithful", align=False)
    assert res.info["precision"] == "fp32" and res.info["trt_profile"] is None and res.info["finite"] is True
    with pytest.raises(ValueError):
        Restorer(tiny["bundle"], device="cpu", backend="auto", engine_root="/x", trt_profile="turbo")
    auto = Restorer(tiny["bundle"], device="cpu", musiq_fn=lambda x: 0.0, detect_fn=lambda a: None,
                    backend="auto", engine_root="/nonexistent", trt_profile="fast")
    assert auto.backends == {"faithful": "pytorch", "realistic": "pytorch"} and auto.trt_profiles == {}


def test_fast_gate_threshold_and_profile_needs_tensorrt():
    from deploy.server import check_reference as C
    assert C.gate_threshold("exact", 30.0) == 30.0                       # the deploy check is unchanged
    assert C.gate_threshold("fast", 30.0) == 35.0                        # fast gate: never below 35 dB
    assert C.gate_threshold("fast", 20.0) == 35.0
    assert C.gate_threshold("fast", 40.0) == 40.0
    with pytest.raises(SystemExit):
        C.main(["--bundle", "/nonexistent", "--profile", "fast"])        # fast only exists on TensorRT


def test_compare_profiles_summary():
    from deploy.server import compare_profiles as CP
    paths = CP.example_paths()
    assert len(paths) == 10 and not any("_thumb" in p for p in paths)
    img = np.asarray(_face(1))
    noisy = np.clip(img.astype(int) + 1, 0, 255).astype(np.uint8)
    a = {"faithful": {"x": (img, 399, True)}, "realistic": {"x": (img, 299, True)}}
    b = {"faithful": {"x": (noisy, 399, True)}, "realistic": {"x": (img, 299, True)}}
    s = CP.summarize(a, b)
    assert 45 < s["faithful"]["min_psnr_db"] < 50 and not s["faithful"]["broken"]
    assert s["realistic"]["min_psnr_db"] == float("inf") and s["realistic"]["same_timestep"]
    json.loads(json.dumps(s))                                            # plain Python types only (saved to /vol)
    bad = {"faithful": {"x": (255 - img, 399, True)}, "realistic": {"x": (img, 399, False)}}
    s = CP.summarize(a, bad)
    assert s["faithful"]["broken"]                                       # < 25 dB
    assert s["realistic"]["broken"] and not s["realistic"]["same_timestep"]   # NaN/Inf


def test_benchmark_stage_breakdown(tiny):
    from collections import defaultdict
    from deploy.server import benchmark as BM
    r = _restorer(tiny)
    want = r.restore(_face(3), "realistic", align=False).face_out
    acc = defaultdict(float)
    BM.attach_stage_timers(r, acc)
    for mode in ("faithful", "realistic"):
        out = BM.breakdown(r, acc, [_face(3)], mode, 2, align=False)
        stages = {"codes", "prompt", "vae_enc", "unet", "vae_dec"} | ({"musiq"} if mode == "realistic" else set())
        assert {k[:-4] for k in out} == stages | {"model_ms"}, out
    assert np.array_equal(np.asarray(r.restore(_face(3), "realistic", align=False).face_out), np.asarray(want))


def test_loadtest_summary_math():
    import numpy as np
    from deploy.loadtest import percentile, summarize
    xs = [5.0, 1.0, 3.0, 2.0, 4.0, 10.0, 7.0]
    for q in (0, 50, 95, 99, 100):
        assert abs(percentile(xs, q) - float(np.percentile(xs, q))) < 1e-9
    assert percentile([], 50) is None and percentile([4.0], 99) == 4.0
    # 4 requests, 3 ok, sent at 0/0/1/1 s; the last one finishes at 1 + 0.5 = 1.5 s -> 3 ok / 1.5 s = 2 img/s
    rows = [{"status": 200, "t_send_s": 0.0, "latency_ms": 400, "server_total_ms": 300},
            {"status": 200, "t_send_s": 0.0, "latency_ms": 800, "server_total_ms": "350"},
            {"status": 503, "t_send_s": 1.0, "latency_ms": 100, "server_total_ms": ""},
            {"status": 200, "t_send_s": 1.0, "latency_ms": 500, "server_total_ms": 320}]
    s = summarize(rows)
    assert s["n"] == 4 and s["n_ok"] == 3 and s["n_503"] == 1 and s["n_429"] == 0 and s["n_error"] == 1
    assert s["latency_ms"]["p50"] == 500.0 and s["server_total_ms"]["p50"] == 320.0
    assert s["wall_s"] == 1.5 and s["throughput_img_s"] == 2.0
    assert s["overhead_ms"]["p50"] == 180.0          # 100, 450, 180 -> median 180


def test_restores_run_on_one_gpu_thread(tiny):
    """Every restore runs on the single GPU thread (per-thread CUDA setup made the first request on each new
    pool thread ~2x slower on the live server)."""
    import threading
    from fastapi.testclient import TestClient
    from deploy.server import app as A
    A.state.clear()
    r = _restorer(tiny)
    names, real = [], r.restore

    def spy(*a, **k):
        names.append(threading.current_thread().name)
        return real(*a, **k)

    r.restore = spy
    A.state["restorer"] = r
    b = io.BytesIO()
    Image.new("RGB", (64, 64), (120, 100, 90)).save(b, format="PNG")
    with TestClient(A.app) as c:
        for _ in range(3):
            assert c.post("/api/restore.png", files={"file": ("f.png", b.getvalue(), "image/png")},
                          data={"align": "false"}, headers={"X-Forwarded-For": f"10.0.0.{len(names)}"}
                          ).status_code in (200, 429)
    assert names and len(set(names)) == 1 and names[0].startswith("gpu"), names

"""Ideas A/B/C probes (attn_probe, eps_probe, invert): processor equivalence, maths helpers, dry runs."""
import json
import math
import os

import pytest
import torch

pytest.importorskip("diffusers")
pytest.importorskip("peft")

from hqprompt import attn_probe, eps_probe, finetune, invert, osdface, probe_common as pc  # noqa: E402
from hqprompt.paths import get_paths  # noqa: E402


# --------------------------------------------------------------------------- attention processor
def _tiny_inputs(seed=0, b=2, scale=1.0):
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(b, 4, 64, 64, generator=g)
    c = torch.randn(b, 77, 1024, generator=g) * scale
    return z, c


def _eps(unet, z, c, t=399):
    with torch.no_grad():
        return unet(z, torch.full((z.shape[0],), t, dtype=torch.long), encoder_hidden_states=c).sample


@pytest.mark.parametrize("scale", [0.02, 1.0])
def test_probe_processor_matches_default(scale):
    m = osdface.tiny_models(seed=0)
    z, c = _tiny_inputs(scale=scale)
    ref = _eps(m.unet, z, c)
    col = attn_probe.Collector()
    layers = attn_probe.install(m.unet, col)
    assert len(layers) == len(attn_probe.attn2_blocks(m.unet)) > 0
    out = _eps(m.unet, z, c)
    assert torch.allclose(out, ref, atol=1e-5, rtol=1e-4), float((out - ref).abs().max())
    col.enabled, col.label = True, "x"
    out2 = _eps(m.unet, z, c)
    assert torch.allclose(out2, ref, atol=1e-5, rtol=1e-4)           # collecting stats does not change output
    rows = attn_probe.layer_table(col, "tiny", layers)
    assert len(rows) == len(layers)
    for r in rows:
        assert r["n_keys"] == 77 and 0 < r["entropy"] <= math.log(77) + 1e-6
        assert r["out_resid_ratio"] > 0 and r["resid_rms"] > 0
    # attn1 keeps its stock processor
    from diffusers.models.attention_processor import AttnProcessor2_0
    assert all(isinstance(blk.attn1.processor, AttnProcessor2_0) for _, blk in attn_probe.attn2_blocks(m.unet))


def test_entropy_uniform_and_onehot():
    for n in (1, 7, 77, 256):
        u = torch.full((3, 5, n), 1.0 / n)
        assert torch.allclose(attn_probe.attention_entropy(u), torch.full((3, 5), math.log(n)), atol=1e-5)
    oh = torch.zeros(2, 77)
    oh[:, 3] = 1
    assert torch.allclose(attn_probe.attention_entropy(oh), torch.zeros(2), atol=1e-6)


def test_zero_prompt_gives_uniform_attention_and_equals_bias_ablation():
    m = osdface.tiny_models(seed=0)
    z, c = _tiny_inputs()
    col = attn_probe.Collector()
    layers = attn_probe.install(m.unet, col)
    col.enabled, col.label = True, "zero"
    e_zero = _eps(m.unet, z, torch.zeros_like(c))
    col.enabled = False
    for r in attn_probe.layer_table(col, "tiny", layers):
        assert abs(r["entropy_ratio"] - 1) < 1e-6 and abs(r["max_prob"] - 1 / 77) < 1e-7
    col.ablate = "bias"
    e_bias = _eps(m.unet, z, c)
    col.ablate = "zero"
    e_abl0 = _eps(m.unet, z, c)
    col.ablate = None
    assert torch.allclose(e_zero, e_bias, atol=1e-5)
    assert not torch.allclose(e_bias, e_abl0, atol=1e-6)                # the bias is not zero


def test_pad_mass_matches_share_for_uniform_attention():
    m = osdface.tiny_models(seed=0)
    z, c = _tiny_inputs()
    col = attn_probe.Collector()
    layers = attn_probe.install(m.unet, col)
    pad = torch.zeros(2, 77, dtype=torch.bool)
    pad[:, 50:] = True
    col.enabled, col.label, col.pad_mask = True, "zero", pad
    _eps(m.unet, z, torch.zeros_like(c))
    for r in attn_probe.layer_table(col, "tiny", layers):
        assert abs(r["pad_mass"] - 27 / 77) < 1e-6 and abs(r["pad_share"] - 27 / 77) < 1e-7


# --------------------------------------------------------------------------- projections and simplex
def test_project_token_ball():
    g = torch.Generator().manual_seed(0)
    P = torch.randn(3, 77, 16, generator=g)
    P[:, :5] *= 0.01                                             # some tokens are already inside
    radius = torch.tensor([0.5, 1.0, 2.0])
    inside = P.norm(dim=-1) <= radius[:, None]
    before = P.clone()
    out = invert.project_token_ball(P, radius)
    n = out.norm(dim=-1)
    assert (n <= radius[:, None] * (1 + 1e-5)).all()
    assert torch.equal(out[inside], before[inside])                        # inside: untouched
    cos = torch.nn.functional.cosine_similarity(out, before, dim=-1)
    assert (cos > 1 - 1e-5).all()                                          # direction kept
    assert torch.allclose(n[~inside], radius[:, None].expand_as(n)[~inside], atol=1e-5)


def test_project_l2_ball():
    D = torch.ones(2, 4, 8, 8)
    budget = torch.tensor([1.0, 100.0])
    out = invert.project_l2_ball(D.clone(), budget)
    assert abs(float(out[0].norm()) - 1.0) < 1e-5
    assert torch.equal(out[1], D[1])


def test_simplex_one_hot_reproduces_official_prompt():
    ec = finetune.load_ec(None, True)
    cb = finetune.load_codebook("lq", None, True)
    from hqprompt.prompt import PromptEncoder
    pe = PromptEncoder("official", cb, ec)
    g = torch.Generator().manual_seed(0)
    idx = torch.randint(0, 1024, (2, 77), generator=g)
    idx[:, 60:] = -1
    atoms, used, lut = invert.simplex_atoms(cb, idx)
    assert len(used) == len(torch.unique(idx[idx >= 0])) and atoms.shape[0] == len(used) + 1
    assert float(atoms[-1].abs().sum()) == 0.0
    a = lut[idx + 1]
    logits = torch.zeros(2, 77, atoms.shape[0]).scatter_(2, a[..., None], 60.0)
    with torch.no_grad():
        got = invert.simplex_tokens(pe.proj, logits, atoms)
        want = pe(idx)
    assert torch.allclose(got, want, atol=1e-5)


# --------------------------------------------------------------------------- end-to-end dry runs
@pytest.fixture(scope="module")
def dry_root(tmp_path_factory):
    """Scratch out_root with the dry-run cache and a tiny 2-step 'row 2' (lq) fine-tune."""
    root = str(tmp_path_factory.mktemp("probes"))
    assert finetune.main(["--prompt", "lq", "--dry_run", "--max_steps", "2", "--save_every", "2", "--warmup", "1",
                          "--out_root", root, "--run_name", "row2"]) == 0
    return root


def _under(path, root):
    return os.path.realpath(path).startswith(os.path.realpath(root) + os.sep)


def test_attn_probe_dry_run(dry_root):
    run = f"{dry_root}/runs/row2"
    assert attn_probe.main(["--dry_run", "--out_root", dry_root, "--n_faces", "3", "--batch_size", "2",
                            "--n_samples", "1", "--run_dir", run, "--gains", "1", "3"]) == 0
    out = f"{dry_root}/probes/attn"
    s = json.load(open(f"{out}/summary.json"))
    assert s["n_faces"] == 3 and s["metric_impl"] == "stub" and s["errors"] == {}
    assert set(s["gain_sweep"]) == {"official", "run"}
    assert [r["gain"] for r in s["gain_sweep"]["official"]["table"]] == [1, 3]
    assert s["gain_sweep"]["official"]["table"][0]["shuf_ratio_vs_g1"] == 1.0
    lay = s["layers"]["official"]
    assert abs(lay["zero_embed"]["entropy_ratio_mean"] - 1) < 1e-6
    assert lay["real_g1"]["n_layers"] == len(s["attn2_layers"])
    assert s["layers"]["run"]["real_g1"]["n_layers"] == len(s["attn2_layers"])
    assert abs(s["layers"]["run"]["zero_embed"]["entropy_ratio_mean"] - 1) < 1e-6
    assert s["ablation_exactness"]["official"]["mean"] < 1e-4
    assert s["token_norms"]["official"]["pad_token_rms"] > 0 and "clip" in s["token_norms"]
    assert "run" in s["token_norms"] and s["run"]["step"] == 2
    assert "code" in s and "env" in s and s["args"]["dry_run"]
    for f in ("per_layer.csv", "per_face.csv", "key_rms_per_layer.csv", "samples/official",
              "samples/run"):
        assert os.path.exists(f"{out}/{f}") and _under(f"{out}/{f}", dry_root)


def test_eps_probe_dry_run(dry_root):
    assert eps_probe.main(["--dry_run", "--out_root", dry_root, "--n_faces", "2", "--batch_size", "2",
                           "--timesteps", "199", "399", "599", "--run_dir", f"{dry_root}/runs/row2"]) == 0
    out = f"{dry_root}/probes/eps"
    s = json.load(open(f"{out}/summary.json"))
    assert s["errors"] == {} and set(s["models"]) == {"official", "run", "base"}
    assert abs(s["k_t"]["399"] - 1.161) < 1e-3
    p = s["predictions"]
    for key in ("official/c", "run/c", "base/c", "base/clip_empty"):
        assert p[key]["drift_by_t"]["399"] == 0.0
        assert p[key]["lpips_actual_vs_t_ignorant_by_t"]["399"] == 0.0     # identical at t = 399
    assert "official_lt_0.1" in p["verdict"] and "base_gt_0.3" in p["verdict"]
    rows = open(f"{out}/per_t.csv").read().splitlines()
    assert len(rows) == 1 + 3 * (2 + 2 + 3)                                # 3 t x (official 2, run 2, base 3)
    assert _under(f"{out}/per_face.csv", dry_root)


def test_eps_probe_rejects_missing_399(dry_root):
    with pytest.raises(SystemExit):
        eps_probe.parse_args(["--dry_run", "--out_root", dry_root, "--timesteps", "99", "199"])


def test_invert_dry_run_and_resume(dry_root):
    argv = ["--dry_run", "--out_root", dry_root, "--n_faces", "2", "--steps", "3", "--log_every", "1",
            "--univ_n", "3", "--univ_steps", "2", "--univ_batch", "2"]
    assert invert.main(argv) == 0
    out = f"{dry_root}/probes/invert"
    s = json.load(open(f"{out}/summary.json"))
    assert s["complete"] and s["n_done"] == 2 and s["errors"] == {}
    res = s["results"]
    for m in invert.METHODS:
        assert res[m]["final_lpips_eval"]["n"] == 2
    assert res["latent_ball"]["rel_change"]["mean"] <= 0.1 + 1e-5
    assert "universal" in res and "prompt_free/latent_free" in res["controllability_share"]
    assert "verdict" in res
    pf = json.load(open(f"{out}/per_face/{s['ids'][0]:05d}.json"))
    assert len(pf["methods"]["prompt_free"]["curve"]) == 4          # steps 0,1,2 and the final eval
    # the norm-constrained prompt stays inside the official token-norm ball
    assert pf["methods"]["prompt_ball"]["token_l2_max"] <= _official_max_token_norm(dry_root, s["ids"][0]) * (1 + 1e-5)
    curves = open(f"{out}/curves.csv").read().splitlines()
    assert len(curves) == 1 + 2 * len(invert.METHODS) * 4
    mtime = os.path.getmtime(f"{out}/per_face/{s['ids'][0]:05d}.json")
    assert invert.main(argv) == 0                                    # resume: nothing recomputed
    assert os.path.getmtime(f"{out}/per_face/{s['ids'][0]:05d}.json") == mtime
    assert json.load(open(f"{out}/summary.json"))["universal_train"]["loaded"] is True
    with pytest.raises(ValueError, match="different settings"):
        invert.main(argv[:6] + ["4"] + argv[7:])                     # --steps changed -> refuse to mix


def test_invert_chunking_is_exact(dry_root):
    base = ["--dry_run", "--out_root", dry_root, "--n_faces", "1", "--steps", "2", "--no_universal"]
    assert invert.main(base + ["--out_dir", f"{dry_root}/probes/inv_all"]) == 0
    assert invert.main(base + ["--out_dir", f"{dry_root}/probes/inv_chunk", "--chunk", "2"]) == 0
    a = json.load(open(f"{dry_root}/probes/inv_all/summary.json"))["results"]
    b = json.load(open(f"{dry_root}/probes/inv_chunk/summary.json"))["results"]
    for m in invert.METHODS:
        assert abs(a[m]["final_loss"]["mean"] - b[m]["final_loss"]["mean"]) < 1e-5, m


def _official_max_token_norm(root, face_id):
    paths = get_paths(out_root=root)
    d = pc.load_split(paths, "val", None)
    k = d["ids"].index(face_id)
    pe = finetune.build_prompt_encoder("official", paths, True, "cpu")
    with torch.no_grad():
        return float(pe(d["idx77"][k:k + 1]).norm(dim=-1).max())


def test_out_dir_outside_out_root_is_refused(dry_root, tmp_path):
    with pytest.raises(PermissionError):
        attn_probe.main(["--dry_run", "--out_root", dry_root, "--n_faces", "1", "--out_dir", str(tmp_path / "x")])


def test_dry_run_needs_out_root():
    with pytest.raises(SystemExit):
        eps_probe.main(["--dry_run"])

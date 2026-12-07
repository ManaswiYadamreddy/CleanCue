"""Identity prompt (idea 1), adaptive timestep analysis (idea 2), evaluate fid / FID extractor (idea 3)."""
import json
import os

import numpy as np
import pytest
import torch
from safetensors.torch import load as _st_load, load_file

from hqprompt import prompt as prompt_lib

FAST = ["--dry_run", "--max_steps", "20", "--save_every", "10", "--warmup", "2", "--lr", "1e-3"]


# ----------------------------------------------------------------------------- IdentityTokens
def test_identity_tokens_shape_rms_and_roundtrip():
    tok = prompt_lib.IdentityTokens(in_dim=32, n_tokens=3, init_gain=0.1)
    e = torch.randn(5, 32)
    out = tok(e)
    assert out.shape == (5, 3, 1024) and out.dtype == torch.float32
    rms = out.pow(2).mean(-1).sqrt()
    assert torch.allclose(rms, torch.full_like(rms, 0.1), atol=1e-4)
    assert not torch.allclose(out[0], out[1])                       # depends on the embedding
    other = prompt_lib.IdentityTokens(in_dim=32, n_tokens=3, init_gain=0.5, seed=7)
    other.load_trainable_state_dict(tok.trainable_state_dict())
    assert torch.equal(other(e), out)
    with pytest.raises(ValueError):
        tok(torch.randn(2, 31))
    with pytest.raises(KeyError):
        other.load_trainable_state_dict({"proj.weight": tok.proj.weight})


# ----------------------------------------------------------------------------- finetune / infer
pytest.importorskip("diffusers")
pytest.importorskip("peft")
from hqprompt import finetune, infer  # noqa: E402


def _ft(hqp_root, *extra):
    return finetune.main(["--prompt", "lq", *FAST, "--out_root", hqp_root.out_root, *extra])


def _infer(hqp_root, run, *extra):
    return infer.main(["--run_dir", run, "--codes", "lq", "--dry_run", "--out_root", hqp_root.out_root, *extra])


def test_id_prompt_args_and_name():
    a = finetune.parse_args(["--prompt", "lq", "--id_prompt", "hq", "--w_anchor", "0", "--prompt_lr", "1e-3"])
    assert (a.id_tokens, a.id_gain) == (4, 0.1)
    assert a.run_name == "lq_l3d0_idhq4_wa0_plr0.001_s0"
    s = finetune.parse_args(["--prompt", "lq", "--id_prompt", "hq", "--w_anchor", "0", "--prompt_lr", "1e-3", "--smoke"])
    assert s.run_name == "smoke_lq_idhq4_wa0_plr0.001_s0"
    assert finetune.parse_args(["--prompt", "lq"]).run_name == "lq_l3d0_s0"      # older names unchanged
    with pytest.raises(SystemExit):
        finetune.parse_args(["--prompt", "lq", "--id_tokens", "2"])


def test_id_prompt_smoke_passes(hqp_root):
    assert _ft(hqp_root, "--smoke", "--id_prompt", "hq", "--w_anchor", "0", "--prompt_lr", "1e-3") == 0
    rep = json.load(open(f"{hqp_root.runs_dir}/smoke_lq_idhq4_wa0_plr0.001_s0/smoke_report.json"))
    assert rep["passed"], rep
    log = [json.loads(l) for l in open(f"{hqp_root.runs_dir}/smoke_lq_idhq4_wa0_plr0.001_s0/train_log.jsonl")]
    assert "id_gain" in log[0] and log[0]["grad_norm_idtok"] > 0


@pytest.mark.parametrize("src", ["hq", "lq"])
def test_id_prompt_train_resume_infer_swap(hqp_root, src):
    name = f"id{src}"
    assert _ft(hqp_root, "--id_prompt", src, "--run_name", name) == 0
    run = f"{hqp_root.runs_dir}/{name}"
    # read without mmap: on NFS a deleted file that is still mapped blocks the rmtree below
    with open(f"{run}/ckpt/step_000020/trainable.safetensors", "rb") as f:
        ref = _st_load(f.read())
    assert {"idtok.proj.weight", "idtok.proj.bias", "idtok.log_gain"} <= set(ref)
    # resume from step 10 reproduces the final weights
    import shutil
    shutil.rmtree(f"{run}/ckpt/step_000020")
    assert _ft(hqp_root, "--id_prompt", src, "--run_name", name, "--resume", f"{run}/ckpt/step_000010") == 0
    again = load_file(f"{run}/ckpt/step_000020/trainable.safetensors")
    assert all(torch.allclose(ref[k], again[k], atol=1e-6) for k in ref)

    assert _infer(hqp_root, run, "--split", "val") == 0
    assert _infer(hqp_root, run, "--split", "val", "--id_swap") == 0
    own, swp = f"{run}/outputs/step_20/lq/val", f"{run}/outputs/step_20/lq_idswap/val"
    meta = json.load(open(f"{swp}/meta.json"))
    assert meta["id_prompt"] == src and meta["id_swap"] is True
    from PIL import Image
    names = sorted(os.listdir(f"{own}/images"))
    assert names == sorted(os.listdir(f"{swp}/images"))
    diffs = [np.abs(np.asarray(Image.open(f"{own}/images/{n}"), dtype=float)
                    - np.asarray(Image.open(f"{swp}/images/{n}"), dtype=float)).mean() for n in names]
    assert max(diffs) > 0, "swapping the identity changed nothing"

    lq_dir = f"{hqp_root.out_root}/dry_run/imgs/lq"
    hq_dir = f"{hqp_root.out_root}/dry_run/imgs/hq"
    if src == "hq":
        with pytest.raises(ValueError):          # needs the clean faces for their identity
            _infer(hqp_root, run, "--input_dir", lq_dir, "--dataset_name", "toy")
    assert _infer(hqp_root, run, "--input_dir", lq_dir, "--dataset_name", "toy", "--hq_dir", hq_dir) == 0


def test_id_swap_refused_without_id_run(hqp_root):
    assert _ft(hqp_root, "--run_name", "plain") == 0
    with pytest.raises(ValueError):
        _infer(hqp_root, f"{hqp_root.runs_dir}/plain", "--split", "val", "--id_swap")


# ----------------------------------------------------------------------------- adaptive timestep
def _write_csv(d, rows):
    os.makedirs(d, exist_ok=True)
    cols = list(next(iter(rows.values())))
    with open(f"{d}/per_image.csv", "w") as f:
        f.write("name," + ",".join(cols) + "\n")
        for n, r in rows.items():
            f.write(n + "," + ",".join(repr(float(r[c])) for c in cols) + "\n")


def test_adaptive_t_picks_small_t_for_clean(hqp_root):
    from hqprompt import adaptive_t
    E = hqp_root.eval_dir
    rng = np.random.default_rng(0)
    names = [f"{i:05d}" for i in range(40)]
    ts = [199, 399]
    # clean: t=199 is better on lpips/deg, same musiq; sev3: t=399 is better
    for L, in_musiq, best in (("clean", 70.0, 199), ("sev3", 20.0, 399)):
        _write_csv(adaptive_t.input_dir(E, L), {n: {"musiq": in_musiq + rng.normal()} for n in names})
        for t in ts:
            good = t == best
            _write_csv(adaptive_t.result_dir(E, L, t),
                       {n: {"lpips": (0.1 if good else 0.2) + 0.01 * rng.normal(), "dists": 0.1,
                            "deg": (10 if good else 20) + rng.normal(), "musiq": 75 + 0.1 * rng.normal()} for n in names})
    assert adaptive_t.main(["--levels", "clean", "sev3", "--ts", "199", "399", "--n_bins", "2",
                            "--out_root", hqp_root.out_root]) == 0
    s = json.load(open(f"{E}/adaptive_t/summary.json"))
    for obj in ("lpips", "deg"):
        assert s["objectives"][obj]["oracle_t"] == {"clean": 199, "sev3": 399}
        for r in s["objectives"][obj]["rules"]:
            assert r["t_per_bin"] == [399, 199]           # low input MUSIQ -> 399, high -> 199
        assert s["objectives"][obj]["cv"]["ALL"]["ci"]["lpips"]["hi"] < 0
    assert s["missing"] == []
    assert os.path.isfile(f"{E}/adaptive_t/report.md")


# ----------------------------------------------------------------------------- FID
def test_fid_picks_inception_not_wrapper():
    from hqprompt.metrics import fid

    class InceptionV3(torch.nn.Module):
        pass

    class Wrapper(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = InceptionV3()

    sc = fid.FIDScorer.__new__(fid.FIDScorer)
    sc.metric = type("M", (), {"net": Wrapper()})()
    assert type(sc.inception()).__name__ == "InceptionV3"
    sc.metric = type("M", (), {"net": torch.nn.Linear(1, 1)})()
    with pytest.raises(RuntimeError):
        sc.inception()


def test_evaluate_fid_merges_into_summary(hqp_root, tmp_path, monkeypatch):
    from hqprompt import evaluate
    from hqprompt.metrics import fid

    class Fake:
        def __init__(self, dev, paths):
            self.cache_hit = False

        def compute(self, restored, ref):
            return 12.5

    monkeypatch.setattr(fid, "FIDScorer", Fake)
    out = f"{hqp_root.out_root}/eval/x"
    os.makedirs(out)
    json.dump({"metrics": {"musiq": {"mean": 70.0}}}, open(f"{out}/summary.json", "w"))
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    assert evaluate.main(["fid", "--restored_dir", str(tmp_path / "a"), "--fid_ref", str(tmp_path / "b"),
                          "--out_dir", out, "--out_root", hqp_root.out_root, "--device", "cpu"]) == 0
    s = json.load(open(f"{out}/summary.json"))
    assert s["fid"]["value"] == 12.5 and s["metrics"]["musiq"]["mean"] == 70.0
    with pytest.raises(FileNotFoundError):
        evaluate.main(["fid", "--restored_dir", str(tmp_path / "a"), "--fid_ref", str(tmp_path / "b"),
                       "--out_dir", f"{hqp_root.out_root}/eval/none", "--out_root", hqp_root.out_root])

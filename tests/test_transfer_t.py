"""Transfer check of the adaptive-timestep rule: fit/save, apply (incl. loud failures), report; degrade --hq_dir;
infer --timestep."""
import json
import os

import numpy as np
import pytest
from PIL import Image

from hqprompt import adaptive_t, transfer_t

NAMES = [f"{i:05d}" for i in range(40)]


def _write_csv(d, rows):
    os.makedirs(d, exist_ok=True)
    cols = list(next(iter(rows.values())))
    with open(f"{d}/per_image.csv", "w") as f:
        f.write("name," + ",".join(cols) + "\n")
        for n, r in rows.items():
            f.write(n + "," + ",".join(repr(float(r[c])) for c in cols) + "\n")


def _ffhq_layout(E, rng, levels=(("clean", 70.0, 199), ("sev3", 20.0, 399)), ts=(199, 399)):
    """clean: t=199 better; sev3: t=399 better (same as test_adaptive_t_picks_small_t_for_clean)."""
    for L, in_musiq, best in levels:
        _write_csv(adaptive_t.input_dir(E, L), {n: {"musiq": in_musiq + rng.normal()} for n in NAMES})
        for t in ts:
            good = t == best
            _write_csv(adaptive_t.result_dir(E, L, t),
                       {n: {"lpips": (0.1 if good else 0.2) + 0.01 * rng.normal(), "dists": 0.1,
                            "deg": (10 if good else 20) + rng.normal(), "musiq": 75 + 0.1 * rng.normal()} for n in NAMES})


def _rule(edges=(50.0,), t_per_bin=(399, 199)):
    return {"edges": list(edges), "t_per_bin": list(t_per_bin), "objective": "lpips", "guard": 0.5, "t_fixed": 399}


def _main(hqp_root, *args):
    return transfer_t.main([*args, "--out_root", hqp_root.out_root])


# ----------------------------------------------------------------------------- fit
def test_fit_saves_frozen_rule_and_ts(hqp_root, capsys):
    E = hqp_root.eval_dir
    _ffhq_layout(E, np.random.default_rng(0))
    out = f"{E}/transfer_t/rule_lpips.json"
    assert _main(hqp_root, "fit", "--levels", "clean", "sev3", "--ts", "199", "399", "--n_bins", "2", "--out", out) == 0
    rule = json.load(open(out))
    assert rule["t_per_bin"] == [399, 199] and len(rule["edges"]) == 1 and 20 < rule["edges"][0] < 70
    assert rule["t_needed"] == [199, 399] and rule["objective"] == "lpips" and rule["guard"] == 0.5
    assert rule["fitted_on"]["levels"] == ["clean", "sev3"] and rule["fitted_on"]["n_rows"] == 80
    assert rule["fitted_on"]["n_per_level"] == {"clean": 40, "sev3": 40}
    assert transfer_t.load_rule(out)["t_fixed"] == 399
    capsys.readouterr()
    assert _main(hqp_root, "ts", "--rule", out) == 0
    assert capsys.readouterr().out.strip() == "199 399"


def test_fit_fails_on_missing_input(hqp_root):
    E = hqp_root.eval_dir
    _ffhq_layout(E, np.random.default_rng(0))
    with pytest.raises(FileNotFoundError):     # sev3 has no t=299 results
        transfer_t.fit(E, ["clean", "sev3"], [199, 299, 399], "lpips", 2, 0.5)
    with pytest.raises(ValueError):
        transfer_t.fit(E, ["clean"], [199], "lpips", 2, 0.5)        # no baseline t


def test_load_rule_validates(tmp_path):
    p = tmp_path / "r.json"
    json.dump({"edges": [1.0], "t_per_bin": [399]}, open(p, "w"))
    with pytest.raises(ValueError):
        transfer_t.load_rule(str(p))
    json.dump(_rule(edges=(1.0,), t_per_bin=(399,)), open(p, "w"))
    with pytest.raises(ValueError):
        transfer_t.load_rule(str(p))
    json.dump(_rule(edges=(5.0, 1.0), t_per_bin=(399, 299, 199)), open(p, "w"))
    with pytest.raises(ValueError):
        transfer_t.load_rule(str(p))


def test_choose_t_bins():
    r = _rule(edges=(20.0, 50.0), t_per_bin=(399, 299, 199))
    assert transfer_t.choose_t(r, [10, 20, 30, 50, 60]).tolist() == [399, 299, 299, 199, 199]


# ----------------------------------------------------------------------------- apply
def _new_set(root, rng, n=30):
    """Input MUSIQ: first half low (-> 399), second half high (-> 199). t=199 is better on lpips by 0.05."""
    names = [f"img_{i:03d}" for i in range(n)]
    f = {nm: (20.0 if i < n // 2 else 70.0) + rng.normal() for i, nm in enumerate(names)}
    _write_csv(f"{root}/input", {nm: {"musiq": f[nm]} for nm in names})
    for t, lp in ((199, 0.15), (399, 0.20)):
        _write_csv(f"{root}/t{t}", {nm: {"lpips": lp + 0.001 * rng.normal(), "musiq": 70 + rng.normal()} for nm in names})
        os.makedirs(f"{root}/out{t}/images")
        for nm in names:
            Image.new("RGB", (4, 4), (t % 256, 0, 0)).save(f"{root}/out{t}/images/{nm}.png")
    return names


def _apply_args(rule_path, root, out, *extra):
    return ["apply", "--rule", rule_path, "--input_scores", f"{root}/input", "--metrics", "lpips", "musiq",
            "--result", f"199={root}/t199", "--result", f"399={root}/t399", "--out_dir", out, *extra]


def test_apply_rule_metrics_share_ci_and_images(hqp_root):
    root = f"{hqp_root.out_root}/set"
    names = _new_set(root, np.random.default_rng(1))
    rp = f"{hqp_root.out_root}/rule.json"
    json.dump(_rule(), open(rp, "w"))
    out = f"{hqp_root.out_root}/eval/transfer_t/set/rule"
    img = ["--images", f"199={root}/out199", "--images", f"399={root}/out399/images"]
    assert _main(hqp_root, *_apply_args(rp, root, out, *img)) == 0
    s = json.load(open(f"{out}/summary.json"))
    tr = s["transfer"]
    assert tr["n"] == 30 and tr["t_share"] == {"199": 0.5, "399": 0.5}
    assert abs(tr["rule_minus_base"]["lpips"]["mean_diff"] + 0.025) < 0.002
    assert tr["rule_minus_base"]["lpips"]["rule_significantly_better"] is True
    assert abs(s["metrics"]["lpips"]["mean"] - tr["rule_means"]["lpips"]) < 1e-12
    from hqprompt.evaluate import read_per_image
    pi = read_per_image(out)
    assert sorted(pi) == names and pi["img_000"]["lpips"] > 0.19 and pi["img_029"]["lpips"] < 0.16
    choice = open(f"{out}/choice.csv").read().splitlines()
    assert choice[0] == "name,input_musiq,t" and choice[1].endswith(",399") and choice[-1].endswith(",199")
    # images: one link per input, to the output of the chosen t
    links = sorted(os.listdir(f"{out}/images"))
    assert links == [f"{n}.png" for n in names]
    assert os.path.realpath(f"{out}/images/img_000.png") == os.path.realpath(f"{root}/out399/images/img_000.png")
    assert os.path.realpath(f"{out}/images/img_029.png") == os.path.realpath(f"{root}/out199/images/img_029.png")
    # rerun into the same folder is fine; a stray file is not
    assert _main(hqp_root, *_apply_args(rp, root, out, *img)) == 0
    Image.new("RGB", (4, 4)).save(f"{out}/images/stray.png")
    with pytest.raises(FileExistsError):
        _main(hqp_root, *_apply_args(rp, root, out, *img))


def test_apply_fails_loudly(hqp_root):
    root = f"{hqp_root.out_root}/set"
    _new_set(root, np.random.default_rng(2))
    rp = f"{hqp_root.out_root}/rule.json"
    json.dump(_rule(), open(rp, "w"))
    out = f"{hqp_root.out_root}/eval/x"
    # a timestep the rule can output has no results
    with pytest.raises(ValueError, match="no results given for t=\\[199\\]"):
        _main(hqp_root, "apply", "--rule", rp, "--input_scores", f"{root}/input", "--metrics", "lpips",
              "--result", f"399={root}/t399", "--out_dir", out)
    # rule outputs t=299 that nobody computed
    rp2 = f"{hqp_root.out_root}/rule2.json"
    json.dump(_rule(edges=(30.0, 60.0), t_per_bin=(399, 299, 199)), open(rp2, "w"))
    with pytest.raises(ValueError, match="299"):
        _main(hqp_root, *_apply_args(rp2, root, out))
    # result dir without per_image.csv
    with pytest.raises(FileNotFoundError):
        _main(hqp_root, "apply", "--rule", rp, "--input_scores", f"{root}/input", "--metrics", "lpips",
              "--result", f"199={root}/nothing", "--result", f"399={root}/t399", "--out_dir", out)
    # names differ between the input scores and a result
    rows = open(f"{root}/t199/per_image.csv").read().splitlines()
    with open(f"{root}/t199/per_image.csv", "w") as fh:
        fh.write("\n".join(rows[:-1]) + "\n")
    with pytest.raises(ValueError, match="names differ"):
        _main(hqp_root, *_apply_args(rp, root, out))
    with open(f"{root}/t199/per_image.csv", "w") as fh:
        fh.write("\n".join(rows[:-1] + [rows[-1].replace("img_029", "other")]) + "\n")
    with pytest.raises(ValueError, match="names differ"):
        _main(hqp_root, *_apply_args(rp, root, out))
    # a non-finite metric value
    with open(f"{root}/t199/per_image.csv", "w") as fh:
        fh.write("\n".join(rows[:-1] + [rows[-1].split(",")[0] + ",nan," + rows[-1].split(",")[2]]) + "\n")
    with pytest.raises(ValueError, match="non-finite"):
        _main(hqp_root, *_apply_args(rp, root, out))
    with open(f"{root}/t199/per_image.csv", "w") as fh:
        fh.write("\n".join(rows) + "\n")
    # an image folder that lacks an image
    os.remove(f"{root}/out199/images/img_029.png")
    with pytest.raises(ValueError, match="names differ"):
        _main(hqp_root, *_apply_args(rp, root, out, "--images", f"199={root}/out199", "--images", f"399={root}/out399"))
    # images requested but no folder for a chosen t
    with pytest.raises(ValueError, match="no --images folder"):
        _main(hqp_root, *_apply_args(rp, root, out, "--images", f"399={root}/out399"))
    assert not os.path.exists(f"{out}/summary.json")
    # input scores without musiq
    _write_csv(f"{root}/input_nomusiq", {f"img_{i:03d}": {"clipiqa": 0.5} for i in range(30)})
    with pytest.raises(ValueError, match="musiq"):
        _main(hqp_root, "apply", "--rule", rp, "--input_scores", f"{root}/input_nomusiq", "--metrics", "lpips",
              "--result", f"199={root}/t199", "--result", f"399={root}/t399", "--out_dir", out)


def test_apply_ffhq_level_and_report(hqp_root):
    E = hqp_root.eval_dir
    _ffhq_layout(E, np.random.default_rng(0))
    rp = f"{E}/transfer_t/rule.json"
    assert _main(hqp_root, "fit", "--levels", "clean", "sev3", "--ts", "199", "399", "--n_bins", "2", "--out", rp) == 0
    for L in ("clean", "sev3"):
        assert _main(hqp_root, "apply", "--rule", rp, "--ffhq_level", L, "--metrics", "lpips", "deg", "musiq",
                     "--out_dir", f"{E}/transfer_t/ffhq_{L}") == 0
    tc = json.load(open(f"{E}/transfer_t/ffhq_clean/summary.json"))["transfer"]
    ts3 = json.load(open(f"{E}/transfer_t/ffhq_sev3/summary.json"))["transfer"]
    assert tc["t_share"] == {"199": 1.0, "399": 0.0} and tc["rule_minus_base"]["lpips"]["hi"] < 0
    assert ts3["t_share"] == {"199": 0.0, "399": 1.0} and ts3["rule_minus_base"]["lpips"]["mean_diff"] == 0
    with pytest.raises(ValueError):
        _main(hqp_root, "apply", "--rule", rp, "--ffhq_level", "clean", "--input_scores", "x", "--metrics", "lpips",
              "--out_dir", f"{E}/transfer_t/bad")
    # FID merged into the rule dir and present in the t=399 score dir -> FID row
    for d, v in ((f"{E}/transfer_t/ffhq_clean", 10.0), (adaptive_t.result_dir(E, "clean", 399), 12.0)):
        sj = f"{d}/summary.json"
        s = json.load(open(sj)) if os.path.isfile(sj) else {}
        s["fid"] = {"value": v}
        json.dump(s, open(sj, "w"))
    md_path = f"{E}/transfer_t/report.md"
    assert _main(hqp_root, "report", "--rule", rp, "--set", f"clean={E}/transfer_t/ffhq_clean",
                 "--set", f"sev3={E}/transfer_t/ffhq_sev3", "--set", f"gone={E}/transfer_t/nothing",
                 "--notes", "a note", "--out", md_path) == 0
    md = open(md_path).read()
    assert "## clean" in md and "## sev3" in md and "(missing:" in md and "- a note" in md
    assert "| FID | 12.0 | 10.0 | -2.000 (no CI) | " in md and "fixed t=199" in md
    assert "t=199: 100.0%" in md and "Frozen rule" in md
    rj = json.load(open(f"{E}/transfer_t/report.json"))
    assert rj["sets"]["gone"] is None and rj["sets"]["clean"]["fid_rule"] == 10.0


# ----------------------------------------------------------------------------- degrade --hq_dir
def test_degrade_hq_dir(tmp_path):
    from hqprompt import degrade
    src = tmp_path / "celeba"
    src.mkdir()
    rng = np.random.default_rng(0)
    for n in ("00000000", "00000001", "face_a"):
        Image.fromarray((rng.random((64, 64, 3)) * 255).astype(np.uint8)).save(src / f"{n}.png")
    out = tmp_path / "out"
    args = ["--out_root", str(out), "--hq_dir", str(src), "--name", "sweep_celeba", "--levels", "1", "2"]
    assert degrade.main(args) == 0
    for k in (1, 2):
        assert sorted(os.listdir(out / "sweep_celeba" / "lq" / f"sev{k}")) == ["00000000.png", "00000001.png", "face_a.png"]
    # same code path and seed formula as the FFHQ sweep
    ref = degrade.degrade(Image.open(src / "00000001.png"), degrade.LEVELS[2], seed=1000 * 2 + 1)
    got = Image.open(out / "sweep_celeba" / "lq" / "sev2" / "00000001.png")
    assert np.array_equal(np.asarray(ref), np.asarray(got))
    lv = json.load(open(out / "sweep_celeba" / "levels.json"))
    assert lv["n"] == 3 and set(lv["levels"]) == {"1", "2"}
    mtime = os.path.getmtime(out / "sweep_celeba" / "lq" / "sev1" / "face_a.png")
    assert degrade.main(args) == 0                                  # rerun skips existing images
    assert os.path.getmtime(out / "sweep_celeba" / "lq" / "sev1" / "face_a.png") == mtime
    assert not (out / "sweep").exists()
    for bad in (["--hq_dir", str(src)], ["--name", "x"], ["--hq_dir", str(src), "--name", "sweep"]):
        with pytest.raises(SystemExit):
            degrade.main(["--out_root", str(out), *bad])


# ----------------------------------------------------------------------------- infer --timestep
def test_infer_timestep_flag(hqp_root):
    pytest.importorskip("diffusers")
    pytest.importorskip("peft")
    from hqprompt import finetune, infer
    fast = ["--dry_run", "--max_steps", "4", "--save_every", "4", "--warmup", "1", "--lr", "1e-3"]
    assert finetune.main(["--prompt", "lq", *fast, "--out_root", hqp_root.out_root, "--run_name", "r"]) == 0
    run = f"{hqp_root.runs_dir}/r"

    def go(*extra):
        return infer.main(["--run_dir", run, "--codes", "lq", "--dry_run", "--out_root", hqp_root.out_root, *extra])

    assert infer.parse_args(["--run_dir", run, "--codes", "lq", "--split", "val"]).timestep == 399
    assert go("--split", "val") == 0
    assert go("--split", "val", "--timestep", "299") == 0
    base, t299 = f"{run}/outputs/step_4/lq/val", f"{run}/outputs/step_4/lq/val_t299"
    assert json.load(open(f"{base}/meta.json"))["timestep"] == 399
    assert json.load(open(f"{t299}/meta.json"))["timestep"] == 299
    names = sorted(os.listdir(f"{base}/images"))
    assert names == sorted(os.listdir(f"{t299}/images"))
    diff = max(np.abs(np.asarray(Image.open(f"{base}/images/{n}"), dtype=float)
                      - np.asarray(Image.open(f"{t299}/images/{n}"), dtype=float)).mean() for n in names)
    assert diff > 0, "changing the timestep changed nothing"
    lq_dir = f"{hqp_root.out_root}/dry_run/imgs/lq"
    assert go("--input_dir", lq_dir, "--dataset_name", "toy", "--timestep", "199") == 0
    assert os.path.isfile(f"{run}/outputs/step_4/lq/toy_t199/meta.json")
    assert not os.path.exists(f"{run}/outputs/step_4/lq/toy")

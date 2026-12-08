"""Transfer check of the adaptive-timestep rule (CPU, reads scored outputs only).

The rule from `adaptive_t` (bins of input MUSIQ -> one timestep per bin) is fitted ONCE on all FFHQ val rows
(no folds), frozen as JSON, and then applied UNCHANGED to other sets and models.

  fit     -> rule JSON: bin edges, t per bin, objective, guard, the levels/timesteps/rows it was fitted on.
             Inputs as in adaptive_t ({eval}/tsev, {eval}/sweep, {eval}/tsweep). Any missing input is an error.
  ts      -> prints the timesteps a rule can output plus the baseline t (space separated), for job scripts.
  apply   -> for one set: per-image input MUSIQ (--input_scores) + per-image results at every t the rule can
             output (--result T=DIR, per_image.csv from `evaluate score`) -> the rule's per-image metrics,
             paired bootstrap rule - fixed t=399, share of images per t. Optional --images T=DIR builds
             {out_dir}/images: one symlink per input to the output the rule picked (for `evaluate fid`).
             Fails loudly if a needed t has no results, if image names differ, or if a value is missing/non-finite.
             `--ffhq_level L` fills --input_scores/--result from the adaptive_t layout (official model, in-sample).
  report  -> markdown table over several applied sets (+ FID where the score dirs have it).

{out_dir}/per_image.csv and summary.json["metrics"] follow the `evaluate score` format, so `evaluate fid` and
`evaluate table` work on an apply out_dir.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np

from hqprompt import adaptive_t
from hqprompt.common import atomic_write_json
from hqprompt.evaluate import DIRECTION, _index_images, paired_bootstrap, read_per_image
from hqprompt.paths import add_path_args, assert_writable, paths_from_args

T_FIXED = adaptive_t.T_FIXED
RULE_KEYS = ("edges", "t_per_bin", "objective", "guard", "t_fixed")


# ----------------------------------------------------------------------------- rule
def fit(eval_dir: str, levels: list[str], ts: list[int], objective: str, n_bins: int, guard: float) -> dict:
    """Fit the rule on all rows of the given FFHQ levels. Every input must exist (no silent drop)."""
    if T_FIXED not in ts:
        raise ValueError(f"--ts must include the baseline t={T_FIXED}")
    if objective not in adaptive_t.METRICS:
        raise ValueError(f"objective {objective!r} not in {adaptive_t.METRICS}")
    res, feat, missing = adaptive_t.load(eval_dir, levels, ts)
    if missing:
        raise FileNotFoundError(f"fit needs every level x t; missing {len(missing)}: {missing[:10]}")
    rows, X, f, ts_used = adaptive_t.build_table(res, feat, ts)
    if sorted(ts_used) != sorted(ts):
        raise ValueError(f"timesteps without common rows: {sorted(set(ts) - set(ts_used))}")
    n_level = {L: sum(r[0] == L for r in rows) for L in levels}
    if not all(n_level.values()):
        raise ValueError(f"levels without usable rows: {n_level}")
    rule = adaptive_t.fit_rule(X, f, ts_used, objective, n_bins, guard)
    return {"edges": [float(e) for e in rule["edges"]], "t_per_bin": [int(t) for t in rule["t_per_bin"]],
            "t_needed": sorted(set(int(t) for t in rule["t_per_bin"]) | {T_FIXED}),
            "objective": objective, "guard": guard, "n_bins": n_bins, "t_fixed": T_FIXED,
            "feature": "MUSIQ of the input image (pyiqa musiq, as scored by `evaluate score`)",
            "bin_rule": "bin = searchsorted(edges, input_musiq, side='right'); t = t_per_bin[bin]",
            "fitted_on": {"data": "FFHQ val, official OSDFace, normal prompt; all rows, no folds",
                          "eval_dir": os.path.abspath(eval_dir), "levels": levels, "ts": ts_used,
                          "n_rows": len(rows), "n_per_level": n_level}}


def load_rule(path: str) -> dict:
    with open(path) as fh:
        rule = json.load(fh)
    miss = [k for k in RULE_KEYS if k not in rule]
    if miss:
        raise ValueError(f"{path}: not a rule file (missing {miss})")
    if len(rule["t_per_bin"]) != len(rule["edges"]) + 1:
        raise ValueError(f"{path}: {len(rule['t_per_bin'])} timesteps for {len(rule['edges'])} edges")
    if list(rule["edges"]) != sorted(rule["edges"]):
        raise ValueError(f"{path}: edges are not sorted")
    return rule


def needed_ts(rule: dict, base_t: int | None = None) -> list[int]:
    return sorted(set(int(t) for t in rule["t_per_bin"]) | {int(rule["t_fixed"] if base_t is None else base_t)})


def choose_t(rule: dict, f) -> np.ndarray:
    b = np.searchsorted(np.asarray(rule["edges"], dtype=np.float64), np.asarray(f, dtype=np.float64), side="right")
    return np.asarray(rule["t_per_bin"], dtype=np.int64)[b]


# ----------------------------------------------------------------------------- apply
def _check_names(what: str, got, expect: set) -> None:
    got = set(got)
    if got != expect:
        raise ValueError(f"{what}: image names differ from the input scores: missing {sorted(expect - got)[:5]} "
                         f"({len(expect - got)}), extra {sorted(got - expect)[:5]} ({len(got - expect)})")


def _value(table: dict, name: str, metric: str, what: str) -> float:
    v = table[name].get(metric, math.nan)
    if not math.isfinite(v):
        raise ValueError(f"{what}: {metric!r} missing or non-finite for {name!r}")
    return v


def apply_set(rule: dict, input_scores: str, results: dict[int, str], metrics: list[str],
              base_t: int | None = None, n_boot: int = 10000, seed: int = 0) -> tuple[list[str], np.ndarray, dict, dict]:
    """-> (names, t per image, {metric: rule values}, summary dict). Raises on any missing piece."""
    base_t = int(rule["t_fixed"] if base_t is None else base_t)
    need = needed_ts(rule, base_t)
    lacking = [t for t in need if t not in results]
    if lacking:
        raise ValueError(f"the rule can output t={need}; no results given for t={lacking}")
    for t in need:
        if not os.path.isfile(f"{results[t]}/per_image.csv"):
            raise FileNotFoundError(f"t={t}: {results[t]}/per_image.csv missing")
    feat_t = read_per_image(input_scores)
    names = sorted(feat_t)
    if not names:
        raise ValueError(f"{input_scores}: no images")
    f = np.array([_value(feat_t, n, "musiq", f"input scores {input_scores}") for n in names])
    tables = {t: read_per_image(results[t]) for t in need}
    for t in need:
        _check_names(f"t={t} ({results[t]})", tables[t], set(names))
    vals = {t: {m: np.array([_value(tables[t], n, m, f"t={t} ({results[t]})") for n in names]) for m in metrics}
            for t in need}
    t_img = choose_t(rule, f)
    rule_v = {m: np.array([vals[int(t)][m][i] for i, t in enumerate(t_img)]) for m in metrics}
    ci = {}
    for m in metrics:
        r = paired_bootstrap(rule_v[m], vals[base_t][m], n_boot=n_boot, seed=seed)
        r["rule_significantly_better"] = (None if m not in DIRECTION else
                                          bool(r["hi"] < 0 if DIRECTION[m] < 0 else r["lo"] > 0))
        r["rule_significantly_worse"] = (None if m not in DIRECTION else
                                         bool(r["lo"] > 0 if DIRECTION[m] < 0 else r["hi"] < 0))
        ci[m] = r
    summary = {
        "metrics": {m: {"mean": float(rule_v[m].mean()), "std": float(rule_v[m].std()), "n": len(names)}
                    for m in metrics},
        "transfer": {"n": len(names), "input_musiq_mean": float(f.mean()), "base_t": base_t,
                     "t_share": {str(t): float(np.mean(t_img == t)) for t in need},
                     "base_means": {m: float(vals[base_t][m].mean()) for m in metrics},
                     "rule_means": {m: float(rule_v[m].mean()) for m in metrics},
                     "per_t_means": {str(t): {m: float(vals[t][m].mean()) for m in metrics} for t in need},
                     "rule_minus_base": ci, "n_boot": n_boot, "seed": seed,
                     "input_scores": os.path.abspath(input_scores),
                     "results": {str(t): os.path.abspath(results[t]) for t in need}},
        "rule": rule,
    }
    return names, t_img, rule_v, summary


def build_rule_images(names: list[str], t_img, images: dict[int, str], out_dir: str, paths) -> int:
    """{out_dir}/{name}.ext -> the output of the chosen t (absolute symlinks). Existing links must match."""
    need = sorted(set(int(t) for t in t_img))
    lacking = [t for t in need if t not in images]
    if lacking:
        raise ValueError(f"no --images folder for t={lacking}")
    idx = {t: _index_images(images[t]) for t in need}
    for t in need:
        _check_names(f"images t={t} ({images[t]})", idx[t], set(names))
    d = assert_writable(out_dir, paths)       # check the folder, not the links (they resolve to the outputs)
    os.makedirs(d, exist_ok=True)
    want = {}
    for n, t in zip(names, t_img):
        src = os.path.realpath(idx[int(t)][n])
        want[n + os.path.splitext(src)[1]] = src
    extra = set(os.listdir(d)) - set(want)
    if extra:
        raise FileExistsError(f"{d} has files the rule did not pick, e.g. {sorted(extra)[:5]}")
    for fn, src in want.items():
        dst = os.path.join(d, fn)
        if os.path.lexists(dst):
            if os.path.realpath(dst) != src:
                raise FileExistsError(f"{dst} exists and does not point to {src}")
            continue
        os.symlink(src, dst)
    return len(want)


def _t_dirs(specs: list[str] | None, what: str) -> dict[int, str]:
    out = {}
    for s in specs or []:
        t, sep, d = s.partition("=")
        if not sep or not d:
            raise ValueError(f"{what} expects T=DIR, got {s!r}")
        if int(t) in out:
            raise ValueError(f"{what}: t={t} given twice")
        out[int(t)] = d
    return out


def cmd_apply(args, paths) -> int:
    rule = load_rule(args.rule)
    results = _t_dirs(args.result, "--result")
    input_scores = args.input_scores
    if args.ffhq_level:
        if results or input_scores:
            raise ValueError("--ffhq_level fills --input_scores and --result; do not give them too")
        E = paths.eval_dir
        input_scores = adaptive_t.input_dir(E, args.ffhq_level)
        results = {t: adaptive_t.result_dir(E, args.ffhq_level, t) for t in needed_ts(rule, args.base_t)}
    if not input_scores:
        raise ValueError("give --input_scores (or --ffhq_level)")
    out = assert_writable(args.out_dir, paths)
    names, t_img, rule_v, summary = apply_set(rule, input_scores, results, args.metrics, args.base_t,
                                              args.n_boot, args.seed)
    summary["transfer"]["label"] = args.label or os.path.basename(out.rstrip("/"))
    summary["transfer"]["rule_file"] = os.path.abspath(args.rule)
    if args.images:
        n = build_rule_images(names, t_img, _t_dirs(args.images, "--images"), f"{out}/images", paths)
        summary["transfer"]["rule_images"] = f"{out}/images"
        print(f"linked {n} images into {out}/images")
    os.makedirs(out, exist_ok=True)
    lines = ["name," + ",".join(args.metrics)]
    lines += [n + "," + ",".join(repr(float(rule_v[m][i])) for m in args.metrics) for i, n in enumerate(names)]
    with open(assert_writable(f"{out}/per_image.csv", paths), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    f = read_per_image(input_scores)
    with open(assert_writable(f"{out}/choice.csv", paths), "w") as fh:
        fh.write("name,input_musiq,t\n" + "\n".join(f"{n},{f[n]['musiq']!r},{int(t)}" for n, t in zip(names, t_img)) + "\n")
    atomic_write_json(f"{out}/summary.json", summary, paths)
    tr = summary["transfer"]
    print(f"{tr['label']}: n {tr['n']}, input MUSIQ {tr['input_musiq_mean']:.2f}, t share {tr['t_share']}")
    for m, r in tr["rule_minus_base"].items():
        print(f"  {m}: rule - t{tr['base_t']} {r['mean_diff']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}]")
    return 0


# ----------------------------------------------------------------------------- report
def _fid(d: str):
    sj = os.path.join(d, "summary.json")
    if not os.path.isfile(sj):
        return None
    with open(sj) as fh:
        return json.load(fh).get("fid", {}).get("value")


def report_markdown(rule: dict, sets: list[tuple[str, str]]) -> tuple[str, dict]:
    fo = rule.get("fitted_on", {})
    md = ["# Transfer check of the adaptive-timestep rule", "",
          f"Frozen rule (objective {rule['objective']}, MUSIQ guard {rule['guard']}): input-MUSIQ bin edges "
          f"{[round(e, 2) for e in rule['edges']]} -> t {rule['t_per_bin']} (baseline t={rule['t_fixed']}).",
          f"Fitted once on {fo.get('data', '?')}: levels {fo.get('levels')}, timesteps {fo.get('ts')}, "
          f"{fo.get('n_rows')} rows. Applied unchanged below.", "",
          "Each cell: rule minus fixed t=399, mean and 95% paired-bootstrap CI over images "
          "(lower is better for lpips/dists/deg, higher for musiq/clipiqa); * = rule significantly better, "
          "! = significantly worse. FID is one number per set (no CI). 'fixed t=...' columns: every image at that t.", ""]
    out = {}
    for label, d in sets:
        sj = os.path.join(d, "summary.json")
        if not os.path.isfile(sj):
            md += [f"## {label}", "", f"(missing: {sj}; did a step fail?)", ""]
            out[label] = None
            continue
        with open(sj) as fh:
            tr = json.load(fh)["transfer"]
        base = tr["base_t"]
        share = ", ".join(f"t={t}: {v:.1%}" for t, v in tr["t_share"].items())
        other = [t for t in tr["per_t_means"] if t != str(base)]   # fixed other t, for context
        md += [f"## {label}", "", f"n = {tr['n']}; input MUSIQ mean {tr['input_musiq_mean']:.2f}; images per t: {share}", "",
               f"| metric | t={base} | rule | rule - t={base} [95% CI] | " + " | ".join(f"fixed t={t}" for t in other) + " |",
               "|---|---|---|---|" + "---|" * len(other)]
        for m, r in tr["rule_minus_base"].items():
            flag = "*" if r.get("rule_significantly_better") else ("!" if r.get("rule_significantly_worse") else "")
            md.append(f"| {m} | {tr['base_means'][m]:.4f} | {tr['rule_means'][m]:.4f} | "
                      f"{r['mean_diff']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}]{flag} | "
                      + " | ".join(f"{tr['per_t_means'][t][m]:.4f}" for t in other) + " |")
        fb, fr = _fid(tr["results"][str(base)]), _fid(d)
        fo = [_fid(tr["results"][t]) for t in other]
        if fb is not None or fr is not None:
            diff = f"{fr - fb:+.3f}" if fb is not None and fr is not None else "n/a"
            md.append(f"| FID | {fb if fb is None else round(fb, 3)} | {fr if fr is None else round(fr, 3)} | {diff} (no CI) | "
                      + " | ".join("" if v is None else f"{v:.3f}" for v in fo) + " |")
        md.append("")
        out[label] = {**tr, "fid_base": fb, "fid_rule": fr}
    return "\n".join(md) + "\n", out


def cmd_report(args, paths) -> int:
    rule = load_rule(args.rule)
    sets = []
    for s in args.set:
        name, sep, d = s.partition("=")
        if not sep or not d:
            raise ValueError(f"--set expects NAME=DIR, got {s!r}")
        sets.append((name, d))
    md, out = report_markdown(rule, sets)
    if args.notes:
        md += "\n" + "\n".join(f"- {n}" for n in args.notes) + "\n"
    rp = assert_writable(args.out, paths)
    os.makedirs(os.path.dirname(rp), exist_ok=True)
    with open(rp, "w") as fh:
        fh.write(md)
    atomic_write_json(os.path.splitext(args.out)[0] + ".json", {"rule": rule, "sets": out}, paths)
    print(md)
    return 0


# ----------------------------------------------------------------------------- cli
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    fp = sub.add_parser("fit")
    fp.add_argument("--levels", nargs="+", default=["clean", "sev0", "sev1", "sev2", "sev3", "sev4", "sev5"])
    fp.add_argument("--ts", type=int, nargs="+", default=[99, 199, 299, 399, 499])
    fp.add_argument("--objective", default="lpips")
    fp.add_argument("--n_bins", type=int, default=5)
    fp.add_argument("--guard", type=float, default=0.5)
    fp.add_argument("--out", required=True, help="rule JSON")

    tp = sub.add_parser("ts")
    tp.add_argument("--rule", required=True)

    pp = sub.add_parser("apply")
    pp.add_argument("--rule", required=True)
    pp.add_argument("--input_scores", default=None, help="score dir with per_image.csv holding the input's musiq")
    pp.add_argument("--result", action="append", metavar="T=DIR", help="score dir of the outputs at timestep T")
    pp.add_argument("--images", action="append", metavar="T=DIR", help="output image dir at timestep T (optional)")
    pp.add_argument("--ffhq_level", default=None, help="official FFHQ level from the adaptive_t layout (in-sample)")
    pp.add_argument("--metrics", nargs="+", required=True)
    pp.add_argument("--base_t", type=int, default=None, help="default: the rule's t_fixed (399)")
    pp.add_argument("--label", default=None)
    pp.add_argument("--n_boot", type=int, default=10000)
    pp.add_argument("--seed", type=int, default=0)
    pp.add_argument("--out_dir", required=True)

    rp = sub.add_parser("report")
    rp.add_argument("--rule", required=True)
    rp.add_argument("--set", action="append", required=True, metavar="NAME=DIR", help="apply out_dir")
    rp.add_argument("--notes", nargs="*", default=[])
    rp.add_argument("--out", required=True, help="report .md (a .json with the same stem is written too)")
    for p in (fp, tp, pp, rp):
        add_path_args(p)
    args = ap.parse_args(argv)
    paths = paths_from_args(args)

    if args.cmd == "fit":
        rule = fit(paths.eval_dir, args.levels, args.ts, args.objective, args.n_bins, args.guard)
        out = assert_writable(args.out, paths)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        atomic_write_json(out, rule, paths)
        print(json.dumps({k: rule[k] for k in ("edges", "t_per_bin", "t_needed", "objective")}))
        return 0
    if args.cmd == "ts":
        print(" ".join(str(t) for t in needed_ts(load_rule(args.rule))))
        return 0
    if args.cmd == "apply":
        return cmd_apply(args, paths)
    return cmd_report(args, paths)


if __name__ == "__main__":
    sys.exit(main())

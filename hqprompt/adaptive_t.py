"""Idea 2b (CPU, reads scored outputs only): does the best one-step timestep depend on how degraded the input is,
and does a per-image timestep rule beat the fixed t=399?

Inputs (per_image.csv from `evaluate score`), for every level L in clean, sev0..sev5 and every t in --ts:
  t=399, sev{k}   -> {eval}/sweep/sev{k}/off_normal      (overnight sweep)
  t!=399, sev0    -> {eval}/tsweep/t{t}_normal           (overnight timestep probe; sev0 = the val LQ set)
  otherwise       -> {eval}/tsev/{L}/t{t}
Input quality (the rule's only feature, no reference needed at test time): MUSIQ of the input image,
  sev{k} -> {eval}/sweep/sev{k}/lq_input, clean -> {eval}/tsev/clean/input.

Rule: bin images by input MUSIQ (quantile edges fitted on the training fold), and in each bin pick the t with the
lowest mean objective (lpips or deg) among the t whose bin mean MUSIQ is at least MUSIQ(t=399) - guard. Two-fold
cross-validation split by face id (the same face at all levels is in one fold), so every reported number is
out-of-fold. Compared with fixed t=399 by paired bootstrap over all (level, face) pairs and per level.
Also reported: the per-level oracle (best single t per level, chosen on all data, so optimistic).
Writes {eval}/adaptive_t/{report.md, summary.json, per_level_t.csv[, curves.png]}.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np

from hqprompt.common import atomic_write_json
from hqprompt.evaluate import DIRECTION, paired_bootstrap, read_per_image
from hqprompt.paths import add_path_args, assert_writable, paths_from_args

T_FIXED = 399
METRICS = ("lpips", "dists", "deg", "musiq")


def result_dir(eval_dir: str, level: str, t: int) -> str:
    if t == T_FIXED and level.startswith("sev"):
        return f"{eval_dir}/sweep/{level}/off_normal"
    if level == "sev0":
        return f"{eval_dir}/tsweep/t{t}_normal"
    return f"{eval_dir}/tsev/{level}/t{t}"


def input_dir(eval_dir: str, level: str) -> str:
    return f"{eval_dir}/tsev/clean/input" if level == "clean" else f"{eval_dir}/sweep/{level}/lq_input"


def load(eval_dir: str, levels: list[str], ts: list[int]) -> tuple[dict, dict, list[str]]:
    """-> (res[level][t] = {name: {metric: v}}, feat[level] = {name: musiq}, missing dirs)."""
    res, feat, missing = {}, {}, []
    for L in levels:
        fi = input_dir(eval_dir, L)
        if not os.path.isfile(f"{fi}/per_image.csv"):
            missing.append(fi)
            continue
        feat[L] = {n: r["musiq"] for n, r in read_per_image(fi).items()}
        res[L] = {}
        for t in ts:
            d = result_dir(eval_dir, L, t)
            if os.path.isfile(f"{d}/per_image.csv"):
                res[L][t] = read_per_image(d)
            else:
                missing.append(d)
        if T_FIXED not in res[L]:
            missing.append(f"{L}: no t={T_FIXED} baseline, level dropped")
            del res[L], feat[L]
    return res, feat, missing


def build_table(res: dict, feat: dict, ts: list[int]) -> tuple[list[tuple[str, str]], np.ndarray, np.ndarray, list[int]]:
    """Rows = (level, name) present at every t of that level and with all METRICS. -> (rows, X (n,T,M), f (n,), ts)."""
    common_ts = sorted(set.intersection(*[set(v) for v in res.values()])) if res else []
    ts = [t for t in ts if t in common_ts]
    rows, X, f = [], [], []
    for L in res:
        names = set.intersection(*[set(res[L][t]) for t in ts]) & set(feat[L])
        for n in sorted(names):
            vals = [[res[L][t][n].get(m, math.nan) for m in METRICS] for t in ts]
            if np.all(np.isfinite(vals)) and math.isfinite(feat[L][n]):
                rows.append((L, n))
                X.append(vals)
                f.append(feat[L][n])
    return rows, np.asarray(X, dtype=np.float64), np.asarray(f, dtype=np.float64), ts


def fit_rule(X: np.ndarray, f: np.ndarray, ts: list[int], objective: str, n_bins: int, guard: float) -> dict:
    mi, oi, ti = METRICS.index("musiq"), METRICS.index(objective), ts.index(T_FIXED)
    edges = np.quantile(f, np.linspace(0, 1, n_bins + 1)[1:-1]) if n_bins > 1 else np.array([])
    b = np.searchsorted(edges, f, side="right")
    choice = []
    for k in range(n_bins):
        m = b == k
        if not m.any():
            choice.append(T_FIXED)
            continue
        mean = X[m].mean(0)                                   # (T, M)
        ok = mean[:, mi] >= mean[ti, mi] - guard
        score = mean[:, oi] * (1 if DIRECTION[objective] < 0 else -1)   # lower score is better
        score = np.where(ok, score, np.inf)
        choice.append(ts[int(np.argmin(score))])
    return {"edges": edges.tolist(), "t_per_bin": choice}


def apply_rule(rule: dict, f: np.ndarray, ts: list[int]) -> np.ndarray:
    b = np.searchsorted(np.asarray(rule["edges"]), f, side="right")
    return np.array([ts.index(rule["t_per_bin"][k]) for k in b])


def fold_of(names: list[str]) -> np.ndarray:
    """Fold by face id (stable across levels): even id -> 0, odd -> 1."""
    return np.array([int(n) % 2 for n in names])


def boot(a, b, seed=0) -> dict:
    return paired_bootstrap(a, b, n_boot=10000, seed=seed)


def fmt_ci(r: dict) -> str:
    return f"{r['mean_diff']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}]"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--levels", nargs="+", default=["clean", "sev0", "sev1", "sev2", "sev3", "sev4", "sev5"])
    ap.add_argument("--ts", type=int, nargs="+", default=[99, 199, 299, 399, 499])
    ap.add_argument("--objectives", nargs="+", default=["lpips", "deg"])
    ap.add_argument("--n_bins", type=int, default=5)
    ap.add_argument("--guard", type=float, default=0.5, help="allowed drop in bin mean MUSIQ vs t=399")
    ap.add_argument("--out_dir", default=None, help="default {eval_dir}/adaptive_t")
    add_path_args(ap)
    args = ap.parse_args(argv)
    paths = paths_from_args(args)
    E = paths.eval_dir
    out = assert_writable(args.out_dir or f"{E}/adaptive_t", paths)
    os.makedirs(out, exist_ok=True)

    res, feat, missing = load(E, args.levels, args.ts)
    rows, X, f, ts = build_table(res, feat, args.ts)
    if not rows or T_FIXED not in ts:
        raise SystemExit(f"no usable data (missing: {missing[:10]})")
    levels = [L for L in args.levels if L in res]
    lev = np.array([r[0] for r in rows])
    names = [r[1] for r in rows]
    ti = ts.index(T_FIXED)
    md = ["# Adaptive timestep (idea 2b)", "",
          f"Levels: {levels}; timesteps: {ts} (t={T_FIXED} is the trained one). Official OSDFace, normal prompt.",
          f"Rows used: {len(rows)} (level, face) pairs. Missing inputs: {len(missing)}"
          + (f" (first: {missing[:5]})" if missing else ""), ""]

    # ---- 1. mean metric per level and t
    csv = ["level,t," + ",".join(METRICS) + ",n"]
    md += ["## 1. Mean metrics per level and timestep", "",
           "| level | input MUSIQ | t | " + " | ".join(METRICS) + " |", "|---|---|---|" + "---|" * len(METRICS)]
    per_level = {}
    for L in levels:
        m = lev == L
        per_level[L] = {}
        for j, t in enumerate(ts):
            mean = X[m, j].mean(0)
            per_level[L][t] = dict(zip(METRICS, map(float, mean)))
            csv.append(f"{L},{t}," + ",".join(f"{v:.6f}" for v in mean) + f",{int(m.sum())}")
            star = " **(trained)**" if t == T_FIXED else ""
            md.append(f"| {L} | {f[m].mean():.1f} | {t}{star} | " + " | ".join(f"{v:.4f}" for v in mean) + " |")
    md.append("")

    summary = {"levels": levels, "ts": ts, "n_rows": len(rows), "missing": missing, "per_level": per_level,
               "guard": args.guard, "n_bins": args.n_bins, "objectives": {}}
    for obj in args.objectives:
        oi = METRICS.index(obj)
        # ---- 2. per-level oracle (optimistic: chosen on all data)
        md += [f"## Objective: {obj}", "", "### Per-level best single t (chosen on all data; optimistic)", "",
               f"| level | best t | {obj} at best | {obj} at 399 | MUSIQ at best | MUSIQ at 399 |", "|---|---|---|---|---|---|"]
        oracle = {}
        for L in levels:
            pl = per_level[L]
            ok = [t for t in ts if pl[t]["musiq"] >= pl[T_FIXED]["musiq"] - args.guard]
            best = min(ok, key=lambda t: pl[t][obj] * (1 if DIRECTION[obj] < 0 else -1))
            oracle[L] = best
            md.append(f"| {L} | {best} | {pl[best][obj]:.4f} | {pl[T_FIXED][obj]:.4f} | "
                      f"{pl[best]['musiq']:.2f} | {pl[T_FIXED]['musiq']:.2f} |")
        md.append("")

        # ---- 3. cross-validated per-image rule from input MUSIQ
        fold = fold_of(names)
        chosen = np.full(len(rows), -1)
        rules = []
        for k in (0, 1):
            tr, te = fold != k, fold == k
            rule = fit_rule(X[tr], f[tr], ts, obj, args.n_bins, args.guard)
            rules.append(rule)
            chosen[te] = apply_rule(rule, f[te], ts)
        sel = X[np.arange(len(rows)), chosen]               # (n, M) out-of-fold choice
        base = X[:, ti]
        md += ["### Per-image rule from input MUSIQ (2-fold CV by face id; out-of-fold)", "",
               f"Bins: {args.n_bins} quantiles of input MUSIQ; MUSIQ guard {args.guard}.", ""]
        for k, r in enumerate(rules):
            md.append(f"- rule fitted on fold {1 - k}: edges {[round(e, 1) for e in r['edges']]} -> t {r['t_per_bin']}")
        md += ["", "Rule minus fixed t=399 (mean, 95% paired-bootstrap CI):", "",
               "| level | n | " + " | ".join(METRICS) + " | t chosen (share) |", "|---|---|" + "---|" * len(METRICS) + "---|"]
        cv = {}
        for L in levels + ["ALL"]:
            m = np.ones(len(rows), bool) if L == "ALL" else lev == L
            cis = {mt: boot(sel[m, j], base[m, j]) for j, mt in enumerate(METRICS)}
            share = {ts[c]: round(float(np.mean(chosen[m] == c)), 2) for c in np.unique(chosen[m])}
            cv[L] = {"ci": cis, "t_share": share}
            md.append(f"| {L} | {int(m.sum())} | " + " | ".join(fmt_ci(cis[mt]) for mt in METRICS) + f" | {share} |")
        md.append("")
        # per-level oracle applied per image (for comparison with the rule)
        o_idx = np.array([ts.index(oracle[L]) for L in lev])
        osel = X[np.arange(len(rows)), o_idx]
        ocis = {mt: boot(osel[:, j], base[:, j]) for j, mt in enumerate(METRICS)}
        md += ["Per-level oracle minus fixed t=399, all rows: "
               + ", ".join(f"{mt} {fmt_ci(ocis[mt])}" for mt in METRICS), ""]
        summary["objectives"][obj] = {"oracle_t": oracle, "oracle_vs_399": ocis, "rules": rules, "cv": cv}

    md += ["Lower is better for lpips/dists/deg; higher for MUSIQ. sev0 = the training degradation; sev1 is mild,",
           "sev5 severe; clean = the HQ face itself. The per-level oracle knows the level, the rule does not."]
    with open(assert_writable(f"{out}/report.md", paths), "w") as fh:
        fh.write("\n".join(md) + "\n")
    with open(assert_writable(f"{out}/per_level_t.csv", paths), "w") as fh:
        fh.write("\n".join(csv) + "\n")
    atomic_write_json(f"{out}/summary.json", summary, paths)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axs = plt.subplots(1, 3, figsize=(15, 4))
        for ax, mt in zip(axs, ("lpips", "deg", "musiq")):
            for L in levels:
                ax.plot(ts, [per_level[L][t][mt] for t in ts], marker="o", label=L)
            ax.axvline(T_FIXED, color="gray", ls="--", lw=0.8)
            ax.set_xlabel("timestep t"), ax.set_title(mt)
        axs[0].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(assert_writable(f"{out}/curves.png", paths), dpi=120)
    except Exception as e:  # plotting is optional
        print(f"(no plot: {type(e).__name__}: {e})")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())

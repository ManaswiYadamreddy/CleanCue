"""Collect the overnight analyses into tables and plots (CPU only; missing pieces are skipped, not fatal).

Reads (all under {out_root}/eval/):
  sweep/sev{k}/{model}/summary.json, sweep/sev{k}/diff_*.json, sweep/sev{k}/cmp_*.json
  interp/{pair}_a{alpha}/summary.json, interp/sanity_*.json
  tsweep/t{t}_{variant}/summary.json, tsweep/diff_t{t}.json
  vae_bound/summary.json, row2/summary.json
Writes {out_root}/eval/overnight_report/{report.md, *.csv, *.png}.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys

from hqprompt.paths import add_path_args, assert_writable, paths_from_args

METRICS = ("lpips", "dists", "deg", "lmd", "musiq")


def _load(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _means(summary_path):
    s = _load(summary_path)
    return {m: s["metrics"][m]["mean"] for m in METRICS if s and m in s["metrics"]} if s else None


def _fmt(v, m=""):
    if v is None:
        return "-"
    return f"{v:.4f}" if m in ("lpips", "dists", "") else f"{v:.3f}"


def _sig(r) -> str:
    """'*' = a significantly better, '!' = a significantly worse (CI excludes 0 on the bad side)."""
    if r.get("a_significantly_better"):
        return "*"
    d = r.get("direction")
    worse = d is not None and (r["lo"] > 0 if d < 0 else r["hi"] < 0)
    return "!" if worse else ""


def _write(path, text, paths):
    p = assert_writable(path, paths)
    with open(p, "w") as f:
        f.write(text)


def sweep_section(ev, out, paths, lines, plots):
    sevs = sorted(int(m.group(1)) for d in glob.glob(f"{ev}/sweep/sev*") if (m := re.search(r"sev(\d+)$", d)))
    if not sevs:
        lines.append("## 1. Severity sweep\n\n(no results)\n")
        return
    levels = (_load(f"{paths.out_root}/sweep/levels.json") or {}).get("levels", {})
    models = ["lq_input", "off_normal", "off_shuffled", "off_zero_embed", "row2", "row3", "row4", "row6"]
    lines.append("## 1. Severity sweep (does the prompt matter more when the input carries less information?)\n")
    lines.append("sev0 = the training degradation (existing LQ set); sev1-5 = our ladder: "
                 + "; ".join(f"sev{k} {v}" for k, v in levels.items()) + "\n")
    csv = ["sev,model," + ",".join(METRICS)]
    for m in ("deg", "lpips", "musiq"):
        lines.append(f"\n**{m}** (mean over 500 val faces)\n")
        lines.append("| sev | " + " | ".join(models) + " |")
        lines.append("|---" * (len(models) + 1) + "|")
        for k in sevs:
            row = []
            for md in models:
                v = _means(f"{ev}/sweep/sev{k}/{md}/summary.json")
                row.append(_fmt(v.get(m) if v else None, m))
            lines.append(f"| {k} | " + " | ".join(row) + " |")
    for k in sevs:
        for md in models:
            v = _means(f"{ev}/sweep/sev{k}/{md}/summary.json")
            if v:
                csv.append(f"{k},{md}," + ",".join(str(v.get(m, "")) for m in METRICS))
    _write(f"{out}/sweep_metrics.csv", "\n".join(csv) + "\n", paths)

    diffs = ["off_normal_vs_off_shuffled", "off_normal_vs_off_zero_embed", "row2_vs_row3", "row2_vs_row4", "row2_vs_row6"]
    lines.append("\n**Prompt sensitivity**: mean LPIPS between the two output sets (same input, different prompt/model)\n")
    lines.append("| sev | " + " | ".join(diffs) + " |")
    lines.append("|---" * (len(diffs) + 1) + "|")
    dcsv = ["sev," + ",".join(diffs)]
    dvals = {d: [] for d in diffs}
    for k in sevs:
        row = []
        for d in diffs:
            j = _load(f"{ev}/sweep/sev{k}/diff_{d}.json")
            v = j["lpips"]["mean"] if j else None
            dvals[d].append(v)
            row.append(_fmt(v))
        lines.append(f"| {k} | " + " | ".join(row) + " |")
        dcsv.append(f"{k}," + ",".join("" if v is None else str(v) for v in [dvals[d][-1] for d in diffs]))
    _write(f"{out}/sweep_diffs.csv", "\n".join(dcsv) + "\n", paths)

    cmps = ["row4_vs_row2", "row3_vs_row2", "row6_vs_row2", "off_shuffled_vs_off_normal"]
    lines.append("\n**Paired bootstrap** (a - b, 95% CI; * = a significantly better, ! = significantly worse)\n")
    lines.append("| sev | comparison | " + " | ".join(("lpips", "deg", "musiq")) + " |")
    lines.append("|---|---|---|---|---|")
    gap = {c: [] for c in cmps}
    for k in sevs:
        for c in cmps:
            j = _load(f"{ev}/sweep/sev{k}/cmp_{c}.json")
            if not j:
                gap[c].append(None)
                continue
            cells = []
            for m in ("lpips", "deg", "musiq"):
                r = j["metrics"].get(m)
                cells.append("-" if not r else f"{r['mean_diff']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}]"
                             + _sig(r))
            gap[c].append(j["metrics"].get("deg", {}).get("mean_diff"))
            lines.append(f"| {k} | {c} | " + " | ".join(cells) + " |")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        for d in diffs:
            ys = dvals[d]
            ax[0].plot([s for s, y in zip(sevs, ys) if y is not None], [y for y in ys if y is not None], "o-", label=d)
        ax[0].set_xlabel("severity"); ax[0].set_ylabel("mean LPIPS between outputs"); ax[0].set_title("prompt sensitivity")
        ax[0].legend(fontsize=7)
        for c in cmps[:3]:
            ys = gap[c]
            ax[1].plot([s for s, y in zip(sevs, ys) if y is not None], [y for y in ys if y is not None], "o-", label=c)
        ax[1].axhline(0, color="gray", lw=0.8)
        ax[1].set_xlabel("severity"); ax[1].set_ylabel("Deg difference (a - b, deg)"); ax[1].set_title("gain vs row 2")
        ax[1].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(assert_writable(f"{out}/sweep.png", paths), dpi=130)
        plots.append("sweep.png")
    except Exception as e:  # plotting is optional
        lines.append(f"\n(plot failed: {e})\n")


def interp_section(ev, out, paths, lines, plots):
    runs = sorted(glob.glob(f"{ev}/interp/*_a*"))
    lines.append("\n## 2. Row 2 <-> row 6 interpolation (perception-distortion)\n")
    if not runs:
        lines.append("(no results)\n")
        return
    pts = {}
    for d in runs:
        m = re.search(r"/([^/]+)_a(-?[\d.]+)$", d)
        v = _means(f"{d}/summary.json")
        if m and v:
            pts.setdefault(m.group(1), []).append((float(m.group(2)), v))
    csv = ["pair,alpha," + ",".join(METRICS)]
    for pair, rows in sorted(pts.items()):
        rows.sort()
        lines.append(f"\n**{pair}** (alpha 0 = row 2, 1 = row 6, >1 extrapolates)\n")
        lines.append("| alpha | " + " | ".join(METRICS) + " |")
        lines.append("|---" * (len(METRICS) + 1) + "|")
        for a, v in rows:
            lines.append(f"| {a:g} | " + " | ".join(_fmt(v.get(m), m) for m in METRICS) + " |")
            csv.append(f"{pair},{a}," + ",".join(str(v.get(m, "")) for m in METRICS))
    for f in sorted(glob.glob(f"{ev}/interp/sanity_*.json")):
        j = _load(f)
        if j:
            lines.append(f"\nsanity {os.path.basename(f)}: mean LPIPS {j['lpips']['mean']:.5f}, "
                         f"max |diff| q95 {j['mean_abs_diff_01']['q95']:.5f} (should be ~0)")
    _write(f"{out}/interp_metrics.csv", "\n".join(csv) + "\n", paths)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        for pair, rows in sorted(pts.items()):
            for j, (x, y) in enumerate((("deg", "musiq"), ("lpips", "musiq"))):
                xs, ys = [v[x] for _, v in rows], [v[y] for _, v in rows]
                ax[j].plot(xs, ys, "o-", label=pair)
                for (a, _), xx, yy in zip(rows, xs, ys):
                    ax[j].annotate(f"{a:g}", (xx, yy), fontsize=7)
                ax[j].set_xlabel(f"{x} (lower = less distortion)"); ax[j].set_ylabel(f"{y} (higher = better perception)")
        ax[0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(assert_writable(f"{out}/interp.png", paths), dpi=130)
        plots.append("interp.png")
    except Exception as e:
        lines.append(f"\n(plot failed: {e})\n")


def tsweep_section(ev, out, paths, lines, plots):
    lines.append("\n## 3. Timestep probe (official model; t=399 is the trained value, others are out of distribution)\n")
    ts = sorted({int(m.group(1)) for d in glob.glob(f"{ev}/tsweep/t*_*") if (m := re.search(r"/t(\d+)_", d))})
    if not ts:
        lines.append("(no results)\n")
        return
    lines.append("| t | normal deg | normal lpips | normal musiq | zero_embed deg | LPIPS(normal vs zero_embed) |")
    lines.append("|---|---|---|---|---|---|")
    csv = ["t,variant," + ",".join(METRICS)]
    sens = []
    for t in ts:
        n, z = _means(f"{ev}/tsweep/t{t}_normal/summary.json"), _means(f"{ev}/tsweep/t{t}_zero_embed/summary.json")
        dj = _load(f"{ev}/tsweep/diff_t{t}.json")
        s = dj["lpips"]["mean"] if dj else None
        sens.append(s)
        lines.append(f"| {t} | {_fmt(n and n.get('deg'), 'deg')} | {_fmt(n and n.get('lpips'), 'lpips')} | "
                     f"{_fmt(n and n.get('musiq'), 'musiq')} | {_fmt(z and z.get('deg'), 'deg')} | {_fmt(s)} |")
        for var, v in (("normal", n), ("zero_embed", z)):
            if v:
                csv.append(f"{t},{var}," + ",".join(str(v.get(m, "")) for m in METRICS))
    _write(f"{out}/tsweep_metrics.csv", "\n".join(csv) + "\n", paths)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(5.5, 4))
        ax.plot([t for t, s in zip(ts, sens) if s is not None], [s for s in sens if s is not None], "o-")
        ax.set_xlabel("timestep t"); ax.set_ylabel("LPIPS(normal prompt vs zero embedding)")
        ax.set_title("prompt sensitivity vs timestep (official)")
        fig.tight_layout()
        fig.savefig(assert_writable(f"{out}/tsweep.png", paths), dpi=130)
        plots.append("tsweep.png")
    except Exception as e:
        lines.append(f"\n(plot failed: {e})\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    add_path_args(ap)
    paths = paths_from_args(ap.parse_args(argv))
    ev = f"{paths.out_root}/eval"
    out = assert_writable(f"{ev}/overnight_report", paths)
    os.makedirs(out, exist_ok=True)
    lines, plots = ["# Overnight analysis report\n"], []
    vb, r2 = _means(f"{ev}/vae_bound/summary.json"), _means(f"{ev}/row2/summary.json")
    lines.append("## 0. VAE ceiling (HQ -> VAE encode/decode) vs row 2\n")
    lines.append("| | " + " | ".join(METRICS) + " |\n|---" * 1 + "|---" * len(METRICS) + "|")
    for name, v in (("VAE ceiling", vb), ("row 2", r2)):
        lines.append(f"| {name} | " + " | ".join(_fmt(v.get(m) if v else None, m) for m in METRICS) + " |")
    for fn in (sweep_section, interp_section, tsweep_section):
        try:
            fn(ev, out, paths, lines, plots)
        except Exception as e:
            lines.append(f"\n({fn.__name__} failed: {e!r})\n")
    lines.append("\n## 4. Anchor-free fine-tunes (--w_anchor 0)\n")
    for f in ("row4_noanchor_vs_row2_noanchor", "row2_noanchor_vs_row2"):
        j = _load(f"{ev}/{f}.json")
        if not j:
            lines.append(f"- {f}: (no result)")
            continue
        cells = [f"{m} {r['mean_diff']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}]" + _sig(r)
                 for m, r in sorted(j["metrics"].items())]
        lines.append(f"- {f}: " + "; ".join(cells))
    j = _load(f"{ev}/diff_row2na_vs_row4na.json")
    lines.append(f"- output difference row2_noanchor vs row4_noanchor: mean LPIPS "
                 + (f"{j['lpips']['mean']:.4f} (anchored rows: 0.004)" if j else "(no result)"))
    lines.append("\nPlots: " + (", ".join(plots) or "none"))
    _write(f"{out}/report.md", "\n".join(lines) + "\n", paths)
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())

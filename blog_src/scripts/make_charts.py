"""Blog charts. Reads the files copied from SCC into ./w and writes PNGs to docs/figures."""
import csv, json, os, sys, collections
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from PIL import Image

W = os.path.join(os.path.dirname(os.path.abspath(__file__)), "w")
OUT = "/Users/manaswiyadamreddy/Documents/CleanCue/docs/figures"
os.makedirs(OUT, exist_ok=True)

# ---- style ----
TXT, TXT2, GRID = "#191919", "#666666", "#e8e8e8"
C = dict(official="#257de0", baseline="#f47230", loss3d="#00b894", cleancode="#6a4ce2",
         idclean="#ee7fac", control="#9a9a9a", fixed="#9a9a9a")
NOISE = "#efefef"
RAMP = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96", "#0e3d7e"]
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 10.5, "axes.titlesize": 11.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.labelsize": 10.5, "axes.edgecolor": "#bdbdbd", "axes.labelcolor": TXT, "text.color": TXT,
    "xtick.color": TXT2, "ytick.color": TXT2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "legend.frameon": False, "legend.fontsize": 9.5, "figure.facecolor": "white", "axes.facecolor": "white",
    "lines.linewidth": 2, "lines.markersize": 6.5, "axes.titlepad": 10,
})
FIGW = 7.6
DPI = 200


def jl(p):
    return json.load(open(os.path.join(W, p)))


def save(fig, name):
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=DPI, facecolor="white", bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    im = Image.open(path).convert("RGB")
    im.quantize(colors=128, method=Image.MEDIANCUT, dither=Image.NONE).save(path, optimize=True)
    print(name, im.size, os.path.getsize(path) // 1024, "KB")


def cmp(p, m):
    d = jl(p)["metrics"][m]
    return d["mean_diff"], d["lo"], d["hi"]


def noise_band(ax, lo, hi, label=None, horizontal=True):
    if horizontal:
        ax.axhspan(lo, hi, color=NOISE, zorder=0, lw=0)
    else:
        ax.axvspan(lo, hi, color=NOISE, zorder=0, lw=0)


# ---------------------------------------------------------------- 1 prompt sensitivity
def prompt_sensitivity():
    d = lambda f: jl("eval/diag/" + f)["lpips"]["mean"]
    items = [
        ("Official: another face's codes", d("official_normal_vs_shuffled.json"), C["official"]),
        ("Official: codes replaced by padding", d("official_normal_vs_zero_code.json"), C["official"]),
        ("Official: prompt set to zero", d("official_normal_vs_zero_embed.json"), C["official"]),
        ("Baseline vs fixed-prompt fine-tune", d("row2_vs_row3.json"), C["fixed"]),
        ("Baseline vs clean-code fine-tune", d("row2_vs_row4.json"), C["cleancode"]),
    ]
    off_err = jl("eval/sweep/sev0/off_normal/summary.json")["metrics"]["lpips"]["mean"]
    base_err = jl("eval/row2/summary.json")["metrics"]["lpips"]["mean"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(FIGW, 3.6), gridspec_kw=dict(width_ratios=[1.0, 0.85], wspace=0.25))
    y = np.arange(len(items))[::-1]
    for yi, (lab, v, col) in zip(y, items):
        a.barh(yi, v, height=0.55, color=col)
        a.text(v + 0.004, yi, f"{v:.3f}", va="center", fontsize=9.5, color=TXT)
    a.axvline(off_err, color=TXT, lw=1.2, ls="--")
    a.text(off_err - 0.004, y[-1] - 0.35, f"for scale: error\nvs true face\n{off_err:.3f}", ha="right", va="bottom",
           fontsize=8.5, color=TXT2)
    a.set_yticks(y, [i[0] for i in items], fontsize=9.3)
    a.set_xlim(0, 0.27)
    a.set_ylim(-0.6, len(items) - 0.1)
    a.set_xlabel("LPIPS between the two outputs")
    a.set_title("Training damage", fontsize=10.5)
    fig.suptitle("Changing the prompt barely changes the output", x=0.0, ha="left", y=1.03, fontsize=11.5, fontweight="bold")
    a.grid(axis="y", visible=False)
    # right: across damage levels
    rows = list(csv.DictReader(open(os.path.join(W, "eval/overnight_report/sweep_diffs.csv"))))
    xs = [int(r["sev"]) for r in rows]
    lines_r = []
    for key, lab, col, ls in [("off_normal_vs_off_zero_embed", "Official: prompt set to zero", C["official"], "--"),
                              ("row2_vs_row4", "Baseline vs clean-code", C["cleancode"], "-"),
                              ("off_normal_vs_off_shuffled", "Official: another face's codes", C["official"], "-")]:
        vs = [float(r[key]) for r in rows]
        b.plot(xs, vs, color=col, ls=ls, marker="o", ms=5, label=lab)
        lines_r.append((lab, vs, col))
    b.legend(loc="upper left", fontsize=8.6, handlelength=2.2)
    b.set_xticks(xs, ["train", "1", "2", "3", "4", "5"])
    b.set_xlabel("Damage level (1 mild ... 5 severe)")
    b.set_ylim(0, 0.045)
    b.set_xlim(-0.3, 5.3)
    b.set_title("Across damage levels", fontsize=10.5)
    b.set_ylabel("LPIPS between the two outputs")
    fig.text(0.0, -0.06, f"500 FFHQ test faces. For scale, the restored output differs from the true face by LPIPS {off_err:.3f} "
             f"(official) / {base_err:.3f} (baseline fine-tune).", fontsize=8.5, color=TXT2)
    save(fig, "prompt_sensitivity.png")
    return dict(items=[(i[0], round(i[1], 4)) for i in items], off_err=off_err, base_err=base_err,
                sweep={r["sev"]: (r["off_normal_vs_off_shuffled"], r["off_normal_vs_off_zero_embed"], r["row2_vs_row4"]) for r in rows})


# ---------------------------------------------------------------- 2 token attention
def token_attention():
    s = jl("probes/attn/summary.json")
    tn = s["token_norms"]
    code = tn["official"]["real_code_token_rms"]["mean"]
    pad = tn["official"]["pad_token_rms"]
    clip = tn["clip"]["non_bos_rms"]["mean"]
    rows = [r for r in csv.DictReader(open(os.path.join(W, "probes/attn/per_layer.csv"))) if r["model"] == "official"]
    ent = collections.defaultdict(dict)
    for r in rows:
        ent[r["condition"]][int(r["layer_index"])] = float(r["entropy_ratio"])
    names = s["attn2_layers"]
    def short(n):
        p = n.split(".")
        if p[0] == "mid_block":
            return "mid"
        return ("down " if p[0] == "down_blocks" else "up ") + f"{p[1]}.{p[3]}"
    order = [i for i, n in enumerate(names) if n.startswith("down")] + \
            [i for i, n in enumerate(names) if n.startswith("mid")] + \
            [i for i, n in enumerate(names) if n.startswith("up")]
    fig, (a, b) = plt.subplots(1, 2, figsize=(FIGW, 3.4), gridspec_kw=dict(width_ratios=[0.8, 1.6], wspace=0.35))
    labs = ["code\ntokens", "padding\ntoken", "CLIP\ntext"]
    vals = [code, pad, clip]
    cols = [C["official"], C["control"], TXT2]
    a.bar(range(3), vals, color=cols, width=0.6)
    for i, v in enumerate(vals):
        a.text(i, v * 1.25, f"{v:.3f}" if v < 0.1 else f"{v:.2f}", ha="center", fontsize=9.5)
    a.set_yscale("log"); a.set_ylim(0.01, 3)
    a.set_xticks(range(3), labs, fontsize=9)
    a.set_ylabel("Token size (RMS, log scale)")
    a.set_title(f"Tokens are ~{clip / code:.0f}x quieter")
    a.grid(axis="x", visible=False)
    x = np.arange(len(order))
    yc = [ent["real_g1"][i] for i in order]
    yt = [ent["clip_face"][i] for i in order]
    b.plot(x, yc, color=C["official"], marker="o", ms=5, lw=1.5, label="OSDFace code prompt")
    b.plot(x, yt, color=TXT2, marker="s", ms=5, lw=1.5, label='CLIP text ("a photo of a face")')
    b.axhline(1, color=TXT, lw=0.8, ls=":")
    b.text(len(order) - 0.6, 1.02, "perfectly flat", ha="right", va="bottom", fontsize=8.5, color=TXT2)
    b.set_xticks(x, [short(names[i]) for i in order], rotation=60, fontsize=8)
    b.set_ylim(0, 1.12)
    b.set_ylabel("Attention flatness\n(entropy / maximum)")
    b.set_title("Cross-attention spreads evenly over the codes")
    b.legend(loc="center left", bbox_to_anchor=(0.0, 0.5))
    b.grid(axis="x", visible=False)
    fig.text(0.0, -0.13, "Official OSDFace, 100 FFHQ test faces, 16 cross-attention layers of the UNet in order "
             "(down, middle, up). 1.0 = attention is spread equally over all 77 tokens.", fontsize=8.5, color=TXT2)
    save(fig, "token_attention.png")
    L = s["layers"]["official"]
    return dict(code=code, pad=pad, clip=clip, ratio=clip / code, ent_code_mean=L["real_g1"]["entropy_ratio_mean"],
                n_gt95=L["real_g1"]["n_layers_entropy_ratio_gt_0.95"], ent_clip_face=L["clip_face"]["entropy_ratio_mean"],
                ent_clip_empty=L["clip_empty"]["entropy_ratio_mean"], min_code=L["real_g1"]["entropy_ratio_min"])


# ---------------------------------------------------------------- 3 gain
def gain():
    t = jl("probes/attn/summary.json")["gain_sweep"]["official"]["table"]
    g = [r["gain"] for r in t]
    shuf = [r["lpips_real_vs_shuf"] for r in t]
    gt = [r["lpips_real_to_gt"] for r in t]
    fig, (a, b) = plt.subplots(1, 2, figsize=(FIGW, 3.4), gridspec_kw=dict(wspace=0.3))
    a.plot(g, gt, color=TXT, marker="o", label="error vs true face")
    a.plot(g, shuf, color=C["official"], marker="o", label="change when codes are\nswapped with another face's")
    a.set_xscale("log"); a.set_xticks(g, [f"x{int(v)}" for v in g]); a.minorticks_off()
    for gi, v in zip(g, shuf):
        a.text(gi, v + 0.03, f"{v:.3f}", ha="center", fontsize=8.5, color=C["official"])
    for gi, v in zip(g[:2], gt[:2]):
        a.text(gi, v - 0.055, f"{v:.3f}", ha="center", fontsize=8.5, color=TXT)
    a.set_ylim(0, 0.72)
    a.set_xlabel("Prompt gain at inference (tokens multiplied by)")
    a.set_ylabel("LPIPS")
    a.set_title("Louder prompt at inference", fontsize=10.5)
    fig.suptitle("A louder prompt makes codes matter, but training turns it back down", x=0.0, ha="left", y=1.03,
                 fontsize=11.5, fontweight="bold")
    a.legend(loc="upper left", fontsize=8.8)
    for run, lab, col in [("lq_l3d0_tg3_wa0.3_plr0.001_s0", "OSDFace's own codes", C["baseline"]),
                          ("hq_true_l3d0_tg3_wa0.3_plr0.001_s0", "clean-image codes (oracle)", C["cleancode"])]:
        arr = np.loadtxt(os.path.join(W, f"runs/{run}.gain.txt"))
        b.plot(arr[:, 0], arr[:, 1], color=col, lw=1.8)
        yoff = 0.28 if "own" in lab else -0.32
        b.text(9900, arr[-1, 1] + yoff, f"{lab}: ends at {arr[-1, 1]:.2f}", va="center", ha="right", fontsize=8.8, color=TXT)
    b.axhline(1, color=TXT, lw=0.8, ls=":")
    b.text(4400, 2.3, "dotted line: gain 1 =\nofficial loudness", fontsize=8.5, color=TXT2)
    b.set_xlim(0, 10000); b.set_ylim(0, 3.2)
    b.set_xticks([0, 2500, 5000, 7500, 10000], ["0", "2.5k", "5k", "7.5k", "10k"])
    b.set_xlabel("Training step")
    b.set_ylabel("Learned prompt gain")
    b.set_title("Learnable gain during fine-tuning", fontsize=10.5)
    fig.text(0.0, -0.07, "Left: official OSDFace, 100 FFHQ test faces. Right: two fine-tunes with a learnable gain "
             "(starting at 3), same GPU and seed.", fontsize=8.5, color=TXT2)
    save(fig, "gain.png")
    return dict(gain=g, shuf=shuf, gt=gt)


# ---------------------------------------------------------------- 4 code info
def code_info():
    s = jl("checks/code_info/lq_double/summary.json")
    sm, pr = s["summary"], s["pairs"]
    fig, ax = plt.subplots(figsize=(FIGW, 3.4))
    groups = [("Codes of the damaged image", "lq_codes_of_lq", "hq_codes_of_lq", "hq_codes_of_lq__minus__lq_codes_of_lq"),
              ("Codes of the clean image", "lq_codes_of_clean", "hq_codes_of_clean", "hq_codes_of_clean__minus__lq_codes_of_clean")]
    w = 0.34
    for gi, (lab, lq, hq, pk) in enumerate(groups):
        for k, (key, col, name) in enumerate([(lq, C["official"], "OSDFace's codebook (trained on damaged faces)"),
                                              (hq, C["cleancode"], "clean-face codebook")]):
            v = sm[key]["lpips"]
            ax.bar(gi + (k - 0.5) * w * 1.08, v, width=w, color=col, label=name if gi == 0 else None)
            ax.text(gi + (k - 0.5) * w * 1.08, v + 0.008, f"{v:.3f}", ha="center", fontsize=9.5)
        dd = pr[pk]["lpips"]
        sig = not (dd["lo"] <= 0 <= dd["hi"])
        ax.text(gi, 0.47, f"clean-face minus OSDFace: {dd['mean_diff']:+.3f}\n[{dd['lo']:+.3f}, {dd['hi']:+.3f}]"
                + (" (clean-face worse)" if sig and dd["mean_diff"] > 0 else " (no difference)" if not sig else ""),
                ha="center", fontsize=8.8, color=TXT2)
    nc = sm["no_codes"]["lpips"]
    ax.set_xticks([0, 1], [g[0] for g in groups])
    ax.set_ylim(0, 0.55)
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylabel("Reconstruction error, LPIPS\n(lower is better)")
    ax.set_title("Clean-face codes carry no more face information")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=9)
    ax.grid(axis="x", visible=False)
    fig.text(0.0, -0.12, f"Same small decoder trained from scratch on each code map (4,000 FFHQ faces), tested on 500. "
             f"No codes at all: {nc:.2f}. 95% paired-bootstrap CI in brackets.", fontsize=8.5, color=TXT2)
    save(fig, "code_info.png")
    return dict(summary={k: round(v["lpips"], 4) for k, v in sm.items()},
                pairs={k: (round(v["lpips"]["mean_diff"], 4), round(v["lpips"]["lo"], 4), round(v["lpips"]["hi"], 4)) for k, v in pr.items()})


# ---------------------------------------------------------------- 5 inversion
def boot_ci(x, n=10000, seed=0):
    r = np.random.default_rng(seed)
    x = np.asarray(x)
    m = r.choice(x, (n, len(x))).mean(1)
    return np.percentile(m, [2.5, 97.5])


def inversion():
    s = jl("probes/invert/summary.json")
    R = s["results"]
    rows = list(csv.DictReader(open(os.path.join(W, "probes/invert/curves.csv"))))
    by = collections.defaultdict(list)
    for r in rows:
        by[(r["method"], r["id"])].append((int(r["step"]), float(r["lpips_train"])))
    per = {m: [v[0][1] - min(x[1] for x in v) for (mm, i), v in by.items() if mm == m]
           for m in ["prompt_free", "prompt_ball", "latent_free", "latent_ball", "simplex"]}
    items = [("Latent, free", "latent_free", TXT2),
             ("Latent, size-limited (10%)", "latent_ball", TXT2),
             ("Prompt, free", "prompt_free", C["official"]),
             ("Prompt, size-limited", "prompt_ball", C["official"]),
             ("One shared prompt for all faces", "universal", C["official"]),
             ("Best mixture of real codes", "simplex", C["cleancode"])]
    lf = R["latent_free"]["delta"]["mean"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(FIGW, 3.5), gridspec_kw=dict(width_ratios=[1.35, 1], wspace=0.3))
    y = np.arange(len(items))[::-1]
    for yi, (lab, key, col) in zip(y, items):
        v = R[key]["delta"]["mean"]
        a.barh(yi, v, height=0.55, color=col)
        if key in per:
            lo, hi = boot_ci(per[key])
            a.errorbar(v, yi, xerr=[[v - lo], [hi - v]], fmt="none", ecolor=TXT, lw=1, capsize=2.5)
            xe = hi
        else:
            xe = v
        a.text(xe + 0.004, yi, f"{v:.3f}  ({v / lf:.0%})", va="center", fontsize=9)
    a.set_yticks(y, [i[0] for i in items], fontsize=9.5)
    a.set_xlim(0, 0.25)
    a.set_xlabel("Improvement in LPIPS after optimising\n(higher = more control)")
    a.grid(axis="y", visible=False)
    steps = list(range(0, 101, 10))
    for key, lab, col, ls in [("latent_free", "latent, free", TXT2, "-"), ("prompt_free", "prompt, free", C["official"], "-"),
                              ("prompt_ball", "prompt, limited", C["official"], "--"), ("simplex", "real codes", C["cleancode"], "-")]:
        M = np.array([[dict(v)[st] for st in steps] for (mm, i), v in by.items() if mm == key])
        mu = M.mean(0)
        b.plot(steps, mu, color=col, ls=ls, lw=1.8)
        b.text(98, mu[-1] + (0.012 if key != "prompt_ball" else -0.016), lab, va="center", ha="right", fontsize=8.8)
    b.set_xlim(0, 100); b.set_ylim(0, 0.26)
    b.set_xlabel("Optimisation step")
    b.set_ylabel("LPIPS to true face\n(lower is better)")
    b.set_title("Optimisation curves (mean)", fontsize=10.5)
    a.set_title("What can each knob achieve?", fontsize=10.5)
    fig.suptitle("The prompt channel can steer the output; real codes cannot", x=0.0, ha="left", y=1.03,
                 fontsize=11.5, fontweight="bold")
    fig.text(0.0, -0.17, f"Official OSDFace, 32 FFHQ test faces, each optimised for 100 steps against its true face (start: LPIPS "
             f"{R['init_lpips']['mean']:.3f}).\nPercent = share of the free-latent improvement. Error bars: 95% bootstrap CI over faces; "
             "the shared prompt is one number (trained on 400 other faces).", fontsize=8.5, color=TXT2)
    save(fig, "inversion.png")
    return {k: round(R[k]["delta"]["mean"], 4) for _, k, _ in items} | dict(init=R["init_lpips"]["mean"],
            share=s["results"]["controllability_share"])


# ---------------------------------------------------------------- 6 identity prompt
def idprompt():
    P = "eval/idprompt/"
    seed = cmp("eval/row2_s1_vs_row2_s0.json", "deg")
    panels = [
        ("vs the same training without identity", [("From the clean photo (oracle)", P + "cmp_idhq_vs_row2_noanchor.json", C["idclean"]),
                                                  ("From the damaged photo (control)", P + "cmp_idlq_vs_row2_noanchor.json", C["control"])]),
        ("own identity vs another face's", [("From the clean photo (oracle)", P + "cmp_idhq_vs_idhq_idswap.json", C["idclean"]),
                                            ("From the damaged photo (control)", P + "cmp_idlq_vs_idlq_idswap.json", C["control"])]),
    ]
    fig, axs = plt.subplots(1, 2, figsize=(FIGW, 2.7), sharey=True, gridspec_kw=dict(wspace=0.08))
    out = {}
    for ax, (title, its) in zip(axs, panels):
        ax.axvspan(seed[1], seed[2], color=NOISE, lw=0, zorder=0)
        ax.axvline(0, color=TXT, lw=0.9)
        for yi, (lab, f, col) in zip([1, 0], its):
            m, lo, hi = cmp(f, "deg")
            out[f.split("/")[-1]] = (round(m, 3), round(lo, 3), round(hi, 3))
            ax.errorbar(m, yi, xerr=[[m - lo], [hi - m]], fmt="o", color=col, ecolor=col, ms=8, lw=2, capsize=3,
                        mec="white", mew=1.5)
            ax.text(m, yi + 0.22, f"{m:+.2f}°" if abs(m) >= 0.01 else f"{m:+.3f}°", ha="center", fontsize=9.5)
        ax.set_title(title, fontsize=10.5, loc="center")
        ax.set_xlim(-0.36, 0.12)
        ax.set_ylim(-0.5, 1.6)
        ax.set_xlabel("Change in identity angle, degrees\n(lower is better)")
        ax.grid(axis="y", visible=False)
    axs[0].set_yticks([1, 0], ["From the clean photo\n(oracle)", "From the damaged photo\n(control)"])
    axs[1].text(seed[2] + 0.005, -0.38, "seed noise", fontsize=8.5, color=TXT2)
    fig.suptitle("Identity tokens help only when they come from the clean photo", x=0.0, ha="left", y=1.1,
                 fontsize=11.5, fontweight="bold")
    d1 = jl(P + "diff_idhq_vs_idswap.json")["lpips"]["mean"]; d2 = jl(P + "diff_idlq_vs_idswap.json")["lpips"]["mean"]
    fig.text(0.0, -0.3, f"500 FFHQ test faces, 95% paired-bootstrap CIs. Grey band: gap between two training runs of the baseline "
             f"[{seed[1]:+.3f}, {seed[2]:+.3f}].\nSwapping in another face's identity changes the output by LPIPS {d1:.4f} "
             f"(clean-photo tokens) / {d2:.4f} (damaged-photo tokens).", fontsize=8.5, color=TXT2)
    save(fig, "idprompt.png")
    return out | dict(seed=seed, swapdiff=(d1, d2))


# ---------------------------------------------------------------- 7 loss3d tradeoff
def loss3d_tradeoff():
    rows = list(csv.DictReader(open(os.path.join(W, "eval/overnight_report/interp_metrics.csv"))))
    fig, ax = plt.subplots(figsize=(FIGW, 4.1))
    res = {}
    for pair, ls, mk, lab in [("s0", "-", "o", "seed 0"), ("s1", "--", "s", "seed 1")]:
        rr = [r for r in rows if r["pair"] == pair]
        a = [float(r["alpha"]) for r in rr]; m = [float(r["musiq"]) for r in rr]; d = [float(r["deg"]) for r in rr]
        res[pair] = list(zip(a, m, d))
        ax.plot(m, d, color=C["loss3d"], ls=ls, lw=1.6, zorder=2)
        for ai, mi, di in zip(a, m, d):
            col = C["baseline"] if ai == 0 else C["loss3d"]
            face = col if ai in (0, 1) else "white"
            ax.plot(mi, di, marker=mk, ms=8 if ai in (0, 1) else 6, color=col, mfc=face, mec=col, mew=1.6, zorder=3, ls="none")
    s0 = {a: (m, d) for a, m, d in res["s0"]}
    ax.annotate("baseline fine-tune\n(mix 0)", s0[0.0], xytext=(74.165, 31.605), fontsize=9,
                ha="center", arrowprops=dict(arrowstyle="-", color=TXT2, lw=0.8))
    ax.annotate("3D-loss model\n(mix 1)", s0[1.0], xytext=(74.045, 31.455), fontsize=9,
                ha="center", arrowprops=dict(arrowstyle="-", color=TXT2, lw=0.8))
    ax.annotate("extrapolated\n(mix 2)", s0[2.0], xytext=(73.985, 31.385), fontsize=9,
                ha="center", arrowprops=dict(arrowstyle="-", color=TXT2, lw=0.8))
    l1 = jl("eval/row6_l3d0.1/summary.json")["metrics"]
    ax.plot(l1["musiq"]["mean"], l1["deg"]["mean"], marker="D", ms=7, color=TXT, mfc="white", mew=1.5, ls="none", zorder=4)
    ax.annotate("trained with\nweight 0.1", (l1["musiq"]["mean"], l1["deg"]["mean"]),
                xytext=(74.255, 31.43), fontsize=9, ha="center",
                arrowprops=dict(arrowstyle="-", color=TXT2, lw=0.8))
    # seed noise scale bar
    sm = abs(cmp("eval/row2_s1_vs_row2_s0.json", "musiq")[0])
    sdlo, sdhi = cmp("eval/row2_s1_vs_row2_s0.json", "deg")[1:]
    x0, y0 = 74.02, 31.57
    ax.plot([x0, x0 + sm], [y0, y0], color=TXT2, lw=2, solid_capstyle="butt")
    ax.plot([x0, x0], [y0 + sdlo, y0 + sdhi], color=TXT2, lw=2, solid_capstyle="butt")
    ax.text(x0 + sm / 2, y0 - 0.025, f"seed noise: two baseline runs\n(MUSIQ gap {sm:.3f}; identity CI ±{max(abs(sdlo), sdhi):.3f}°)",
            fontsize=8.3, color=TXT2, va="top", ha="center")
    ax.invert_xaxis()
    ax.set_xlabel("Realism, MUSIQ (higher is better; axis reversed)")
    ax.set_ylabel("Identity angle, degrees\n(lower is better)")
    ax.set_title("More 3D loss: identity improves, realism drops")
    hand = [Line2D([], [], color=C["loss3d"], ls="-", marker="o", mfc="white", label="mix of the two fine-tunes, seed 0"),
            Line2D([], [], color=C["loss3d"], ls="--", marker="s", mfc="white", label="seed 1")]
    ax.legend(handles=hand, loc="lower left")
    fig.text(0.0, -0.05, "500 FFHQ test faces (training damage). Mix a: weights = baseline + a x (3D-loss model - baseline), "
             "a = 0 ... 2; a > 1 extrapolates.", fontsize=8.5, color=TXT2)
    save(fig, "loss3d_tradeoff.png")
    return dict(res=res, l01=(l1["musiq"]["mean"], l1["deg"]["mean"]), seed_musiq=sm, seed_deg=(sdlo, sdhi))


# ---------------------------------------------------------------- 8 severity
def severity():
    seedD = cmp("eval/row2_s1_vs_row2_s0.json", "deg")
    seedM = cmp("eval/row2_s1_vs_row2_s0.json", "musiq")
    fig, (a, b) = plt.subplots(1, 2, figsize=(FIGW, 3.3), gridspec_kw=dict(wspace=0.45))
    xs = np.arange(6)
    out = {}
    for ax, met, sd, title, ylab in [(a, "deg", seedD, "Identity: gain at every level", "Change in identity angle, degrees\n(lower is better)"),
                                     (b, "musiq", seedM, "Realism (MUSIQ): a small cost", "Change in MUSIQ\n(higher is better)")]:
        band = max(abs(sd[1]), abs(sd[2]))
        ax.axhspan(-band, band, color=NOISE, lw=0, zorder=0)
        ax.axhline(0, color=TXT, lw=0.9)
        for off, key, col, lab in [(-0.1, "row6_vs_row2", C["loss3d"], "3D-loss model"),
                                   (0.1, "row4_vs_row2", C["cleancode"], "clean-code fine-tune")]:
            v = [cmp(f"eval/sweep/sev{s}/cmp_{key}.json", met) for s in range(6)]
            out[(met, key)] = [tuple(round(x, 3) for x in t) for t in v]
            m = np.array([t[0] for t in v]); lo = np.array([t[1] for t in v]); hi = np.array([t[2] for t in v])
            ax.errorbar(xs + off, m, yerr=[m - lo, hi - m], fmt="o", color=col, ms=6.5, lw=1.8, capsize=2.5,
                        mec="white", mew=1.2, label=lab)
        ax.set_xticks(xs, ["train", "1", "2", "3", "4", "5"])
        ax.set_xlabel("Damage level")
        ax.set_title(title, fontsize=10.5)
        ax.set_ylabel(ylab)
        ax.grid(axis="x", visible=False)
    a.set_ylim(-0.32, 0.08)
    b.set_ylim(-0.45, 0.1)
    a.text(5.3, band if False else max(abs(seedD[1]), abs(seedD[2])) + 0.008, "seed noise", ha="right", fontsize=8.3, color=TXT2)
    b.legend(loc="lower left", bbox_to_anchor=(0.0, 0.12), fontsize=8.8)
    fig.text(0.0, -0.17, "Each model minus the baseline fine-tune, 500 FFHQ test faces per level, 95% paired-bootstrap CIs.\n"
             "Grey band: gap between two baseline training runs (CI bounds, measured on the training damage only).", fontsize=8.5,
             color=TXT2)
    save(fig, "severity.png")
    return out | dict(seedD=seedD, seedM=seedM)


# ---------------------------------------------------------------- 9 timestep sweep
def timestep_sweep():
    rows = list(csv.DictReader(open(os.path.join(W, "eval/adaptive_t/per_level_t.csv"))))
    by = collections.defaultdict(dict)
    for r in rows:
        by[r["level"]][int(r["t"])] = r
    vae = jl("eval/vae_bound/summary.json") if os.path.exists(os.path.join(W, "eval/vae_bound/summary.json")) else None
    levels = [("clean", "clean input", RAMP[0], "-"), ("sev1", "level 1", RAMP[1], "-"), ("sev2", "level 2", RAMP[2], "-"),
              ("sev3", "level 3", RAMP[3], "-"), ("sev4", "level 4", RAMP[4], "-"), ("sev5", "level 5", RAMP[5], "-"),
              ("sev0", "training damage", TXT, "--")]
    fig, axs = plt.subplots(1, 3, figsize=(FIGW, 3.5), gridspec_kw=dict(wspace=0.42))
    for ax, met, title in zip(axs, ["lpips", "deg", "musiq"],
                              ["Error to true face, LPIPS\n(lower is better)", "Identity angle, degrees\n(lower is better)",
                               "Realism, MUSIQ\n(higher is better)"]):
        for lv, lab, col, ls in levels:
            ts = sorted(by[lv])
            ax.plot(ts, [float(by[lv][t][met]) for t in ts], color=col, ls=ls, marker="o", ms=4, lw=1.6, label=lab)
        ax.axvline(399, color=TXT2, lw=0.8, ls=":")
        ax.set_xticks([99, 199, 299, 399, 499], ["99", "199", "299", "399", "499"], fontsize=8.5)
        ax.set_xlabel("Timestep t")
        ax.set_title(title, fontsize=10, loc="left")
        ax.grid(axis="x", visible=False)
    axs[0].text(405, 0.57, "OSDFace\nuses 399", fontsize=8, color=TXT2)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=7, fontsize=8.6, handlelength=1.6, columnspacing=1.0)
    fig.suptitle("Smaller timestep: much more faithful on clean or mildly damaged inputs; less realistic on heavy damage",
                 x=0.0, ha="left", y=1.05, fontsize=11, fontweight="bold")
    fig.text(0.0, -0.12, "Official OSDFace, 500 FFHQ test faces per curve.", fontsize=8.5, color=TXT2)
    save(fig, "timestep_sweep.png")
    return {lv: {t: (round(float(by[lv][t]["lpips"]), 4), round(float(by[lv][t]["deg"]), 2), round(float(by[lv][t]["musiq"]), 2))
                 for t in sorted(by[lv])} for lv, *_ in levels}


# ---------------------------------------------------------------- 10 timestep rule
def timestep_rule():
    cv = jl("eval/adaptive_t/summary.json")["objectives"]["lpips"]["cv"]
    rows = []
    for lv, lab in [("clean", "clean input"), ("sev0", "training damage"), ("sev1", "level 1"), ("sev2", "levels 2-5")]:
        c = cv[lv]["ci"]
        rows.append(("FFHQ, official (cross-validated)", lab, {m: (c[m]["mean_diff"], c[m]["lo"], c[m]["hi"]) for m in ("lpips", "deg", "musiq")},
                     cv[lv]["t_share"].get("299", 0.0), C["official"]))
    for s, lab in [("off_celeba_clean", "clean input"), ("off_celeba_sev1", "level 1"), ("off_celeba_sev2", "level 2"),
                   ("off_celeba_heavy", "CelebA-Test damage")]:
        t = jl(f"eval/transfer_t/{s}/rule/summary.json")["transfer"]
        c = t["rule_minus_base"]
        rows.append(("CelebA, official (rule unchanged)", lab, {m: (c[m]["mean_diff"], c[m]["lo"], c[m]["hi"]) for m in ("lpips", "deg", "musiq")},
                     t["t_share"].get("299", 0.0), C["official"]))
    for s, lab in [("row2_ffhq_clean", "clean input"), ("row2_ffhq_sev0", "training damage"), ("row2_ffhq_sev1", "level 1")]:
        t = jl(f"eval/transfer_t/{s}/rule/summary.json")["transfer"]
        c = t["rule_minus_base"]
        rows.append(("FFHQ, baseline fine-tune (rule unchanged)", lab, {m: (c[m]["mean_diff"], c[m]["lo"], c[m]["hi"]) for m in ("lpips", "deg", "musiq")},
                     t["t_share"].get("299", 0.0), C["baseline"]))
    # check sev2..5 all exactly zero
    for lv in ["sev2", "sev3", "sev4", "sev5"]:
        assert all(cv[lv]["ci"][m]["mean_diff"] == 0 for m in ("lpips", "deg", "musiq")), lv
    n = len(rows)
    gaps = [0 if i == 0 or rows[i][0] == rows[i - 1][0] else 0.7 for i in range(n)]
    ys = []
    y = 0
    for g in gaps:
        y -= 1 + g
        ys.append(y)
    fig, axs = plt.subplots(1, 4, figsize=(FIGW, 5.0), sharey=True,
                            gridspec_kw=dict(width_ratios=[1, 1, 1, 0.42], wspace=0.12))
    for ax, met, title in zip(axs[:3], ["lpips", "deg", "musiq"],
                              ["LPIPS change\n(lower is better)", "Identity change, degrees\n(lower is better)", "MUSIQ change\n(higher is better)"]):
        ax.axvline(0, color=TXT, lw=0.9)
        for yi, r in zip(ys, rows):
            m, lo, hi = r[2][met]
            ax.errorbar(m, yi, xerr=[[m - lo], [hi - m]], fmt="o", color=r[4], ms=5.5, lw=1.6, capsize=2,
                        mec="white", mew=1)
        ax.set_title(title, fontsize=9.8, loc="center")
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="x", labelsize=8.5)
    axs[0].set_yticks(ys, [r[1] for r in rows], fontsize=9)
    axs[0].set_xlim(-0.05, 0.007); axs[1].set_xlim(-3.4, 0.4); axs[2].set_xlim(-0.48, 0.15)
    ax = axs[3]
    ax.set_xlim(0, 1); ax.axis("off")
    ax.set_title("switched\nto t=299", fontsize=9.8, loc="center")
    for yi, r in zip(ys, rows):
        ax.text(0.5, yi, f"{r[3]:.0%}", ha="center", va="center", fontsize=9)
    # group headers
    prev = None
    for yi, r in zip(ys, rows):
        if r[0] != prev:
            axs[0].text(-0.052, yi + 0.62, r[0], fontsize=9.3, fontweight="bold", color=TXT, ha="right",
                        transform=axs[0].transData)
            prev = r[0]
    axs[0].set_ylim(min(ys) - 0.7, max(ys) + 1.0)
    fig.suptitle("The timestep rule helps where it switches, and does nothing where it does not", x=0.0, ha="left",
                 y=1.02, fontsize=11, fontweight="bold")
    fig.text(0.0, -0.04, "Rule minus fixed t=399, mean and 95% paired-bootstrap CI. Rule: input MUSIQ above 50.68 → t=299,\n"
             "else t=399. FFHQ: 500 faces per level (2-fold cross-validation); CelebA: 3,000 faces per set.", fontsize=8.5, color=TXT2)
    save(fig, "timestep_rule.png")
    return [(r[0], r[1], {k: tuple(round(x, 4) for x in v) for k, v in r[2].items()}, round(r[3], 3)) for r in rows]


# ---------------------------------------------------------------- 11 latency
def latency():
    # CLAUDE.md, Deployment, FAST PROFILE line (L4, n=30, total p50 in ms)
    data = {"faithful (3D-loss model)": [374, 348, 166], "realistic (official + timestep rule)": [442, 427, 180]}
    backs = ["PyTorch", "TensorRT, exact", "TensorRT, fp16"]
    cols = ["#9a9a9a", C["official"], "#0f4a96"]
    fig, ax = plt.subplots(figsize=(FIGW, 2.9))
    h = 0.24
    for gi, (mode, vs) in enumerate(data.items()):
        for k, v in enumerate(vs):
            y = gi + (k - 1) * (h + 0.03)
            ax.barh(y, v, height=h, color=cols[k], label=backs[k] if gi == 0 else None)
            extra = f"  ({vs[0] / v:.1f}x faster)" if k == 2 else ""
            ax.text(v + 5, y, f"{v} ms{extra}", va="center", fontsize=9.3)
    ax.set_yticks([0, 1], list(data.keys()))
    ax.invert_yaxis()
    ax.set_xlim(0, 520)
    ax.set_xlabel("Median time per 512x512 face on an NVIDIA L4, ms (lower is better)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=9)
    ax.grid(axis="y", visible=False)
    ax.set_title("Inference speed of the two shipped configurations", pad=28)
    fig.text(0.0, -0.2, "In-process benchmark on one L4 GPU, n=30 per bar, whole pipeline (codebook encoder, VAE, UNet; the realistic mode\n"
             "also runs MUSIQ for the rule). Exact = research precision (bf16/fp32). fp16 passed a 35 dB PSNR check against research outputs.",
             fontsize=8.5, color=TXT2)
    save(fig, "latency.png")
    return data


if __name__ == "__main__":
    which = sys.argv[1:] or ["prompt_sensitivity", "token_attention", "gain", "code_info", "inversion", "idprompt",
                             "loss3d_tradeoff", "severity", "timestep_sweep", "timestep_rule", "latency"]
    res = {}
    for w in which:
        res[w] = globals()[w]()
    res = {k: ({str(kk): vv for kk, vv in v.items()} if isinstance(v, dict) else v) for k, v in res.items()}
    json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "numbers.json"), "w"), indent=1, default=str)

"""Compose blog face figures. Run with /opt/anaconda3/bin/python3 compose.py"""
import os, shutil
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

W = os.path.dirname(os.path.abspath(__file__))
IMG = os.path.join(W, "img")
CSV = os.path.join(W, "csv")
OUT = "/Users/manaswiyadamreddy/Documents/CleanCue/docs/figures"
os.makedirs(OUT, exist_ok=True)
FONT = "/System/Library/Fonts/Supplemental/Arial.ttf"
FONTB = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
NUMS = {}  # figure -> list of printed numbers (for the report)


def font(sz, bold=False):
    return ImageFont.truetype(FONTB if bold else FONT, sz)


_csv = {}


def val(rel, name, col="deg"):
    if rel not in _csv:
        _csv[rel] = pd.read_csv(os.path.join(CSV, rel, "per_image.csv"), dtype={"name": str}).set_index("name")
    return float(_csv[rel].loc[name, col])


def load(rel, size):
    return Image.open(os.path.join(IMG, rel)).convert("RGB").resize((size, size), Image.LANCZOS)


def diffmap(a_rel, b_rel, size, k=8):
    a = np.asarray(Image.open(os.path.join(IMG, a_rel)).convert("RGB"), dtype=np.float32)
    b = np.asarray(Image.open(os.path.join(IMG, b_rel)).convert("RGB"), dtype=np.float32)
    d = np.abs(a - b)
    m = float(d.mean())
    im = Image.fromarray(np.clip(d * k, 0, 255).astype(np.uint8)).resize((size, size), Image.LANCZOS)
    return im, m


def grid(name, headers, rows, tile=256, row_labels=None, footer=None, gap=8, cap_lines=1):
    """rows: list of rows; each cell = (PIL image or None, caption str or None)."""
    ncol = len(headers)
    hf, cf, lf = font(19), font(16), font(18, True)
    hh = 54 if any("\n" in h for h in headers) else 32
    lw = 120 if row_labels else 0
    caph = 8 + 20 * cap_lines
    fh = 34 if footer else 0
    Wd = lw + ncol * tile + (ncol - 1) * gap + 2 * gap
    Ht = hh + len(rows) * (tile + caph) + fh + gap
    im = Image.new("RGB", (Wd, Ht), "white")
    dr = ImageDraw.Draw(im)
    for j, h in enumerate(headers):
        x = gap + lw + j * (tile + gap) + tile / 2
        dr.multiline_text((x, hh - 6), h, font=hf, fill=(30, 30, 30), anchor="md", align="center", spacing=3)
    for i, row in enumerate(rows):
        y = hh + i * (tile + caph)
        if row_labels:
            dr.multiline_text((gap + lw / 2 - 4, y + tile / 2), row_labels[i], font=lf, fill=(30, 30, 30),
                              anchor="mm", align="center")
        for j, (cell, cap) in enumerate(row):
            x = gap + lw + j * (tile + gap)
            if cell is None:
                dr.rectangle([x, y, x + tile - 1, y + tile - 1], fill=(242, 242, 242))
                dr.multiline_text((x + tile / 2, y + tile / 2), "no clean\nphoto exists", font=cf,
                                  fill=(140, 140, 140), anchor="mm", align="center")
            else:
                im.paste(cell, (x, y))
            if cap:
                dr.multiline_text((x + tile / 2, y + tile + 4), cap, font=cf, fill=(95, 95, 95), anchor="ma",
                                  align="center", spacing=2)
    if footer:
        dr.text((Wd / 2, Ht - gap - 6), footer, font=font(15), fill=(110, 110, 110), anchor="md")
    path = os.path.join(OUT, name)
    q = 88
    while True:
        im.save(path, quality=q, optimize=True, progressive=True)
        if os.path.getsize(path) <= 245 * 1024 or q <= 60:
            break
        q -= 4
    print(name, im.size, os.path.getsize(path) // 1024, "KB q", q)


def deg(x):
    return f"identity {x:.1f}°"


HQ = "sweep/hq_val/{}.png"
LQ = "sweep/lq/sev0/{}.png"
OFF = "outputs/official/{}/images/{}.png"
R2 = "runs/lq_l3d0_s0/outputs/step_10000/lq/{}/images/{}.png"
R6 = "runs/lq_l3d0.3_s0/outputs/step_10000/lq/{}/images/{}.png"
IDS = ["23799", "03456", "67915"]

# ---------------- hero ----------------
T = 300
rows = []
for i in IDS:
    rows.append([(load(HQ.format(i), T), None), (load(LQ.format(i), T), None),
                 (load(OFF.format("ffhq_val_normal", i), T), deg(val("sweep/sev0/off_normal", i))),
                 (load(R6.format("val", i), T), deg(val("row6_l3d0.3", i)))])
grid("hero.jpg", ["Clean original", "Damaged input", "Official OSDFace", "3D-loss model (mine)"], rows, tile=T,
     footer="Identity angle = ArcFace angle between output and clean original (lower = same person).")

# ---------------- degradation ----------------
T = 220
i = IDS[0]
cells = [(load(HQ.format(i), T), None), (load(LQ.format(i), T), "random recipe")]
lv = {1: "blur 1, ×2\nnoise 3, JPEG 90", 2: "blur 2, ×4\nnoise 8, JPEG 70", 3: "blur 4, ×8\nnoise 12, JPEG 50",
      4: "blur 6, ×12\nnoise 18, JPEG 40", 5: "blur 8, ×16\nnoise 25, JPEG 30"}
for k in range(1, 6):
    cells.append((load(f"sweep/lq/sev{k}/{i}.png", T), lv[k]))
grid("degradation.jpg", ["Clean", "Training damage", "Level 1", "Level 2", "Level 3", "Level 4", "Level 5"],
     [cells], tile=T, gap=6, cap_lines=2,
     footer="Levels: Gaussian blur σ, bicubic downscale factor, noise σ (0–255), JPEG quality; then upscaled back to 512 px.")

# ---------------- swap ----------------
T = 240
rows = []
for i in IDS:
    own = OFF.format("ffhq_val_normal", i)
    sh = OFF.format("ffhq_val_shuffled", i)
    ze = OFF.format("ffhq_val_zero_embed", i)
    d1, m1 = diffmap(own, sh, T)
    d2, m2 = diffmap(own, ze, T)
    rows.append([(load(LQ.format(i), T), None),
                 (load(own, T), deg(val("sweep/sev0/off_normal", i))),
                 (load(sh, T), deg(val("sweep/sev0/off_shuffled", i))),
                 (load(ze, T), deg(val("sweep/sev0/off_zero_embed", i))),
                 (d1, f"mean |Δ| {m1:.1f} / 255"), (d2, f"mean |Δ| {m2:.1f} / 255")])
grid("swap_faces.jpg", ["Damaged input", "Own codes", "Another face's\ncodes", "Prompt removed\n(zero embedding)",
                        "|own − another|\n× 8", "|own − removed|\n× 8"], rows, tile=T, gap=6,
     footer="All outputs from official OSDFace. Difference maps are absolute pixel differences multiplied by 8.")

# ---------------- loss3d ----------------
T = 240
rows = []
for i in ["47128", "33811", "02935"]:
    d, m = diffmap(R6.format("val", i), R2.format("val", i), T)
    rows.append([(load(HQ.format(i), T), None), (load(LQ.format(i), T), None),
                 (load(R2.format("val", i), T), deg(val("row2", i))),
                 (load(R6.format("val", i), T), deg(val("row6_l3d0.3", i))),
                 (d, f"mean |Δ| {m:.1f} / 255")])
grid("loss3d_faces.jpg", ["Clean original", "Damaged input", "Baseline fine-tune", "3D-loss model",
                          "|3D-loss − baseline|\n× 8"], rows, tile=T,
     footer="The 3 test faces (of 500) with the largest identity gain; the average gain is much smaller (0.22°).")

# ---------------- drift ----------------
T = 260
rows = []
for i in IDS[:2]:
    rows.append([(load(HQ.format(i), T), None),
                 (load(OFF.format("clean_val_normal", i), T), deg(val("fixedpoint/off_clean_it1", i))),
                 (load(OFF.format("clean_val_it2_normal", i), T), deg(val("fixedpoint/off_clean_it2", i))),
                 (load(OFF.format("clean_val_it3_normal", i), T), deg(val("fixedpoint/off_clean_it3", i)))])
grid("drift.jpg", ["Clean input", "Pass 1", "Pass 2 (pass 1 fed back)", "Pass 3"], rows, tile=T,
     footer="Official OSDFace applied to an undamaged photo, then to its own output. Angles vs the clean input.")

# ---------------- timestep ----------------
T = 240
rows = []
for i in IDS[:2]:
    r = [(load(HQ.format(i), T), None)]
    for t, d in [(399, "clean_val_normal"), (299, "clean_val_normal_t299"), (199, "clean_val_normal_t199"),
                 (99, "clean_val_normal_t99")]:
        rel = f"tsev/clean/t{t}"
        r.append((load(OFF.format(d, i), T), f"{deg(val(rel, i))}\nMUSIQ {val(rel, i, 'musiq'):.1f}"))
    rows.append(r)
grid("timestep_clean.jpg", ["Clean input", "t = 399 (default)", "t = 299", "t = 199", "t = 99"], rows, tile=T,
     cap_lines=2, footer="Official OSDFace on undamaged photos with different fixed timesteps. MUSIQ: higher = sharper-looking.")

# ---------------- celeba / lfw ----------------
T = 240
rows, labels = [], []
CB = "data/CelebA/{}/{}.png"
for c in ["00000689", "00001147"]:
    rows.append([(load(CB.format("CelebA_Validation/celeba_512_validation", c), T), None),
                 (load(CB.format("Self_CelebA_Validation_v2/self_celeba_512_v2", c), T), None),
                 (load(OFF.format("celeba_normal", c), T), deg(val("benchmark/celeba/official", c))),
                 (load(R2.format("celeba", c), T), deg(val("benchmark/celeba/row2", c))),
                 (load(R6.format("celeba", c), T), deg(val("benchmark/celeba/row6", c)))])
    labels.append("CelebA")
for c in ["Alejandro_Fernandez_0001_00", "Bertie_Ahern_0001_00"]:
    m = lambda rel: f"MUSIQ {val(rel, c, 'musiq'):.1f}"
    rows.append([(None, None), (load(f"data/LFW/cropped_faces/{c}.png", T), m("benchmark/lfw/lq_input")),
                 (load(OFF.format("lfw_normal", c), T), m("benchmark/lfw/official")),
                 (load(R2.format("lfw", c), T), m("benchmark/lfw/row2")),
                 (load(R6.format("lfw", c), T), m("benchmark/lfw/row6"))])
    labels.append("LFW")
grid("celeba_lfw.jpg", ["Clean original", "Input", "Official OSDFace", "Baseline fine-tune", "3D-loss model"], rows,
     tile=T, row_labels=labels, gap=6,
     footer="CelebA: identity angle to the clean photo (lower = better). LFW (real low-quality photos): MUSIQ (higher = sharper-looking).")

# ---------------- demo ----------------
shutil.copy("/Users/manaswiyadamreddy/Documents/CleanCue/docs/readme/demo_page.jpg", os.path.join(OUT, "demo.jpg"))
print("demo.jpg", Image.open(os.path.join(OUT, "demo.jpg")).size, os.path.getsize(os.path.join(OUT, "demo.jpg")) // 1024)

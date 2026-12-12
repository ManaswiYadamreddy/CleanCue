"""Generate the three blog SVG diagrams (hand-laid-out; helpers only for boxes/arrows)."""
import sys
from xml.sax.saxutils import escape

OUT = sys.argv[1]
FONT = "Helvetica Neue, Arial, sans-serif"
STY = {
    "train": ("#dff0e0", "#3a8a4a"),
    "frozen": ("#f2f2f2", "#888888"),
    "data": ("#ffffff", "#555555"),
}
P1 = "#c8553d"   # orange-red accent
P2 = "#2c6fbb"   # blue accent
WARN = []


def tw(s, size):
    return len(s) * size * 0.55


class SVG:
    def __init__(self, w, h, title):
        self.w, self.h, self.parts = w, h, []
        self.title = title

    def add(self, s):
        self.parts.append(s)

    def text(self, x, y, s, size=13, anchor="middle", weight="normal", fill="#222", italic=False):
        st = ' font-style="italic"' if italic else ""
        self.add(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" '
                 f'font-weight="{weight}" fill="{fill}"{st}>{escape(s)}</text>')

    def box(self, x, y, w, h, kind, lines, size=13, r=8, dash=None, stroke=None, fill=None,
            first_bold=True, sw=1.5, valign="center"):
        f, s = STY.get(kind, ("#fff", "#555"))
        f = fill or f
        s = stroke or s
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{f}" '
                 f'stroke="{s}" stroke-width="{sw}"{d}/>')
        lh = size + 4
        n = len(lines)
        y0 = y + h / 2 - (n - 1) * lh / 2 + size * 0.35 if valign == "center" else y + 8 + size
        for i, ln in enumerate(lines):
            sz = size if i == 0 else size - 1
            if tw(ln, sz) > w - 10:
                WARN.append(f"{self.title}: '{ln}' ~{tw(ln, sz):.0f}px > box {w - 10}")
            self.text(x + w / 2, y0 + i * lh, ln, size=sz,
                      weight="bold" if (i == 0 and first_bold) else "normal")

    def arrow(self, pts, color="#444", dash=None, sw=1.6, marker="ah"):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        p = " ".join(f"{a},{b}" for a, b in pts)
        self.add(f'<polyline points="{p}" fill="none" stroke="{color}" stroke-width="{sw}"{d} '
                 f'marker-end="url(#{marker})"/>')

    def save(self, name):
        defs = "".join(
            f'<marker id="{mid}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" '
            f'markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{c}"/></marker>'
            for mid, c in (("ah", "#444"), ("ah1", P1), ("ah2", P2), ("ahg", "#3a8a4a")))
        svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" '
               f'width="{self.w}" height="{self.h}" font-family="{FONT}" role="img" '
               f'aria-label="{escape(self.title)}">\n<title>{escape(self.title)}</title>\n'
               f'<defs>{defs}</defs>\n<rect width="100%" height="100%" fill="#ffffff"/>\n'
               + "\n".join(self.parts) + "\n</svg>\n")
        open(f"{OUT}/{name}", "w").write(svg)

    def legend(self, x, y, items):
        cx = x
        for kind, label, dash, stroke in items:
            f, s = STY.get(kind, ("#fff", "#555"))
            dd = f' stroke-dasharray="{dash}"' if dash else ""
            self.add(f'<rect x="{cx}" y="{y - 11}" width="22" height="14" rx="3" fill="{f}" '
                     f'stroke="{stroke or s}" stroke-width="1.5"{dd}/>')
            self.text(cx + 28, y, label, size=12, anchor="start", fill="#333")
            cx += 28 + tw(label, 12) + 22
        return cx


def face_icon(svg, cx, cy, s=1.0, muted=False):
    c = "#999" if muted else "#555"
    svg.add(f'<ellipse cx="{cx}" cy="{cy}" rx="{16*s}" ry="{20*s}" fill="none" stroke="{c}" stroke-width="1.3"/>'
            f'<circle cx="{cx-6*s}" cy="{cy-5*s}" r="{1.8*s}" fill="{c}"/>'
            f'<circle cx="{cx+6*s}" cy="{cy-5*s}" r="{1.8*s}" fill="{c}"/>'
            f'<path d="M{cx-6*s},{cy+8*s} Q{cx},{cy+13*s} {cx+6*s},{cy+8*s}" fill="none" stroke="{c}" stroke-width="1.3"/>')


def face_box(svg, x, y, w, h, lines, muted=False):
    svg.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="#fff" stroke="#555" stroke-width="1.5"/>')
    face_icon(svg, x + w / 2, y + 30, 0.9, muted)
    for i, ln in enumerate(lines):
        sz = 13 if i == 0 else 12
        if tw(ln, sz) > w - 8:
            WARN.append(f"{svg.title}: face '{ln}' too wide")
        svg.text(x + w / 2, y + 68 + i * 16, ln, size=sz, weight="bold" if i == 0 else "normal")


# ---------------------------------------------------------------- pipeline.svg
def pipeline():
    s = SVG(760, 470, "OSDFace pipeline and where the two proposals plug in")
    s.text(20, 26, "How OSDFace restores a face in one step", size=15, anchor="start", weight="bold")
    # damaged face
    face_box(s, 20, 120, 92, 112, ["Damaged", "face", "512×512"], muted=True)
    # image path (row 1)
    s.box(140, 60, 140, 80, "frozen", ["VAE encoder", "(image → latent)", "64×64×4 latent"])
    # UNet
    s.add('<rect x="310" y="48" width="220" height="172" rx="8" fill="#f2f2f2" stroke="#888" stroke-width="1.5"/>')
    s.text(420, 72, "Stable Diffusion UNet", size=13, weight="bold")
    s.text(420, 90, "(predicts the noise in a latent)", size=12)
    s.text(420, 112, "one step at fixed t = 399", size=12)
    s.text(420, 128, "16 transformer blocks", size=12)
    s.text(420, 144, "+ OSDFace's LoRA (866 M)", size=12)
    s.box(320, 158, 200, 48, "train", ["+ our new LoRA, 3.3 M", "(small extra trainable weights)"], size=12)
    s.box(560, 60, 100, 80, "frozen", ["VAE decoder", "(latent →", "image)"])
    face_box(s, 680, 120, 72, 112, ["Restored", "face"])
    # prompt path (row 2)
    s.box(140, 280, 150, 76, "frozen", ["Codebook encoder", "dictionary learned on", "damaged faces · 29 M"], size=12)
    s.box(310, 280, 120, 76, "data", ["77 codes", "from a 16×16 grid;", "1,024 entries"], size=12)
    s.box(460, 280, 160, 76, "train", ["Prompt projection", "2-layer MLP", "512 → 1024, 0.4 M"], size=12)
    # arrows
    s.arrow([(112, 160), (126, 160), (126, 100), (138, 100)])
    s.arrow([(112, 200), (126, 200), (126, 318), (138, 318)])
    s.arrow([(280, 100), (308, 100)])
    s.arrow([(530, 100), (558, 100)])
    s.arrow([(660, 100), (670, 100), (670, 176), (678, 176)])
    s.arrow([(290, 318), (308, 318)])
    s.arrow([(430, 318), (458, 318)])
    s.arrow([(540, 280), (540, 250), (500, 250), (500, 222)])
    s.text(548, 247, "prompt tokens", size=12, anchor="start", fill="#333")
    s.text(548, 262, "(enter via cross-attention)", size=12, anchor="start", fill="#333")
    # Proposal 1 callout
    s.add(f'<rect x="132" y="272" width="166" height="92" rx="10" fill="none" stroke="{P1}" stroke-width="2" stroke-dasharray="6 4"/>')
    s.box(20, 386, 330, 44, "data", ["Proposal 1: swap the codebook", "use codes from a dictionary learned on clean faces"],
          size=12, stroke=P1, dash="6 4", fill="#fbeeea")
    s.arrow([(215, 384), (215, 366)], color=P1, marker="ah1")
    # Proposal 2 callout
    s.box(440, 386, 300, 44, "data", ["Proposal 2: 3D face-shape loss", "restored vs clean face, training only"],
          size=12, stroke=P2, dash="6 4", fill="#eaf1fa")
    s.arrow([(716, 234), (716, 384)], color=P2, marker="ah2", dash="4 3")
    # legend
    s.legend(20, 458, [("train", "trained by me", None, None), ("frozen", "official OSDFace, frozen", None, None),
                       ("data", "data", None, None)])
    s.text(740, 458, "M = million parameters", size=12, anchor="end", fill="#555")
    s.save("pipeline.svg")


# ---------------------------------------------------------------- training.svg
def training():
    s = SVG(760, 520, "Training setup shared by every model")
    s.text(20, 26, "One training recipe for every model", size=15, anchor="start", weight="bold")
    face_box(s, 20, 70, 92, 112, ["Damaged", "face"], muted=True)
    s.box(140, 86, 130, 80, "frozen", ["Codebook", "encoder", "→ 256 codes"])
    s.box(298, 86, 160, 80, "train", ["Prompt projection", "(retrained) 0.4 M", "+ token positions 0.26 M"], size=12)
    s.add('<rect x="486" y="58" width="172" height="136" rx="8" fill="#f2f2f2" stroke="#888" stroke-width="1.5"/>')
    s.text(572, 80, "VAE + UNet, one step", size=13, weight="bold")
    s.text(572, 97, "official weights, frozen", size=12)
    s.box(498, 110, 148, 72, "train", ["+ new LoRA, 3.3 M", "rank 16, on 128", "attention layers"], size=12)
    face_box(s, 678, 70, 72, 112, ["Restored", "face"])
    s.arrow([(112, 126), (138, 126)])
    s.arrow([(270, 126), (296, 126)])
    s.arrow([(458, 126), (484, 126)])
    s.arrow([(658, 126), (676, 126)])
    s.arrow([(66, 70), (66, 46), (572, 46), (572, 56)])
    s.text(320, 41, "damaged face into the VAE encoder", size=12, fill="#555")
    # P1 callout around codebook encoder
    s.add(f'<rect x="132" y="78" width="146" height="96" rx="10" fill="none" stroke="{P1}" stroke-width="2" stroke-dasharray="6 4"/>')
    s.text(205, 194, "Proposal 1: swap the codes", size=12, fill=P1, weight="bold")
    # clean original + loss box
    face_box(s, 20, 250, 92, 112, ["Clean", "original"])
    s.add('<rect x="140" y="226" width="610" height="196" rx="10" fill="#fafafa" stroke="#555" stroke-width="1.5"/>')
    s.text(160, 250, "Training loss: restored face vs clean original", size=14, anchor="start", weight="bold")
    rows = [
        ("Pixel error (mean squared error)", "× 1", None),
        ("DISTS (frozen network; compares structure and texture)", "× 1", None),
        ("ArcFace identity (frozen face recognizer, ResNet-18)", "× 0.1", None),
        ("Anchor term: stay close to official OSDFace's output", "× 1", None),
    ]
    y = 278
    for label, wgt, _ in rows:
        s.add(f'<circle cx="166" cy="{y-4}" r="3" fill="#555"/>')
        s.text(178, y, label, size=13, anchor="start")
        s.text(720, y, wgt, size=13, anchor="end", weight="bold")
        y += 24
    # P2 row
    s.add(f'<rect x="156" y="{y-14}" width="580" height="48" rx="8" fill="#eaf1fa" stroke="{P2}" stroke-width="2" stroke-dasharray="6 4"/>')
    s.text(168, y + 4, "Proposal 2: + 3D face-shape loss (D3DFR, ResNet-50, frozen)", size=13, anchor="start", fill=P2, weight="bold")
    s.text(168, y + 23, "compares 80 identity + 64 expression coefficients", size=12, anchor="start", fill="#333")
    s.text(720, y + 4, "× λ", size=13, anchor="end", weight="bold", fill=P2)
    s.arrow([(714, 184), (714, 224)])
    s.arrow([(112, 306), (138, 306)])
    # gradient arrow
    s.arrow([(572, 224), (572, 184)], color="#3a8a4a", dash="5 4", marker="ahg")
    s.arrow([(378, 224), (378, 168)], color="#3a8a4a", dash="5 4", marker="ahg")
    s.text(386, 206, "gradients", size=12, anchor="start", fill="#2d6e3a")
    s.text(580, 214, "gradients", size=12, anchor="start", fill="#2d6e3a")
    s.text(140, 446, "Gradients update only the green parts: about 4 M parameters, 0.4% of the 0.98 B model.",
           size=13, anchor="start", fill="#2d6e3a", weight="bold")
    s.text(140, 466, "Same for every model: 10,000 FFHQ faces · AdamW, learning rate 5e-5 · 10,000 steps · batch 2",
           size=12, anchor="start", fill="#333")
    cx = s.legend(20, 506, [("train", "trained by me", None, None), ("frozen", "official OSDFace, frozen", None, None),
                            ("data", "Proposal 1", "6 4", P1), ("data", "Proposal 2", "6 4", P2)])
    s.add(f'<line x1="{cx}" y1="501" x2="{cx+22}" y2="501" stroke="#3a8a4a" stroke-width="1.6" stroke-dasharray="5 4"/>')
    s.text(cx + 28, 506, "gradients", size=12, anchor="start", fill="#333")
    s.save("training.svg")


# ---------------------------------------------------------------- timestep.svg
def timestep():
    s = SVG(760, 516, "Timestep schematic and the per-image rule")
    s.text(20, 26, "One step at a fixed timestep, and the per-image rule", size=15, anchor="start", weight="bold")
    # noise axis
    x0, x1, ya = 60, 700, 110
    s.add('<defs><linearGradient id="ng" x1="0" x2="1"><stop offset="0" stop-color="#ffffff"/>'
          '<stop offset="1" stop-color="#9a9a9a"/></linearGradient></defs>')
    s.add(f'<rect x="{x0}" y="{ya-14}" width="{x1-x0}" height="28" rx="6" fill="url(#ng)" stroke="#888" stroke-width="1.2"/>')
    s.text(x0, ya + 34, "t = 0: clean latent", size=12, anchor="start", fill="#333")
    s.text(x1, ya + 34, "t = 999: pure noise", size=12, anchor="end", fill="#333")
    s.text(380, 70, "Noise level t that the UNet assumes the input latent z has", size=13)

    def tick(t, label, color, bold=False):
        x = x0 + (x1 - x0) * t / 999
        s.add(f'<line x1="{x}" y1="{ya-20}" x2="{x}" y2="{ya+20}" stroke="{color}" stroke-width="{3 if bold else 2}"/>')
        return x
    xa = tick(99, "", "#3a8a4a")
    xb = tick(299, "", P2, True)
    xc = tick(399, "", P1, True)
    s.text(xa, ya - 24, "t = 99", size=12, fill="#3a8a4a", weight="bold")
    s.text(xb - 6, ya - 24, "t = 299", size=12, fill=P2, weight="bold", anchor="end")
    s.text(xc + 6, ya - 24, "t = 399 (OSDFace)", size=12, fill=P1, weight="bold", anchor="start")
    # keep / redraw
    s.arrow([(330, 176), (90, 176)], color="#555")
    s.text(96, 196, "smaller t: keep more of the input", size=12, anchor="start", fill="#333")
    s.arrow([(430, 176), (690, 176)], color="#555")
    s.text(684, 196, "larger t: redraw more of the face", size=12, anchor="end", fill="#333")
    # formula
    s.add('<rect x="110" y="214" width="540" height="64" rx="8" fill="#fafafa" stroke="#888" stroke-width="1.2"/>')
    # x̂0 = ( z − √(1 − ᾱt) ε̂ ) / √ᾱt  laid out by hand
    s.add('<text x="380" y="244" font-size="16" text-anchor="middle" fill="#222">'
          'x̂<tspan dy="4" font-size="11">0</tspan><tspan dy="-4"> = ( z − √(1 − ᾱ</tspan>'
          '<tspan dy="4" font-size="11">t</tspan><tspan dy="-4">) · ε̂ ) / √ᾱ</tspan>'
          '<tspan dy="4" font-size="11">t</tspan></text>')
    s.add('<text x="380" y="266" font-size="12" text-anchor="middle" fill="#444">z = latent of the input photo; '
          'ε̂ = noise predicted by the UNet; ᾱ<tspan dy="3" font-size="9">t</tspan><tspan dy="-3"> = share of signal left at step t</tspan></text>')
    # rule flow
    s.text(20, 312, "The rule (no retraining): choose t from the input photo's quality", size=14, anchor="start", weight="bold")
    face_box(s, 20, 346, 92, 112, ["Input", "photo"], muted=True)
    s.box(140, 366, 170, 72, "frozen", ["MUSIQ score", "no-reference quality", "score (higher = sharper)"], size=12)
    cx, cy = 400, 402
    s.add(f'<polygon points="{cx},{cy-32} {cx+62},{cy} {cx},{cy+32} {cx-62},{cy}" fill="#fff" stroke="#555" stroke-width="1.5"/>')
    s.text(cx, cy - 2, "score", size=12)
    s.text(cx, cy + 14, "> 50.68?", size=12, weight="bold")
    s.box(510, 330, 140, 40, "data", ["t = 299", "nearly clean input"], size=12, stroke=P2)
    s.box(510, 434, 140, 40, "data", ["t = 399", "damaged input"], size=12, stroke=P1)
    s.box(676, 366, 74, 72, "frozen", ["One", "step"], size=13)
    s.arrow([(112, 402), (138, 402)])
    s.arrow([(310, 402), (336, 402)])
    s.arrow([(cx, cy - 32), (cx, 350), (508, 350)])
    s.text(cx + 8, 344, "yes", size=12, anchor="start", fill=P2, weight="bold")
    s.arrow([(cx, cy + 32), (cx, 454), (508, 454)])
    s.text(cx + 8, 448, "no", size=12, anchor="start", fill=P1, weight="bold")
    s.arrow([(650, 350), (662, 350), (662, 394), (674, 394)])
    s.arrow([(650, 454), (662, 454), (662, 410), (674, 410)])
    s.text(20, 500, "Threshold fitted on FFHQ; the same rule, never refitted, also helped on CelebA and on my fine-tuned model.",
           size=12, anchor="start", fill="#555")
    s.save("timestep.svg")


pipeline()
training()
timestep()
print("\n".join(WARN) or "no width warnings")

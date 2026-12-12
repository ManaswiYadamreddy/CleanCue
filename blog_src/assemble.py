"""Assemble section fragments into docs/index.html: TOC, figure numbering, reading time."""
import re, glob, os, html, sys

BLOG = os.path.dirname(os.path.abspath(__file__))
OUT = "/Users/manaswiyadamreddy/Documents/CleanCue/docs/index.html"

tpl = open(os.path.join(BLOG, "template.html")).read()
files = sorted(glob.glob(os.path.join(BLOG, "sections", "*.html")))
tldr = ""
parts = []
for f in files:
    s = open(f).read()
    if os.path.basename(f).startswith("00_"):
        tldr = s
    else:
        parts.append(s)
body = "\n\n".join(parts)

# Figure numbering: every <figure> gets id fig-<img stem> and "Fig. N." in its caption.
fig_ids = {}
counter = [0]
def number_fig(m):
    block = m.group(0)
    src = re.search(r'src="figures/([^".]+)\.', block)
    counter[0] += 1
    n = counter[0]
    fid = "fig-" + (src.group(1) if src else f"n{n}")
    fig_ids[fid] = n
    block = re.sub(r"<figure(?![^>]*\bid=)", f'<figure id="{fid}"', block, count=1)
    block = re.sub(r"<b>\s*Fig\.\s*[?\dN]+\.?\s*</b>", f"<b>Fig. {n}.</b>", block, count=1)
    return block
body = re.sub(r"<figure\b.*?</figure>", number_fig, body, flags=re.S)
# Cross references written as <a href="#fig-name">Fig. ?</a> or {{fig:name}}
body = re.sub(r'<a href="#(fig-[\w-]+)">Fig\.\s*\?</a>',
              lambda m: f'<a href="#{m.group(1)}">Fig. {fig_ids.get(m.group(1), "??")}</a>', body)
body = re.sub(r"\{\{fig:([\w-]+)\}\}",
              lambda m: f'<a href="#fig-{m.group(1)}">Fig. {fig_ids.get("fig-" + m.group(1), "??")}</a>', body)

# Tables: number captions "<b>Table ?.</b>" in order; a prose "Table ?" refers to the next numbered table.
tok = list(re.finditer(r"<b>Table \?\.</b>|Table \?", body))
caps = [i for i, m in enumerate(tok) if m.group(0).startswith("<b>")]
out_parts, last, num = [], 0, {}
for i, m in enumerate(tok):
    if i in caps:
        num[i] = caps.index(i) + 1
        rep = f"<b>Table {num[i]}.</b>"
    else:
        nxt = [c for c in caps if c > i]
        rep = f"Table {caps.index(nxt[0]) + 1}" if nxt else "the table above"
    out_parts.append(body[last:m.start()] + rep); last = m.end()
body = "".join(out_parts) + body[last:]

# Citations: number by first appearance; build the reference list from refs.html.
refs = dict(re.findall(r'(?s)<li id="ref-([\w-]+)">(.*?)</li>', open(os.path.join(BLOG, "refs.html")).read()))
order = []
for k in re.findall(r'href="#ref-([\w-]+)"', body):
    if k in refs and k not in order:
        order.append(k)
def cite(m):
    k = m.group(1)
    return f'<a class="cite" href="#ref-{k}">[{order.index(k) + 1}]</a>' if k in order else m.group(0)
body = re.sub(r'<a class="cite" href="#ref-([\w-]+)">\[[^\]]*\]</a>', cite, body)
reflist = "\n".join(f'<li id="ref-{k}">{refs[k]}</li>' for k in order)
body = body.replace("{{REFERENCES}}", f'<ol class="references">\n{reflist}\n</ol>')
unused = [k for k in refs if k not in order]
if unused: print("uncited refs (dropped):", unused)

# TOC from <section id> + h2, and h3 with ids.
toc = ['<details class="toc" open><summary>Contents</summary><ol>']
open_sub = False
for m in re.finditer(r'<section id="([\w-]+)"[^>]*>\s*<h2[^>]*>(.*?)</h2>|<h3 id="([\w-]+)"[^>]*>(.*?)</h3>', body, re.S):
    if m.group(1):
        if open_sub:
            toc.append("</ol></li>"); open_sub = False
        elif len(toc) > 1:
            toc.append("</li>")
        title = re.sub(r"<[^>]+>", "", m.group(2)).strip()
        title = re.sub(r"^\d+\.\s*", "", title)
        toc.append(f'<li><a href="#{m.group(1)}">{title}</a>')
    else:
        if not open_sub:
            toc.append("<ol>"); open_sub = True
        title = re.sub(r"<[^>]+>", "", m.group(4)).strip()
        toc.append(f'<li><a href="#{m.group(3)}">{title}</a></li>')
toc.append("</ol></li>" if open_sub else "</li>")
toc.append("</ol></details>")

# Layout only: in results tables mark numeric columns (class "num": right-aligned,
# tabular figures); text columns stay left-aligned and wrap.
NUM = re.compile(r"^\s*(?:[−\-+±~≈<>]\s*)?\$?\(?\d[\d.,]*")
def _cells(row):
    return list(re.finditer(r"(?s)<(t[hd])\b([^>]*)>(.*?)</\1>", row))
def _add_class(tag, attrs, cls):
    if 'class="' in attrs:
        return re.sub(r'class="', f'class="{cls} ', attrs, count=1)
    return attrs + f' class="{cls}"'
def mark_numeric(m):
    t = m.group(0)
    body_rows = re.findall(r"(?s)<tbody>.*?</tbody>", t)
    rows = re.findall(r"(?s)<tr\b.*?</tr>", body_rows[0] if body_rows else t)
    stats = {}
    for r in rows:
        for i, c in enumerate(_cells(r)):
            txt = html.unescape(re.sub(r"<[^>]+>", "", c.group(3))).strip()
            if not txt or txt in "–—-":
                continue
            n, k = stats.get(i, (0, 0))
            stats[i] = (n + 1, k + bool(NUM.match(txt)))
    numcols = {i for i, (n, k) in stats.items() if i > 0 and k / n >= 0.6}
    if not numcols:
        return t
    ncols = max(len(_cells(r)) for r in rows) if rows else 0
    def fix_row(r, header):
        cells = _cells(r)
        out, last, col = [], 0, 0
        spans = [int((re.search(r'colspan="(\d+)"', c.group(2)) or [0, 1])[1]) for c in cells]
        # header rows that do not cover every column are aligned to the right edge
        if header and sum(spans) < ncols:
            col = ncols - sum(spans)
        for c, sp in zip(cells, spans):
            attrs = c.group(2)
            if sp > 1:
                attrs = _add_class(c.group(1), attrs, "group")
            elif col in numcols:
                attrs = _add_class(c.group(1), attrs, "num")
            out.append(r[last:c.start()] + f"<{c.group(1)}{attrs}>{c.group(3)}</{c.group(1)}>")
            last = c.end(); col += sp
        return "".join(out) + r[last:]
    def fix_section(sec_m):
        sec = sec_m.group(0)
        header = sec.startswith("<thead")
        return re.sub(r"(?s)<tr\b.*?</tr>", lambda rm: fix_row(rm.group(0), header), sec)
    if "<thead" in t or "<tbody" in t:
        return re.sub(r"(?s)<(thead|tbody)>.*?</\1>", fix_section, t)
    return re.sub(r"(?s)<tr\b.*?</tr>", lambda rm: fix_row(rm.group(0), False), t)
body = re.sub(r'(?s)<table class="results">.*?</table>', mark_numeric, body)

# Layout only: wrap bare tables so wide ones scroll sideways on phones.
body = re.sub(r"(?s)(?<!<div class=\"table-wrap\">)(<table\b.*?</table>)", r'<div class="table-wrap">\1</div>', body)

text = re.sub(r"<[^>]+>", " ", body)
words = len(text.split())
out = (tpl.replace("{{TLDR}}", tldr).replace("{{TOC}}", "\n".join(toc))
          .replace("{{BODY}}", body).replace("{{READING_TIME}}", str(round(words / 230))))
open(OUT, "w").write(out)

left = re.findall(r".{60}Fig\.\s*\?.{30}", body)
missing = sorted(set(re.findall(r'src="(figures/[^"]+)"', body)))
missing = [p for p in missing if not os.path.exists(os.path.join(os.path.dirname(OUT), p))]
print(f"wrote {OUT}: {len(files)} fragments, {counter[0]} figures, {words} words")
print("unresolved Fig. ? refs:", len(left))
for l in left: print("   ", l.replace("\n", " "))
print("missing images:", missing)
print("unknown cites:", sorted(set(re.findall(r"href=\"#ref-([\w-]+)\"", body)) - set(refs)))

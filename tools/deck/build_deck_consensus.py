#!/usr/bin/env python3
"""(2026-11-27) Deck of the consensus-pose ("route B") class maps: label-free classes K = 3, 4, 5 and the heterorefinement classes of each dataset,
all reconstructed by the same route (class particles keep the poses of one consensus NU refinement -> homogeneous reconstruction).
Input DATA/<DS>/collect.json + DATA/<DS>/render/<key>_v1.png, _v2.png (rb_collect.py / rb_render.sh on hudson), DATA/notes.json (summary text, bias table).
Usage: build_deck_routeB.py DATA OUT.pptx"""
import json, math, os, sys
from PIL import Image
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN

DATA, OUT = sys.argv[1].rstrip("/") + "/", sys.argv[2]
DSS = [("J4001", "J4001 · gP25 WT", "256 px (1.04 Å/px)", "hetref", ["P6", "P7", "P8"]),
       ("J399", "J399 · hP7 E1371Q ATP", "256 px (1.04 Å/px)", "hetero", [f"C{6 + i:02d}" for i in range(9)]),
       ("J4624", "J4624 · eP37 WT T2a", "128 px (2.08 Å/px)", "hetero", [f"C{6 + i:02d}" for i in range(5)]),
       ("J2708", "J2708 · eP30 F508del E1371W", "128 px (2.10 Å/px)", "hetero", [f"C{6 + i:02d}" for i in range(4)])]
SETS = [("free_K3", "Label-free classes, K = 3"), ("free_K4", "Label-free classes, K = 4"), ("free_K5", "Label-free classes, K = 5")]
W, H = 13.333, 7.5; DARK = RGBColor(0x1F, 0x2A, 0x37); GREY = RGBColor(0x6B, 0x72, 0x80); TEAL = RGBColor(0x0F, 0x76, 0x6E); RED = RGBColor(0xB4, 0x3C, 0x3C); LIGHT = RGBColor(0xF3, 0xF4, 0xF6)
notes = json.load(open(DATA + "notes.json")) if os.path.exists(DATA + "notes.json") else {}
CROP = os.path.join(os.path.dirname(os.path.abspath(OUT)), ".deck_crops_routeB"); os.makedirs(CROP, exist_ok=True)
prs = Presentation(); prs.slide_width = Inches(W); prs.slide_height = Inches(H); blank = prs.slide_layouts[6]

def text(s, x, y, w, h, t, size=14, bold=False, color=DARK, align=PP_ALIGN.LEFT):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)); tf = tb.text_frame; tf.word_wrap = True
    for i, line in enumerate(t if isinstance(t, list) else [t]):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph(); p.alignment = align; r = p.add_run(); r.text = line; r.font.size = Pt(size); r.font.bold = bold; r.font.color.rgb = color; r.font.name = "Calibri"
    return tb
def head(s, title, sub=None):
    text(s, 0.45, 0.25, W - 0.9, 0.6, title, 26, True); bar = s.shapes.add_shape(1, Inches(0.45), Inches(0.92), Inches(1.2), Inches(0.05)); bar.fill.solid(); bar.fill.fore_color.rgb = TEAL; bar.line.fill.background()
    if sub: text(s, 0.45, 1.0, W - 0.9, 0.5, sub, 13, color=GREY)
def table(s, x, y, w, rows, colw, size=11, rowh=0.3):
    t = s.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(rowh * len(rows))).table
    for j, cw in enumerate(colw): t.columns[j].width = Inches(w * cw / sum(colw))
    for i, r in enumerate(rows):
        t.rows[i].height = Inches(rowh)
        for j, v in enumerate(r):
            c = t.cell(i, j); c.text = str(v); p = c.text_frame.paragraphs[0]; p.runs[0].font.size = Pt(size); p.runs[0].font.name = "Calibri"; p.runs[0].font.bold = i == 0
            p.runs[0].font.color.rgb = RGBColor(255, 255, 255) if i == 0 else DARK; c.fill.solid(); c.fill.fore_color.rgb = TEAL if i == 0 else (LIGHT if i % 2 else RGBColor(255, 255, 255))
            c.margin_top = c.margin_bottom = Inches(0.03)
    return t
def bbox(ds):
    """one crop box per dataset so every map is shown at the same scale"""
    bb = None
    for f in sorted(os.listdir(DATA + ds + "/render")):
        if not f.endswith(".png"): continue
        b = Image.open(DATA + ds + "/render/" + f).convert("RGBA").split()[3].getbbox()
        if b: bb = b if bb is None else (min(bb[0], b[0]), min(bb[1], b[1]), max(bb[2], b[2]), max(bb[3], b[3]))
    return bb
def pic(ds, key, v, bb):
    src = f"{DATA}{ds}/render/{key}_{v}.png"
    if not os.path.exists(src): return None
    out = f"{CROP}/{ds}_{key}_{v}.png"; im = Image.open(src).convert("RGBA").crop(bb); bg = Image.new("RGB", im.size, "white"); bg.paste(im, (0, 0), im); bg.save(out); return out, im.width / im.height
fmt = lambda v, d=2: "–" if v is None else f"{v:.{d}f}"
def closest(r, hn):
    cc = r.get("cc_het") or {}
    if not cc: return "", None
    b = max(cc, key=cc.get); return hn[int(b[1:])], cc[b]
def caption(name, r, hn, het=False):
    c = [name, f"{r['n']:,} particles · {fmt(r['fsc']['masked'])} Å", f"NBD1 {fmt(r.get('nbd1'))}× consensus"]
    if not het:
        b, v = closest(r, hn); c.append(f"nearest heteroref: {b} (cc {fmt(v)})" if b else "")
    return c
def grid(s, ds, items, bb, y0=1.55, y1=7.3):
    n = len(items); ncol = n if n <= 5 else math.ceil(n / 2); nrow = math.ceil(n / ncol); cw = (W - 0.6) / ncol; ch = (y1 - y0) / nrow; caph = 0.95 if nrow == 1 else 0.8
    for i, (key, cap) in enumerate(items):
        x = 0.3 + (i % ncol) * cw; y = y0 + (i // ncol) * ch; a = pic(ds, key, "v1", bb); b = pic(ds, key, "v2", bb)
        if a:
            ar = a[1]; ih = min(ch - caph, (cw - 0.1) / (2 * ar)); iw = ih * ar; xo = x + (cw - 2 * iw) / 2
            s.shapes.add_picture(a[0], Inches(xo), Inches(y), height=Inches(ih)); s.shapes.add_picture(b[0], Inches(xo + iw), Inches(y), height=Inches(ih))
        else: ih = ch - caph
        tb = text(s, x, y + ih, cw, caph, cap, 10 if ncol > 4 else 11, align=PP_ALIGN.CENTER, color=DARK); tb.text_frame.paragraphs[0].runs[0].font.bold = True

# ---- title + summary ----
s = prs.slides.add_slide(blank); text(s, 0.8, 2.4, W - 1.6, 1.2, notes.get("title", "Label-free classes: consensus-pose maps"), 38, True)
text(s, 0.8, 3.7, W - 1.6, 1.0, notes.get("subtitle", ""), 18, color=GREY); text(s, 0.8, 6.6, W - 1.6, 0.4, notes.get("date", ""), 12, color=GREY)
for sl in notes.get("slides", []):
    s = prs.slides.add_slide(blank); head(s, sl["title"], sl.get("sub")); y = 1.6
    if sl.get("bullets"):
        tb = text(s, 0.6, y, W - 1.2, 0.3 * len(sl["bullets"]) + 0.5, ["•  " + b for b in sl["bullets"]], sl.get("size", 16))
        for p in tb.text_frame.paragraphs: p.space_after = Pt(8)
        y += 0.52 * len(sl["bullets"]) + 0.3
    if sl.get("table"): table(s, 0.6, sl.get("table_y", y), W - 1.2, sl["table"], sl.get("colw", [1] * len(sl["table"][0])), sl.get("tsize", 12), sl.get("rowh", 0.34))
    if sl.get("foot"): text(s, 0.6, 6.75, W - 1.2, 0.6, sl["foot"], 11, color=GREY)

# ---- per dataset ----
over = [["Dataset", "Stack", "Consensus NU", "Label-free classes (K 3–5)", "Heteroref classes, same route", "Best match per heteroref class (same-route cc)"]]
pages = []
for ds, title, stack, het, hn in DSS:
    cj = DATA + ds + "/collect.json"
    if not os.path.exists(cj): continue
    res = json.load(open(cj)); bb = bbox(ds); rec = {k[6:]: v for k, v in res.items() if k.startswith("recon_") and v.get("fsc")}
    lf = [v["fsc"]["masked"] for k, v in rec.items() if k.startswith("free_")]; hf = [(hn[int(k.split("_g")[1])], v) for k, v in sorted(rec.items()) if k.startswith(het + "_")]
    best = {}
    for k, v in rec.items():
        if k.startswith("free_"):
            for h, c in (v.get("cc_het") or {}).items(): best[h] = max(best.get(h, -1), c)
    over.append([title, stack, f"{fmt(res['nu_all']['fsc']['masked'])} Å", f"{min(lf):.2f}–{max(lf):.2f} Å" if lf else "–", " / ".join(f"{n} {fmt(v['fsc']['masked'])}" for n, v in hf if v["n"] and v["n"] > 15000),
                 "  ".join(f"{hn[int(h[1:])]} {c:.2f}" for h, c in sorted(best.items()) if rec.get(f"{het}_{h}", {}).get("n", 0) > 15000)])
    pages.append((ds, title, stack, het, hn, res, rec, bb))
s = prs.slides.add_slide(blank); head(s, "All datasets: one route for every class", "Class particles keep the poses of one consensus NU refinement; each class is then reconstructed without any new pose search. FSC = gold-standard 0.143, consensus mask.")
table(s, 0.45, 1.75, W - 0.9, over, [1.6, 1.0, 0.8, 1.3, 2.2, 2.6], 11, 0.55)
text(s, 0.45, 6.5, W - 0.9, 0.8, notes.get("overview_foot", ""), 11, color=GREY)
for ds, title, stack, het, hn, res, rec, bb in pages:
    # table slide
    s = prs.slides.add_slide(blank); head(s, title + " — all classes", f"{stack}; consensus NU {fmt(res['nu_all']['fsc']['masked'])} Å. NBD1 = NBD1/TMD density relative to the consensus map. 'Nearest heteroref' = correlation of (map − consensus) with the heteroref class maps made by the same route (evaluation only).")
    rows = [["Set", "Class", "Particles", "FSC (Å)", "NBD1", "Nearest heteroref (cc)", "cryoSPARC job"]]
    for sk, st in SETS + [(het, "Heteroref classes")]:
        for k in sorted(x for x in rec if x.startswith(sk + "_g")):
            r = rec[k]; g = int(k.split("_g")[1]); b, v = closest(r, hn); ish = sk == het
            if ish and (r["n"] or 0) < 3000: continue
            rows.append([st if g == 0 else "", hn[g] if ish else f"g{g}", f"{r['n']:,}", fmt(r["fsc"]["masked"]), fmt(r.get("nbd1")), "" if ish else f"{b} ({fmt(v)})", f"P17 {r['job']}"])
    half = math.ceil((len(rows) - 1) / 2) + 1
    if len(rows) > 14:
        table(s, 0.35, 1.75, 6.25, rows[:half], [1.7, 0.6, 0.9, 0.7, 0.6, 1.6, 0.9], 10, 0.3); table(s, 6.75, 1.75, 6.25, [rows[0]] + rows[half:], [1.7, 0.6, 0.9, 0.7, 0.6, 1.6, 0.9], 10, 0.3)
    else: table(s, 1.5, 1.75, W - 3.0, rows, [1.7, 0.6, 0.9, 0.7, 0.6, 1.6, 0.9], 11, 0.32)
    sub = "Two side views 90° apart; surface coloured by (class − consensus): red = more density, blue = less. Membrane region at the top, NBDs at the bottom. Maps low-passed to 6 Å, protein envelope."
    for sk, st in SETS:
        items = [("recon_" + k, caption(f"class g{k.split('_g')[1]}", rec[k], hn)) for k in sorted(x for x in rec if x.startswith(sk + "_g"))]
        if items: s = prs.slides.add_slide(blank); head(s, f"{title} — {st}", sub); grid(s, ds, items, bb)
    items = [("recon_" + k, caption(hn[int(k.split("_g")[1])], rec[k], hn, True)) for k in sorted(x for x in rec if x.startswith(het + "_g")) if (rec[k]["n"] or 0) >= 3000]
    if items: s = prs.slides.add_slide(blank); head(s, f"{title} — heterorefinement classes, same route", sub + " Shown for comparison only."); grid(s, ds, items, bb)
prs.save(OUT); print("saved", OUT, len(prs.slides), "slides")

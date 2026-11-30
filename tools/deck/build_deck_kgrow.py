#!/usr/bin/env python3
"""Deck for the "how many distinct volumes" definitions (pipeline/9_volumes: kgrow.py + ktraj.py), RPC-ICA and RPC-mixture, all datasets.
Label-free only: NO heteroref map, label or comparison anywhere.   Usage: build_deck_kgrow.py OUT.pptx [DS ...]   (renders from 7_refine/maps/render.sh)"""
import json, os, sys
from PIL import Image
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
OUT = sys.argv[1]; DSS = sys.argv[2:] or ["J4001", "J399", "J4624", "J2708"]
B = os.environ.get("WORK", "/data/hCFTR/mae2183/cryoem-classification/results_cryodrgn/model_pipeline") + "/"; MAPS = os.environ.get("MAPS", B + "purify") + "/"; SD = os.environ.get("SETS_DIR", B + "od") + "/"; MS = [("ica", "RPC-ICA"), ("gmm", "RPC-mixture")]
TTL = {"J4001": "J4001 · gP25 WT", "J399": "J399 · hP7 E1371Q ATP", "J4624": "J4624 · eP37 WT T2a", "J2708": "J2708 · eP30 F508del E1371W"}
DEFN = {1: "Definition 1 — seed-reproducible", 2: "Definition 2 — effect size (signal ≥ one class's noise)"}
CROP = os.path.abspath(".deck_crops_kgrow3"); os.makedirs(CROP, exist_ok=True)
DARK = RGBColor(0x1F, 0x2A, 0x37); GREY = RGBColor(0x6B, 0x72, 0x80); TEAL = RGBColor(0x2A, 0x9D, 0x8F); LIGHT = RGBColor(0xF3, 0xF4, 0xF6); WHITE = RGBColor(255, 255, 255); W = 13.333
prs = Presentation(); prs.slide_width, prs.slide_height = Inches(W), Inches(7.5)
res_of = lambda r: r["fsc"]["masked"] if r and r.get("fsc") else None
fmt = lambda v: "–" if v is None else f"{v:.2f}"
def text(s, x, y, w, h, lines, size=12, color=DARK, bold=False, align=None):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)); tf = tb.text_frame; tf.word_wrap = True
    for i, ln in enumerate(lines if isinstance(lines, list) else [lines]):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph(); r = p.add_run(); r.text = ln; r.font.size = Pt(size); r.font.color.rgb = color; r.font.bold = bold and i == 0
        if align: p.alignment = align
    tf.margin_left = tf.margin_right = Inches(0.02); return tb
def header(s, title, sub):
    text(s, 0.45, 0.22, W - 0.9, 0.6, title, 22, DARK, True)
    bar = s.shapes.add_shape(1, Inches(0.45), Inches(0.86), Inches(1.2), Inches(0.05)); bar.fill.solid(); bar.fill.fore_color.rgb = TEAL; bar.line.fill.background()
    if sub: text(s, 0.45, 0.93, W - 0.9, 0.6, sub, 11, GREY)
def table(s, rows, x, y, w, colw, size=9, rowh=0.25, hl=None):
    t = s.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(rowh * len(rows))).table
    for j, cw in enumerate(colw): t.columns[j].width = Inches(w * cw / sum(colw))
    for i, row in enumerate(rows):
        t.rows[i].height = Inches(rowh)
        for j, v in enumerate(row):
            c = t.cell(i, j); c.text = str(v) if str(v) else " "; r = c.text_frame.paragraphs[0].runs[0]; r.font.size = Pt(size)
            on = bool(hl and (i, j) in hl); r.font.bold = i == 0 or on; r.font.color.rgb = WHITE if i == 0 else (TEAL if on else DARK)
            c.fill.solid(); c.fill.fore_color.rgb = TEAL if i == 0 else (LIGHT if i % 2 else WHITE); c.margin_top = c.margin_bottom = Inches(0.01); c.margin_left = c.margin_right = Inches(0.04)
def bbox(files):
    bb = None
    for f in files:
        if not os.path.exists(f): continue
        b = Image.open(f).convert("RGBA").split()[3].getbbox()
        if b: bb = b if bb is None else (min(bb[0], b[0]), min(bb[1], b[1]), max(bb[2], b[2]), max(bb[3], b[3]))
    return bb
def crop(src, bb, tag):
    out = f"{CROP}/{tag}_{os.path.basename(src)}"; im = Image.open(src).convert("RGBA").crop(bb); bg = Image.new("RGB", im.size, "white"); bg.paste(im, (0, 0), im); bg.save(out); return out
def maps_row(s, items, y0, label, bb, areaw, tag, ncol=None, maxh=2.3):
    n = max(ncol or len(items), 4); asp = (bb[2] - bb[0]) / (bb[3] - bb[1]); gap = 0.08; pw = min((areaw - gap * (n - 1)) / n, maxh * asp); ph = pw / asp
    text(s, 0.45, y0, areaw, 0.3, label, 12, TEAL, True)
    for c, (cap, f) in enumerate(items):
        x = 0.45 + c * (pw + gap); y = y0 + 0.3
        if os.path.exists(f): s.shapes.add_picture(crop(f, bb, tag), Inches(x), Inches(y), Inches(pw), Inches(ph))
        else: text(s, x, y + ph / 2, pw, 0.3, "missing", 10, GREY, align=PP_ALIGN.CENTER)
        text(s, x, y + ph + 0.01, pw, 0.6, cap, 8 if n <= 8 else 7, TEAL, True, PP_ALIGN.CENTER)
    return y0 + 0.3 + ph + 0.62
# ---- title + method
s = prs.slides.add_slide(prs.slide_layouts[6])
text(s, 0.8, 2.3, W - 1.6, 1.0, "How many distinct volumes? Three definitions", 34, DARK, True)
text(s, 0.8, 3.4, W - 1.6, 1.5, ["RPC-ICA and RPC-mixture, own-pose NU maps, J4001 · J399 · J4624 · J2708 — label-free (no heteroref map, label or comparison).", "2026-11-30"], 16, GREY)
s = prs.slides.add_slide(prs.slide_layouts[6])
header(s, "Grow K, keep only new structure, merge what is the same", "No similarity threshold: decisions are tests against the maps' own half-map noise (5 % family-wise) plus the rule each definition adds.")
steps = [("Shared", "K = 2, 3, … up to 12 (cap): each class NU-refined on its own poses. A class map's difference from consensus is first explained by a NON-NEGATIVE mix of the volumes "
          "already found (same change at another strength, or a blend of known states). Residual blob test: 3D Laplacian of Gaussian (4–12 Å, scale-normalized) "
          "vs the same filter on the half-map noise; null = phase-randomized noise, Gumbel fit; corrected for the K maps tested."),
         ("Definition 1", "Seed-reproducible: the residual must ALSO appear in an independent run of the same method (seed 1): its LoG pattern correlates with a significant "
          "seed-1 residual beyond phase-randomized chance."),
         ("Definition 2", "Effect size: the residual's signal power must be at least the noise power of one class map at that K (signal-to-noise ≥ 1)."),
         ("Stop / merge", "Stop after 3 consecutive K with nothing new; K* = last K with a new volume. At K*, classes that are not new relative to each other (both ways) "
          "are pooled and NU-refined again → final volumes."),
         ("Definition 3", "Continuum: no counting. Particles ordered along the run's main coordinate, cut into 8 equal bins; one own-pose NU map per bin (a trajectory).")]
for i, (a, b) in enumerate(steps):
    y = 1.6 + i * 1.08; text(s, 0.6, y, 2.2, 0.9, a, 14, TEAL, True); text(s, 2.8, y + 0.02, 10.0, 1.05, b, 11, DARK)
# ---- summary
data = {}
for ds in DSS:
    D = f"{MAPS}{ds}_full/"
    if not os.path.exists(D + "cs/collect.json"): continue
    data[ds] = dict(col=json.load(open(D + "cs/collect.json")), cc=json.load(open(D + "cs/cc_all.json")) if os.path.exists(D + "cs/cc_all.json") else {},
                    o={(m, d): json.load(open(D + f"kgrow/{m}_def{d}.json")) for m, _ in MS for d in (1, 2) if os.path.exists(D + f"kgrow/{m}_def{d}.json")})
rows = [["Dataset", "Method", "Def 1: K* → volumes", "Def 2: K* → volumes", "Def 3: trajectory"]]
for ds, X in data.items():
    for m, nm in MS:
        c = []
        for d in (1, 2):
            o = X["o"].get((m, d)); c.append((f"K* = {o['kstar']} → {len(o['merged'])}" + (" (cap, no plateau)" if o.get("capped") else "")) if o and "kstar" in o else "–")
        rows.append([TTL[ds] if m == MS[0][0] else "", nm, c[0], c[1], "8 maps"])
s = prs.slides.add_slide(prs.slide_layouts[6]); header(s, "Summary: number of distinct volumes", "K* = last K that added a new volume; → number of final volumes after merging.")
table(s, rows, 0.45, 1.7, W - 0.9, [1.8, 1.2, 1.6, 1.6, 1.2], 11, 0.4)
# ---- per dataset / method
rf = lambda ds, key: f"{SD}cmp/full_{ds}/renders/solid_{ds}_full_{key}.png"
for ds, X in data.items():
    col, CC = X["col"], X["cc"]
    for m, nm in MS:
        allf = [rf(ds, k) for k in col if k.startswith((f"nu_{m}_", f"nu_{m}s1_"))]; bb = bbox(allf)
        if bb is None: continue
        for d in (1, 2):
            o = X["o"].get((m, d))
            if not o or "kstar" not in o: continue
            ks = o["kstar"]; Kmax = max(t["K"] for t in o["trace"])
            s = prs.slides.add_slide(prs.slide_layouts[6])
            header(s, f"{TTL[ds]} — {nm} — {DEFN[d]}", f"Growth K = 2–{Kmax}: K* = {ks}; {len(o['set'])} new volumes found on the way; merging the K* classes → {len(o['merged'])} final volumes.")
            rows = [["K", "Maps", "New", "Set", "New maps: T / threshold" + (" · seed-1 match c / threshold" if d == 1 else " · signal-to-noise")]]; size = 0
            for K in range(2, Kmax + 1):
                tt = [t for t in o["trace"] if t["K"] == K]; nw = [t for t in tt if t["new"]]; size += len(nw)
                ex = lambda t: (f" · {t['rep']['c']:.2f}/{t['rep']['c_thr']:.2f}" if t.get("rep") else "") if d == 1 else f" · {t.get('snr', 0):.2f}"
                rows.append([K, len(tt), len(nw), size, ", ".join(f"g{t['map'].split('_g')[-1]} {t['T']:.0f}/{t['thr']:.1f}{ex(t)}" for t in nw) or "—"])
            table(s, rows, 0.45, 1.65, W - 0.9, [0.4, 0.5, 0.45, 0.45, 7.5], 8 if len(rows) > 16 else 9, 0.24 if len(rows) > 16 else 0.27, {(i, 2) for i, r in enumerate(rows) if i and r[0] == ks})
            s = prs.slides.add_slide(prs.slide_layouts[6]); grp = {k: gi for gi, g in enumerate(o["merged"]) for k in g["members"]}
            header(s, f"{TTL[ds]} — {nm} — {DEFN[d]}: {len(o['merged'])} volumes", f"Top: the K* = {ks} classes (→ final volume). Bottom: final volumes, pooled classes NU-refined on their own poses. "
                   "Unsharpened, protein mask, 35,000 Å³, NBDs up. NBD1 = NBD1/TMD density vs consensus.")
            y = maps_row(s, [([f"g{k.split('_g')[-1]} → F{grp[k] + 1}", f"{col[k].get('n') or 0:,}", f"{fmt(res_of(col[k]))} Å"], rf(ds, k)) for k in o["kstar_maps"]], 1.5,
                         f"{nm} classes, K = {ks}", bb, 9.3, ds, ncol=max(len(o["kstar_maps"]), len(o["merged"])), maxh=1.9)
            fin = [f"nu_{m}_def{d}final_g{g}" for g in range(len(o["merged"]))]
            items = [([f"F{gi + 1} (" + "+".join("g" + k.split("_g")[-1] for k in g["members"]) + ")", f"{(col.get(fin[gi]) or {}).get('n') or g['n']:,}",
                       f"{fmt(res_of(col.get(fin[gi])))} Å · NBD1 {fmt((col.get(fin[gi]) or {}).get('nbd1'))}"], rf(ds, fin[gi])) for gi, g in enumerate(o["merged"])]
            maps_row(s, items, y, f"Final volumes ({len(items)})", bb, 9.3, ds, ncol=max(len(o["kstar_maps"]), len(o["merged"])), maxh=1.9)
            mx = [[""] + [f"F{i + 1}" for i in range(len(fin))]] + [[f"F{i + 1}"] + ["—" if i == j else (f"{CC[a][b]:.2f}" if a in CC and b in CC[a] else "") for j, b in enumerate(fin)] for i, a in enumerate(fin)]
            tx = 9.95; text(s, tx, 1.5, W - 0.3 - tx, 0.3, "cc, final volumes", 11, DARK, True)
            table(s, mx, tx, 1.8, W - 0.3 - tx, [1] * (len(fin) + 1), 7 if len(fin) > 6 else 8, 0.22)
            text(s, tx, 1.9 + 0.22 * len(mx), W - 0.3 - tx, 1.0, "cc of (map − consensus), 8 Å, envelope; final volumes only.", 7, GREY)
        # trajectory
        tk = [f"nu_{m}_traj_g{g}" for g in range(8)]
        if any(k in col for k in tk):
            s = prs.slides.add_slide(prs.slide_layouts[6])
            header(s, f"{TTL[ds]} — {nm} — Definition 3: continuum (trajectory)", "Particles ordered along the run's main coordinate, 8 equal-population bins (bin 1 = low end); each bin NU-refined on its own poses. "
                   "Unsharpened, protein mask, 35,000 Å³, NBDs up.")
            items = [([f"bin {g + 1}", f"{(col.get(k) or {}).get('n') or 0:,}", f"{fmt(res_of(col.get(k)))} Å · NBD1 {fmt((col.get(k) or {}).get('nbd1'))}"], rf(ds, k)) for g, k in enumerate(tk)]
            y = maps_row(s, items, 1.6, f"{nm}: main coordinate, low → high", bb, W - 0.9, ds, ncol=8, maxh=2.6)
            prof = [f"bin {g + 1}: NBD1 {fmt((col.get(k) or {}).get('nbd1'))}" for g, k in enumerate(tk)]
            nn = [(col.get(k) or {}).get("nbd1") for k in tk]
            text(s, 0.45, y + 0.1, W - 0.9, 0.8, "NBD1 along the trajectory: " + "  →  ".join(fmt(v) for v in nn), 12, DARK)
prs.save(OUT); print("saved", OUT, len(prs.slides), "slides")

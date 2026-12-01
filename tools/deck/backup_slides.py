"""Append one backup slide per dataset to a deck: the seed-reproducible ICA classes (K = 5), seed 0 on top and the independent seed 1 below,
paired by map correlation.  DATA as for build_deck_present.py plus seed_match_K5.json.
Usage: backup_slides.py DATA DECK.pptx"""
import json, os, sys, numpy as np
from PIL import Image
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
H, DECK = sys.argv[1].rstrip("/") + "/", sys.argv[2]; V = json.load(open(H + "variant_scores.json")); SM = json.load(open(H + "seed_match_K5.json")); K = 5
NAME = {"J4001": "WT + ATP", "J4624": "WT + T2a nanobody", "J2708": "F508del/E1371W + ATP", "J399": "E1371Q + ATP"}
HN = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../config/heteroref_names.json")))
DARK, GREY, LF = RGBColor(0x19, 0x19, 0x19), RGBColor(0x66, 0x66, 0x66), RGBColor(0x1E, 0x9E, 0x84)
prs = Presentation(DECK); W = prs.slide_width / 914400
if any(sh.has_text_frame and sh.text_frame.text.startswith("Backup") for s in prs.slides for sh in s.shapes): sys.exit("backup slides already present")


def text(s, x, y, w, h, lines, size, color=DARK, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP):
    tf = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)).text_frame; tf.word_wrap = True; tf.vertical_anchor = anchor
    for i, line in enumerate(lines if isinstance(lines, list) else [lines]):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph(); p.alignment = align; r = p.add_run(); r.text = line
        r.font.name = "Arial"; r.font.size = Pt(size); r.font.bold = bold if i == 0 else False; r.font.color.rgb = color


def picfit(s, path, x, y, w, h, pad=8):
    a = np.array(Image.open(path).convert("RGBA")); fg = (a[..., 3] > 10) & (a[..., :3].min(-1) < 245); ys, xs = np.where(fg)
    im = Image.fromarray(a[max(ys.min() - pad, 0):ys.max() + pad, max(xs.min() - pad, 0):xs.max() + pad]); tmp = "/tmp/_bk_crop.png"; im.save(tmp)
    sc = min(w / im.width, h / im.height); pw, ph = im.width * sc, im.height * sc
    s.shapes.add_picture(tmp, Inches(x + (w - pw) / 2), Inches(y + (h - ph) / 2), Inches(pw), Inches(ph))


for ds, name in NAME.items():
    r = V[ds]["rows"][f"ica_K{K}"]; C = np.array(r["C"]); m = SM[ds]; tot0, tot1 = sum(r["n"]), sum(m["n1"])
    order = sorted(range(K), key=lambda i: (r["match"][i], -C[i].max())); R = f"{H}renders/full_{ds}/renders/solid_{ds}_full_nu_"
    s = prs.slides.add_slide(prs.slide_layouts[6]); text(s, 0.5, 0.3, W - 1, 0.6, f"Backup: {name}, seed-reproducible classes (K = 5)", 26, DARK, True)
    text(s, 0.5, 0.88, W - 1, 0.4, f"ICA start, own-pose NU maps. Seed 1 = independent run, paired with seed 0 (map cc mean {np.mean(m['cc']):.2f}, range {min(m['cc']):.2f}–{max(m['cc']):.2f})", 14, GREY)
    text(s, 0.15, 1.7, 1.1, 1.8, ["Seed 0"], 14, LF, True, anchor=MSO_ANCHOR.MIDDLE); text(s, 0.15, 4.55, 1.1, 1.8, ["Seed 1"], 14, RGBColor(0x3B, 0x4F, 0x73), True, anchor=MSO_ANCHOR.MIDDLE)
    cw = (W - 1.5) / K
    for j, i in enumerate(order):
        x = 1.3 + j * cw; h0 = r["match"][i]; k1 = m["match"][i]
        picfit(s, f"{R}ica_K{K}_g{i}.png", x + 0.05, 1.35, cw - 0.1, 1.95)
        text(s, x, 3.3, cw, 0.75, [f"Class {j + 1}", f"{r['n'][i]:,} ({100 * r['n'][i] / tot0:.0f}%) · {r['res'][i]:.2f} Å", f"closest hetero: {HN[ds][h0].split()[0]} ({C[i, h0]:.2f})"], 10.5, DARK, align=PP_ALIGN.CENTER)
        picfit(s, f"{R}icas1_K{K}_g{k1}.png", x + 0.05, 4.2, cw - 0.1, 1.95)
        text(s, x, 6.15, cw, 0.6, [f"{m['n1'][k1]:,} ({100 * m['n1'][k1] / tot1:.0f}%) · {m['res1'][k1]:.2f} Å", f"matches class {j + 1}: cc {m['cc'][i]:.2f}"], 10.5, DARK, align=PP_ALIGN.CENTER)
    text(s, 0.5, 6.95, W - 1, 0.35, "cc = correlation of (class map − consensus) difference maps, 8 Å. Hetero names: " + ", ".join(HN[ds]), 10, GREY)
prs.save(DECK); print("saved", DECK, len(prs.slides), "slides")

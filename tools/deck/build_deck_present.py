"""Short talk deck: datasets, the RPC-ICA pipeline, variant choice, K choice, per-dataset results vs heteroref, issues.
DATA holds variant_scores.json (score_variants.py), variant_table.json, krules.json (krules.py), cls2d/montage_*.png (cls2d.py / avg2d.py),
fit/*.png (pdbfit_render.py), old/*.png (homogeneous vs NU consensus), plots/*.png (present_plots.py) and renders/ (7_refine/maps/render.sh).
Usage: build_deck_present.py DATA OUT.pptx"""
import json, sys, os, numpy as np
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.oxml.ns import qn
H = sys.argv[1].rstrip("/") + "/"; OUT = sys.argv[2]
V = json.load(open(H + "variant_scores.json")); VT = json.load(open(H + "variant_table.json")); KR = json.load(open(H + "krules.json"))
FONT = "Arial"; DARK = RGBColor(0x19, 0x19, 0x19); GREY = RGBColor(0x66, 0x66, 0x66); LF = RGBColor(0x1E, 0x9E, 0x84); HR = RGBColor(0x3B, 0x4F, 0x73)
LIGHT = RGBColor(0xF2, 0xF2, 0xF2); ACC = RGBColor(0x25, 0x7D, 0xE0)
DS = ["J4001", "J4624", "J2708", "J399"]
NAME = {"J4001": "WT + ATP", "J4624": "WT + T2a nanobody", "J2708": "F508del/E1371W + ATP", "J399": "E1371Q + ATP"}
KSEL = {"J4001": 3, "J4624": 3, "J2708": 3, "J399": 4}
HN = {"J4001": ["P6", "P7", "P8", "Alt"], "J4624": ["C06", "C07", "C08", "C09", "C10"],
      "J2708": ["C06 · NBD1-less", "C07 · SC′/AO′", "C08 · NBD1-less wide", "C09 · V-shaped"],
      "J399": ["C06 · SC", "C07 · AC", "C08 · AO", "C09 · SEPD", "C10 · AEPD", "C11 · V-shaped"]}
CONS = {"J4001": 3.16, "J4624": 2.86, "J2708": 3.49, "J399": 2.80}
MONT = {"J4001": "WT", "J4624": "T2a", "J2708": "F508", "J399": "E1371Q"}
MN = {"free": "PCA (RPC)", "vq": "Codebook", "diffmap": "Diffusion map", "mlp": "MLP autoencoder", "ica": "ICA", "gmm": "Mixture (DP-GMM)", "umap": "UMAP"}

prs = Presentation(); prs.slide_width = Inches(13.333); prs.slide_height = Inches(7.5); W = 13.333


def text(s, x, y, w, h, t, size=14, color=DARK, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, italic=False):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)); tf = tb.text_frame; tf.word_wrap = True; tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.04); tf.margin_top = tf.margin_bottom = Inches(0.02)
    for i, line in enumerate(t if isinstance(t, list) else [t]):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph(); p.alignment = align
        segs = line if isinstance(line, tuple) else ((line, bold),)
        for seg, b in segs:
            r = p.add_run(); r.text = seg; f = r.font; f.name = FONT; f.size = Pt(size); f.bold = b; f.italic = italic; f.color.rgb = color
    return tb


def bullets(s, x, y, w, h, items, size=15, gap=6):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)); tf = tb.text_frame; tf.word_wrap = True
    for i, it in enumerate(items):
        lvl = 1 if it.startswith("  ") else 0; p = tf.paragraphs[0] if i == 0 else tf.add_paragraph(); p.space_after = Pt(gap)
        r = p.add_run(); r.text = ("– " if lvl else "• ") + it.strip(); r.font.name = FONT; r.font.size = Pt(size - 2 * lvl); r.font.color.rgb = GREY if lvl else DARK
        if lvl: p.level = 1
    return tb


def slide(title, sub=None):
    s = prs.slides.add_slide(prs.slide_layouts[6]); text(s, 0.5, 0.3, W - 1, 0.6, title, 26, DARK, True)
    if sub: text(s, 0.5, 0.88, W - 1, 0.4, sub, 14, GREY)
    return s


def crop(path, pad=8):
    from PIL import Image
    os.makedirs(H + "crop", exist_ok=True); o = H + "crop/" + path.replace(H, "").replace("/", "_")
    if not os.path.exists(o):
        im = Image.open(path).convert("RGBA"); a = np.array(im); bg = (a[..., 3] < 10) | (a[..., :3].min(-1) > 245)
        ys, xs = np.where(~bg); b = (max(xs.min() - pad, 0), max(ys.min() - pad, 0), min(xs.max() + pad, a.shape[1]), min(ys.max() + pad, a.shape[0])); im.crop(b).save(o)
    return o


def picfit(s, path, x, y, w, h):
    from PIL import Image
    p = crop(path); iw, ih = Image.open(p).size; sc = min(w / iw, h / ih); pw, ph = iw * sc, ih * sc
    return s.shapes.add_picture(p, Inches(x + (w - pw) / 2), Inches(y + (h - ph) / 2), Inches(pw), Inches(ph))


def pic(s, path, x, y, w=None, h=None):
    return s.shapes.add_picture(path, Inches(x), Inches(y), Inches(w) if w else None, Inches(h) if h else None)


def arrow(s, x1, y1, x2, y2):
    c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2)); c.line.color.rgb = GREY; c.line.width = Pt(1.5)
    ln = c.line._get_or_add_ln(); t = ln.makeelement(qn("a:tailEnd"), {"type": "triangle"}); ln.append(t)


def table(s, x, y, w, rows, colw, size=12, rowh=0.34, bold_rows=(), head_fill=LIGHT):
    t = s.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(rowh * len(rows))).table
    for j, cw in enumerate(colw): t.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        t.rows[i].height = Inches(rowh)
        for j, v in enumerate(row):
            c = t.cell(i, j); c.text = str(v); c.margin_left = c.margin_right = Inches(0.06); c.vertical_anchor = MSO_ANCHOR.MIDDLE
            c.fill.solid(); c.fill.fore_color.rgb = head_fill if i == 0 else (RGBColor(0xE6, 0xF1, 0xFC) if i in bold_rows else RGBColor(0xFF, 0xFF, 0xFF))
            for p in c.text_frame.paragraphs:
                p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
                for r in p.runs: r.font.name = FONT; r.font.size = Pt(size); r.font.color.rgb = DARK; r.font.bold = (i == 0) or (i in bold_rows)
    return t


# 1 title
s = prs.slides.add_slide(prs.slide_layouts[6])
text(s, 0.8, 2.3, W - 1.6, 1.2, "Label-free conformational classes of CFTR", 36, DARK, True)
text(s, 0.8, 3.3, W - 1.6, 0.8, "Residual-PCA clustering (ICA start) on four cryo-EM datasets: method choice, number of classes, and comparison with heterorefinement", 18, GREY)
text(s, 0.8, 5.6, W - 1.6, 0.4, "December 1, 2026", 14, GREY)

# 2 datasets
s = slide("Four datasets", "Representative 2D class averages of single CFTR particles in detergent micelles (TMDs in the micelle, NBDs below)")
cw = (W - 1.0) / 4
for i, d in enumerate(DS):
    x = 0.5 + i * cw; col = V[d]["rows"][f"ica_K{KSEL[d]}"]; n = sum(col["n"])
    text(s, x, 1.45, cw - 0.2, 0.45, NAME[d], 18, DARK, True, PP_ALIGN.CENTER)
    pic(s, H + f"cls2d/montage_{MONT[d]}.png", x + (cw - 0.2 - 2.55) / 2, 2.0, w=2.55)
    text(s, x, 5.9, cw - 0.2, 0.7, [f"{n:,} particles", f"consensus map {CONS[d]:.2f} Å"], 14, GREY, align=PP_ALIGN.CENTER)
text(s, 0.5, 6.7, W - 1, 0.5, "2D averages: original cryoSPARC 2D classification jobs; E1371Q + ATP: particles grouped by refined viewing direction and averaged (original 2D files unreadable on the NAS).", 11, GREY)

# 3 pipeline
s = slide("Pipeline: residual-PCA clustering with an ICA start", "Every particle keeps one pose from a single consensus refinement; classes are found in image residuals, then each class is refined on its own")
X = [0.45, 4.75, 9.05]; Y = [1.45, 4.35]; PW = 3.85; PH = 2.75
steps = [("1  Fit a PDB model", "V-shaped model (WT) or NBD-dimer 6MSM (E1371Q) fitted into the consensus map → protein envelope and TMD1/TMD2/NBD1/NBD2 masks"),
         ("2  Consensus NU refinement", "One map from all particles; non-uniform refinement sharpens the rigid TMDs (3.87 → 3.15 Å, WT). Poses are fixed from here on"),
         ("3  Residuals → ICA coordinate", "Image minus consensus projection (CTF applied), probabilistic PCA inside the envelope; ICA picks the most non-Gaussian direction"),
         ("4  Conditioned search", "Further coordinates fitted conditional on the first; particles grouped into 300 cells, each cell back-projected into two half-maps"),
         ("5  Map-space k-means, choose K", "Cluster the 300 cell maps; K = elbow of the within-class variance measured between half-maps (noise cancels)"),
         ("6  Own-pose NU per class", "Each class refined from the consensus map with its own pose search, as heterorefinement classes are")]
for k, (t, d) in enumerate(steps):
    x, y = X[k % 3], Y[k // 3]
    text(s, x, y, PW, 0.32, t, 14, DARK, True); text(s, x, y + 0.32, PW, 0.75, d, 10.5, GREY)
    iy = y + 1.05; ih = PH - 1.1
    if k == 0:
        picfit(s, H + "fit/J4001_fit.png", x + 0.1, iy, 1.75, ih - 0.25); picfit(s, H + "fit/J399_fit.png", x + 1.95, iy, 1.75, ih - 0.25)
        text(s, x + 0.1, iy + ih - 0.25, 1.75, 0.25, "WT · V-shaped model", 9, GREY, align=PP_ALIGN.CENTER); text(s, x + 1.95, iy + ih - 0.25, 1.75, 0.25, "E1371Q · 6MSM", 9, GREY, align=PP_ALIGN.CENTER)
    elif k == 1:
        picfit(s, H + "old/nu11_9_25.png", x + 0.1, iy, 1.75, ih - 0.25); picfit(s, H + "old/nu11_9_27.png", x + 1.95, iy, 1.75, ih - 0.25)
        text(s, x + 0.1, iy + ih - 0.25, 1.75, 0.25, "homogeneous · 3.87 Å", 9, GREY, align=PP_ALIGN.CENTER); text(s, x + 1.95, iy + ih - 0.25, 1.75, 0.25, "non-uniform · 3.15 Å", 9, GREY, align=PP_ALIGN.CENTER)
    elif k == 2: pic(s, H + "plots/pipe_hist.png", x + 0.3, iy, h=ih)
    elif k == 3: pic(s, H + "plots/pipe_scatter.png", x + 0.6, iy, h=ih)
    elif k == 4: pic(s, H + "plots/elbow.png", x + 0.4, iy, h=ih)
    else:
        for g in range(3): picfit(s, H + f"renders/full_J4001/renders/solid_J4001_full_nu_ica_K3_g{g}.png", x + 0.05 + g * 1.25, iy, 1.2, ih)
    if k % 3 < 2: arrow(s, x + PW - 0.05, y + 0.16, x + PW + 0.35, y + 0.16)
arrow(s, X[2] + 1.9, Y[0] + PH + 0.0, X[0] + 1.9, Y[1] - 0.05)

# 4 variant choice
s = slide("Which variant? Seven ways to pick the starting coordinate", "Scored against the heteroref classes (comparison only, never used inside the method) and against an independent seed")
rows = [["Start coordinate", "Volume similarity\n(K 2–8)", "Size agreement\n(K 2–8)", "Seed reproducibility\n(ARI, K 2–8)", "At chosen K:\nvolume · size · seed"]]
order = sorted(VT, key=lambda m: -sum(VT[m]["elbow"]))
for m in order:
    a, e = VT[m]["all"], VT[m]["elbow"]; rows.append([MN[m], f"{a[0]:.2f}", f"{a[1]:.2f}", f"{a[2]:.2f}", f"{e[0]:.2f} · {e[1]:.2f} · {e[2]:.2f}"])
table(s, 0.5, 1.5, 7.6, rows, [2.1, 1.3, 1.3, 1.5, 1.4 + 0.0], 12, 0.42, bold_rows=(order.index("ica") + 1,))
bullets(s, 8.5, 1.5, 4.4, 5.4, [
    "Volume similarity: how well our class maps match heteroref maps (cc of difference maps, weighted by class size, both directions)",
    "Size agreement: each class assigned to its most similar heteroref map; class sizes summed per heteroref class and compared (1 = same split). Done on the heteroref partition, so K = 2 and K = 8 are compared fairly",
    "Seed reproducibility: particle labels from two independent runs (ARI)",
    "Volume similarity is a tie (spread 0.02, seed-to-seed noise ±0.03)",
    "ICA: most reproducible and best combined score at the chosen K → used from here on"], 13, 7)
text(s, 0.5, 6.85, 7.6, 0.4, "Means over the four datasets; all maps own-pose NU refined.", 11, GREY)

# 5 K choice
s = slide("How many classes? A label-free rule that stops", "Rules tested without any heteroref input; judged by whether a second seed gives the same K and by the maps it yields")
pic(s, H + "plots/elbow.png", 0.4, 1.45, w=5.6)
def kr(ds, rule):
    r = KR[f"{ds}/ica"]
    if rule == "phys":
        c = KR[ds + "/phys"]; ks = [K for K in range(2, 9) if c.get(f"ica_K{K}", {}).get("calB") == K]; return max(ks) if ks else 1
    return r[rule]
def agree(ds, K):
    r = V[ds]["rows"][f"ica_K{min(max(K, 2), 8)}"]; return (r["V_cov"] + r["V_prec"]) / 2, r["S"]
rows = [["Rule (ICA start)", "K per dataset", "Same K, 2nd seed", "Volume · size"]]
for lab, key, s1 in [("Elbow of within-class variance", "elbow", "elbow_s1"), ("Weakest class halves", "offblend", "offblend_s1"),
                     ("Seed-reproducible classes", "K_rep", None), ("Thermally distinct domain fits", "phys", None)]:
    ks = [kr(d, key) for d in DS]; same = f"{sum(KR[f'{d}/ica'][key] == KR[f'{d}/ica'][s1] for d in DS)}/4" if s1 else "–"
    va = np.mean([agree(d, k)[0] for d, k in zip(DS, ks)]); sa = np.mean([agree(d, k)[1] for d, k in zip(DS, ks)])
    rows.append([lab, " / ".join(map(str, ks)), same, f"{va:.2f} · {sa:.2f}"])
rows.append(["Distinct-volume growth test", "no stop ≤ 12", "–", "–"]); rows.append(["Half-map cross-validation", "10 / 10 / 10 / 10", "–", "–"])
table(s, 6.3, 1.5, 6.6, rows, [2.75, 1.45, 1.15, 1.25], 12, 0.42, bold_rows=(1,))
text(s, 6.3, 4.6, 6.6, 0.3, "K per dataset: WT + ATP / WT + T2a / F508del / E1371Q", 11, GREY)
bullets(s, 6.3, 5.0, 6.6, 2.0, [
    "Elbow: same K on both seeds for all four datasets (26 of 28 variant × dataset runs), best size agreement",
    "Growth test and cross-validation keep splitting: the particles form a continuum (one free-energy basin in every dataset)",
    "Chosen: elbow → K = 3, 3, 3, 4"], 13, 5)

# 6-9 results
for d in DS:
    K = KSEL[d]; r = V[d]["rows"][f"ica_K{K}"]; h = V[d]["hetero"]; nh = len(h["names"]); C = np.array(r["C"])
    s = slide(f"{NAME[d]}: ICA classes (K = {K}) vs heterorefinement",
              f"All maps own-pose NU refined from the same consensus map · seed reproducibility ARI {r['R']:.2f} · size agreement {r['S']:.2f} · heteroref coverage {r['V_cov']:.2f}")
    tot_l = sum(r["n"]); tot_h = sum(h["n"]); order = sorted(range(K), key=lambda i: (r["match"][i], -C[i].max()))
    ncol = max(K, nh); cw = min(2.05, (W - 1.6) / ncol); x0 = 1.3
    text(s, 0.2, 1.55, 1.15, 1.9, ["Label-free", "(ICA)"], 13, LF, True, anchor=MSO_ANCHOR.MIDDLE)
    text(s, 0.2, 4.35, 1.15, 1.9, ["Hetero-", "refinement"], 13, HR, True, anchor=MSO_ANCHOR.MIDDLE)
    for j, i in enumerate(order):
        x = x0 + j * cw; picfit(s, H + f"renders/full_{d}/renders/solid_{d}_full_nu_ica_K{K}_g{i}.png", x + 0.05, 1.3, cw - 0.1, 1.95)
        m = r["match"][i]; cc = C[i, m]
        text(s, x, 3.25, cw, 0.75, [(( f"Class {j + 1}", True),), f"{r['n'][i]:,} ({100 * r['n'][i] / tot_l:.0f}%) · {r['res'][i]:.2f} Å",
                                    f"closest: {HN[d][m].split(' ·')[0]} (cc {cc:.2f})"], 10.5, DARK, align=PP_ALIGN.CENTER)
    for g in range(nh):
        x = x0 + g * cw; picfit(s, H + f"renders/full_{d}/renders/solid_{d}_full_nu_hetero_g{g}.png", x + 0.05, 4.1, cw - 0.1, 1.95)
        text(s, x, 6.05, cw, 0.75, [((HN[d][g], True),), f"{h['n'][g]:,} ({100 * h['n'][g] / tot_h:.0f}%) · {h['res'][g]:.2f} Å",
                                    f"matched share: {100 * r['p'][g]:.0f}%"], 10.5, DARK, align=PP_ALIGN.CENTER)
    text(s, 0.5, 6.95, W - 1, 0.35, "cc = correlation of (class map − consensus) difference maps, 8 Å. Matched share = summed size of our classes whose closest heteroref map is this one." + (" Heteroref C12–C14 (< 9k particles each) not shown." if d == "J399" else ""), 10, GREY)

# 10 issues
s = slide("Current issues and next steps")
text(s, 0.5, 1.3, 6.0, 0.4, "Issues", 18, DARK, True)
bullets(s, 0.5, 1.8, 6.0, 5.2, [
    "No barriers between states: one free-energy basin in every dataset; growth and cross-validation never stop → K is a resolution choice on a continuum",
    "Heteroref classes recovered weakly or not at all: WT P7 (cc 0.52) and Alt, T2a C07 and C10, F508del V-shaped, E1371Q SEPD and V-shaped (AC/AO matches only cc 0.13–0.35)",
    "E1371Q: heteroref classes differ little from each other (cc ≤ 0.4), our 4th class matches none",
    "Seed reproducibility falls with K (WT ARI 0.66 at K 3 → 0.31 at K 8)",
    "Map similarity to heteroref is partly selection bias (sorted noise gives cc 0.45–0.6)",
    "Consensus poses smear the NBDs during classification; own-pose NU fixes the final maps only"], 14, 6)
text(s, 6.9, 1.3, 6.0, 0.4, "Next 1–2 weeks", 18, DARK, True)
bullets(s, 6.9, 1.8, 6.0, 5.2, [
    "NBD-focused residual model (NBD1 / NBD2 masks) to recover the P7-like and V-shaped states",
    "Re-estimate poses per class inside the loop (local refinement between iterations)",
    "Better K rule: held-out likelihood of the residual model + seed agreement; check against the thermally distinct domain-fit count once K 9–12 finish",
    "E1371Q: test the consensus envelope and micelle subtraction",
    "Freeze the ICA + elbow recipe in the repository and rerun all four datasets end to end"], 14, 6)
prs.save(OUT); print("saved", OUT, len(prs.slides), "slides")

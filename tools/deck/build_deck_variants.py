#!/usr/bin/env python3
"""(2026-11-28) RPC variants deck, same layout as CFTR_RPC_vs_heteroref_fullres_K2-8.pptx: one section per variant of the main-coordinate step
(codebook = start_vq, diffusion map = start_diffmap, MLP autoencoder = start_mlp); per dataset a table + one slide per K = 2-8 with ALL heteroref maps (top),
the K variant class maps (bottom), particles + masked GSFSC under every map, and a cc matrix.
Route for every map: ONE consensus NU per dataset (full-size particles, CTF refined); each class keeps those poses and is simply reconstructed
(homo_reconstruct) -> one frame, one alignment quality for all classes.  Heteroref classes (and J4001 Alt0/Alt1) reconstructed the same way.
Top-row pictures + captions: the original heteroref maps where on disk (as in the K2-8 deck); cc always between the same-route reconstructions.
Usage: build_deck_variants.py IN.pptx DATA_FULL DATA_OWN OUT.pptx      (IN = CFTR_fullres_maps_11_27.pptx: only its title slide, heteroref captions and slide size are used)"""
import json, os, re, sys
from PIL import Image
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.opc.packuri import PackURI
from pptx.enum.text import PP_ALIGN
IN, DF, DO, OUT = sys.argv[1], sys.argv[2].rstrip("/") + "/", sys.argv[3].rstrip("/") + "/", sys.argv[4]
CROP = os.path.join(os.path.dirname(os.path.abspath(OUT)), ".deck_crops_var"); os.makedirs(CROP, exist_ok=True)
C = lambda n: [f"C{i:02d}" for i in range(6, 6 + n)]
KS = list(range(2, 9))
ROUTE = os.environ.get("ROUTE", "recon")   # (11-28) "nu" = own-pose NU per class (heteroref too, nu_hetero/nu_alt); "recon" = consensus-pose reconstructions
P = "nu" if ROUTE == "nu" else "recon"
RT = "own-pose NU" if P == "nu" else "consensus-pose recon"
DSN = {"J4001": ("J4001 · gP25 WT", ["P6", "P7", "P8", "Alt"], "320 px (0.83 Å/px)", lambda h: None if h == "Alt" else f"class_{h}"),
       "J399": ("J399 · hP7 E1371Q ATP", C(6), "320 px (0.83 Å/px)", lambda h: f"orig_{h}"),
       "J4624": ("J4624 · eP37 WT T2a", C(5), "320 px (0.83 Å/px)", lambda h: f"class_{h}"),
       "J2708": ("J2708 · eP30 F508del E1371W", C(4), "250 px (1.075 Å/px)", lambda h: None)}
HETS = {ds: [(h, f"{P}_hetero_g{g}", DSN[ds][3](h)) for g, h in enumerate(DSN[ds][1])] for ds in DSN}
HETS["J4001"] += [("Alt0", f"{P}_alt_g0", "class_Alt0"), ("Alt1", f"{P}_alt_g1", "class_Alt1")]
JOBSTATS = {("J4001", "P6"): (85480, 3.02), ("J4001", "P7"): (55151, 3.64), ("J4001", "P8"): (81674, 3.16), ("J4001", "Alt0"): (13452, 5.31), ("J4001", "Alt1"): (17627, 6.32)}
METHODS = [("free", "RPC", "RPC (as in the K2-8 deck): plain PCA of the residual-PCA coordinates gives the main coordinate. Shown here by the SAME consensus-pose route as the variants."),
           ("vq", "RPC-codebook", "Codebook: 300 k-means cells (a codebook) in the residual-PCA coordinates are back-projected; PCA of the cell MAPS gives the main coordinate "
            "(each particle scored by its 8 nearest cells)."),
           ("diffmap", "RPC-diffusion map", "Diffusion map: spectral (diffusion-map) embedding of the residual-PCA coordinates on a 30,000-particle subsample (30-NN graph), "
            "extended to every particle by k-NN regression; its first coordinate is the main coordinate."),
           ("mlp", "RPC-MLP", "MLP: denoising autoencoder (8 → 128 → 128 → 1 → 128 → 128 → 8) on the residual-PCA coordinates; the 1-D bottleneck "
            "(a nonlinear principal curve) is the main coordinate.")]
METHODS += [("ica", "RPC-ICA", "ICA: FastICA of the residual-PCA coordinates (independent components = maximal non-Gaussianity, not variance); the most BIMODAL component "
             "(Sarle's coefficient) is the main coordinate."),
            ("gmm", "RPC-mixture", "Bayesian mixture: Dirichlet-process Gaussian mixture (full covariances) on the residual-PCA coordinates; the posterior log-odds between the "
             "two heaviest states is the main coordinate."),
            ("umap", "RPC-UMAP", "UMAP: 1-D manifold embedding of the residual-PCA coordinates (fuzzy-graph cross-entropy, optimized - not an eigenproblem) on a "
             "50,000-particle subsample, extended to every particle by k-NN regression.")]
SEL = os.environ.get("DECK_METHODS")   # (11-28) e.g. DECK_METHODS=ica -> a deck for one method; default = RPC + codebook + diffusion map + MLP
METHODS = [x for x in METHODS if x[0] in SEL.split(",")] if SEL else METHODS[:4]
DARK = RGBColor(0x1F, 0x2A, 0x37); GREY = RGBColor(0x6B, 0x72, 0x80); TEAL = RGBColor(0x2A, 0x9D, 0x8F); NAVY = RGBColor(0x4A, 0x5D, 0x7E)
LIGHT = RGBColor(0xF3, 0xF4, 0xF6); WHITE = RGBColor(255, 255, 255); W = 13.333
fmt = lambda v: "–" if v is None else f"{v:.2f}"
res_of = lambda r: r["fsc"]["masked"] if r and r.get("fsc") else None
prs = Presentation(IN); title_of = lambda s: s.shapes[0].text_frame.text if s.shapes and s.shapes[0].has_text_frame else ""
data = {d: json.load(open(DF + d + "/collect.json")) for d in DSN if os.path.exists(DF + d + "/collect.json")}
CCA = {d: json.load(open(DF + d + "/cc_all.json")) for d in DSN if os.path.exists(DF + d + "/cc_all.json")}
ccv = lambda ds, a, b: CCA.get(ds, {}).get(a, {}).get(b)
ORIG = {}
for s in prs.slides:   # original full-data heteroref stats from the input deck's captions (J4001 replaced by the job values)
    d = next((d for d in DSN if title_of(s).startswith(DSN[d][0]) and "all heterorefinement" in title_of(s)), None)
    if not d or d == "J2708": continue
    for sh in s.shapes:
        m = sh.has_text_frame and re.match(r"(\S+)\n([\d,]+) particles\n(\d+\.\d+) Å \(full-data", sh.text_frame.text)
        if m: ORIG[(d, m.group(1))] = (int(m.group(2).replace(",", "")), float(m.group(3)))
ORIG.update(JOBSTATS)
# ---- keep only the title slide
lst = prs.slides._sldIdLst
for i in range(len(lst) - 1, 0, -1):
    el = lst[i]; prs.part.drop_rel(el.rId); lst.remove(el)
t0 = prs.slides[0]; NEWT = [(f"{METHODS[0][1]}: K = 2–8 {'own-pose refined' if P == 'nu' else 'consensus-pose'} maps vs heteroref" if SEL else "RPC and its variants: codebook, diffusion map, MLP"), ("J4001 · J399 · J4624 · J2708 — every class (and every heteroref class) NU-refined on its own poses from the consensus map, as the heteroref maps were" if P == "nu" else "J4001 · J399 · J4624 · J2708 — like-for-like: every class (all four methods and heteroref) reconstructed at one set of consensus poses"), "2026-11-28"]
for sh, new in zip([x for x in t0.shapes if x.has_text_frame and x.text_frame.text.strip()], NEWT):
    rs = sh.text_frame.paragraphs[0].runs
    if rs: rs[0].text = new; [setattr(x, "text", "") for x in rs[1:]]
    for p in sh.text_frame.paragraphs[1:]:
        for x in p.runs: x.text = ""
def text(s, x, y, w, h, lines, size=12, color=DARK, bold=False, align=None):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)); tf = tb.text_frame; tf.word_wrap = True
    for i, ln in enumerate(lines if isinstance(lines, list) else [lines]):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph(); r = p.add_run(); r.text = ln; r.font.size = Pt(size); r.font.color.rgb = color; r.font.bold = bold and i == 0
        if align: p.alignment = align
    tf.margin_left = tf.margin_right = Inches(0.02); return tb
def header(s, title, sub):
    text(s, 0.45, 0.22, W - 0.9, 0.6, title, 22, DARK, True)
    bar = s.shapes.add_shape(1, Inches(0.45), Inches(0.86), Inches(1.2), Inches(0.05)); bar.fill.solid(); bar.fill.fore_color.rgb = TEAL; bar.line.fill.background()
    if sub: text(s, 0.45, 0.93, W - 0.9, 0.5, sub, 11, GREY)
def table(s, rows, x, y, w, colw, size=9, rowh=0.26, hl=None, hdr=TEAL):
    t = s.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(rowh * len(rows))).table
    for j, cw in enumerate(colw): t.columns[j].width = Inches(w * cw / sum(colw))
    for i, row in enumerate(rows):
        t.rows[i].height = Inches(rowh)
        for j, v in enumerate(row):
            c = t.cell(i, j); c.text = str(v) if str(v) else " "; r = c.text_frame.paragraphs[0].runs[0]; r.font.size = Pt(size)
            r.font.bold = i == 0 or bool(hl and (i, j) in hl); r.font.color.rgb = WHITE if i == 0 else (TEAL if hl and (i, j) in hl else DARK)
            c.fill.solid(); c.fill.fore_color.rgb = hdr if i == 0 else (LIGHT if i % 2 else WHITE); c.margin_top = c.margin_bottom = Inches(0.01); c.margin_left = c.margin_right = Inches(0.04)
def table_slide(title, sub, rows, colw, size=10, rowh=0.27):
    s = prs.slides.add_slide(prs.slide_layouts[6]); header(s, title, sub)
    halves = [rows] if len(rows) <= 19 else [rows[:(len(rows) + 1) // 2 + 1], [rows[0]] + rows[(len(rows) + 1) // 2 + 1:]]
    tw = (W - 0.9) if len(halves) == 1 else (W - 1.1) / 2
    for k, rr in enumerate(halves): table(s, rr, 0.45 + k * (tw + 0.2), 1.8, tw, colw, size, rowh)
    return s
def bbox(files):
    bb = None
    for f in files:
        b = Image.open(f).convert("RGBA").split()[3].getbbox()
        if b: bb = b if bb is None else (min(bb[0], b[0]), min(bb[1], b[1]), max(bb[2], b[2]), max(bb[3], b[3]))
    return bb
def crop(src, bb, tag):
    out = f"{CROP}/{tag}.png"
    if not os.path.exists(out): im = Image.open(src).convert("RGBA").crop(bb); bg = Image.new("RGB", im.size, "white"); bg.paste(im, (0, 0), im); bg.save(out)
    return out
# ---- method slide
s = prs.slides.add_slide(prs.slide_layouts[6])
header(s, "RPC and its variants: only the main-coordinate step changes", "Same residual-PCA clustering (RPC) pipeline; step 3 (how the main heterogeneity coordinate is found) is swapped. No neural network on images, no heteroref input.")
steps = [("Shared steps", "Fixed consensus poses → probabilistic PCA of particle–consensus residuals (8 directions, 50–7 Å) → [main coordinate] → conditioned iterative search "
          "for further coordinates → 300 cells back-projected, cell maps grouped into K classes by weighted k-means.")] + [(n, d) for _, n, d in METHODS] + \
        [("Route (this deck)", ("Each class: its own NU refinement on the full-size particles, started from the consensus map (no heteroref map or label as input), "
          "poses re-refined per class, exactly like the heteroref class maps. Heteroref classes refined the same way for the cc." if P == "nu" else "ONE consensus NU refinement per dataset on the full-size particles (CTF refined). Every class keeps those poses and is simply reconstructed: "
          "one frame and one alignment quality for all classes. Heteroref classes reconstructed the same way."))]
for i, (a, b) in enumerate(steps):
    y = 1.55 + i * 0.9; text(s, 0.6, y, 3.0, 0.8, a, 14, TEAL, True); text(s, 3.6, y + 0.02, 9.2, 0.9, b, 12, DARK)
# ---- overview
over = [["Dataset", "Method", "Consensus NU", f"Classes K 2–8, {RT}", f"Heteroref classes, {RT}"]]
for ds in DSN:
    if ds not in data: continue
    R = data[ds]; hf = [res_of(R[k]) for _, k, _ in HETS[ds] if res_of(R.get(k))]
    for m, name, _ in METHODS:
        v = [res_of(r) for k, r in R.items() if re.match(rf"{P}_{m}_K[2-8]_g\d+$", k) and res_of(r)]
        over.append([DSN[ds][0] if m == METHODS[0][0] else "", name, f"{fmt(res_of(R['nu_all']))} Å" if m == METHODS[0][0] else "", f"{min(v):.2f}–{max(v):.2f} Å" if v else "–", f"{min(hf):.2f}–{max(hf):.2f} Å" if hf and m == METHODS[0][0] else ""])
table_slide(f"Overview: {METHODS[0][1] if SEL and len(METHODS) == 1 else 'RPC and variants'}, {'own-pose NU' if P == 'nu' else 'consensus poses'}", "Masked GSFSC 0.143. " + ("Every class NU-refined on its own poses, started from the consensus NU map." if P == "nu" else "All maps of a dataset share one consensus NU (its poses and CTF); classes are reconstructed, not refined."),
            over, [1.6, 1.2, 1.0, 2.0, 1.8], 11, 0.4)
# ---- sections
for m, name, desc in METHODS:
    s = prs.slides.add_slide(prs.slide_layouts[6]); text(s, 0.8, 2.6, W - 1.6, 1.0, name, 40, TEAL, True); text(s, 0.8, 3.7, W - 1.6, 1.5, desc, 16, DARK)
    for ds in DSN:
        if ds not in data: continue
        R = data[ds]; ttl, _, stack, _ = DSN[ds]; HS = HETS[ds]; hn = [h[0] for h in HS]; hk = [h[1] for h in HS]; H = len(HS)
        def closest(key):
            v = {j: ccv(ds, key, hk[j]) for j in range(H)}; v = {j: x for j, x in v.items() if x is not None}; return (max(v, key=v.get), v) if v else (None, v)
        rows = [["Set", "Class", "Particles", f"{RT} (Å)", "NBD1", "Closest heteroref (cc)"]]
        for k in KS:
            for g in range(k):
                r = R.get(f"{P}_{m}_K{k}_g{g}")
                if not r: continue
                b, v = closest(f"{P}_{m}_K{k}_g{g}")
                rows.append([f"{name} K = {k}" if g == 0 else "", f"g{g}", f"{(r.get('n') or 0):,}", fmt(res_of(r)), fmt(r.get("nbd1")), f"{hn[b]} ({v[b]:.2f})" if b is not None else ""])
        for j, (h, key, _) in enumerate(HS):
            r = R.get(key)
            if r: rows.append(["Heteroref" if j == 0 else "", h, f"{(r.get('n') or 0):,}", fmt(res_of(r)), fmt(r.get("nbd1")), ""])
        table_slide(f"{ttl} — {name}: all classes", f"{stack}; consensus NU {fmt(res_of(R['nu_all']))} Å (CTF refined); " + ("every class NU-refined on its own poses from it. " if P == "nu" else "every class reconstructed at those poses. ") + "Masked GSFSC 0.143. "
                    "NBD1 = NBD1/TMD density vs consensus. cc = (map − consensus), same route (evaluation only).", rows, [1.5, 0.6, 0.9, 1.3, 0.6, 1.4], 9 if len(rows) > 19 else 10, 0.24 if len(rows) > 19 else 0.27)
        het = []
        for h, key, o in HS:
            f = f"{DO}renders/solid_{ds}_{o}.png" if o else None
            if f and os.path.exists(f) and (ds, h) in ORIG: n, rs = ORIG[(ds, h)]; het.append((h, f, n, rs, "orig"))
            else: r = R.get(key); het.append((h, f"{DF}{ds}/renders/solid_{ds}_full_{key}.png", r and r.get("n"), res_of(r), "full"))
        cls = {k: [(g, f"{DF}{ds}/renders/solid_{ds}_full_{P}_{m}_K{k}_g{g}.png", R.get(f"{P}_{m}_K{k}_g{g}")) for g in range(k)] for k in KS}
        bb = bbox([x[1] for x in het if os.path.exists(x[1])] + [x[1] for k in KS for x in cls[k] if os.path.exists(x[1])])
        asp = (bb[2] - bb[0]) / (bb[3] - bb[1]); ncol = max(H, max(KS)); areaw = 8.55 if ncol <= 6 else 9.75
        gap = 0.12 if ncol <= 6 else 0.05; pw = min((areaw - gap * (ncol - 1)) / ncol, 2.1 * asp); ph = pw / asp
        for k in KS:
            s = prs.slides.add_slide(prs.slide_layouts[6])
            header(s, f"{ttl} — K = {k}: {name} vs heteroref classes",
                   f"Top: heteroref classes. Bottom: the {k} {name} classes (label-free, no heteroref input). " + ("Class maps: own-pose NU per class from the consensus map. " if P == "nu" else "Variant maps: consensus-pose reconstructions (one consensus NU, poses kept). ")
                   + "Unsharpened, protein mask, 35,000 Å³, NBDs up.")
            for row, (lab, items, col) in enumerate([("Heteroref classes   (name / particles / masked GSFSC)", het, NAVY), (f"{name} classes, K = {k}   ({RT}, {stack})", cls[k], TEAL)]):
                y0 = 1.5 + row * (ph + 0.85); text(s, 0.45, y0, areaw, 0.3, lab, 12, col, True)
                for c, it in enumerate(items):
                    x = 0.45 + c * (pw + gap); y = y0 + 0.3
                    if row == 0: h, f, n, rs, src = it; cap = [h + ("*" if src == "full" and ds != "J2708" else ""), f"{n:,}" if n else "–", f"{fmt(rs)} Å"]
                    else: g, f, r = it; cap = [f"g{g}", f"{r['n']:,}" if r and r.get("n") else "–", f"{fmt(res_of(r))} Å"]
                    if os.path.exists(f): s.shapes.add_picture(crop(f, bb, f"{ds}_{os.path.basename(f)[:-4]}"), Inches(x), Inches(y), Inches(pw), Inches(ph))
                    else:
                        b_ = s.shapes.add_shape(1, Inches(x), Inches(y), Inches(pw), Inches(ph)); b_.fill.solid(); b_.fill.fore_color.rgb = LIGHT; b_.line.fill.background()
                        text(s, x, y + ph / 2 - 0.15, pw, 0.3, "missing", 10, GREY, align=PP_ALIGN.CENTER)
                    text(s, x, y + ph + 0.01, pw, 0.5, cap, 9 if ncol <= 6 else 7, col, True, PP_ALIGN.CENTER)
            mtx = [[""] + hn]; hl = set()
            for g in range(H): mtx.append([hn[g]] + ["—" if j == g else (f"{ccv(ds, hk[g], hk[j]):.2f}" if ccv(ds, hk[g], hk[j]) is not None else "") for j in range(H)])
            for g in range(k):
                b, vals = closest(f"{P}_{m}_K{k}_g{g}"); mtx.append([f"g{g}"] + [f"{vals[j]:.2f}" if j in vals else "" for j in range(H)])
                if b is not None: hl.add((len(mtx) - 1, 1 + b))
            tx = 0.45 + areaw + 0.2; tw = W - 0.35 - tx; text(s, tx, 1.5, tw, 0.3, "cc between maps", 12, DARK, True)
            table(s, mtx, tx, 1.82, tw, [1.0] + [1] * H, 8 if H > 5 else 9, 0.25, hl, NAVY)
            note = [f"cc of (map − consensus) at 8 Å inside the envelope, between {'own-pose NU maps' if P == 'nu' else 'consensus-pose reconstructions'} (heteroref ones too), so all values are comparable. Bold = closest heteroref per class."]
            if ds == "J2708": note.append("J2708: original heteroref maps not on disk; heteroref pictures are the same-route reconstructions.")
            else: note.append("Heteroref pictures + captions: original full-data NU maps" + ("; * = original not on disk, same-route map shown." if any(x[4] == "full" for x in het) else "."))
            if ds == "J399": note.append("C12–C14 (< 9k particles) left out.")
            if ds == "J4001": note.append("Alt0 / Alt1 = the two classes of hetero J2980 of the AltNBD1 class (NU J2982 / J2984); captions from the cryoSPARC jobs.")
            text(s, tx, 1.82 + 0.25 * len(mtx) + 0.1, tw, 2.5, note, 9 if len(note) <= 2 else 7, GREY)
for i, sl in enumerate(prs.slides): sl.part.partname = PackURI(f"/ppt/slides/slide{i + 1}.xml")
prs.save(OUT); print("saved", OUT, len(prs.slides), "slides")

"""(2026-11-08) Append "low-resolution recon tree vs heterorefinement" slides (one per dataset in CONFIGS) to a deck, written to
a new file. Styling copied from slide 6 of CFTR_update_11_7.pptx (title, header bar + bold 11 pt header). Per slide:
  top left   tree parameters: net held-out gain vs K per image-fit band (fig_compare.py kscore.png) + one line of settings
  top right  ab initio + NU maps (consensus, tree groups, heteroref classes; solid colours, deck render style) + captions
  bottom     10 A difference density over the consensus at the random-pair noise maximum (tree ends, classes, random control)
             + ONE metric bar chart: protein-only map difference x random subsets (fig_compare.py sep.png)
Usage (python-pptx venv): add_compare_slides.py IN.pptx OUT.pptx NAME [NAME ...]"""
import copy, json, sys
from pathlib import Path
from PIL import Image
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor

R = Path("/data/hCFTR/mae2183/cryoem-classification/results_cryodrgn")
INK, MUTED = RGBColor(0x2E, 0x33, 0x38), RGBColor(0x62, 0x66, 0x6A)


def hp12():
    C = R / "J207_hP12_IDOR4/recon_tree/compare_lowres"
    cmp_ = json.load(open(C / "compare.json")); m = cmp_["maps"]
    n = dict(consensus=61040, r0=17091, r1=26217, r2=17732, C06=35067, C07=25973)
    cap = lambda k, lab: f"{lab}\n{n[k] / 1000:.1f}k · {m[k]['res_0143']:.2f} Å"
    return dict(
        dir=C,
        title="hP12 J207: Low-Resolution Recon Tree vs Heterorefinement",
        k_head="Recon tree: scoring the image fit at lower resolution",
        k_text="Volume PC1 axis · half the particles build each group map, the other half are scored · net gain = fit gain − "
               "cost of fewer particles · K = 2–8, best kept. Only 40–15 Å passes: K = 3; no group splits further.",
        maps_head="Ab initio + NU maps (same 61,040 particles, same settings)",
        maps=[("consensus", cap("consensus", "consensus"), "grey"), ("r0", cap("r0", "tree r0"), "group"),
              ("r1", cap("r1", "tree r1"), "group"), ("r2", cap("r2", "tree r2"), "group"),
              ("C06", cap("C06", "heteroref C06"), "class"), ("C07", cap("C07", "heteroref C07"), "class")],
        maps_note=f"Each tree group is 57 % C06 / 43 % C07, like the whole set (AMI {cmp_['particles']['ami']:.3f}): the two sortings are unrelated.",
        diff_head="Where the maps differ (10 Å, shown above the largest random-subset difference)",
        diffs=[("r2_minus_r0", "tree r2 − r0"), ("C07_minus_C06", "heteroref C07 − C06"), ("rand1_minus_rand0", "random − random (17k each)")],
        diff_note="red = more density in the first map, blue = less. Tree: one blob in the TMD cavity (inner vestibule: K190, R303, "
                  "D1152), r0 < r1 < r2. Heteroref: no protein difference above noise (72 % of its difference is in the micelle).",
        sep_head="How different, on the protein (one metric)",
        notes=("hP12 J207 (IDOR4), 61,040 particles. Recon tree on volume PC1 with the cross-validated test (corrected rule), K = 2 to 8, "
               "best K kept. With the default image-fit band (30-6 A) every K fails: the gain from splitting is smaller than the cost "
               "of building each map from fewer particles. At 30-10 A K = 2 nearly breaks even (0.15 vs 0.67 needed). At 40-15 A every K "
               "passes and K = 3 scores best (6.7; K = 4 6.2, K = 2 5.8); none of the three groups splits again. "
               "Each group and each of the two J207 heterorefinement protein classes (C06, C07) was run through ab initio (1 class) + "
               "NU with the same settings as the J4001 groups (P7 J637 / J647): P12 J379-J393; two random 17,091-particle subsets "
               "(J394-J399) give the noise baseline. Maps aligned in the deck frame. "
               "Metric: rms difference of two maps at 10 A on the protein (within 4 A of the fitted model), divided by the noise "
               "expected from their half maps, then by the same number for the two random subsets (= 1.0). r0 vs r2 = 2.7x random; "
               "C06 vs C07 = 1.3x on the protein but 2.6x over the whole map: their difference is mostly the micelle. "
               "Difference density at 6.5 noise sd (just above the random pair's maximum, 6.3): r2 - r0 shows one ~9,000 A^3 blob inside "
               "the TMDs near K190, R303, L986, T990, D1152, L1156 (pore inner vestibule), weakest in r0, strongest in r2; possibly the "
               "bound compound, a lipid or detergent - needs checking at higher resolution / with the model. Resolutions follow particle "
               "number (consensus 3.54 A; 17-26k maps 3.8-4.3 A)."))


CONFIGS = {"J207_hP12_IDOR4": hp12}
COL = {"grey": None}


def crop(src, box, dst):
    im = Image.open(src).crop(box); im.save(dst); return dst


def build(prs, cfg):
    tmpl = prs.slides[5]; shp = {s.name: s for s in tmpl.shapes}
    s = prs.slides.add_slide(tmpl.slide_layout)
    for ph in list(s.placeholders):
        ph._element.getparent().remove(ph._element)
    sp = s.shapes._spTree

    def clone(name, x, y, text=None, w=None):
        e = copy.deepcopy(shp[name]._element); sp.append(e); sh = s.shapes[-1]
        sh.left, sh.top = Inches(x), Inches(y)
        if w is not None:
            sh.width = Inches(w)
        if text is not None:
            r = sh.text_frame.paragraphs[0].runs; r[0].text = text
            for extra in r[1:]:
                extra._r.getparent().remove(extra._r)
        return sh

    def head(x, y, w, text, bar="Traj Bar vol"):
        clone(bar, x - 0.16, y + 0.02); clone("Traj Head vol", x, y, text, w)

    def note(x, y, w, h, text, size=9, color=MUTED, center=False):
        tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)); tf = tb.text_frame; tf.word_wrap = True
        for k, line in enumerate(text.split("\n")):
            p = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
            r = p.add_run(); r.text = line; r.font.size = Pt(size); r.font.color.rgb = color; r.font.name = "Roboto"
            if center:
                from pptx.enum.text import PP_ALIGN
                p.alignment = PP_ALIGN.CENTER
        for side in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
            setattr(tf, side, 0)
        return tb

    clone("Title 1", 0.45, 0.22, cfg["title"])
    D = cfg["dir"]; F = D / "figs"
    head(0.6, 0.98, 4.4, cfg["k_head"], "Traj Bar lat")
    s.shapes.add_picture(str(F / "kscore.png"), Inches(0.45), Inches(1.3), width=Inches(4.2))
    note(0.6, 4.08, 4.2, 0.6, cfg["k_text"], size=8.5)
    head(5.25, 0.98, 7.6, cfg["maps_head"])
    x0, wmap = 5.15, 1.27
    for i, (nm, cap, kind) in enumerate(cfg["maps"]):
        x = x0 + i * wmap + (0.12 if i >= 1 else 0) + (0.12 if i >= 4 else 0)
        p = crop(D / f"renders/solid_{nm}.png", (175, 55, 525, 625), F / f"map_{nm}.png")
        s.shapes.add_picture(str(p), Inches(x + 0.12), Inches(1.32), height=Inches(1.75))
        note(x - 0.05, 3.1, wmap + 0.1, 0.42, cap, size=8.5, color=INK, center=True)
    note(5.27, 3.62, 7.6, 0.3, cfg["maps_note"], size=8.5)
    head(0.6, 4.78, 7.4, cfg["diff_head"], "Traj Bar lat")
    for i, (nm, cap) in enumerate(cfg["diffs"]):
        p = crop(D / f"renders/diff_{nm}.png", (125, 40, 575, 660), F / f"diff_{nm}.png")
        x = 0.55 + i * 2.35
        s.shapes.add_picture(str(p), Inches(x + 0.35), Inches(5.08), height=Inches(1.6))
        note(x, 6.7, 2.3, 0.2, cap, size=8.5, color=INK, center=True)
    note(0.6, 6.95, 7.2, 0.45, cfg["diff_note"], size=8)
    head(8.35, 4.78, 4.6, cfg["sep_head"])
    s.shapes.add_picture(str(F / "sep.png"), Inches(8.2), Inches(5.1), width=Inches(4.75))
    s.notes_slide.notes_text_frame.text = cfg["notes"]


src, dst = sys.argv[1], sys.argv[2]
prs = Presentation(src)
assert prs.slides[5].shapes.title.text.startswith("Following PC1")
for name in sys.argv[3:]:
    build(prs, CONFIGS[name]())
prs.save(dst)
print("saved", dst, len(prs.slides), "slides")

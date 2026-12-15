"""(2026-11-08) Append slide-6-style slides (latent PC1 row over volume PC1 row, K = 20 decoded maps each) for hP12 J207 and"""
import copy, json, sys
from pathlib import Path
from pptx import Presentation

R = Path("/data/hCFTR/mae2183/cryoem-classification/results_cryodrgn")
SETS = [("J207_hP12_IDOR4", "hP12 J207 (IDOR4, 61k particles)",
         "hP12 J207: no dominant direction in z (latent PCs 1-3 hold {l0:.1f} / {l1:.1f} / {l2:.1f} % of the variance, about what the "
         "VAE prior alone gives). Volume PC1 is reproducible (bootstrap |cos| {vb:.3f}) but only {ratio:.1f}x PC2 ({v0:.1f} vs {v1:.1f} %). "
         "The maps change very little along either axis; colour = difference from this dataset's own trajectory mean, so with so "
         "little change it is mostly noise. Recon tree: K = 2-8 all fail the held-out reconstruction test, 1 group. Note the "
         "cryoSPARC map for this set came out in the mirror hand; maps were flipped for display."),
        ("J399_hP7_E1371Q_ATP", "J399 (E1371Q + ATP, 300k particles)",
         "J399: latent PCs 1-3 hold {l0:.1f} / {l1:.1f} / {l2:.1f} % of z variance (no dominant latent direction, as for J4001). "
         "Volume PC1 holds {v0:.1f} % of map variance ({ratio:.1f}x PC2, {v1:.1f} %), bootstrap |cos| {vb:.4f}; the maps go from "
         "blue (less density than the trajectory mean) at one end to red at the long right-hand tail.")]

src, dst = sys.argv[1], sys.argv[2]
prs = Presentation(src)
tmpl = prs.slides[5]
assert tmpl.shapes.title.text.startswith("Following PC1"), tmpl.shapes.title.text
shp = {s.name: s for s in tmpl.shapes}
for name, label, note in SETS:
    st = json.load(open(R / name / "traj20/stats.json"))
    lv, vv = [100 * x for x in st["latent_var"]], [100 * x for x in st["volume_var"]]
    s = prs.slides.add_slide(tmpl.slide_layout)
    for ph in list(s.placeholders):
        ph._element.getparent().remove(ph._element)
    for nm in ("Title 1", "Traj Bar lat", "Traj Head lat", "Traj Bar vol", "Traj Head vol"):
        s.shapes._spTree.append(copy.deepcopy(shp[nm]._element))
    new = {x.name: x for x in s.shapes}

    def settext(sh, t):
        r = sh.text_frame.paragraphs[0].runs
        r[0].text = t
        for extra in r[1:]:
            extra._r.getparent().remove(extra._r)
    settext(new["Title 1"], f"{label}: 20 Decoded Maps Along PC1 (VAE)")
    settext(new["Traj Head lat"], f"Latent PC1  ({lv[0]:.1f} % of z variance; PC2 {lv[1]:.1f} %)")
    settext(new["Traj Head vol"], f"Volume PC1  ({vv[0]:.1f} % of map variance; PC2 {vv[1]:.1f} %)")
    for sp in ("lat", "vol"):
        ref = shp[f"Traj Fig {sp}"]
        pic = s.shapes.add_picture(str(R / name / f"traj20/figs/traj20_{sp}.png"), ref.left, ref.top, width=ref.width)
        pic.name = f"Traj Fig {sp}"
    s.notes_slide.notes_text_frame.text = note.format(l0=lv[0], l1=lv[1], l2=lv[2], v0=vv[0], v1=vv[1], ratio=vv[0] / vv[1],
                                                      vb=st["volume_pc1_boot_cos"]["median"])
prs.save(dst)
print("saved", dst, len(prs.slides), "slides")

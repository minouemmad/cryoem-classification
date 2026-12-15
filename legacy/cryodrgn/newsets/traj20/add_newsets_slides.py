"""(2026-11-09, user: add the finished J4624 / J2708 cryoDRGN volumes to the slides) Insert one slide per new dataset (latent PC1 row"""
import copy, json, sys
from pathlib import Path
import numpy as np
from pptx import Presentation

R = Path("/data/hCFTR/mae2183/cryoem-classification/results_cryodrgn")


def tree(d, t):
    lv = np.load(R / d / "recon_tree" / t / "leaves.npy"); n = np.bincount(lv[lv >= 0])
    ami = open(R / d / "recon_tree" / f"{t}.log").read().strip().splitlines()[-1].split("AMI")[-1].strip()
    return f"{len(n)} group{'s' if len(n) > 1 else ''} ({' / '.join(f'{x / 1e3:.0f}k' for x in n)}), AMI vs heteroref {ami}"


SETS = [("J4624_eP37_WT_T2a", "J4624 (WT + T2a, 298k particles)"),
        ("J2708_eP30_F508del_E1371W", "J2708 (F508del-E1371W, 229k)")]
deck = sys.argv[1]
prs = Presentation(deck)
T = [s.shapes.title.text if s.shapes.title is not None else "" for s in prs.slides]
for name, _ in SETS:
    for i in [i for i, t in enumerate(T) if t.startswith(name.split("_")[0] + " (")][::-1]:
        sid = prs.slides._sldIdLst[i]; prs.part.drop_rel(sid.rId); prs.slides._sldIdLst.remove(sid)
    T = [s.shapes.title.text if s.shapes.title is not None else "" for s in prs.slides]
ti = [i for i, t in enumerate(T) if t.startswith("J399 (E1371Q")][0]
tmpl = prs.slides[ti]; shp = {s.name: s for s in tmpl.shapes}
pos = ti + 1
for name, label in SETS:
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
        p = s.shapes.add_picture(str(R / name / f"traj20/figs/traj20_{sp}.png"), ref.left, ref.top, width=ref.width)
        p.name = f"Traj Fig {sp}"
    s.notes_slide.notes_text_frame.text = (
        f"{label}: cryoDRGN VAE (Gaussian prior, zdim 10, 128 px, 50 epochs) on NU-refined poses from a fresh homogeneous -> NU refinement "
        f"of the heteroref particle set (same recipe as J4001). Latent PCs 1-3 hold {lv[0]:.1f} / {lv[1]:.1f} / {lv[2]:.1f} % of z variance "
        f"(latent PC1 bootstrap |cos| {st['latent_pc1_boot_cos']['median']:.3f}); volume PC1 holds {vv[0]:.1f} % of map variance "
        f"({vv[0] / vv[1]:.1f}x PC2), bootstrap |cos| {st['volume_pc1_boot_cos']['median']:.3f}. Colour = difference from this dataset's own "
        f"trajectory mean. Recon trees (held-out reconstruction test): volume PC1 -> {tree(name, 'tree_volume_pc1_incremental')}; "
        f"latent PC1 -> {tree(name, 'tree_latent_pc1_incremental')}. Heteroref labels are evaluation only." + (" The decoded maps came out in the mirror hand and were flipped for display." if json.load(open(R / name / "traj20/aligned/fit.json"))["hand"] == "mirror" else ""))
    lst = prs.slides._sldIdLst; el = lst[-1]; lst.remove(el); lst.insert(pos, el); pos += 1
prs.part.rename_slide_parts([sid.rId for sid in prs.slides._sldIdLst])
prs.save(deck)
print("saved", deck, len(prs.slides), "slides")
for i, s in enumerate(prs.slides, 1):
    print(f"  {i:2d} {(s.shapes.title.text if s.shapes.title is not None else '')[:90]}")

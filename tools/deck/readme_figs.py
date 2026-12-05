"""README figures, one per dataset: the 8 RPC classes (PCA start, K = 8) in one row, left to right along the model's main coordinate, and each
baseline (heterogeneous refinement) map above the RPC class it is most similar to.  Pairs are taken by difference-map correlation, highest
first, one baseline map per RPC class.
Pictures and captions are those of the K = 8 PCA-start slides.   Usage: readme_figs.py DECK.pptx DATA OUTDIR
DATA = $WORK/purify, holding <DS>_full/cs/{cc_all.json (8_compare/cc_all.py), trajectory.json (8_compare/trajectory.py)}"""
import io, json, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from pptx import Presentation

deck, data, out = Presentation(sys.argv[1]), sys.argv[2], sys.argv[3]
SETS = {"J4001": ("WT + ATP", ["P6", "P7", "P8", "Alt0", "Alt1"]), "J4624": ("WT + T2a nanobody", ["C06", "C07", "C08", "C09", "C10"]),
        "J2708": ("F508del/E1371W + ATP", ["C06", "C07", "C08", "C09"]), "J399": ("E1371Q + ATP", ["C06", "C07", "C08", "C09", "C10", "C11"])}


def slide_maps(title):
    """{name: (picture, particles, resolution)} from the captions "name / particles / x Å" and the picture above each"""
    s = next(s for s in deck.slides if any(h.has_text_frame and h.text_frame.text.startswith(title) for h in s.shapes))
    pics = [h for h in s.shapes if h.shape_type == 13]; maps = {}
    for h in s.shapes:
        t = h.text_frame.text.split("\n") if h.has_text_frame else []
        if len(t) == 3 and t[2].endswith("Å"):
            p = min((p for p in pics if abs(p.left - h.left) < 100000 and p.top < h.top), key=lambda p: h.top - p.top)
            im = np.array(Image.open(io.BytesIO(p.image.blob)).convert("RGB")); y, x = np.nonzero(im.min(-1) < 245)
            maps[t[0]] = (im[y.min():y.max() + 1, x.min():x.max() + 1], t[1], t[2])
    return maps


for ds, (title, names) in SETS.items():
    maps = slide_maps(f"{title} — K = 8: RPC, PCA start")
    cc, tr = json.load(open(f"{data}/{ds}_full/cs/cc_all.json")), json.load(open(f"{data}/{ds}_full/cs/trajectory.json"))
    key = {n: f"nu_alt_g{n[-1]}" if n.startswith("Alt") else f"nu_hetero_g{i}" for i, n in enumerate(names)}
    order = [int(k) for k in np.argsort(tr["rpc"])]
    sim = {(k, n): cc[f"nu_free_K8_g{k}"][key[n]] for k in range(8) for n in names}
    above = {}
    for k, n in sorted(sim, key=sim.get, reverse=True):
        if k not in above and n not in above.values(): above[k] = n
    print(title, "left to right:", [(above.get(k, "-"), round(sim[k, above[k]], 2) if k in above else "") for k in order])

    fig, ax = plt.subplots(2, 8, figsize=(16, 6.2))
    for a in ax.ravel(): a.axis("off")
    for j, k in enumerate(order):
        for r, name, label, colour in ((0, above.get(k), above.get(k), "#3B4F73"), (1, f"g{k}", "RPC", "#1F7A6E")):
            if name is None: continue
            im, count, res = maps[name]; ax[r, j].imshow(im); ax[r, j].set_title(f"{label}\n{count} · {res}", fontsize=10, color=colour)
    plt.tight_layout(h_pad=1.2, w_pad=0.3)
    fig.savefig(f"{out}/rpc_{ds}.png", dpi=110, facecolor="white"); plt.close(fig)

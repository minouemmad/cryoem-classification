"""README figures: label-free ICA class maps at the chosen K (top) above the heteroref maps (bottom, comparison only), one PNG per dataset.
Usage: readme_figs.py DATA OUTDIR   (DATA as for build_deck_present.py)"""
import glob, json, os, sys, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from PIL import Image
for f in glob.glob("/usr/share/fonts/liberation/LiberationSans*.ttf"): fm.fontManager.addfont(f)
plt.rcParams.update({"font.family": ["Arial", "Liberation Sans"], "font.size": 10})
H, O = sys.argv[1].rstrip("/") + "/", sys.argv[2].rstrip("/") + "/"; V = json.load(open(H + "variant_scores.json"))
SETS = {"J4001": ("WT + ATP", 3), "J4624": ("WT + T2a nanobody", 3), "J2708": ("F508del/E1371W + ATP", 3), "J399": ("E1371Q + ATP", 4)}
HN = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../config/heteroref_names.json")))


def load(p):
    a = np.array(Image.open(p).convert("RGBA")); fg = (a[..., 3] > 10) & (a[..., :3].min(-1) < 245); ys, xs = np.where(fg)
    a = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]; a[a[..., 3] < 10] = 255; return a[..., :3]


for ds, (name, K) in SETS.items():
    r, h = V[ds]["rows"][f"ica_K{K}"], V[ds]["hetero"]; C = np.array(r["C"]); nh = len(h["names"])
    order = sorted(range(K), key=lambda i: (r["match"][i], -C[i].max())); ncol = max(K, nh); R = f"{H}renders/full_{ds}/renders/solid_{ds}_full_nu_"
    fig, ax = plt.subplots(2, ncol, figsize=(1.9 * ncol, 5.6))
    for a in ax.ravel(): a.axis("off")
    for j, i in enumerate(order):
        m = r["match"][i]; ax[0, j].imshow(load(f"{R}ica_K{K}_g{i}.png"))
        ax[0, j].set_title(f"Class {j + 1}\n{r['n'][i]:,} ({100 * r['n'][i] / sum(r['n']):.0f}%) · {r['res'][i]:.2f} Å\nclosest {HN[ds][m].split()[0]} (cc {C[i, m]:.2f})", fontsize=9)
    for g in range(nh):
        ax[1, g].imshow(load(f"{R}hetero_g{g}.png"))
        ax[1, g].set_title(f"{HN[ds][g]}\n{h['n'][g]:,} ({100 * h['n'][g] / sum(h['n']):.0f}%) · {h['res'][g]:.2f} Å", fontsize=9)
    fig.text(0.005, 0.73, "label-free\n(ICA)", fontsize=11, weight="bold", color="#1E9E84", va="center")
    fig.text(0.005, 0.27, "hetero-\nrefinement", fontsize=11, weight="bold", color="#3B4F73", va="center")
    fig.suptitle(f"{name}: K = {K} · seed ARI {r['R']:.2f} · size agreement {r['S']:.2f} · heteroref coverage {r['V_cov']:.2f}", fontsize=12, weight="bold")
    plt.tight_layout(rect=(0.07, 0, 1, 0.95)); fig.savefig(f"{O}ica_{ds}.png", dpi=110, facecolor="white"); plt.close(fig); print(ds)

# summary figure: ICA classes of all four datasets, one row each
fig, ax = plt.subplots(4, 4, figsize=(8.4, 11.2))
for a in ax.ravel(): a.axis("off")
for row, (ds, (name, K)) in enumerate(SETS.items()):
    r = V[ds]["rows"][f"ica_K{K}"]; C = np.array(r["C"]); order = sorted(range(K), key=lambda i: (r["match"][i], -C[i].max()))
    for j, i in enumerate(order):
        ax[row, j].imshow(load(f"{H}renders/full_{ds}/renders/solid_{ds}_full_nu_ica_K{K}_g{i}.png"))
        ax[row, j].set_title(f"{100 * r['n'][i] / sum(r['n']):.0f}% · {r['res'][i]:.2f} Å", fontsize=10)
    ax[row, 0].text(-0.02, 1.2, f"{name}  (K = {K})", transform=ax[row, 0].transAxes, fontsize=12, weight="bold", va="bottom")
plt.tight_layout(h_pad=1.5); fig.savefig(f"{O}ica_maps.png", dpi=110, facecolor="white")

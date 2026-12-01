"""Plots for build_deck_present.py: ICA-coordinate histogram, first two coordinates coloured by class, within-class variance elbow.
DATA/pipe_plot.npz: <DS>_S0all (ICA coordinate, all particles), <DS>_S and <DS>_lab (2 coordinates and K labels, 20k subsample).
Usage: present_plots.py DATA   -> DATA/plots/*.png"""
import glob, json, sys, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
for f in glob.glob("/usr/share/fonts/liberation/LiberationSans*.ttf"): fm.fontManager.addfont(f)   # metric-compatible with Arial
plt.rcParams.update({"font.family": ["Arial", "Liberation Sans"], "font.size": 13, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666"})
D = sys.argv[1].rstrip("/") + "/"; z = np.load(D + "pipe_plot.npz"); KR = json.load(open(D + "krules.json"))
CAT = ["#257de0", "#f47230", "#00b894", "#f2a600"]; NAME = {"J4001": "WT + ATP", "J4624": "WT + T2a Nb", "J399": "E1371Q + ATP", "J2708": "F508del/E1371W + ATP"}
s = z["J4001_S0all"]; lo, hi = np.percentile(s, [0.5, 99.5])
fig, ax = plt.subplots(figsize=(4, 2.6)); ax.hist(s[(s > lo) & (s < hi)], bins=80, color=CAT[0], edgecolor="white", linewidth=0.3)
ax.set(xlabel="ICA coordinate", ylabel="particles", yticks=[]); plt.tight_layout(); plt.savefig(D + "plots/pipe_hist.png", dpi=220); plt.close()
S, L = z["J4001_S"], z["J4001_lab"]; fig, ax = plt.subplots(figsize=(4, 3.2))
for k in range(3): ax.scatter(*S[L == k, :2].T, s=2, color=CAT[k], alpha=0.5, linewidths=0, label=f"class {k + 1}")
ax.set(xlim=np.percentile(S[:, 0], [0.5, 99.5]), ylim=np.percentile(S[:, 1], [0.5, 99.5]), xlabel="coordinate 1 (ICA)", ylabel="coordinate 2", xticks=[], yticks=[])
ax.legend(markerscale=5, frameon=False, fontsize=11, loc="upper right"); plt.tight_layout(); plt.savefig(D + "plots/pipe_scatter.png", dpi=220); plt.close()
fig, ax = plt.subplots(figsize=(5.6, 3.8)); K = np.arange(1, 11)
for c, ds in zip(CAT, ["J4001", "J4624", "J399", "J2708"]):
    w, e = np.array(KR[f"{ds}/ica"]["within"]), KR[f"{ds}/ica"]["elbow"]; e = e[0] if isinstance(e, list) else e
    ax.plot(K, w, "o-", color=c, lw=2, ms=4, label=f"{NAME[ds]}  (K = {e})"); ax.plot(e, w[e - 1], "o", ms=12, mfc="none", mec=c, mew=2)
ax.set(xlabel="K (number of classes)", ylabel="within-class variance\n(relative to K = 1)", xticks=K)
ax.legend(frameon=False, fontsize=11); ax.grid(axis="y", color="#efefef"); plt.tight_layout(); plt.savefig(D + "plots/elbow.png", dpi=220); plt.close()

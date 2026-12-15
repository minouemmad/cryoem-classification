"""(2026-11-08) Figures for the low-resolution recon-tree comparison slide of one dataset"""
import json, re, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = Path(sys.argv[1]); (out / "figs").mkdir(parents=True, exist_ok=True)
sepj = json.load(open(sys.argv[2])); i = sys.argv.index("--")
bars = [a.split("=", 1) for a in sys.argv[3:i]]; logs = [a.split("=", 1) for a in sys.argv[i + 1:]]
INK, MUTED, GRID = "#2E3338", "#62666A", "#E3E5E8"
COLS = ["#B9BEC5", "#8A93A0", "#2A9D8F", "#4A5D7E"]
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.edgecolor": "#C9CED6"})

fig, ax = plt.subplots(figsize=(4.6, 3.0), dpi=200)
for (lab, f), c in zip(logs, COLS[1:] if len(logs) < 4 else COLS):
    K, S, Q, chosen = [], [], [], None
    for l in open(f):
        m = re.match(r"\S+ r K (\d) corrected: .* score (-?[\d.]+) \(required ([\d.]+)\)", l)
        if m:
            K.append(int(m.group(1))); S.append(float(m.group(2))); Q.append(float(m.group(3)))
    o = np.argsort(K); K, S, Q = np.array(K)[o], np.array(S)[o], np.array(Q)[o]
    ok = S > Q
    ax.plot(K, S, "-o", color=c, lw=1.8, ms=4, label=lab)
    if ok.any():
        b = K[ok][np.argmax(S[ok])]; ax.plot(b, S[K == b], "o", ms=11, mfc="none", mec=c, mew=1.6)
ax.axhline(0, color="#C9CED6", lw=0.8)
ax.set_xlabel("K (groups at the first split)"); ax.set_ylabel("net held-out gain")
ax.grid(axis="y", color=GRID, lw=0.6); [ax.spines[k].set_visible(False) for k in ("top", "right")]
ax.legend(frameon=False, fontsize=8.5, title="image-fit band", title_fontsize=8.5, loc="lower left")
fig.savefig(out / "figs/kscore.png", bbox_inches="tight", transparent=True); plt.close(fig)

fig, ax = plt.subplots(figsize=(4.6, 0.42 * len(bars) + 0.7), dpi=200)
vals = [sepj["protein"][p]["rel"] for _, p in bars]
y = np.arange(len(bars))[::-1]
cols = ["#B9BEC5" if "rand" in p else "#4A5D7E" if p.startswith("C") else "#2A9D8F" for _, p in bars]
ax.barh(y, vals, color=cols, height=0.62)
for yy, v in zip(y, vals):
    ax.text(v + 0.04, yy, f"{v:.1f}×", va="center", fontsize=9, color=INK)
ax.axvline(1, color=MUTED, lw=0.9, ls="--")
ax.set_yticks(y); ax.set_yticklabels([b for b, _ in bars], fontsize=9)
ax.set_xlabel("map difference on the protein, × random subsets", fontsize=9)
ax.set_xlim(0, max(vals) * 1.18); [ax.spines[k].set_visible(False) for k in ("top", "right")]
fig.savefig(out / "figs/sep.png", bbox_inches="tight", transparent=True); plt.close(fig)
print("ok", out / "figs")

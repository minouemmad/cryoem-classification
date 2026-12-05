"""True state volumes above the 16 RPC class volumes: classes are back-projected from their particles, matched one-to-one to states,
low-passed to 8 A inside the envelope, and each contoured to the true map's enclosed volume.   Usage: figure.py WORK CRYOBENCH/Ribosembly OUT.png"""
import glob, os, subprocess, sys
from pathlib import Path
import numpy as np, mrcfile, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy import ndimage
from scipy.optimize import linear_sum_assignment
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parents[1] / "lib"))
from fastbp import FastBP, lowpass

work, src, png = sys.argv[1:4]; D = work + "/data/Ribosembly/"; O = work + "/figure/"; os.makedirs(O, exist_ok=True)
gt = np.load(D + "gt_labels.npy"); lab = np.load(work + "/pipe/Ribosembly/start_free/mc/labels_k16.npy")
env = np.load(work + "/env/Ribosembly/env64.npy").astype(np.float32)
soft = ndimage.gaussian_filter(np.repeat(np.repeat(np.repeat(env, 2, 0), 2, 1), 2, 2), 1.5)
prep = lambda v: lowpass(np.asarray(v, np.float32), 3.0, 8.0) * soft
def save(name, v):
    with mrcfile.new(O + name + ".mrc", overwrite=True) as h: h.set_data(v.astype(np.float32)); h.voxel_size = 3.0

truth = [prep(mrcfile.open(f, permissive=True).data) for f in sorted(glob.glob(src + "/vols/128_org/*.mrc"))]
N = np.zeros((16, 16)); np.add.at(N, (lab, gt), 1); classes, states = linear_sum_assignment(-N)
bp = FastBP(D + "particles.128.mrcs", D + "poses.pkl", D + "ctf.pkl"); info = {}
for k, s in zip(classes, states):
    a, b = bp.halves(np.flatnonzero(lab == k), seed=0); v = prep((a + b) / 2); m = soft > 0.5
    save(f"truth_{s}", truth[s]); save(f"rpc_{s}", v)
    info[s] = (N[k, s] / N[k].sum(), np.corrcoef(v[m], truth[s][m])[0, 1])
subprocess.run([os.environ["CHIMERAX"], "--nogui", "--offscreen", "--exit", "--script", str(HERE / "cx_render.py")],
               env=dict(os.environ, D=O, LD_LIBRARY_PATH=os.environ.get("CX_LD", "")), check=True, capture_output=True)

im = {(k, s): plt.imread(f"{O}{k}_{s}.png") for k in ("truth", "rpc") for s in range(16)}
y, x = np.nonzero(np.any([v[..., 3] > 0.02 for v in im.values()], 0)); im = {k: v[y.min():y.max() + 1, x.min():x.max() + 1] for k, v in im.items()}
fig = plt.figure(figsize=(16, 11))
g = fig.add_gridspec(5, 8, height_ratios=[1, 1, .22, 1, 1], hspace=.16, wspace=.04, left=.035, right=.995, top=.96, bottom=.035)
ax = np.array([[fig.add_subplot(g[r, c]) for c in range(8)] for r in (0, 1, 3, 4)])
for s in range(16):
    r, c = 2 * (s // 8), s % 8
    ax[r, c].imshow(im["truth", s]); ax[r + 1, c].imshow(im["rpc", s]); ax[r, c].set_title(f"State {s + 1}", fontsize=13)
    ax[r + 1, c].set_xlabel(f"{100 * info[s][0]:.0f}% · {info[s][1]:.2f}", fontsize=11)
for a in ax.ravel():
    a.set_xticks([]); a.set_yticks([])
    for sp in a.spines.values(): sp.set_visible(False)
for r in range(4):
    ax[r, 0].set_ylabel("RPC" if r % 2 else "Ground truth", fontsize=13, color="#1F7A6E" if r % 2 else "#555555")
plt.savefig(png, dpi=110, facecolor="white"); print("wrote", png)

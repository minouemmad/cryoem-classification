"""(2026-11-08) Where do two aligned NU maps differ? As J4001 traj20/pc_regions.py: share of the squared 10 A difference"""
import json, sys
from pathlib import Path
import numpy as np, mrcfile
from numpy.fft import fftn, ifftn, fftshift, ifftshift
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter, binary_dilation
V7 = Path("/data/hCFTR/mae2183/cryoem-classification/results_cryodrgn/J4001_gP25_WT/candidate_groups_epoch50/presentation_v7")
DOM = {"TMD1": (1, 388), "NBD1": (389, 678), "R": (679, 844), "TMD2": (845, 1202), "NBD2": (1203, 1480)}
REG = list(DOM) + ["near", "far"]
A = Path(sys.argv[1]); pairs = [p.split("|") for p in sys.argv[2:]]
xyz, dom = [], []
for l in open(V7 / "models/D1557_fitT.pdb"):
    if l.startswith("ATOM"):
        r = int(l[22:26])
        for k, (a, b) in DOM.items():
            if a <= r <= b:
                xyz.append([float(l[30:38]), float(l[38:46]), float(l[46:54])]); dom.append(k)
xyz, dom = np.array(xyz), np.array(dom)
names = sorted({x for p in pairs for x in p})
with mrcfile.open(A / f"{names[0]}.mrc") as mm:
    n0 = mm.data.shape[0]; apix = float(mm.voxel_size.x); origin = np.array([mm.header.origin.x, mm.header.origin.y, mm.header.origin.z])
ijk = (xyz - origin) / apix; ijk[:, 2] = (n0 - 1) - ijk[:, 2]; X = ijk * apix + origin
g = np.indices((n0,) * 3).reshape(3, -1).T[:, ::-1] * apix + origin
d, i = cKDTree(X).query(g)
lab = np.where(d <= 4.0, dom[i], np.where(d <= 10.0, "near", "far"))
N = 120; SIG = 10 / (2.355 * apix * 2)


def lo(v):
    F = fftshift(fftn(v)); c, h = v.shape[0] // 2, N // 2
    out = gaussian_filter(np.real(ifftn(ifftshift(F[c - h:c + h, c - h:c + h, c - h:c + h]))), SIG)
    return np.repeat(np.repeat(np.repeat(out, 2, 0), 2, 1), 2, 2)


L = {k: lo(mrcfile.read(A / f"{k}.mrc").astype(np.float64)).ravel() for k in names}
mc = np.mean(list(L.values()), 0)
mask = gaussian_filter(binary_dilation((mc > mc.mean() + 1.5 * mc.std()).reshape((n0,) * 3), iterations=3).astype(float), 1.5).ravel()
w = mask / mask.sum()
Z = {}
for k, v in L.items():
    mu = (w * v).sum(); Z[k] = (v - mu) / np.sqrt((w * (v - mu) ** 2).sum())
out = dict(voxel_share={r: float(mask[lab == r].sum() / mask.sum()) for r in REG}, pairs={})
print("voxel share ", "  ".join(f"{r} {100 * out['voxel_share'][r]:.0f}%" for r in REG))
for a, b in pairs:
    e = mask * (Z[a] - Z[b]) ** 2
    out["pairs"][f"{a}|{b}"] = s = {r: float(e[lab == r].sum() / e.sum()) for r in REG}
    print(f"{a + '|' + b:12s}", "  ".join(f"{r} {100 * s[r]:.0f}%" for r in REG))
json.dump(out, open(A.parent / "regions.json", "w"), indent=1)

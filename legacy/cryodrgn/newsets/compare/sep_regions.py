"""(2026-11-08) Map difference relative to a random-subset pair, on the whole envelope and on the protein only"""
import json, os, sys
from pathlib import Path
import numpy as np, mrcfile
from numpy.fft import fftn, ifftn, fftshift, ifftshift
from scipy.ndimage import gaussian_filter, binary_dilation, zoom
from scipy.spatial import cKDTree
A = sys.argv[1]; rp = sys.argv[2].split(","); pairs = [p.split(",") for p in sys.argv[3:]]
V7 = Path("/data/hCFTR/mae2183/cryoem-classification/results_cryodrgn/J4001_gP25_WT/candidate_groups_epoch50/presentation_v7")
names = sorted(set(rp) | {x for p in pairs for x in p})
with mrcfile.open(f"{A}/{names[0]}.mrc") as m:
    apix = float(m.voxel_size.x); n0 = m.data.shape[0]; org = np.array([m.header.origin.x, m.header.origin.y, m.header.origin.z])
N = 120; SIG = 10 / (2.355 * apix * 2)
def lo(v):
    F = fftshift(fftn(v)); c, h = v.shape[0] // 2, N // 2
    return zoom(gaussian_filter(np.real(ifftn(ifftshift(F[c - h:c + h, c - h:c + h, c - h:c + h]))), SIG), n0 / N, order=1)
rd = lambda n: mrcfile.read(f"{A}/{n}.mrc").astype(np.float64)
L = {k: lo(rd(k)) for k in names}
mc = np.mean(list(L.values()), 0)
env = gaussian_filter(binary_dilation(mc > mc.mean() + 1.5 * mc.std(), iterations=3).astype(float), 1.5)
xyz = np.array([[float(l[30:38]), float(l[38:46]), float(l[46:54])] for l in open(V7 / "models/D1557_fitT.pdb") if l.startswith("ATOM")])
ijk = (xyz - org) / apix; ijk[:, 2] = (n0 - 1) - ijk[:, 2]; X = ijk * apix + org
g = np.indices((n0,) * 3).reshape(3, -1).T[:, ::-1] * apix + org
prot = (cKDTree(X).query(g)[0] <= 4.0).reshape((n0,) * 3)
W = {"all": env, "protein": env * prot}
out = {}
for reg, wv in W.items():
    w = wv / wv.sum()
    Z, NZ = {}, {}
    for k in names:
        v = L[k]; mu = (w * v).sum(); sd = np.sqrt((w * (v - mu) ** 2).sum()); Z[k] = (v - mu) / sd
        dh = (lo(rd(k + "_hA")) - lo(rd(k + "_hB"))) / sd; NZ[k] = float((w * dh * dh).sum() / 4)
    sep = lambda a, b: float(np.sqrt((w * (Z[a] - Z[b]) ** 2).sum() / (NZ[a] + NZ[b])))
    base = sep(*rp)
    out[reg] = {f"{a}|{b}": dict(sep=sep(a, b), rel=sep(a, b) / base) for a, b in pairs + [rp]}
    print(reg, "random pair sep", round(base, 2))
    for k, v in out[reg].items():
        print(f"   {k:14s} sep {v['sep']:.2f}   x random {v['rel']:.2f}")
json.dump(out, open(Path(A).parent / "sep_regions.json", "w"), indent=1)

"""(2026-11-08) Deck-style inputs for aligned NU maps (as traj20/premask.py): true hand (z flip) x protein_maskT ->"""
import json, os, sys
import numpy as np, mrcfile
from scipy.ndimage import gaussian_filter
A = sys.argv[1]; noise = sys.argv[2].split(","); sets = [s.split(",") for s in sys.argv[3:]]
O = os.path.join(os.path.dirname(A), "maskedT"); os.makedirs(O, exist_ok=True)
V7 = "/data/hCFTR/mae2183/cryoem-classification/results_cryodrgn/J4001_gP25_WT/candidate_groups_epoch50/presentation_v7"
mask = mrcfile.read(f"{V7}/models/protein_maskT.mrc").astype(np.float32)
apix = float(mrcfile.open(f"{V7}/models/ref_true.mrc").voxel_size.x)
sel = mask > 0.5; SIG = 10 / (2.355 * apix)


def save(a, n):
    with mrcfile.new(f"{O}/{n}.mrc", overwrite=True) as o:
        o.set_data(a.astype(np.float32)); o.voxel_size = apix


def load(n):
    v = mrcfile.read(f"{A}/{n}.mrc")[::-1].astype(np.float32) * mask
    return (v - v[sel].mean()) / v[sel].std()


def diffs(names):
    V = {n: load(n) for n in names}; m = np.mean(list(V.values()), 0)
    return V, {n: gaussian_filter(v - m, SIG) * mask for n, v in V.items()}, m


_, Dn, mn = diffs(noise)
core = mn > np.percentile(mn[sel], 85)
sd = float(np.median([d[core].std() for d in Dn.values()]))
for s in sets + [noise]:
    V, D, _ = diffs(s)
    for n in s:
        save(V[n], n); save(D[n], n + "_diff")
        print(n, "diff sd / noise sd", round(float(D[n][core].std()) / sd, 2))
json.dump(dict(diff_sd=sd, noise=noise, sets=sets, apix=apix), open(f"{O}/render.json", "w"))

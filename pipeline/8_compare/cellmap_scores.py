"""Heteroref agreement of a run's classes straight from its cell maps (no refinement), for quick comparison of runs.
Class map = n-weighted mean of the run's cell half-map averages (mc/MP_model_cells.npz); heteroref maps = own-pose NU maps Fourier-cropped
to the same 64 grid, same low-pass and envelope.  Scores as in score_variants.py: V_cov, V_prec, S, R (ARI vs RUN_s1), plus ARI vs the first RUN.
Usage: cellmap_scores.py OUT.json RUN [RUN ...]"""
import json, os, sys, numpy as np, mrcfile
from sklearn.metrics import adjusted_rand_score as ari
WORK = os.environ["WORK"]; MAPS = os.environ.get("MAPS", WORK + "/purify"); sys.path.insert(0, os.environ["FASTBP_DIR"])
from fastbp import lowpass
NH = {"J4001": 4, "J4624": 5, "J2708": 4, "J399": 6}; LP = float(os.environ.get("MP_LP", "10")); out, runs = {}, sys.argv[2:]


def to64(v):
    n = v.shape[0]; c = n // 2; F = np.fft.fftshift(np.fft.fftn(v))[c - 32:c + 32, c - 32:c + 32, c - 32:c + 32]
    return np.real(np.fft.ifftn(np.fft.ifftshift(F))).astype(np.float32)


for ds, nh in NH.items():
    row = next(l.split() for l in open(WORK + "/datasets.tsv") if l.split() and l.split()[0] == ds); env = np.load(row[4]).astype(bool); ap = float(row[6])
    col = json.load(open(f"{MAPS}/{ds}_full/cs/collect.json")); nu = lambda k: lowpass(to64(mrcfile.read(col[k]["map"]).astype(np.float32)), ap, LP)[env]
    c0 = nu("nu_all"); H = np.array([(x := nu(f"nu_hetero_g{g}")) * (x @ c0) / (x @ x) - c0 for g in range(nh)])
    fh = np.array([col[f"nu_hetero_g{g}"]["n"] for g in range(nh)], float); fh /= fh.sum(); lab = {}
    for run in runs + [r + "_s1" for r in runs]:
        mc = f"{WORK}/pipe/{ds}/{run}/mc/"
        if os.path.exists(mc + "MP.json"):
            z, c = np.load(mc + "MP_model_labels.npz"), np.load(mc + "MP_model_cells.npz"); lab[run] = (z, c["cell"], (c["A"] + c["B"]) / 2, json.load(open(mc + "MP.json"))["model"])
    for run in runs:
        if run not in lab: continue
        z, cell, X, mj = lab[run]; n = np.bincount(cell, minlength=len(X)).astype(float); m0 = n @ X / n.sum(); rows = {}
        for K in range(2, 11):
            L = z[f"K{K}"]; D = np.array([n[L == k] @ X[L == k] / n[L == k].sum() - m0 for k in range(K)])
            C = np.corrcoef(np.vstack([D, H]))[:K, K:]; q = np.array([n[L == k].sum() for k in range(K)]) / n.sum(); a = C.argmax(1)
            p = np.array([q[a == h].sum() for h in range(nh)]); pl = lambda r: lab[r][0][f"K{K}"][lab[r][1]]
            rows[K] = dict(V_cov=round(float(fh @ C.max(0)), 3), V_prec=round(float(q @ C.max(1)), 3), S=round(float(np.minimum(p, fh).sum()), 3),
                           R=round(ari(pl(run), pl(run + "_s1")), 3) if run + "_s1" in lab else None, ari_ref=round(ari(pl(run), pl(runs[0])), 3) if runs[0] in lab else None)
        out[f"{ds}/{run}"] = dict(elbow=mj["elbow"], elbow_s1=lab[run + "_s1"][3]["elbow"] if run + "_s1" in lab else None, rows=rows)
        print(ds, run, "elbow", out[f"{ds}/{run}"]["elbow"], out[f"{ds}/{run}"]["elbow_s1"], rows[out[f"{ds}/{run}"]["elbow"]], flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=0)

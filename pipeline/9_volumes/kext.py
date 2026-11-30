"""Extend a pipeline run's class labels beyond K = 10 with the SAME grouping as 6_classes/classes.py: the 300 saved cell half-maps (mc/MP_model_cells.npz),
normalized the same way, grouped by weighted k-means on the cell maps (k-means++ seeding, 20 restarts, seeds 0..19).  K 1..10 are kept exactly as they are.
Usage: kext.py RUNDIR KMAX      (RUNDIR = $WORK/pipe/<DS>/<RUN>)  -> rewrites mc/MP_model_labels.npz with K1..KMAX (original kept as mc/MP_model_labels.K10.npz)"""
import os, shutil, sys, numpy as np
D, KMAX = sys.argv[1].rstrip("/") + "/mc/", int(sys.argv[2])
z = np.load(D + "MP_model_cells.npz"); cell, A, B = z["cell"], z["A"].astype(np.float64), z["B"].astype(np.float64)
lf = D + "MP_model_labels.npz"
if not os.path.exists(D + "MP_model_labels.K10.npz"): shutil.copy(lf, D + "MP_model_labels.K10.npz")
L = dict(np.load(D + "MP_model_labels.K10.npz")); assert (L["cell"] == cell).all()
n = np.bincount(cell, minlength=len(A)).astype(float); g = ((A + B) / 2).mean(); A /= g; B /= g; X = (A + B) / 2


def kmaps(X, n, K, restarts=20):   # identical to mp_classes.kmaps
    best = None; W = n / n.sum()
    for r in range(restarts):
        rs = np.random.default_rng(r); c = [rs.choice(len(X), p=W)]
        for _ in range(1, K):
            d = np.min([((X - X[i]) ** 2).sum(1) for i in c], 0) * W; c.append(rs.choice(len(X), p=d / d.sum()))
        C = X[c]
        for _ in range(100):
            lab = np.argmin(((X[:, None] - C[None]) ** 2).sum(-1), 1); C2 = np.array([(X[lab == k] * n[lab == k, None]).sum(0) / n[lab == k].sum() if (lab == k).any() else C[k] for k in range(K)])
            if np.allclose(C2, C): break
            C = C2
        J = float((n * ((X - C[lab]) ** 2).sum(1)).sum())
        if best is None or J < best[0]: best = (J, lab.copy())
    return best[1]


for K in range(11, KMAX + 1):
    if f"K{K}" in L: continue
    L[f"K{K}"] = kmaps(X, n, K); print(sys.argv[1], "K", K, "particles", np.bincount(L[f"K{K}"][cell], minlength=K).tolist(), flush=True)
np.savez(lf, **L); print("saved", lf, sorted(k for k in L if k != "cell"))

"""Score the Ribosembly runs against the true states.  Reports the elbow K, and the 16-class grouping of the same cell maps (K = 16 is GIVEN
here: the pipeline's class step stops at 10).   Usage: score.py WORK   -> WORK/pipe/Ribosembly/<run>/mc/labels_k16.npy"""
import json, sys
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score


def kmaps(X, n, K, restarts=12):
    """n-weighted k-means of the cell maps (k-means++ seeding), best of `restarts`"""
    best = None; x2 = (X ** 2).sum(1)
    dist = lambda C: x2[:, None] - 2 * X @ C.T + (C ** 2).sum(1)[None]
    for r in range(restarts):
        rs = np.random.default_rng(r); c = [rs.choice(len(X), p=n / n.sum())]
        for _ in range(1, K):
            d = np.maximum(dist(X[c]).min(1), 0) * n / n.sum(); c.append(rs.choice(len(X), p=d / d.sum()))
        C = X[c]
        for _ in range(100):
            lab = dist(C).argmin(1)
            new = np.array([n[lab == k] @ X[lab == k] / n[lab == k].sum() if (lab == k).any() else C[k] for k in range(K)])
            if np.allclose(new, C): break
            C = new
        J = float((n * ((X - C[lab]) ** 2).sum(1)).sum())
        if best is None or J < best[0]: best = (J, lab)
    return best[1]


work = sys.argv[1]; gt = np.load(work + "/data/Ribosembly/gt_labels.npy")
for run in ("start_ica", "start_ica_s1"):
    mc = f"{work}/pipe/Ribosembly/{run}/mc/"; z = np.load(mc + "MP_model_cells.npz"); cell = z["cell"]
    A, B = z["A"].astype(float), z["B"].astype(float); n = np.bincount(cell, minlength=len(A)).astype(float); X = (A + B) / 2 / ((A + B) / 2).mean()
    lab = kmaps(X, n, 16)[cell]; np.save(mc + "labels_k16.npy", lab)
    N = np.zeros((16, 16)); np.add.at(N, (lab, gt), 1); i, j = linear_sum_assignment(-N)
    print(f"{run}: elbow K = {json.load(open(mc + 'MP.json'))['model']['elbow']} | 16 classes: ARI {adjusted_rand_score(gt, lab):.3f}, "
          f"correctly assigned {N[i, j].sum() / len(gt):.3f}")

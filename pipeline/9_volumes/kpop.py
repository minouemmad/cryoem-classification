"""How many separate particle POPULATIONS (not just distinguishable averages)?  Label-free: no heteroref map or label is read"""
import os, json, sys, numpy as np, diptest
DS, RUN = sys.argv[1], sys.argv[2]; KMAX = int(sys.argv[3]) if len(sys.argv) > 3 else 20; ALPHA, NSUB = 0.05, 20000
B = os.environ.get("WORK", "/data/hCFTR/mae2183/cryoem-classification/results_cryodrgn/model_pipeline") + "/"; MAPS = os.environ.get("MAPS", B + "purify") + "/"; SD = os.environ.get("SETS_DIR", B + "od") + "/"; O = f"{B}pipe/{DS}/{RUN}/"
S = np.load(O + "iter2/S_final.npy").astype(np.float64); wt = np.load(O + "iter2/wt_current.npy") if __import__("os").path.exists(O + "iter2/wt_current.npy") else np.ones(S.shape[1])
S, wt = S[:, :len(wt)], wt[:S.shape[1]]; X = S * wt
z = np.load(O + "mc/MP_model_labels.npz"); cell = z["cell"]; rs = np.random.default_rng(0); out = dict(ds=DS, run=RUN, alpha=ALPHA, nsub=NSUB, dims=int(X.shape[1]), K={})
for K in range(2, KMAX + 1):
    if f"K{K}" not in z: break
    lab = z[f"K{K}"][cell]; C = np.array([X[lab == k].mean(0) for k in range(K)]); n = np.bincount(lab, minlength=K)
    pairs = []
    for i in range(K):
        for j in range(i + 1, K):
            m = (C[i] + C[j]) / 2; d = ((C - m) ** 2).sum(1)
            if np.all(d[[i, j]] <= np.delete(d, [i, j]).min() if K > 2 else True): pairs.append((i, j))
    a = ALPHA / max(1, len(pairs)); par = list(range(K)); res = []
    def root(x):
        while par[x] != x: x = par[x]
        return x
    for i, j in pairs:
        idx = np.flatnonzero((lab == i) | (lab == j)); idx = rs.choice(idx, min(NSUB, len(idx)), replace=False)
        u = C[j] - C[i]; p = X[idx] @ (u / np.linalg.norm(u)); dip, pv = diptest.diptest(p)
        bim = pv < a; res.append(dict(pair=[i, j], dip=round(float(dip), 5), p=float(pv), bimodal=bool(bim)))
        if not bim: par[root(j)] = root(i)
    comp = {}
    for k in range(K): comp.setdefault(root(k), []).append(k)
    pops = sorted(comp.values(), key=lambda g: -n[g].sum())
    out["K"][K] = dict(sizes=n.tolist(), pairs=res, populations=pops, pop_sizes=[int(n[g].sum()) for g in pops])
    print(f"{RUN} K={K:2d}  neighbour pairs {len(pairs):2d}  bimodal {sum(r['bimodal'] for r in res):2d}  populations {len(pops)}  sizes {[int(n[g].sum()) for g in pops]}", flush=True)
json.dump(out, open(O + "mc/kpop.json", "w"), indent=1)

"""Grow-K search for distinct class volumes under two definitions, label-free (NO heteroref map or label is read).
Maps: own-pose NU maps nu_<M>_K<k>_g<j> (seed-0 run) and nu_<M>s1_K<k>_g<j> (independent seed-1 run of the same method) in $MAPS/<DS>_full.
Fields: difference from the consensus NU map, from the mean of the two half maps (scaled to the consensus inside the envelope); noise field n = (A - B) / 2.
Explain: the candidate's difference is fitted by a NON-NEGATIVE mix of the volumes already found -> residual r (and its noise field).
Blob test (3D Laplacian of Gaussian, scale-normalized, sigma 4.2-12.5 A): T = max over scales / envelope of |LoG(r)| / sd(LoG(noise)); null = phase-randomized
noise fields, Gumbel fit; significant at alpha = 0.05 / (maps tested at that K).
  DEF1 (seed-reproducible): significant AND reproduced: the residual's LoG pattern correlates with the residual of some seed-1 map at the same K (explained by the
       same set) beyond chance (null: phase-randomized copies of the candidate's residual, Gumbel fit of the max correlation, alpha = 0.05), and that seed-1 residual
       is itself significant.
  DEF2 (effect size): significant AND residual signal >= the noise of one class map at that K: (|LoG r|^2 - |LoG n_r|^2) / median_k |LoG n_k|^2 >= 1 at some scale.
Growth: K = 2, 3, ...; stop after PATIENCE (3) consecutive K with nothing new; K* = last K that added a volume.  Merge at K*: i and j are the same if neither is
NEW given the other (same rule; alpha corrected for all pairs); pooled = connected components.
Usage: kgrow.py DS M [KMAX=12] -> $MAPS/<DS>_full/kgrow/<M>_def{1,2}.json; prints 'DEF<d> STOP <K*>' or 'DEF<d> CONTINUE <K>' per definition"""
import json, os, sys, numpy as np, mrcfile
from scipy.ndimage import gaussian_laplace
from scipy.optimize import nnls
from scipy.stats import gumbel_r
DS, M = sys.argv[1], sys.argv[2]; KMAX = int(sys.argv[3]) if len(sys.argv) > 3 else 12; M1 = M + "s1"
ALPHA, PATIENCE, SIG, NSUR = 0.05, 3, (1.0, 1.5, 2.0, 3.0), 40
B = os.environ.get("WORK", "/data/hCFTR/mae2183/cryoem-classification/results_cryodrgn/model_pipeline") + "/"; MAPS = os.environ.get("MAPS", B + "purify") + "/"; SD = os.environ.get("SETS_DIR", B + "od") + "/"; D = f"{MAPS}{DS}_full/"; os.makedirs(D + "kgrow", exist_ok=True)
row = [l.split() for l in open(os.environ.get("DATASETS", B + "datasets.tsv")) if l.split() and l.split()[0] == DS][0]; ap64 = float(row[6]); env = np.load(row[4]).astype(bool)
col = json.load(open(D + "cs/collect.json")); FD = D + "kgrow/fields/"; os.makedirs(FD, exist_ok=True); rs = np.random.default_rng(0)


def to64(v):
    n = v.shape[0]; F = np.fft.fftshift(np.fft.fftn(v)); c = n // 2
    return np.real(np.fft.ifftn(np.fft.ifftshift(F[c - 32:c + 32, c - 32:c + 32, c - 32:c + 32]))).astype(np.float32) * (64 / n) ** 3


def LoG(v): return np.array([(gaussian_laplace(v, s) * s * s)[env] for s in SIG])     # (scales, envelope voxels)


c0 = to64(mrcfile.read(col["nu_all"]["map"]).astype(np.float32)); F = {}
def fields(key):
    f = col[key]["map"]; a = to64(mrcfile.read(f.replace("volume_map.mrc", "volume_map_half_A.mrc")).astype(np.float32))
    b = to64(mrcfile.read(f.replace("volume_map.mrc", "volume_map_half_B.mrc")).astype(np.float32)); x = (a + b) / 2; s = float(x[env] @ c0[env]) / float(x[env] @ x[env])
    return s * x - c0, s * (a - b) / 2
def get(key):
    """difference d (envelope voxels) and the LoG (scales x envelope) of d and of its noise field; one cache file per map, written once."""
    r = col.get(key)
    if not r or not r.get("map") or not r.get("final"): return None
    if key not in F:
        cf = FD + key + ".npz"
        if os.path.exists(cf): z = np.load(cf); F[key] = (z["d"].astype(np.float32), z["Ld"].astype(np.float32), z["Ln"].astype(np.float32))
        else:
            d, n = fields(key); F[key] = (d[env], LoG(d), LoG(n)); np.savez(cf, d=F[key][0].astype(np.float16), Ld=F[key][1].astype(np.float16), Ln=F[key][2].astype(np.float16))
    return F[key]
def resid(key, refs):
    d, Ld, Ln = get(key)
    if not refs: return d, Ld, Ln
    X = np.array([get(k)[0] for k in refs]).T.astype(np.float64); a, _ = nnls(X, d.astype(np.float64))
    return d - sum(w * get(k)[0] for w, k in zip(a, refs)), Ld - sum(w * get(k)[1] for w, k in zip(a, refs)), Ln - sum(w * get(k)[2] for w, k in zip(a, refs))
T_of = lambda Lr, Lrn: float(max(np.abs(Lr[i]).max() / Lrn[i].std() for i in range(len(SIG))))
def phase_rand(v):
    if v.ndim == 1: g = np.zeros(env.shape, np.float32); g[env] = v; v = g      # envelope-only field embedded in the grid
    G = np.fft.rfftn(v); return np.fft.irfftn(G * np.exp(1j * rs.uniform(0, 2 * np.pi, G.shape)), v.shape).astype(np.float32)
# null of T (pooled, z is normalized per field)
NULL = D + f"kgrow/{M}_v3_nullT.npy"
if os.path.exists(NULL): nullT = np.load(NULL)
else:
    pool = [k for k in col if k.startswith(f"nu_{M}_K") and get(k) is not None]; nullT = []
    for k in rs.choice(pool, min(10, len(pool)), replace=False):
        n = fields(k)[1]
        for _ in range(20): sn = phase_rand(n); L = LoG(sn); nullT.append(T_of(L, L))
    nullT = np.array(nullT); np.save(NULL, nullT)
GT = gumbel_r.fit(nullT); thrT = lambda a: float(gumbel_r.ppf(1 - a, *GT))
def snr(Lr, Lrn, K):
    nk = [get(k)[2] for k in (f"nu_{M}_K{K}_g{j}" for j in range(K)) if get(k) is not None]
    den = np.median([[float((L[i] ** 2).sum()) for i in range(len(SIG))] for L in nk], 0)
    return float(max(((Lr[i] ** 2).sum() - (Lrn[i] ** 2).sum()) / den[i] for i in range(len(SIG))))
def reproduced(key, refs, K, a):
    """max corr of the candidate residual's LoG with seed-1 residuals (same refs) vs phase-randomized copies of the candidate residual."""
    r, Lr, _ = resid(key, refs); others = [k for k in (f"nu_{M1}_K{K}_g{j}" for j in range(K)) if get(k) is not None]
    if not others: return False, None, None
    oth = []
    for k in others:
        _, Lo, Lon = resid(k, refs); oth.append((k, Lo.ravel(), T_of(Lo, Lon)))
    corr = lambda x, y: float(np.corrcoef(x, y)[0, 1])
    c = [(corr(Lr.ravel(), o), k, t) for k, o, t in oth]; best = max(c)
    null = [max(corr(LoG(phase_rand(r)).ravel(), o) for _, o, _ in oth) for _ in range(NSUR)]
    g = gumbel_r.fit(null); thr = float(gumbel_r.ppf(1 - a, *g)); ok = best[0] > thr and best[2] > thrT(ALPHA / len(others))
    return ok, dict(match=best[1], c=round(best[0], 3), c_thr=round(thr, 3), T_match=round(best[2], 2)), others
def test(key, refs, K, ntest, deff):
    _, Lr, Lrn = resid(key, refs); T = T_of(Lr, Lrn); a = ALPHA / max(1, ntest); sig = T > thrT(a); info = dict(T=round(T, 2), thr=round(thrT(a), 2))
    if deff == 2: s = snr(Lr, Lrn, K); info["snr"] = round(s, 3); return sig and s >= 1, info
    if not sig: return False, info
    ok, rep, _ = reproduced(key, refs, K, a); info["rep"] = rep; return ok, info
res = {}
for deff in (1, 2):
    out = dict(ds=DS, method=M, definition=deff, rules=dict(alpha=ALPHA, patience=PATIENCE, log_sigma_A=[round(s * ap64, 1) for s in SIG], null_n=len(nullT)), trace=[], set=[])
    last_new, quiet, kstar, need = None, 0, None, None
    for K in range(2, KMAX + 1):
        have = [k for k in (f"nu_{M}_K{K}_g{j}" for j in range(K)) if get(k) is not None]
        if not have or (deff == 1 and not any(get(f"nu_{M1}_K{K}_g{j}") is not None for j in range(K))): need = K; break
        new = []
        for k in have:
            isnew, info = test(k, out["set"], K, len(have), deff); out["trace"].append(dict(K=K, map=k, n=col[k].get("n"), new=isnew, **info))
            if isnew: new.append(k)
        out["set"] += new
        if new: last_new, quiet = K, 0
        else: quiet += 1
        print(f"{DS} {M} DEF{deff} K={K:2d} new {len(new)}/{len(have)} set {len(out['set'])}", flush=True)
        if quiet >= PATIENCE: kstar = last_new; break
    if kstar is None and need is not None:
        res[deff] = f"CONTINUE {need}"; json.dump(out, open(D + f"kgrow/{M}_def{deff}.json", "w"), indent=1); continue
    if kstar is None: kstar = last_new; out["note"] = f"no plateau: reached KMAX = {KMAX} without {PATIENCE} quiet K"; out["capped"] = True
    keys = [k for k in (f"nu_{M}_K{kstar}_g{j}" for j in range(kstar)) if get(k) is not None]; L = len(keys); S = [[None] * L for _ in range(L)]
    for i in range(L):
        for j in range(L):
            if i != j: S[i][j] = bool(test(keys[i], [keys[j]], kstar, L * (L - 1), deff)[0])   # True: i has structure j does not explain
    par = list(range(L))
    def root(x):
        while par[x] != x: x = par[x]
        return x
    for i in range(L):
        for j in range(i + 1, L):
            if not S[i][j] and not S[j][i]: par[root(j)] = root(i)
    groups = {}
    for i, k in enumerate(keys): groups.setdefault(root(i), []).append(k)
    out.update(kstar=kstar, kstar_maps=keys, kstar_distinct=S, merged=[dict(members=g, n=int(sum(col[k].get("n") or 0 for k in g))) for g in groups.values()])
    out["final_label_map"] = {int(k.split("_g")[-1]): gi for gi, g in enumerate(groups.values()) for k in g}
    json.dump(out, open(D + f"kgrow/{M}_def{deff}.json", "w"), indent=1); res[deff] = f"STOP {kstar} {len(groups)}"
for deff in (1, 2): print(f"DEF{deff} {res[deff]}")

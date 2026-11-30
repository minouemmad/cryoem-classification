"""Step 1 of the physics check: free-energy landscape of the particle ensemble along the run's leading coordinates.  Label-free (no heteroref map or label).
G(s) = -ln p(s) in kT: the particle populations of a vitrified ensemble (assumes cooling is fast compared with the motion, the usual cryo-EM landscape assumption).
Density: binned Gaussian KDE; bandwidth chosen by held-out likelihood (smooth half the particles, score the other half), then scaled to the full set -> no user smoothing knob.
Basins: merge tree of G (persistence): every local minimum except the deepest dies at a saddle; barrier = G(saddle) - G(min).  Significance: bootstrap of the particles
(multinomial on the bins, NB resamples), barrier re-measured at the same saddle and basin cells; z = mean / sd, one-sided, Bonferroni over the candidate minima at 5 %.
Basins = 1 + significant minima.  1D on coordinates 0, 1, 2 of iter2/S_final; 2D on (0,1), (0,2), (1,2).
Seed reproducibility: R^2 of each coordinate predicted linearly from the independent seed-1 run of the same method.  This is NOT per-particle measurement noise
(both runs see the same noisy images); image noise blurs basins together, so a single basin is an upper bound on the sharpness of the true landscape.
Usage: fes.py DS RUN -> $MAPS/<DS>_full/phys/fes_<RUN>.json and .npz (G profiles / maps)"""
import json, os, sys, numpy as np
from scipy.ndimage import gaussian_filter
from scipy.stats import norm
DS, RUN = sys.argv[1], sys.argv[2]; NB, ALPHA, NC = 400, 0.05, 3
B = os.environ.get("WORK", "/data/hCFTR/mae2183/cryoem-classification/results_cryodrgn/model_pipeline") + "/"; MAPS = os.environ.get("MAPS", B + "purify") + "/"; SD = os.environ.get("SETS_DIR", B + "od") + "/"; O = f"{MAPS}{DS}_full/phys/"; os.makedirs(O, exist_ok=True)
S = np.load(f"{B}pipe/{DS}/{RUN}/iter2/S_final.npy")[:, :NC].astype(np.float64); N = len(S); rs = np.random.default_rng(0)
med = np.median(S, 0); mad = np.median(np.abs(S - med), 0) * 1.4826; Z = (S - med) / mad          # robust standardization (axes in robust sd units)
half = rs.permutation(N) < N // 2


def hist(X, edges): return np.histogramdd(X, bins=edges)[0]


def smooth(Hc, sig): return gaussian_filter(Hc, sig, mode="constant", truncate=4.0)


def lcv(X, edges):
    """isotropic bandwidth (robust-sd units) maximizing the held-out log likelihood; returns the full-data bandwidth in bins per axis."""
    w = np.array([e[1] - e[0] for e in edges]); Ht, Hv = hist(X[half], edges), hist(X[~half], edges); best = None
    for h in np.geomspace(0.01, 1.0, 30):
        p = smooth(Ht, h / w); p = p / p.sum(); ll = float((Hv * np.log(np.maximum(p, 1e-300))).sum())
        if best is None or ll > best[1]: best = (h, ll)
    d = X.shape[1]; h = best[0] * 2 ** (-1 / (4 + d)); return h, h / w


def neighbours(c, shp):
    if len(shp) == 1: return [x for x in (c - 1, c + 1) if 0 <= x < shp[0]]
    i, j = divmod(c, shp[1]); out = []
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            if (di or dj) and 0 <= i + di < shp[0] and 0 <= j + dj < shp[1]: out.append((i + di) * shp[1] + j + dj)
    return out


def merge_tree(G, valid):
    flat = G.ravel(); V = valid.ravel(); idx = np.flatnonzero(V); idx = idx[np.argsort(flat[idx], kind="stable")]
    par = -np.ones(flat.size, int); mem, mn, deaths = {}, {}, []
    def find(x):
        while par[x] != x: par[x] = par[par[x]]; x = par[x]
        return x
    for c in idx:
        roots = sorted({find(n) for n in neighbours(c, G.shape) if par[n] >= 0}, key=lambda r: flat[mn[r]])
        if not roots: par[c] = c; mem[c] = [c]; mn[c] = c; continue
        keep = roots[0]
        for r in roots[1:]:
            deaths.append(dict(min=int(mn[r]), saddle=int(c), cells=np.array(mem[r]), barrier=float(flat[c] - flat[mn[r]])))
            par[r] = keep; mem[keep] += mem.pop(r); mn.pop(r)
        par[c] = keep; mem[keep].append(c)
    return deaths


def landscape(axes, nbins):
    X = Z[:, axes]; edges = [np.linspace(*np.quantile(X[:, k], [0.0005, 0.9995]), nbins + 1) for k in range(len(axes))]
    h, sig = lcv(X, edges); Hc = hist(X, edges); n_in = Hc.sum(); p = smooth(Hc, sig)
    valid = p >= 1.0                                       # at least one particle expected in the cell (smoothed count)
    G = -np.log(np.maximum(p / n_in, 1e-300)); G = G - G[valid].min()
    deaths = merge_tree(np.where(valid, G, np.inf), valid); m = max(1, len(deaths)); bars = np.zeros((NB, len(deaths)))
    pr = (Hc / n_in).ravel()
    for b in range(NB):
        Gb = -np.log(np.maximum(smooth(rs.multinomial(int(n_in), pr).reshape(Hc.shape).astype(float), sig) / n_in, 1e-300)).ravel()
        for i, d in enumerate(deaths): bars[b, i] = Gb[d["saddle"]] - Gb[d["cells"]].min()
    zc = norm.ppf(1 - ALPHA / m); basins = []
    for i, d in enumerate(deaths):
        mu, sd = float(bars[:, i].mean()), float(bars[:, i].std()) + 1e-12; z = mu / sd
        if z > zc:
            pos = np.unravel_index(d["min"], G.shape); loc = [float((edges[k][pos[k]] + edges[k][pos[k] + 1]) / 2) for k in range(len(axes))]
            basins.append(dict(min_at_sd=[round(x, 3) for x in loc], min_at_quantile=[round(float((X[:, k] < loc[k]).mean()), 3) for k in range(len(axes))],
                               barrier_kT=round(d["barrier"], 3), boot_mean=round(mu, 3), boot_sd=round(sd, 3), z=round(z, 2),
                               mass=round(float(p.ravel()[d["cells"]].sum() / p.sum()), 4)))
    cen = [((e[:-1] + e[1:]) / 2) for e in edges]
    return dict(axes=list(axes), bandwidth_sd=round(float(h), 4), candidates=len(deaths), z_crit=round(float(zc), 2), n_basins=1 + len(basins),
                basins=sorted(basins, key=lambda x: -x["z"]), G_range_kT=round(float(G[valid].max()), 2)), np.where(valid, G, np.nan), cen


# seed reproducibility of the coordinates (independent seed-1 run of the same method)
rel = None; s1 = f"{B}pipe/{DS}/{RUN}_s1/iter2/S_final.npy"
if os.path.exists(s1) and not RUN.endswith("_s1"):
    T = np.load(s1).astype(np.float64); k = rs.choice(N, min(60000, N), replace=False); A1 = np.c_[T[k], np.ones(len(k))]
    rel = [round(float(1 - ((S[k, c] - A1 @ np.linalg.lstsq(A1, S[k, c], rcond=None)[0]) ** 2).mean() / S[k, c].var()), 3) for c in range(NC)]
out = dict(ds=DS, run=RUN, n=N, coords=NC, boot=NB, alpha=ALPHA, seed_reproducibility_R2=rel, d1={}, d2={}); arr = {}
for a in range(NC):
    r, G, cen = landscape((a,), 256); out["d1"][str(a)] = r; arr[f"G1_{a}"] = G; arr[f"x1_{a}"] = cen[0]
    print(f"{DS} {RUN} 1D coord {a}: bandwidth {r['bandwidth_sd']} sd, {r['candidates']} candidate minima -> {r['n_basins']} basin(s)", flush=True)
for a, b in ((0, 1), (0, 2), (1, 2)):
    r, G, cen = landscape((a, b), 96); out["d2"][f"{a}{b}"] = r; arr[f"G2_{a}{b}"] = G; arr[f"x2_{a}{b}_0"], arr[f"x2_{a}{b}_1"] = cen
    print(f"{DS} {RUN} 2D coords {a},{b}: bandwidth {r['bandwidth_sd']} sd, {r['candidates']} candidate minima -> {r['n_basins']} basin(s)", flush=True)
json.dump(out, open(O + f"fes_{RUN}.json", "w"), indent=1); np.savez(O + f"fes_{RUN}.npz", **arr)
print(f"FES {DS} {RUN} seed-R2 {rel} | basins 1D {[out['d1'][k]['n_basins'] for k in out['d1']]} 2D {[out['d2'][k]['n_basins'] for k in out['d2']]}", flush=True)

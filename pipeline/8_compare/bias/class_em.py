"""(2026-11-27) Purification of the label-free classes: fixed-pose mixture EM on the images.

Start = any label vector (pipeline classes, or random).  Two FIXED particle folds: class maps are built from fold A and score fold B (and vice versa),
so no particle is scored against a map that contains it and the two fold maps of a class are independent half maps (gold-standard FSC).
Per iteration
  1. class maps per fold (back-projection, weak regulariser), soft envelope mask (PU_MASK), per-shell Wiener weight = FSC between the two fold maps;
  2. whitened Gaussian log-likelihood of every image under every class map in the band PU_LO-PU_HI A, with per-image scale a_i and per-shell noise
     (both from the consensus fit):  l_ik = sum_band [a_i x c P_k - a_i^2 (c P_k)^2 / 2] / sigma^2;
  3. posterior p_ik ~ pi_k exp(l_ik / T); mixing weights pi_k = mean posterior (class sizes are NOT pushed to be equal);
  4. assignment: sample (stochastic EM, default) | argmax.
Evaluation only (never used in a step): PU_EVAL = heterorefinement labels -> composition printed per class.
Env: PU_OUT PU_INIT(labels .npy | rand) PU_K PU_ASSIGN PU_MASK(env|none) PU_DIL PU_LO PU_HI PU_IT PU_T PU_REG PU_NULL PU_SEED PU_PI(free|equal) PU_STACK PU_POSES PU_CTF PU_ENV64
"""
import json, os, sys, time
import numpy as np, torch, mrcfile
from scipy import ndimage as nd
sys.path.insert(0, os.environ.get("PU_LIB", "/data/hCFTR/mae2183/cryoem-classification/scripts/cryodrgn"))
from fastbp import FastBP, fsc_curve, resolution
from cryodrgn import fft

E = os.environ.get
O = E("PU_OUT") + "/"; os.makedirs(O, exist_ok=True)
D0 = "/data/hCFTR/mae2183/cryoem-classification/results_cryodrgn/model_pipeline/data/J4001/"
STACK, POSES, CTF = E("PU_STACK", D0 + "particles.128.mrcs"), E("PU_POSES", D0 + "poses.pkl"), E("PU_CTF", D0 + "ctf.pkl")
ENV64 = E("PU_ENV64", "/data/hCFTR/mae2183/cryoem-classification/results_cryodrgn/J4001_gP25_WT/method_rank/knee/env.npy")
INIT = E("PU_INIT", "rand"); K = int(E("PU_K", "3")); ASSIGN = E("PU_ASSIGN", "sample"); MASK = E("PU_MASK", "env"); DIL = int(E("PU_DIL", "3"))
LO, HI = float(E("PU_LO", "60")), float(E("PU_HI", "5")); IT = int(E("PU_IT", "30")); TAUTO = E("PU_T", "1") == "auto"; T = 1.0 if TAUTO else float(E("PU_T", "1")); REG = float(E("PU_REG", "0.05"))
NULL = E("PU_NULL", "") == "1"; SEED = int(E("PU_SEED", "0")); PIMODE = E("PU_PI", "free"); EVAL = E("PU_EVAL", ""); NULLSEED = E("PU_NULLSEED", "") == "1"; HOLD = E("PU_HOLD", "") == "1"; WIENER = E("PU_WIENER", "map"); FOCUS = E("PU_FOCUS", ""); FDIL = int(E("PU_FDIL", "4")); WARM = int(E("PU_WARM", "0")); CUR_IT = 0; SCALE = E("PU_SCALE", "fixed")   # fixed: a_i from the consensus fit | profile: scale maximised per image and class (amplitude-free score)
t0 = time.time(); say = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)
rng = np.random.default_rng(SEED); torch.manual_seed(SEED)

bp = FastBP(STACK, POSES, CTF); N = bp.data.N; D = bp.D; dev = bp.dev
if NULL and not NULLSEED: bp.simulate(seed=7 + SEED)
if INIT == "rand": lab = rng.integers(0, K, N)
else:
    lab = np.load(INIT).astype(int); assert len(lab) == N; K = int(lab.max()) + 1
    if (lab < 0).any(): lab[lab < 0] = rng.integers(0, K, int((lab < 0).sum()))
lab0 = lab.copy(); fold = rng.random(N) < 0.5
ev = np.load(EVAL).astype(int) if EVAL else None
band = bp.band_mask(LO, HI); nb = int(band.sum())
# PU_HOLD=1 (selection-bias-free maps): a fixed random half of the lattice pixels scores the particles; the final "holdout" maps are back-projected from the other half only,
# so the noise that selected a particle is not in the map.  PU_NULLSEED=1 (bias size): class maps are built once from the REAL images and the start labels, then the stack is
# replaced by the homogeneous simulation and scored against those real maps; whatever class difference the back-projected simulated particles show is selection bias alone.
pix_in = torch.ones_like(band)
if HOLD: pix_in = torch.rand(band.shape, device=band.device, generator=torch.Generator(device=band.device).manual_seed(11 + SEED)) < 0.5; band = band & pix_in
_orig_batch = bp._batch; PIXSEL = None
def _batch_sel(ii):
    ff, rot, c = _orig_batch(ii)
    if PIXSEL is not None: ff = ff * PIXSEL; c = c * PIXSEL
    return ff, rot, c
bp._batch = _batch_sel
say(f"K {K} init {INIT} sizes {np.bincount(lab, minlength=K).tolist()} band {LO}-{HI} A ({nb} px) assign {ASSIGN} mask {MASK} T {T} null {NULL}")

# ---- real <-> Hartley (D = 129 lattice), soft envelope ----
def to_real(H): return fft.ihtn_center(H[:-1, :-1, :-1].cpu())
def to_h(v):
    h = fft.htn_center(torch.as_tensor(v, dtype=torch.float32)); S = torch.zeros((D, D, D)); S[:-1, :-1, :-1] = h
    S[-1] = S[0]; S[:, -1] = S[:, 0]; S[:, :, -1] = S[:, :, 0]; return S.to(dev)
env = np.load(ENV64).astype(bool); env = np.repeat(np.repeat(np.repeat(env, 2, 0), 2, 1), 2, 2)
soft = nd.gaussian_filter(nd.binary_dilation(env, iterations=DIL).astype(np.float32), 1.5) if MASK == "env" else np.ones((D - 1,) * 3, np.float32)
soft_t = torch.as_tensor(soft)
foc_t = torch.ones((D - 1,) * 3)
if FOCUS:   # soft domain mask(s) from the fitted model (regions.npz: TMD1 NBD1 TMD2 NBD2), dilated FDIL voxels (2.075 A each)
    rg = np.load(E("PU_REGIONS", "/data/hCFTR/mae2183/cryoem-classification/results_cryodrgn/J4001_gP25_WT/method_rank/knee/regions.npz")); fm = np.zeros((64,) * 3, bool)
    for nm in FOCUS.split("+"): fm |= rg[nm].astype(bool)
    fm = np.repeat(np.repeat(np.repeat(fm, 2, 0), 2, 1), 2, 2); foc_t = torch.as_tensor(nd.gaussian_filter(nd.binary_dilation(fm, iterations=FDIL).astype(np.float32), 1.5)); WIENER = "dev"
g = torch.arange(D, device=dev) - D // 2; r3 = torch.sqrt((g[:, None, None] ** 2 + g[None, :, None] ** 2 + g[None, None, :] ** 2).float())
sh3 = r3.round().long().clamp(max=D // 2); nsh = D // 2 + 1; res_sh = (D - 1) * bp.apix / np.maximum(np.arange(nsh), 1e-9)

def shell_fsc(a, b):
    num = torch.zeros(nsh, device=dev).index_add_(0, sh3.ravel(), (a * b).ravel()); da = torch.zeros(nsh, device=dev).index_add_(0, sh3.ravel(), (a * a).ravel())
    db = torch.zeros(nsh, device=dev).index_add_(0, sh3.ravel(), (b * b).ravel()); return (num / (da * db).sqrt().clamp(min=1e-30)).cpu().numpy()

def class_maps(lab, sel=None):
    """masked fold maps M[f][k] with per-shell Wiener weights; returns maps, FSC-0.143 resolution per class, raw real-space fold maps.
    PU_WIENER=map: weight the whole class map by the FSC of its two fold maps (original).
    PU_WIENER=dev: M_k = consensus + w_k * (class_k - consensus), w_k from the FSC of the two fold DEVIATION maps: an unreliable (small / noisy) class is shrunk to the
    consensus instead of being penalised for its noise.  PU_FOCUS=<regions>: the deviation is confined to a soft domain mask (classification on that domain only)."""
    M = [[None] * K, [None] * K]; raw = [[None] * K, [None] * K]; res = []; nn = np.zeros((2, K))
    for k in range(K):
        for f in (0, 1):
            idx = np.flatnonzero((lab == k) & (fold == bool(f)) & (True if sel is None else sel)); nn[f, k] = len(idx)
            raw[f][k] = to_real(bp.hvol(idx, reg=REG)) if len(idx) >= 50 else torch.zeros((D - 1,) * 3)
    dev_mode = WIENER == "dev" and CUR_IT > WARM
    if dev_mode: cons = [sum(nn[f, k] * raw[f][k] for k in range(K)) / max(nn[f].sum(), 1) for f in (0, 1)]; Hc = [to_h(cons[f] * soft_t) for f in (0, 1)]
    for k in range(K):
        for f in (0, 1): M[f][k] = to_h((raw[f][k] - cons[f]) * foc_t * soft_t) if dev_mode else to_h(raw[f][k] * soft_t)
        fs = shell_fsc(M[0][k], M[1][k]); w = np.clip(fs, 0, 1); bad = np.flatnonzero(fs[3:] < 0.143)
        cut = bad[0] + 3 if len(bad) else nsh; w[cut:] = 0; res.append(float(res_sh[min(cut, nsh - 1)]))
        wt = torch.as_tensor(w, dtype=torch.float32, device=dev)[sh3]
        for f in (0, 1): M[f][k] = (Hc[f] + M[f][k] * wt) if dev_mode else M[f][k] * wt
    return M, res, raw

# ---- per-image scale and per-shell noise from the consensus ----
r2 = (bp.lat.freqs2d[bp.mask].norm(dim=1) * (D - 1)).round().long().clamp(max=D // 2)
@torch.no_grad()
def consensus_fit():
    H = bp.hvol(np.arange(N), reg=REG); a = torch.empty(N, device=dev); acc = torch.zeros(nsh, device=dev, dtype=torch.float64); cnt = torch.zeros_like(acc)
    for s in range(0, N, 2000):
        ii = np.arange(s, min(N, s + 2000)); ff, rot, c = bp._batch(ii); pred = c * bp.project(H, ii, rot)
        ai = (ff[:, band] * pred[:, band]).sum(1) / pred[:, band].pow(2).sum(1).clamp(min=1e-20); a[s: s + len(ii)] = ai
        r = ff - ai[:, None] * pred; acc.index_add_(0, r2, r.pow(2).sum(0).double()); cnt.index_add_(0, r2, torch.full_like(r2, len(ii), dtype=torch.float64))
    med = a.median(); a = a.clamp(0.2 * med, 5 * med); return a, (acc / cnt.clamp(min=1)).float()[r2]
M_seed = None
if NULLSEED: M_seed = class_maps(lab)[0]; bp.simulate(seed=7 + SEED)
a_i, var = consensus_fit(); ivar = (1.0 / var.clamp(min=1e-12))[band]
np.save(O + "scale.npy", a_i.cpu().numpy().astype(np.float32))
say(f"scale median {a_i.median().item():.3f} (5-95 % {a_i.quantile(0.05).item():.3f}-{a_i.quantile(0.95).item():.3f})")

@torch.no_grad()
def loglik(M):
    """cross-fold log-likelihoods (N, K) and the noise-inflation factor rho: variance of the class-difference statistic at a WRONG pose (rotation of the next image
    in the batch) on the residual, relative to its model variance; rho = 1 if the noise model is right, > 1 means over-confident posteriors (use T = rho)."""
    L = torch.empty((N, K), device=dev); t2 = 0.0; v2 = 0.0
    for f in (0, 1):
        dst = np.flatnonzero(fold == bool(f)); src = M[1 - f]
        for bi, s in enumerate(range(0, len(dst), 2000)):
            ii = dst[s: s + 2000]; ff, rot, c = bp._batch(ii); ai = a_i[ii][:, None]; xw = ff[:, band] * ivar * ai; cb = c[:, band]; Ps = []
            for k in range(K):
                P = bp.project(src[k], ii, rot)[:, band] * cb; Ps.append(P)
                if SCALE == "profile": L[ii, k] = 0.5 * ((ff[:, band] * ivar * P).sum(1)).clamp(min=0).pow(2) / (P.pow(2) * ivar).sum(1).clamp(min=1e-20)
                else: L[ii, k] = (xw * P).sum(1) - 0.5 * (ai ** 2 * P.pow(2) * ivar).sum(1)
            if bi % 8 == 0 and K > 1:
                r = ff[:, band] - ai * torch.stack(Ps).mean(0); rs = rot.roll(1, 0); q0 = bp.project(src[0], ii, rs)[:, band]
                for k in range(1, K):
                    dP = (bp.project(src[k], ii, rs)[:, band] - q0) * cb; t2 += float(((r * ivar * ai * dP).sum(1) ** 2).sum()); v2 += float((ai ** 2 * dP.pow(2) * ivar).sum())
    return L, t2 / max(v2, 1e-30)

def comp(lab, sel=None):
    if ev is None: return None
    out = []
    for k in range(K):
        m = (lab == k) & (True if sel is None else sel); out.append([round(float((ev[m] == u).mean()), 3) if m.any() else 0 for u in (0, 1, 2, 3, -1)])
    return out

pi = np.full(K, 1.0 / K) if PIMODE == "equal" else np.bincount(lab, minlength=K) / N; hist = []
for it in range(1, IT + 1):
    CUR_IT = it
    M, res, raw = class_maps(lab)
    if M_seed is not None: M = M_seed
    L, rho = loglik(M); del M
    if TAUTO: T = max(rho, 1.0)
    logp = L / T + torch.log(torch.as_tensor(pi, device=dev, dtype=torch.float32).clamp(min=1e-6)); p = torch.softmax(logp, 1)
    final = it > IT - 2 or NULLSEED
    cvll = float(torch.logsumexp(logp, 1).mean()); cvll1 = float(torch.logsumexp(L + torch.log(torch.as_tensor(pi, device=dev, dtype=torch.float32).clamp(min=1e-6)), 1).mean())   # held-out log-likelihood per image (at T, and at T = 1)
    new = (p.argmax(1) if (ASSIGN == "argmax" or final) else torch.multinomial(p, 1).squeeze(1)).cpu().numpy()
    if PIMODE != "equal": pi = p.mean(0).cpu().numpy()
    pmax = p.max(1).values; srt = torch.sort(torch.cat([L, L], 1) if K == 1 else L, 1).values
    h = dict(it=it, sizes=np.bincount(new, minlength=K).tolist(), pi=[round(float(x), 4) for x in pi], changed=round(float((new != lab).mean()), 4), res=[round(r, 2) for r in res],
             scale_mean=[round(float(a_i[torch.as_tensor(new == k, device=dev)].mean()), 3) for k in range(K)], rho=round(rho, 3), T=round(T, 3), cvll=round(cvll, 4), cvll1=round(cvll1, 4), pmax_mean=round(float(pmax.mean()), 4), frac_p90=round(float((pmax > 0.9).float().mean()), 4), margin_med=round(float((srt[:, -1] - srt[:, -2]).median()), 3), comp=comp(new))
    lab = new; hist.append(h); say(json.dumps(h)); json.dump(dict(K=K, init=INIT, band=[LO, HI], assign=ASSIGN, mask=MASK, T=T, null=NULL, wiener=WIENER, focus=FOCUS, scale=SCALE, start_sizes=np.bincount(lab0, minlength=K).tolist(), iters=hist), open(O + "summary.json", "w"), indent=1)
    if min(h["sizes"]) < 200: say("class collapsed; stop"); break

P = p.cpu().numpy(); np.save(O + "post.npy", P.astype(np.float16)); np.save(O + "labels.npy", lab.astype(np.int8)); np.save(O + "fold.npy", fold); np.save(O + "loglik.npy", L.cpu().numpy().astype(np.float32))
# final maps + core subsets (posterior threshold): resolution and composition
fin = {}
for tau in (0.0, 0.5, 0.7, 0.9):
    sel = P.max(1) >= tau; M, res, raw = class_maps(lab, sel); del M
    fin[str(tau)] = dict(sizes=[int(((lab == k) & sel).sum()) for k in range(K)], res=[round(r, 2) for r in res], comp=comp(lab, sel)); say("core", tau, json.dumps(fin[str(tau)]))
    if tau in (0.0, 0.7):
        for k in range(K):
            for f in (0, 1):
                with mrcfile.new(O + f"core{int(tau * 100):02d}_class{k}_half{'AB'[f]}.mrc", overwrite=True) as m: m.set_data(np.asarray(raw[f][k], dtype=np.float32)); m.voxel_size = bp.apix
if HOLD:
    PIXSEL = (~pix_in).float(); M, res, raw = class_maps(lab); del M; PIXSEL = None
    for k in range(K):
        for f in (0, 1):
            with mrcfile.new(O + f"holdout_class{k}_half{'AB'[f]}.mrc", overwrite=True) as m: m.set_data(np.asarray(raw[f][k], dtype=np.float32)); m.voxel_size = bp.apix
json.dump(dict(K=K, init=INIT, band=[LO, HI], assign=ASSIGN, mask=MASK, T=T, null=NULL, wiener=WIENER, focus=FOCUS, scale=SCALE, start_sizes=np.bincount(lab0, minlength=K).tolist(), iters=hist, final=fin, done=True), open(O + "summary.json", "w"), indent=1)
open(O + "DONE", "w").write("ok\n"); say("done")

"""Step 2 of the physics check: how many PHYSICALLY distinct states are among the own-pose class maps?  Label-free (NO heteroref map or label is read).
Model: the atomic model that best fit this dataset's CONSENSUS map (env/<DS>/fit_out.txt, chosen as in mp_regions.py: D1557 inward-facing for J4001/J4624,
6MSM for J2708/J399), moved into the pipeline frame (hand flip undone).  Bodies: CORE = TMD1+TMD2 (reference frame), TMD1 1-380, TMD2 840-1172, NBD1 381-645, NBD2 1173-1480.
1. Consensus NU map (Fourier-cropped to 128^3, blurred 1 voxel): every body fitted as a rigid body from the model placement, local multi-start search bounded to
   15 deg / 8 A (all fits are bounded the same way), score = mean density at its atoms.
2. Every own-pose NU class map and its two half maps: every body refitted locally from its consensus pose.  Descriptor (24 numbers, A): for TMD1/TMD2/NBD1/NBD2
   the rotation (rotation vector x radius of gyration) and the centroid shift RELATIVE TO THE CORE FRAME, vs the consensus.  Occupancy = mean density at the fitted
   atoms / the same in the consensus (map scaled to the consensus by least squares).
3. Fit noise: half-map pose differences, pooled with a 1/n particle scaling: Sigma_fit(map) = S_pool / n + diag((d_A - d_B)^2) / 4.
4. Thermal width of ONE basin: anisotropic network model (C-alpha, 15 A cutoff, unit springs) of the same model -> descriptor covariance (kT/gamma) L H+ L^T.
   kT/gamma from the model's B-factors (upper bound: EM B-factors include blurring) and gamma = 1 kcal/mol/A^2 (kT/gamma = 0.59 A^2); a grid 0.1-10 A^2 is reported too.
5. Two maps are the SAME physical state when their descriptor difference lies inside the 95 % ellipsoid of thermal + fit noise (chi2, 24 dof); states = complete-
   linkage clusters.  Counted per method per K (seed 0 and seed 1), over the trajectory bins, over the merged finals, and over ALL K maps of a method (K-free count).
Usage: domfit.py DS -> $MAPS/<DS>_full/phys/domfit.json (per-map fits cached in phys/fits/<key>.json; rerun = incremental)"""
import json, os, re, sys, time, numpy as np, mrcfile
from scipy import fft as sfft
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation
from scipy.stats import chi2
from scipy.cluster.hierarchy import linkage, fcluster
DS = sys.argv[1]; B = os.environ.get("WORK", "/data/hCFTR/mae2183/cryoem-classification/results_cryodrgn/model_pipeline") + "/"; MAPS = os.environ.get("MAPS", B + "purify") + "/"; SD = os.environ.get("SETS_DIR", B + "od") + "/"; D = f"{MAPS}{DS}_full/"; P = D + "phys/"
os.makedirs(P + "fits", exist_ok=True); E = f"{B}env/{DS}/"; A = float(open(E + "apix.txt").read()); N64, NG = 64, 128; AG = A * N64 / NG; rs = np.random.default_rng(0)
txt = open(E + "fit_out.txt").read()
fits = [(mo, int(h), json.loads(c)[0], np.array(json.loads(p))) for mo, h, c, p in re.findall(r"MODEL (\S+) HAND (\d) CORR (\[.*?\]) POS (\[\[.*?\]\]) MPOS", txt)]
model, hand, mcorr, T = max(fits, key=lambda x: x[2])
MP = {"vshape": os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../reference/pdb/D1557_fitT.pdb"),
      "6msm": os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../reference/pdb/6msm_protein.pdb")}[model]
L = [l for l in open(MP) if l.startswith("ATOM") and l[76:78].strip() != "H" and not l[12:16].strip().startswith("H")]
chains = {l[21] for l in L}; L = [l for l in L if l[21] == "A"] if "A" in chains and len(chains) > 1 else L
res = np.array([int(l[22:26]) for l in L]); nm = np.array([l[12:16].strip() for l in L]); bf = np.array([float(l[60:66]) for l in L])
xyz = np.array([[float(l[30:38]), float(l[38:46]), float(l[46:54])] for l in L]); xyz = (T[:, :3] @ xyz.T).T + T[:, 3]
if hand: xyz[:, 2] = (N64 - 1) * A - xyz[:, 2]
BODY = {"CORE": [(1, 380), (840, 1172)], "TMD1": [(1, 380)], "TMD2": [(840, 1172)], "NBD1": [(381, 645)], "NBD2": [(1173, 1480)]}; DB = ["TMD1", "TMD2", "NBD1", "NBD2"]
SEL = {b: np.any([(res >= a) & (res <= c) for a, c in r], 0) for b, r in BODY.items()}
print(f"{DS} model {model} hand {hand} consensus-fit corr {mcorr} atoms {len(L)} bodies {[(b, int(s.sum())) for b, s in SEL.items()]}", flush=True)


def load_json(f):
    for _ in range(20):
        try: return json.load(open(f))
        except Exception: time.sleep(15)
    raise RuntimeError("cannot read " + f)


def crop(v):
    n = v.shape[0]
    if n == NG: return v
    F = sfft.fftshift(sfft.fftn(v, workers=2)); c, h = n // 2, NG // 2
    return np.real(sfft.ifftn(sfft.ifftshift(F[c - h:c + h, c - h:c + h, c - h:c + h]), workers=2)).astype(np.float32)


def prep(f): return gaussian_filter(crop(mrcfile.read(f).astype(np.float32)), 1.0)


def dens(v, X): return float(map_coordinates(v, [X[:, 2] / AG, X[:, 1] / AG, X[:, 0] / AG], order=1, mode="nearest").mean())


def geom(X): c = X.mean(0); return c, float(np.sqrt(((X - c) ** 2).sum(1).mean()))


def move(p, X, c, rg): return (X - c) @ Rotation.from_rotvec(p[:3] / rg).as_matrix().T + c + p[3:]


BND = [(-0.26 * 1, 0.26 * 1)] * 3 + [(-8.0, 8.0)] * 3          # local only: rotation <= 15 deg (scaled by rg below), shift <= 8 A (a free search slid NBD1 23 A)


def fit(v, X, starts=1, spread=(0.0, 0.0)):
    c, rg = geom(X); f = lambda p: -dens(v, move(p, X, c, rg)); best = None; bnd = [(lo * rg, hi * rg) for lo, hi in BND[:3]] + BND[3:]
    for s in range(starts):
        p0 = np.zeros(6) if s == 0 else np.clip(np.r_[rs.normal(0, spread[0], 3), rs.normal(0, spread[1], 3)], [b[0] for b in bnd], [b[1] for b in bnd])
        r = minimize(f, p0, method="Powell", bounds=bnd, options=dict(xtol=0.02, ftol=1e-6, maxfev=4000))
        if best is None or r.fun < best.fun: best = r
    return best.x, -best.fun


def homog(p, c, rg):
    R = Rotation.from_rotvec(p[:3] / rg).as_matrix(); H = np.eye(4); H[:3, :3] = R; H[:3, 3] = c + p[3:] - R @ c; return H


# 1. consensus fit
col = load_json(D + "cs/collect.json"); c0 = prep(col["nu_all"]["map"]); m90 = c0 > np.quantile(c0, 0.9)
X0, G0 = {}, {}
for b in BODY:
    X = xyz[SEL[b]]; p, s = fit(c0, X, starts=12, spread=(2.0, 1.5)); c, rg = geom(X); X0[b] = move(p, X, c, rg); G0[b] = geom(X0[b])
    print(f"  consensus fit {b:4s} shift {np.round(p[3:], 2).tolist()} rot {round(float(np.linalg.norm(p[:3])), 2)} A-eq  density {s:.3f}", flush=True)
S0 = {b: dens(c0, X0[b]) for b in BODY}


def descriptor(v):
    """24-vector relative to the core frame + 4 occupancies, for map array v (already scaled to the consensus)."""
    H = {}; occ = []
    for b in BODY:
        p, s = fit(v, X0[b]); H[b] = homog(p, *G0[b])
        if b in DB: occ.append(s / S0[b])
    Gc = np.linalg.inv(H["CORE"]); d = []
    for b in DB:
        Rl = Gc @ H[b]; c, rg = G0[b]; d += list(Rotation.from_matrix(Rl[:3, :3]).as_rotvec() * rg) + list(Rl[:3, :3] @ c + Rl[:3, 3] - c)
    return d, occ


# 2. class maps
PAT = re.compile(r"^nu_(ica|gmm)(s1)?_(K\d+|traj|def[12]final)_g\d+$")
keys = sorted(k for k in col if PAT.match(k) and col[k].get("map") and col[k].get("final")); t0 = time.time(); R = {}
for i, k in enumerate(keys):
    cf = P + f"fits/{k}.json"
    if os.path.exists(cf): R[k] = json.load(open(cf)); continue
    f = col[k]["map"]; out = dict(n=col[k].get("n"))
    for tag, ff in (("full", f), ("A", f.replace("volume_map.mrc", "volume_map_half_A.mrc")), ("B", f.replace("volume_map.mrc", "volume_map_half_B.mrc"))):
        v = prep(ff); v = v * float(v[m90] @ c0[m90]) / float(v[m90] @ v[m90]); out[tag], out["occ_" + tag] = descriptor(v)
    json.dump(out, open(cf, "w")); R[k] = out
    if i % 10 == 0: print(f"  fitted {k} ({i + 1}/{len(keys)}, {time.time() - t0:.0f} s)  occ NBD1 {out['occ_full'][2]:.2f} NBD2 {out['occ_full'][3]:.2f}", flush=True)
keys = [k for k in keys if k in R and R[k].get("n")]
# 3. fit noise (pooled 1/n)
dAB = np.array([np.subtract(R[k]["A"], R[k]["B"]) for k in keys]); nn = np.array([R[k]["n"] for k in keys], float)
Spool = (dAB[:, :, None] * dAB[:, None, :] * nn[:, None, None]).mean(0) / 4
SF = {k: Spool / R[k]["n"] + np.diag(dAB[i] ** 2) / 4 for i, k in enumerate(keys)}
# 4. ANM thermal covariance
ca = nm == "CA"; Xc = xyz[ca]; rc = res[ca]; n = len(Xc); dv = Xc[:, None] - Xc[None]; r2 = (dv ** 2).sum(-1); mk = (r2 < 15.0 ** 2) & ~np.eye(n, dtype=bool)
blk = -dv[..., :, None] * dv[..., None, :] / np.where(mk, r2, 1.0)[..., None, None] * mk[..., None, None]
for i in range(n): blk[i, i] = -blk[i].sum(0)
Hs = blk.transpose(0, 2, 1, 3).reshape(3 * n, 3 * n); del blk, dv
w, V = np.linalg.eigh(Hs); Hp = (V[:, 6:] / w[6:]) @ V[:, 6:].T
msf = np.array([np.trace(Hp[3 * i:3 * i + 3, 3 * i:3 * i + 3]) for i in range(n)]); bca = bf[ca]
ktg_B = float((3 / (8 * np.pi ** 2)) * (bca @ msf) / (msf @ msf)); ktg_1 = 0.593


def rigid_proj(I):
    X = Xc[I]; c = X.mean(0); J = np.zeros((3 * len(X), 6))
    for j, r in enumerate(X - c): J[3 * j:3 * j + 3, :3] = -np.array([[0, -r[2], r[1]], [r[2], 0, -r[0]], [-r[1], r[0], 0]]); J[3 * j:3 * j + 3, 3:] = np.eye(3)
    Pm = np.zeros((6, 3 * n)); cols = (3 * np.flatnonzero(I)[:, None] + np.arange(3)).ravel(); Pm[:, cols] = np.linalg.pinv(J); return Pm, c


def sk(v): return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


inb = lambda b: np.any([(rc >= a) & (rc <= c) for a, c in BODY[b]], 0)
Pc, cc_ = rigid_proj(inb("CORE")); Lm = []
for b in DB:
    Pb, cb = rigid_proj(inb(b)); rg = G0[b][1]
    Lm.append(rg * (Pb[:3] - Pc[:3])); Lm.append(Pb[3:] - Pc[3:] + sk(cb - cc_) @ Pc[:3])
Lm = np.vstack(Lm); SU = Lm @ Hp @ Lm.T
print(f"  ANM: {n} C-alpha, kT/gamma from B-factors {ktg_B:.3f} A^2 (gamma = 1 kcal/mol/A^2 -> {ktg_1}); thermal sd per body (A-eq) "
      f"{np.round(np.sqrt(np.diag(SU * ktg_1)).reshape(4, 6).mean(1), 2).tolist()} at gamma 1", flush=True)
# 5. counting
CRIT = float(chi2.ppf(0.95, 24))


def states(ks, ktg):
    ks = [k for k in ks if k in SF]
    if len(ks) < 2: return len(ks), [0] * len(ks)
    X = np.array([R[k]["full"] for k in ks]); m = len(ks); Dm = np.zeros((m, m))
    for i in range(m):
        for j in range(i + 1, m):
            d = X[i] - X[j]; Dm[i, j] = Dm[j, i] = float(d @ np.linalg.solve(ktg * SU + SF[ks[i]] + SF[ks[j]], d))
    lab = fcluster(linkage(np.sqrt(Dm[np.triu_indices(m, 1)]), "complete"), np.sqrt(CRIT), "distance"); return int(lab.max()), lab.tolist()


GRID = sorted({0.1, 0.2, ktg_1, 1.0, 2.0, 5.0, 10.0, round(ktg_B, 3)})
out = dict(ds=DS, model=model, hand=hand, model_fit_corr=mcorr, bodies={b: int(SEL[b].sum()) for b in BODY}, chi2_crit=CRIT, ktg_B=ktg_B, ktg_gamma1=ktg_1, grid=GRID,
           consensus_density=S0, fit_noise_sd_pooled_at_n1e4=np.sqrt(np.diag(Spool) / 1e4).round(3).tolist(),
           thermal_sd_gamma1=np.sqrt(np.diag(SU * ktg_1)).round(3).tolist(), maps={k: dict(n=R[k]["n"], desc=np.round(R[k]["full"], 3).tolist(),
           occ=np.round(R[k]["occ_full"], 3).tolist()) for k in keys}, count={})
for m in ("ica", "gmm"):
    for s in ("", "s1"):
        ks_all = [k for k in keys if re.match(rf"^nu_{m}{s}_K\d+_g\d+$", k)]
        Ks = sorted({int(k.split("_K")[1].split("_")[0]) for k in ks_all})
        for K in Ks:
            ks = [k for k in ks_all if k.startswith(f"nu_{m}{s}_K{K}_g")]
            out["count"][f"{m}{s}_K{K}"] = {str(g): states(ks, g)[0] for g in GRID}
        out["count"][f"{m}{s}_allK"] = {str(g): states(ks_all, g)[0] for g in GRID}
    for tag in ("traj", "def1final", "def2final"):
        ks = sorted((k for k in keys if k.startswith(f"nu_{m}_{tag}_g")), key=lambda x: int(x.rsplit("_g", 1)[1]))
        if ks: out["count"][f"{m}_{tag}"] = {str(g): states(ks, g)[0] for g in GRID}
    tk = sorted((k for k in keys if k.startswith(f"nu_{m}_traj_g")), key=lambda x: int(x.rsplit("_g", 1)[1]))
    if len(tk) > 1:
        out[f"{m}_traj_step_D2_gamma1"] = [round(float(np.subtract(R[a]["full"], R[b]["full"]) @ np.linalg.solve(ktg_1 * SU + SF[a] + SF[b], np.subtract(R[a]["full"], R[b]["full"]))), 1)
                                          for a, b in zip(tk[:-1], tk[1:])]
json.dump(out, open(P + "domfit.json", "w"), indent=1)
for k, v in out["count"].items(): print(f"COUNT {DS} {k:14s} " + "  ".join(f"{g}:{v[str(g)]}" for g in GRID), flush=True)
for m in ("ica", "gmm"):
    if f"{m}_traj_step_D2_gamma1" in out: print(f"TRAJ {DS} {m} consecutive-bin D2 (crit {CRIT:.1f}) {out[f'{m}_traj_step_D2_gamma1']}", flush=True)
print("DOMFITDONE", DS, flush=True)

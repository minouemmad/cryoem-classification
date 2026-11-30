"""Domain occupancy of P8-like maps.  Usage: nbd_occ.py DS HETIDX (index of the reference heteroref class in recon_hetero_g*)
Per map: NBD1/TMD, NBD2/TMD, TMD2/TMD1 mean density, divided by the same ratio in the consensus NU map (1 = like consensus).
Maps: the reference class's own particles (own-pose NU and consensus-pose recon), then for every method and K the class closest to it."""
import os, glob, json, sys, numpy as np, mrcfile
B = os.environ.get("WORK", "/data/hCFTR/mae2183/cryoem-classification/results_cryodrgn/model_pipeline") + "/"; MAPS = os.environ.get("MAPS", B + "purify") + "/"; SD = os.environ.get("SETS_DIR", B + "od") + "/"; DS, H = sys.argv[1], int(sys.argv[2])
PD = os.environ.get("CS_PROJECT_DIR", "/data/hCFTR/mae2183/cs_projects/CS-j4001-rae-window-centre-scan-plateau-sizes") + "/"
rg = np.load(B + f"env/{DS}/regions.npz"); M = {k: rg[k].astype(bool) for k in ("TMD1", "TMD2", "NBD1", "NBD2")}; TMD = M["TMD1"] | M["TMD2"]
c = json.load(open(MAPS + f"{DS}_full/cs/collect.json")); cc = json.load(open(MAPS + f"{DS}_full/cs/cc_all.json"))


def to64(v):
    n = v.shape[0]; F = np.fft.fftshift(np.fft.fftn(v)); m = n // 2
    return np.real(np.fft.ifftn(np.fft.ifftshift(F[m - 32:m + 32, m - 32:m + 32, m - 32:m + 32]))).astype(np.float32)


def occ(f):
    v = to64(mrcfile.read(f).astype(np.float32)); t = v[TMD].mean()
    return np.array([v[M["NBD1"]].mean() / t, v[M["NBD2"]].mean() / t, v[M["TMD2"]].mean() / v[M["TMD1"]].mean()])


na = c["nu_all"]; nu = na.get("map") or sorted(glob.glob(f"{PD}{na['job']}/{na['job']}_*volume_map.mrc"))[-1]
r0 = occ(nu); ref = f"recon_hetero_g{H}"; nref = f"nu_hetero_g{H}"
keys = [nref, ref]
for m in ("free", "vq", "diffmap", "mlp", "ica", "gmm", "umap"):
    for pre, r in (("recon", ref), ("nu", nref)):
        for k in range(2, 9):
            cand = [(v, x) for x, v in cc.get(r, {}).items() if x.startswith(f"{pre}_{m}_K{k}_g")]
            if cand: keys.append(max(cand)[1])
print(f"{DS}  consensus NU: NBD1/TMD {r0[0]:.3f}  NBD2/TMD {r0[1]:.3f}  (rows: relative to consensus)", flush=True)
for k in keys:
    if k not in c or not c[k].get("map"): continue
    o = occ(c[k]["map"]) / r0; x = 1.0 if k == ref else cc[ref].get(k)
    print(f"{k:22s} n={str(c[k].get('n')):7s} NBD1 {o[0]:.2f}  NBD2 {o[1]:.2f}  TMD2/TMD1 {o[2]:.2f}  cc_ref {x if x is None else round(x, 2)}", flush=True)

"""(2026-11-27) Deck inputs for one dataset: every class map (and the consensus) low-passed to LP A on a <= 128^3 grid, scaled to the consensus, plus its
difference from the consensus; and a view frame from the consensus (long axis vertical, NBDs down if domain regions exist).
Usage: render_prep.py D [COLLECT.json] [LP]  ->  D/render/{<key>.mrc, <key>_diff.mrc, consensus.mrc, render.json}"""
import json, os, sys, numpy as np, mrcfile
D = sys.argv[1].rstrip("/") + "/"; CJ = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] else D + "cs/collect.json"; LP = float(sys.argv[3]) if len(sys.argv) > 3 else 6.0
res = json.load(open(CJ)); O = D + "render/"; os.makedirs(O, exist_ok=True)
def load(f):
    with mrcfile.open(f) as m: v = m.data.astype(np.float32); ap = float(m.voxel_size.x)
    n = v.shape[0]
    if n > 128:
        F = np.fft.fftshift(np.fft.fftn(v)); c = n // 2; v = np.real(np.fft.ifftn(np.fft.ifftshift(F[c - 64:c + 64, c - 64:c + 64, c - 64:c + 64]))).astype(np.float32) * (128 / n) ** 3; ap *= n / 128
    f1 = np.fft.fftfreq(v.shape[0], d=ap); r = np.sqrt(sum(x ** 2 for x in np.meshgrid(f1, f1, f1, indexing="ij"))); return np.real(np.fft.ifftn(np.fft.fftn(v) * np.exp(-2 * (r * LP) ** 2))).astype(np.float32), ap
def wr(f, v, ap):
    with mrcfile.new(f, overwrite=True) as h: h.set_data(v.astype(np.float32)); h.voxel_size = ap
# protein envelope (dataset env64, dilated, soft) removes the micelle from the pictures; domain regions orient the view (TMDs up, NBDs down)
from scipy import ndimage as nd
B = os.environ.get("WORK", "/data/hCFTR/mae2183/cryoem-classification/results_cryodrgn/model_pipeline") + "/"; sj = D + "seeds/seeds.json"; DS = (json.load(open(sj)).get("_meta") or {}).get("ds", "J4001") if os.path.exists(sj) else "J4001"
row = [l.split() for l in open(B + "datasets.tsv") if l.split() and l.split()[0] == DS][0]; up2 = lambda m: np.repeat(np.repeat(np.repeat(m, 2, 0), 2, 1), 2, 2)
soft = nd.gaussian_filter(nd.binary_dilation(up2(np.load(row[4]).astype(bool)), iterations=3).astype(np.float32), 1.2)
rf = [f for f in (B + f"env/{DS}/regions.npz", os.path.dirname(row[4]) + "/regions.npz") if os.path.exists(f)]; rg = np.load(rf[0]) if rf else None
c0, ap = load(res["nu_all"]["map"]); assert c0.shape == soft.shape, (c0.shape, soft.shape); c0 = c0 * soft; wr(O + "consensus.mrc", c0, ap); n = c0.shape[0]
# view frame: principal axes of the positive consensus density (array order z, y, x -> coordinates x, y, z)
w = np.clip(c0 - 2.5 * c0.std(), 0, None); zz, yy, xx = np.nonzero(w); ww = w[zz, yy, xx]; X = np.stack([xx, yy, zz], 1) * ap; cen = (X * ww[:, None]).sum(0) / ww.sum()
ev, evec = np.linalg.eigh(np.cov((X - cen).T, aweights=ww)); up, right = evec[:, 2], evec[:, 1]
if rg is not None:
    cz = lambda m: np.array(np.nonzero(m)).mean(1)[::-1]; dirv = cz(rg["TMD1"].astype(bool) | rg["TMD2"].astype(bool)) - cz(rg["NBD1"].astype(bool) | rg["NBD2"].astype(bool))
    if up @ dirv < 0: up = -up
names = []; sds = []
for key, r in res.items():
    if key == "nu_all" or not r.get("map") or not os.path.exists(r["map"]): continue
    v, _ = load(r["map"]); v = v * soft; s = float((v * c0).sum() / (v * v).sum()); v = v * s; wr(O + key + ".mrc", v, ap); wr(O + key + "_diff.mrc", v - c0, ap); names.append(key); sds.append(float((v - c0)[w > 0].std()))
json.dump(dict(names=names, apix=ap, n=n, center=cen.tolist(), up=up.tolist(), right=right.tolist(), diff_sd=float(np.median(sds)) if sds else 0.0, lp=LP), open(O + "render.json", "w"), indent=1); print(len(names), "maps ->", O)

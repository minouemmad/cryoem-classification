"""(2026-11-27) EVALUATION ONLY, any dataset: class maps of purification runs (all-pixel 'core00' and held-out-pixel 'holdout') against fixed-pose maps of the
heterorefinement classes built by the same back-projection.  Per class: NBD1 / TMD density relative to the consensus, cc of (map - consensus) with every reference
class (8 A, envelope), d2 = |x - C|^2 / (largest reference pair distance)^2.   pu_eval2.py DS --ref  (GPU, once)  |  pu_eval2.py DS [run-name filters]"""
import glob, json, os, sys, numpy as np, mrcfile
sys.path.insert(0, os.path.join(os.environ.get("ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")), "lib"))
from fastbp import lowpass
DS = sys.argv[1]; B = os.environ.get("WORK", "/data/hCFTR/mae2183/cryoem-classification/results_cryodrgn/model_pipeline") + "/"; PB = B + "bias/"; R = PB + f"ref_{DS}/"; os.makedirs(R, exist_ok=True)
row = [l.split() for l in open(B + "datasets.tsv") if l.split() and l.split()[0] == DS][0]; AP = float(row[6]) / 2
hl = sorted(glob.glob(B + f"od/{DS}/hetero_K*/labels.npy"))[0]; ev = np.load(hl).astype(int); KH = int(ev.max()) + 1; names = [f"H{k}" for k in range(KH)]
if "--ref" in sys.argv:
    from fastbp import FastBP
    bp = FastBP(*row[1:4])
    for nm, idx in [(names[k], np.flatnonzero(ev == k)) for k in range(KH)] + [("all", np.arange(len(ev)))]:
        a, b = bp.halves(idx, seed=0)
        for h, v in (("A", a), ("B", b)):
            with mrcfile.new(R + f"{nm}_half{h}.mrc", overwrite=True) as m: m.set_data(v); m.voxel_size = AP
    sys.exit()
up = lambda m: np.repeat(np.repeat(np.repeat(m, 2, 0), 2, 1), 2, 2); env = up(np.load(row[4]).astype(bool))
rf = [f for f in (B + f"env/{DS}/regions.npz", os.path.dirname(row[4]) + "/regions.npz") if os.path.exists(f)]
rg = np.load(rf[0]) if rf else None; nbd = up(rg["NBD1"].astype(bool)) if rg is not None else None; tmd = up(rg["TMD1"].astype(bool) | rg["TMD2"].astype(bool)) if rg is not None else None
rd = lambda f: mrcfile.read(f).astype(np.float32)
def prep(a, b): v = (a + b) / 2; return v, lowpass(v, AP, 8.0)[env]
ref = {nm: prep(rd(R + f"{nm}_halfA.mrc"), rd(R + f"{nm}_halfB.mrc")) for nm in names + ["all"]}; c0v, c0 = ref["all"]
big = [n for n in names if (ev == names.index(n)).sum() >= 0.04 * len(ev)]; span = max(float(((ref[a][1] - ref[b][1]) ** 2).sum()) for a in big for b in big)
r0 = c0v[nbd].mean() / c0v[tmd].mean() if nbd is not None else 1.0
def rowm(v, l):
    x = l * float(l @ c0) / float(l @ l); out = dict(nbd1=round(float(v[nbd].mean() / v[tmd].mean() / r0), 3) if nbd is not None else None)
    out["cc"] = {nm: round(float(np.corrcoef(x - c0, ref[nm][1] - c0)[0, 1]), 2) for nm in big}; out["d2"] = {nm: round(float(((x - ref[nm][1]) ** 2).sum()) / span, 3) for nm in big}; return out
res = {"ref": {nm: dict(rowm(*ref[nm]), n=int((ev == names.index(nm)).sum())) for nm in big}}
print(f"{DS} heteroref classes (fixed pose): " + "  ".join(f"{k} n={v['n']} nbd1 {v['nbd1']}" for k, v in res["ref"].items()))
flt = [a for a in sys.argv[2:] if not a.startswith("-")]
for d in sorted(glob.glob(PB + f"{DS}_*/DONE"), key=os.path.getmtime):
    d = os.path.dirname(d) + "/"; nm = d.split("/")[-2]
    if flt and not any(a in nm for a in flt): continue
    s = json.load(open(d + "summary.json")); res[nm] = {}; sz = s["final"]["0.0"]["sizes"]
    for kind, pat in (("all", "core00_class*_halfA.mrc"), ("hold", "holdout_class*_halfA.mrc")):
        for k, f in enumerate(sorted(glob.glob(d + pat))):
            if sz[k] < 500: continue
            r = rowm(*prep(rd(f), rd(f.replace("halfA", "halfB")))); r["n"] = sz[k]; res[nm][f"{kind}_c{k}"] = r; b = max(r["cc"], key=r["cc"].get); nr = min(r["d2"], key=r["d2"].get)
            print(f"{nm:26s} {kind:4s} c{k} n={sz[k]:6d} nbd1 {r['nbd1']}  best cc {b} {r['cc'][b]:5.2f}  nearest {nr} d2 {r['d2'][nr]:.2f}  | " + " ".join(f"{q}:{r['cc'][q]:.2f}" for q in big))
json.dump(res, open(PB + f"eval_{DS}.json", "w"), indent=1)

"""Route B results of one dataset (no cryoSPARC needed).  Usage: collect.py D [STATE.json] [HETSET]     D = $MAPS/<DS><TAG>/
Per reconstruction / local refinement: particles, GSFSC 0.143 resolution (consensus FSC mask and unmasked), NBD1 / TMD density relative to the consensus NU map,
and - EVALUATION ONLY - cc of (map - consensus) with every heteroref class map made by the SAME route (8 A, envelope, 64^3 grid).  Writes D/cs/collect.json."""
import glob, json, os, sys, numpy as np, mrcfile
D = sys.argv[1].rstrip("/") + "/"; SF = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] else D + "cs/state.json"; HET = sys.argv[3] if len(sys.argv) > 3 else "hetero"
B = os.environ.get("WORK", "/data/hCFTR/mae2183/cryoem-classification/results_cryodrgn/model_pipeline") + "/"; MAPS = os.environ.get("MAPS", B + "purify") + "/"; SD = os.environ.get("SETS_DIR", B + "od") + "/"; PD = os.environ.get("CS_PROJECT_DIR", "/data/hCFTR/mae2183/cs_projects/CS-j4001-rae-window-centre-scan-plateau-sizes") + "/"
st = json.load(open(SF)); sd = json.load(open(D + "seeds/seeds.json")) if os.path.exists(D + "seeds/seeds.json") else {}; DS = (sd.get("_meta") or {}).get("ds", "J4001")
row = [l.split() for l in open(os.environ.get("DATASETS", B + "datasets.tsv")) if l.split() and l.split()[0] == DS][0]; ap64 = float(row[6]); env = np.load(row[4]).astype(bool)
rf = [f for f in (B + f"env/{DS}/regions.npz", os.path.dirname(row[4]) + "/regions.npz") if os.path.exists(f)]; rg = np.load(rf[0]) if rf else None
nbd = rg["NBD1"].astype(bool) if rg is not None else None; tmd = (rg["TMD1"].astype(bool) | rg["TMD2"].astype(bool)) if rg is not None else None
def to64(v):
    n = v.shape[0]; F = np.fft.fftshift(np.fft.fftn(v)); c = n // 2; return np.real(np.fft.ifftn(np.fft.ifftshift(F[c - 32:c + 32, c - 32:c + 32, c - 32:c + 32]))).astype(np.float32) * (64 / n) ** 3
def lp64(v, res=8.0):
    f = np.fft.fftfreq(64, d=ap64); r = np.sqrt(sum(x ** 2 for x in np.meshgrid(f, f, f, indexing="ij"))); return np.real(np.fft.ifftn(np.fft.fftn(v) * np.exp(-2 * (r * res) ** 2))).astype(np.float32)
last = lambda j, s: (sorted(glob.glob(f"{PD}{j}/{j}_*_{s}.mrc")) or sorted(glob.glob(f"{PD}{j}/{j}_{s}.mrc")) or [None])[-1]
NU = st.get("nu_all") or json.load(open(D + "cs/state.json"))["nu_all"]; MF = last(NU, "volume_mask_fsc")
def fsc(j):
    A, Bm = last(j, "volume_map_half_A"), last(j, "volume_map_half_B")
    if not A: return None
    ap = float(mrcfile.open(A, header_only=True).voxel_size.x); a, b = mrcfile.read(A), mrcfile.read(Bm); M = last(j, "volume_mask_fsc") or MF; m = mrcfile.read(M) if M else 1.0; n = a.shape[0]
    k = np.fft.fftfreq(n); Rr = np.round(np.sqrt(sum(x ** 2 for x in np.meshgrid(k, k, k, indexing="ij"))) * n).astype(int).ravel(); out = {}
    for lab, w in (("unmasked", 1.0), ("masked", m)):
        FA, FB = np.fft.fftn(a * w).ravel(), np.fft.fftn(b * w).ravel(); f = np.bincount(Rr, (FA * FB.conj()).real) / np.sqrt(np.bincount(Rr, abs(FA) ** 2) * np.bincount(Rr, abs(FB) ** 2)); f = f[1:n // 2]
        i = next((i for i in range(len(f)) if f[i] < 0.143), len(f)); out[lab] = round(n * ap / (i + 1), 2)
    out["nyquist"] = round(2 * ap, 2); return out
OUT = D + ("cs/collect.json" if SF.endswith("state.json") else "cs/collect_" + os.path.basename(SF)); res = json.load(open(OUT)) if os.path.exists(OUT) else {}; maps = {}
c0v = to64(mrcfile.read(last(NU, "volume_map")).astype(np.float32)); c0 = lp64(c0v)[env]; r0 = float(c0v[nbd].mean() / c0v[tmd].mean()) if nbd is not None else None
if "nu_all" not in res: res["nu_all"] = dict(job=NU, fsc=fsc(NU), map=last(NU, "volume_map"))
for key, j in st.items():
    if key == "nu_all" or not key.startswith(("recon_", "local_", "nu_")): continue
    f = last(j, "volume_map")
    if not f or os.path.getmtime(f) > __import__("time").time() - 60: continue
    v = to64(mrcfile.read(f).astype(np.float32)); x = lp64(v)[env]; maps[key] = x * float(x @ c0) / float(x @ x) - c0
    if key not in res or "final" not in res[key]:
        pc = sorted(glob.glob(f"{PD}{j}/{j}_*particles.cs")); done = os.path.exists(f"{PD}{j}/{j}_volume_map.mrc") or len(glob.glob(f"{PD}{j}/*.csg")) > 0
        res[key] = dict(job=j, map=f, sharp=last(j, "volume_map_sharp"), fsc=fsc(j), n=int(len(np.load(pc[-1]))) if pc else None, nbd1=round(float(v[nbd].mean() / v[tmd].mean()) / r0, 3) if r0 else None)
        if done: res[key]["final"] = True
for kind in ("recon", "nu"):
    hk = sorted(k for k in maps if k.startswith(f"{kind}_{HET}_"))
    for key in maps:
        if key.split("_")[0] == kind: res[key]["cc_het"] = {h.split("_")[-1]: round(float(np.corrcoef(maps[key], maps[h])[0, 1]), 2) for h in hk if h != key}
json.dump(res, open(OUT, "w"), indent=1)
print(f"{DS} consensus NU {NU}: {res['nu_all']['fsc']}")
for key in sorted(res):
    r = res[key]
    if key == "nu_all" or not r.get("fsc"): continue
    cc = r.get("cc_het") or {}; b = max(cc, key=cc.get) if cc else ""
    print(f"{key:26s} {r['job']:6s} n={r['n']}  FSC {r['fsc']['masked']} A (unmasked {r['fsc']['unmasked']})  nbd1 {r['nbd1']}  " + (f"closest heteroref {b} cc {cc[b]:.2f} | " + " ".join(f"{h}:{c:.2f}" for h, c in cc.items()) if cc else ""))

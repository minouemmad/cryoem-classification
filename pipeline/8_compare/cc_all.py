"""Pairwise cc of (map - consensus) for EVERY own-pose NU map and consensus-pose reconstruction of $MAPS/<DS>_full (keys nu_*, from cs/collect.json), same definition as rb_collect:
64^3 Fourier crop, 8 A Gaussian low-pass, inside the dataset envelope, map scaled to the consensus before subtraction.  Writes <DS>_full/cs/cc_all.json {key: {key2: cc}}.
Usage: cc_all.py DS"""
import os, json, sys, numpy as np, mrcfile
DS = sys.argv[1]; B = os.environ.get("WORK", "/data/hCFTR/mae2183/cryoem-classification/results_cryodrgn/model_pipeline") + "/"; MAPS = os.environ.get("MAPS", B + "purify") + "/"; SD = os.environ.get("SETS_DIR", B + "od") + "/"; D = f"{MAPS}{DS}_full/cs/"
row = [l.split() for l in open(os.environ.get("DATASETS", B + "datasets.tsv")) if l.split() and l.split()[0] == DS][0]; ap64 = float(row[6]); env = np.load(row[4]).astype(bool)
def to64(v):
    n = v.shape[0]; F = np.fft.fftshift(np.fft.fftn(v)); c = n // 2; return np.real(np.fft.ifftn(np.fft.ifftshift(F[c - 32:c + 32, c - 32:c + 32, c - 32:c + 32]))).astype(np.float32) * (64 / n) ** 3
def lp64(v, res=8.0):
    f = np.fft.fftfreq(64, d=ap64); r = np.sqrt(sum(x ** 2 for x in np.meshgrid(f, f, f, indexing="ij"))); return np.real(np.fft.ifftn(np.fft.fftn(v) * np.exp(-2 * (r * res) ** 2))).astype(np.float32)
col = json.load(open(D + "collect.json")); c0 = lp64(to64(mrcfile.read(col["nu_all"]["map"]).astype(np.float32)))[env]; M = {}
for k, r in col.items():
    if k.startswith(("nu_", "recon_")) and k != "nu_all" and r.get("map"):
        x = lp64(to64(mrcfile.read(r["map"]).astype(np.float32)))[env]; M[k] = x * float(x @ c0) / float(x @ x) - c0
ks = sorted(M); C = np.corrcoef(np.array([M[k] for k in ks]))
json.dump({a: {b: round(float(C[i, j]), 3) for j, b in enumerate(ks)} for i, a in enumerate(ks)}, open(D + "cc_all.json", "w"), indent=0); print(DS, len(ks), "maps")

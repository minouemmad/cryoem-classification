"""(2026-11-08) Recon-tree group maps vs heterorefinement class maps (all ab initio + NU), as J4001 presentation_v8/"""
import glob, json, re, sys
import numpy as np, mrcfile
from numpy.fft import fftn, ifftn, fftshift, ifftshift, rfftn
from scipy.ndimage import gaussian_filter, binary_dilation
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score

S = json.load(open(sys.argv[1])); A = S["aligned"]
src = open("/data/hCFTR/mae2183/cryoem-classification/results_cryodrgn/J4001_gP25_WT/candidate_groups_epoch50/presentation_v6/nu_resolution.py").read()
exec(src[src.index("def fsc"):src.index("def keys")])
N, APIX0 = 120, 1.10666667
SIG = 10 / (2.355 * APIX0 * 2)


def resolution(pdir, job):
    its = sorted(int(m.group(1)) for f in glob.glob(f"{pdir}/{job}/{job}_*_volume_map_half_A.mrc") if (m := re.search(r"_(\d{3})_volume_map_half_A", f)))
    pre = f"{pdir}/{job}/{job}_{its[-1]:03d}"
    a = mrcfile.read(pre + "_volume_map_half_A.mrc").astype(np.float32); b = mrcfile.read(pre + "_volume_map_half_B.mrc").astype(np.float32)
    m = mrcfile.read(pre + "_volume_mask_fsc.mrc").astype(np.float32)
    with mrcfile.open(pre + "_volume_map_half_A.mrc", permissive=True) as h:
        apix = float(h.voxel_size.x)
    return float(res_at(fsc(a, b, m), 0.143, a.shape[0], apix))


def lo(v):
    F = fftshift(fftn(v)); c, h = v.shape[0] // 2, N // 2
    return gaussian_filter(np.real(ifftn(ifftshift(F[c - h:c + h, c - h:c + h, c - h:c + h]))), SIG)


G, C, K = list(S["groups"]), list(S["classes"]), list(S["consensus"])
allm = {**S["groups"], **S["classes"], **S["consensus"]}
rd = lambda n: mrcfile.read(f"{A}/{n}.mrc").astype(np.float64)
raw = {k: rd(k) for k in allm}
low = {k: lo(v) for k, v in raw.items()}
mc = np.mean([low[k] for k in G + C], 0)
mask = gaussian_filter(binary_dilation(mc > mc.mean() + 1.5 * mc.std(), iterations=3).astype(float), 1.5)
w = mask.ravel() / mask.sum()


def zpar(v):
    v = v.ravel(); mu = (w * v).sum(); sd = np.sqrt((w * (v - mu) ** 2).sum()); return mu, sd


Z, NZ = {}, {}
for k in allm:
    mu, sd = zpar(low[k]); Z[k] = (low[k].ravel() - mu) / sd
    d = (lo(rd(k + "_hA")) - lo(rd(k + "_hB"))).ravel() / sd
    NZ[k] = float((w * d * d).sum() / 4)


def wcc(a, b):
    a = a - (w * a).sum(); b = b - (w * b).sum()
    return float((w * a * b).sum() / np.sqrt((w * a * a).sum() * (w * b * b).sum()))


gm = np.mean([Z[k] for k in G], 0); cm = np.mean([Z[k] for k in C], 0)
mfull = gaussian_filter(np.mean([raw[k] for k in G + C], 0), 2.0)
mk = gaussian_filter(binary_dilation(mfull > mfull.mean() + 2.0 * mfull.std(), iterations=4).astype(float), 3.0)
n = mfull.shape[0]
F = {k: rfftn(v * mk) for k, v in raw.items()}
f = np.fft.fftfreq(n); fr = np.fft.rfftfreq(n)
shell = np.minimum((np.sqrt(f[:, None, None] ** 2 + f[None, :, None] ** 2 + fr[None, None, :] ** 2) * n).astype(int), n // 2)


def fsc05(a, b):
    num = np.bincount(shell.ravel(), (F[a] * np.conj(F[b])).real.ravel(), n // 2 + 1)
    da = np.bincount(shell.ravel(), (np.abs(F[a]) ** 2).ravel(), n // 2 + 1)
    db = np.bincount(shell.ravel(), (np.abs(F[b]) ** 2).ravel(), n // 2 + 1)
    return float(res_at(num / np.sqrt(da * db + 1e-30), 0.5, n, APIX0))


def sep(a, b):
    d = Z[a] - Z[b]; return float(np.sqrt((w * d * d).sum() / (NZ[a] + NZ[b])))


out = dict(maps={}, pairs={})
for k, (pdir, job) in allm.items():
    out["maps"][k] = dict(job=job, set="group" if k in G else "class" if k in C else "consensus", res_0143=resolution(pdir, job),
                          noise_var_z=NZ[k])
ordered = G + C + K
for i, a in enumerate(ordered):
    for b in ordered[i + 1:]:
        p = dict(cc10=wcc(Z[a], Z[b]), fsc05=fsc05(a, b), sep=sep(a, b))
        if a in G and b in C:
            p["dev"] = wcc(Z[a] - gm, Z[b] - cm)
        out["pairs"][f"{a}|{b}"] = p
lg, lc = np.load(S["labels"]["groups"]), np.load(S["labels"]["classes"])
keep = (lg >= 0) & (lc >= 0)
T = np.zeros((lg.max() + 1, lc.max() + 1), int); np.add.at(T, (lg[keep], lc[keep]), 1)
out["particles"] = dict(table=T.tolist(), groups=G, classes=C, ami=float(adjusted_mutual_info_score(lc[keep], lg[keep])),
                        ari=float(adjusted_rand_score(lc[keep], lg[keep])), n=int(keep.sum()))
json.dump(out, open(f"{S['out']}/compare.json", "w"), indent=1)
for k, v in out["maps"].items():
    print(f"{k:14s} {v['job']:6s} {v['res_0143']:.2f} A")
for k, v in out["pairs"].items():
    print(f"{k:28s}", {a: round(b, 3) for a, b in v.items()})
print("particles", T.tolist(), "AMI", round(out["particles"]["ami"], 4))

"""Route B inputs for any dataset: STAR of all particles + one STAR per class on a chosen stack (128 px, 256 px, or a 'readable' restack with .kept.npy),
and the consensus seed volume (fixed-pose back-projection of the 128 px stack, Fourier-padded to the stack's box).
Usage: prep.py DS TAG STACK BOX NAME LABELS.npy [NAME LABELS.npy ...]     (labels: 128-px stack index -> class, < 0 = not in any class)
Output: $MAPS/<DS><TAG>/seeds/{all.star, all_<BOX>.mrc, <NAME>_g<k>.star, seeds.json}"""
import glob, json, os, re, sys, numpy as np, mrcfile
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../lib"))
DS, TAG, STACK, BOX = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]); sets = list(zip(sys.argv[5::2], sys.argv[6::2]))
B = os.environ.get("WORK", "/data/hCFTR/mae2183/cryoem-classification/results_cryodrgn/model_pipeline") + "/"; MAPS = os.environ.get("MAPS", B + "purify") + "/"; SD = os.environ.get("SETS_DIR", B + "od") + "/"; O = f"{MAPS}{DS}{TAG}/seeds/"; os.makedirs(O, exist_ok=True)
row = [l.split() for l in open(os.environ.get("DATASETS", B + "datasets.tsv")) if l.split() and l.split()[0] == DS][0]; S128, POSES, CTF = row[1:4]; ap64 = float(row[6]); ps128 = ap64 / 2; psize = ps128 * 128 / BOX
kept = np.load(STACK + ".kept.npy") if os.path.exists(STACK + ".kept.npy") else None; okf = np.load(STACK + ".ok.npy") if os.path.exists(STACK + ".ok.npy") else None
# rows of every particle from a 2-class STAR set (covers the whole stack); image name = idx@path
src = sorted(glob.glob(f"{SD}{DS}/start_free_K2/cryosparc/*_g[01].star")); assert len(src) == 2, src
head, rows = [], {}
for g, f in enumerate(src):
    for l in open(f).read().splitlines():
        if "@" in l: rows[int(l.split("@")[0].split()[-1]) - 1] = l
        elif g == 0: head.append(l)
N = len(rows); print(DS, "particles", N, "stack", STACK, "box", BOX, "psize %.4f" % psize, flush=True)
def fix_head(t):   # optics rows: voltage psize cs amp group box dim name
    return re.sub(r"^(\d+\.\d+ )(\d+\.\d+)( \S+ \S+ \d+ )(\d+)( 2 \S+)[ \t]*$", lambda m: f"{m.group(1)}{psize:.6f}{m.group(3)}{BOX}{m.group(5)}", t, flags=re.M)
head = fix_head("\n".join(head)).rstrip("\n"); assert f" {BOX} 2 " in head, head[:600]
new = np.arange(N) if kept is None else np.full(N, -1)
if kept is not None:
    new[kept] = np.arange(len(kept))
    if okf is not None: new[kept[~okf]] = -1
def line(i): l = rows[i]; a = l.index("@"); b = l.index(" ", a); return f"{new[i] + 1:06d}@{STACK}" + l[b:]
def star(f, idx): idx = [i for i in idx if new[i] >= 0]; open(f, "w").write(head + "\n" + "\n".join(line(i) for i in idx) + "\n"); return len(idx)
out = json.load(open(O + "seeds.json")) if os.path.exists(O + "seeds.json") else {}; out["_meta"] = dict(ds=DS, stack=STACK, box=BOX, psize=psize, n=N)
if "all" not in out:
    from fastbp import FastBP
    bp = FastBP(S128, POSES, CTF); a, b = bp.halves(np.arange(N), seed=0); v = (a + b) / 2
    if BOX != 128:
        F = np.fft.fftshift(np.fft.fftn(v)); Pd = np.zeros((BOX,) * 3, np.complex64); c = BOX // 2; Pd[c - 64:c + 64, c - 64:c + 64, c - 64:c + 64] = F; v = np.fft.ifftn(np.fft.ifftshift(Pd)).real.astype(np.float32) * (BOX / 128) ** 3
    with mrcfile.new(O + f"all_{BOX}.mrc", overwrite=True) as h: h.set_data(v.astype(np.float32)); h.voxel_size = psize
    out["all"] = dict(vol=O + f"all_{BOX}.mrc", star=O + "all.star")
out["all"]["n"] = star(O + "all.star", range(N)); json.dump(out, open(O + "seeds.json", "w"), indent=1)
for nm, lf in sets:
    lab = np.load(lf).astype(int); assert len(lab) == N, (nm, len(lab), N); st, ns = [], []
    for k in range(lab.max() + 1): f = O + f"{nm}_g{k}.star"; ns.append(star(f, np.flatnonzero(lab == k))); st.append(f)
    out[nm] = dict(labels=lf, stars=st, n=ns); print(nm, ns, flush=True)
json.dump(out, open(O + "seeds.json", "w"), indent=1)

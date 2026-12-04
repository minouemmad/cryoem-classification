"""CryoBench Ribosembly (https://zenodo.org/records/12528292, unzipped) -> pipeline inputs: one stack in ground-truth order scaled to unit std,
poses, CTF and the true state of every particle (used for scoring only).   Usage: prepare.py CRYOBENCH/Ribosembly OUTDIR"""
import glob, os, pickle, shutil, sys
import numpy as np, mrcfile

src, out = sys.argv[1:3]; os.makedirs(out, exist_ok=True)
files = sorted(glob.glob(src + "/images/*.mrcs")); head = [np.fromfile(f, np.int32, count=24) for f in files]      # headers lack a machine stamp
n = [int(h[2]) for h in head]
stacks = [np.memmap(f, np.float32, "r", offset=1024 + int(h[23]), shape=(int(h[2]), 128, 128)) for f, h in zip(files, head)]
sample = np.concatenate([a[::200].ravel() for a in stacks]); mu, sd = float(sample.mean()), float(sample.std())
with mrcfile.new_mmap(out + "/particles.128.mrcs", shape=(sum(n), 128, 128), mrc_mode=2, overwrite=True) as o:
    i = 0
    for a in stacks:
        for j in range(0, len(a), 5000):
            b = (np.array(a[j:j + 5000]) - mu) / sd; o.data[i:i + len(b)] = b; i += len(b)
    o.voxel_size = 3.0
shutil.copy(src + "/combined_poses.pkl", out + "/poses.pkl"); shutil.copy(src + "/combined_ctfs.pkl", out + "/ctf.pkl")
gt = np.asarray(pickle.load(open(src + "/gt_latents.pkl", "rb"))).astype(int)
assert len(gt) == sum(n) and list(np.bincount(gt)) == n
np.save(out + "/gt_labels.npy", gt); print(len(gt), "particles,", len(files), "states")

"""Side-by-side test: the J4001clean inputs restricted to particles whose orientation agrees between two NU seeds (pose_stability.npz)"""
import os
import pickle

import mrcfile
import numpy as np

R = "/data/hCFTR/mae2183/cryoem-classification/results_cryodrgn"
src, out = f"{R}/J4001clean/inputs", f"{R}/J4001stable/inputs"
os.makedirs(out, exist_ok=True)
keep = np.flatnonzero(~np.load(f"{R}/J4001clean/nu_consensus/pose_stability.npz")["unstable"])
np.save(f"{out}/rows_in_J4001clean.npy", keep)
rot, trans = pickle.load(open(f"{src}/poses.pkl", "rb"))
pickle.dump((rot[keep], trans[keep]), open(f"{out}/poses.pkl", "wb"))
pickle.dump(pickle.load(open(f"{src}/ctf.pkl", "rb"))[keep], open(f"{out}/ctf.pkl", "wb"))
with mrcfile.mmap(f"{src}/particles.128.mrcs", permissive=True) as a:
    with mrcfile.new_mmap(f"{out}/particles.128.mrcs", shape=(len(keep), 128, 128), mrc_mode=2, overwrite=True) as b:
        b.voxel_size = a.voxel_size
        for i in range(0, len(keep), 5000):
            b.data[i:i + 5000] = a.data[keep[i:i + 5000]]
print("kept", len(keep), "of", len(rot))

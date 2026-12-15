"""Orientation stability from two NU refinements that differ only in random seed: per-particle angle between the two poses (after removing"""
import glob
import os
import sys

import numpy as np
from scipy.spatial.transform import Rotation as Rot


def key(path, idx):
    b = os.path.basename(path.decode())
    return (b.split("_", 1)[1] if "/imported/" in path.decode() else b), int(idx)


a = np.load(sys.argv[1])
b = np.load(sorted(glob.glob(f"{sys.argv[2]}/*_[0-9][0-9][0-9]_particles.cs"))[-1])
pos = {key(p, i): k for k, (p, i) in enumerate(zip(a["blob/path"], a["blob/idx"]))}
rows = np.array([pos[key(p, i)] for p, i in zip(b["blob/path"], b["blob/idx"])])
Ra = Rot.from_rotvec(a["alignments3D/pose"][rows]).as_matrix()
Rb = Rot.from_rotvec(b["alignments3D/pose"]).as_matrix()


def angle(G, rel):
    return np.degrees(np.arccos(np.clip((np.einsum("ij,nij->n", G, rel) - 1) / 2, -1, 1)))


best = None
for rel in (np.swapaxes(Ra, 1, 2) @ Rb, Rb @ np.swapaxes(Ra, 1, 2)):
    G = np.eye(3)
    for _ in range(8):
        u, _, vt = np.linalg.svd(rel[angle(G, rel) < 20].sum(0))
        G = u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt
    d = angle(G, rel)
    if best is None or np.median(d) < np.median(best):
        best = d
out = np.full(len(a), np.nan)
out[rows] = best
np.savez(sys.argv[3], angle_deg=out, unstable=~(out <= 20))
print("particles", len(a), "compared", len(rows), "median %.1f deg" % np.median(best),
      " ".join(">%d deg %.3f" % (t, np.mean(best > t)) for t in (5, 10, 20, 90)))

"""(2026-11-08) One STAR per recon-tree leaf (same layout as write_star.py, no poses) for cryoSPARC ab initio + NU"""
import os, sys, subprocess
from pathlib import Path
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from datasets import R
name, tree, tag = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
N = Path(R) / name / "nu_consensus"
full = (N / f"{name}_particles.star").read_text().split("\n")
hdr_end = next(i for i, l in enumerate(full) if l.startswith("_rlnOpticsGroup #7")) + 1
rows = [l for l in full[hdr_end:] if l.strip()]
leaves = np.load(tree / "leaves.npy")
assert len(rows) == len(leaves), (len(rows), len(leaves))
(tree / "cryosparc").mkdir(exist_ok=True)
for k in range(leaves.max() + 1):
    out = tree / "cryosparc" / f"{tag}_leaf{k}.star"
    out.write_text("\n".join(full[:hdr_end] + [r for r, l in zip(rows, leaves) if l == k]) + "\n\n")
    print(out, int((leaves == k).sum()))

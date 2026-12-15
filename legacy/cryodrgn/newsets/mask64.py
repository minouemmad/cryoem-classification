"""64 px feature mask from the decoded centres (J399 recon_tree recipe = candidate_groups.py analyze): mean |decoded volume|,"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/data/hCFTR/mae2183/cryoem-classification/scripts/cryodrgn")
from candidate_groups import read_volume
from cryodrgn.masking import cosine_dilation_mask
from cryodrgn.mrcfile import write_mrc

d, out = Path(sys.argv[1]), sys.argv[2]
m = json.load(open(d / "sample.json"))
box, apix = m["box"], m["apix"]
env = np.zeros((box,) * 3)
for i in range(m["samples"]):
    env += np.abs(read_volume(d / "volumes" / f"vol_{i + 1:03d}.mrc", box, apix))
env /= m["samples"]
mask = cosine_dilation_mask(env, threshold=float(np.quantile(env, 0.90)), dilation=6, edge_dist=6, apix=apix).astype(np.float32)
write_mrc(out, mask, Apix=apix, is_vol=True)
print("mask voxels", int((mask > 0.5).sum()))

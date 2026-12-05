"""Where each class of one run sits on the model's main coordinate (mean over its particles, standardised).
Writes purify/<DS>_full/cs/trajectory.json, which orders the classes in the README figures.
Usage: trajectory.py DS [RUN=start_free] [K=8]"""
import json, os, sys
import numpy as np

ds, run, K = sys.argv[1], (sys.argv[2:] or ["start_free"])[0], int((sys.argv[3:] or [8])[0])
W = os.environ.get("WORK", "/data/hCFTR/mae2183/cryoem-classification/results_cryodrgn/model_pipeline"); P = f"{W}/purify/{ds}_full/"
s = np.load(f"{W}/pipe/{ds}/{run}/iter2/S_final.npy")[:, 0]; s = (s - s.mean()) / s.std()
lab = np.load(f"{W}/od/{ds}/{run}_K{K}/labels.npy")
out = {"rpc": [float(s[lab == k].mean()) for k in range(K)]}
json.dump(out, open(P + "cs/trajectory.json", "w"), indent=1); print(ds, out)

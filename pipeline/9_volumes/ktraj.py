"""Continuum view: particles ordered along the run's main coordinate (iter2 S_final column 0) and cut into NB equal-population bins -> labels for an
ordered series of own-pose NU maps (a trajectory).  Label-free.
Usage: ktraj.py DS RUN [NB]   -> $SETS_DIR/<DS>/<RUN>_traj/labels.npy (stack order, bin 0 = lowest coordinate) + set.json"""
import json, os, sys, numpy as np
DS, RUN = sys.argv[1], sys.argv[2]; NB = int(sys.argv[3]) if len(sys.argv) > 3 else 8
B = os.environ.get("WORK", "/data/hCFTR/mae2183/cryoem-classification/results_cryodrgn/model_pipeline") + "/"; MAPS = os.environ.get("MAPS", B + "purify") + "/"; SD = os.environ.get("SETS_DIR", B + "od") + "/"; s = np.load(f"{B}pipe/{DS}/{RUN}/iter2/S_final.npy")[:, 0].astype(np.float64)
lab = np.minimum((np.argsort(np.argsort(s)) * NB) // len(s), NB - 1).astype(np.int16); O = f"{SD}{DS}/{RUN}_traj/"; os.makedirs(O, exist_ok=True); np.save(O + "labels.npy", lab)
edges = [float(np.quantile(s, q)) for q in np.linspace(0, 1, NB + 1)]
json.dump(dict(ds=DS, run=RUN, nb=NB, sizes=np.bincount(lab, minlength=NB).tolist(), edges=edges), open(O + "set.json", "w"), indent=1)
print(DS, RUN, "traj", np.bincount(lab, minlength=NB).tolist())

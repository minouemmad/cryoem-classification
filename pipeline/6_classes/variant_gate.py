"""Signal gate for new RPC main-coordinate variants (criteria fixed BEFORE results were seen).
Per dataset a variant PASSES if: K_rep >= 3 (classes reproducible across an independent seed, repro.py) AND keep_rounds >= 2 AND ARI vs RPC (start_free) K=4 labels < 0.8 (not a duplicate).
A variant is FRUITFUL if it passes on >= 3 of 4 datasets AND on more datasets than the random-axis control (randdir).  Existing variants (free, vq, diffmap, mlp) listed for reference.
Writes $SETS_DIR/variant_gate.json.  Usage: variant_gate.py"""
import json, os, numpy as np
from sklearn.metrics import adjusted_rand_score
B = os.environ.get("WORK", "/data/hCFTR/mae2183/cryoem-classification/results_cryodrgn/model_pipeline") + "/"; MAPS = os.environ.get("MAPS", B + "purify") + "/"; SD = os.environ.get("SETS_DIR", B + "od") + "/"; DSS = ["J4001", "J4624", "J2708", "J399"]
NEW = ["ica", "gmm", "umap", "randdir"]; OLD = ["free", "vq", "diffmap", "mlp"]
def labs(ds, run, K=4):
    d = B + f"pipe/{ds}/{run}/mc/"
    if not os.path.exists(d + "MP_model_labels.npz"): return None
    return np.load(d + "MP_model_labels.npz")[f"K{K}"][np.load(d + "MP_model_cells.npz")["cell"]]
out = {"criteria": "pass = K_rep>=3 & keep_rounds>=2 & ARI(K4 vs RPC)<0.8; fruitful = pass on >=3/4 datasets and more than randdir", "rows": {}}
for m in OLD + NEW:
    for ds in DSS:
        f = SD + f"repro_{ds}_start_{m}.json"; r = json.load(open(f)) if os.path.exists(f) else None
        a, b = labs(ds, f"start_{m}"), labs(ds, "start_free"); ari = float(adjusted_rand_score(a, b)) if a is not None and b is not None else None
        row = dict(K_rep=r and r["K_rep"], K_distinct=r and r["K_distinct"], keep_rounds=r and r["keep_rounds"], ari_vs_rpc_K4=None if ari is None else round(ari, 3))
        row["pass"] = bool(r and r["K_rep"] >= 3 and r["keep_rounds"] >= 2 and ari is not None and (m == "free" or ari < 0.8))
        out["rows"][f"{m}/{ds}"] = row
npass = {m: sum(out["rows"][f"{m}/{d}"]["pass"] for d in DSS) for m in OLD + NEW}
out["n_pass"] = npass; out["fruitful"] = [m for m in ["ica", "gmm", "umap"] if npass[m] >= 3 and npass[m] > npass["randdir"]]
json.dump(out, open(SD + "variant_gate.json", "w"), indent=1)
for m in OLD + NEW: print(f"{m:8s} pass {npass[m]}/4  " + "  ".join(f"{d}: Krep {out['rows'][f'{m}/{d}']['K_rep']} rounds {out['rows'][f'{m}/{d}']['keep_rounds']} ARI {out['rows'][f'{m}/{d}']['ari_vs_rpc_K4']}" for d in DSS))
print("FRUITFUL:", " ".join(out["fruitful"]) or "none")

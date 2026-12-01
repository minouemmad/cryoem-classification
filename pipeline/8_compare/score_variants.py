"""Score every start variant against the heteroref classes (comparison only) and its own seed replicate.
For each dataset, method and K = 2..8 (own-pose NU class maps nu_<m>_K<K>_g<i> in $MAPS/<DS>_full/cs/collect.json; cc from cc_all.py):
  V_cov  = sum_h f_h max_c cc(c,h)    every heteroref state found (weighted by heteroref class size f_h)
  V_prec = sum_c q_c max_h cc(c,h)    every class map heteroref-like (weighted by class size q_c)
  S      = sum_h min(p_h, f_h)        size agreement on the heteroref partition; p_h = summed size of the classes whose closest map is h
  S_rev  = sum_c min(r_c, q_c)        the same on our partition (heteroref classes assigned to their closest class); (S + S_rev) / 2 penalises over-splitting
  R      = ARI of particle labels, start_<m> vs start_<m>_s1
variant_table.json: per method, means over datasets of [(V_cov + V_prec) / 2, S, R] over K = 2..8 ("all") and at the
chosen K = elbow of start_ica in every dataset ("elbow"), so all methods are compared at the same K.
Usage: score_variants.py  -> $MAPS/variant_scores.json, $MAPS/variant_table.json"""
import json, os, numpy as np
from sklearn.metrics import adjusted_rand_score as ari
WORK = os.environ["WORK"]; MAPS = os.environ.get("MAPS", WORK + "/purify")
HET = json.load(open(os.path.join(os.path.dirname(__file__), "../../config/heteroref_names.json")))
METH = ["free", "vq", "diffmap", "mlp", "ica", "gmm", "umap"]


def labels(ds, run, K):
    p = f"{WORK}/pipe/{ds}/{run}/mc/"; z = np.load(p + "MP_model_labels.npz")
    return z[f"K{K}"][np.load(p + "MP_model_cells.npz")["cell"]] if f"K{K}" in z.files else None


out = {}
for ds, hn in HET.items():
    col = json.load(open(f"{MAPS}/{ds}_full/cs/collect.json")); cc = json.load(open(f"{MAPS}/{ds}_full/cs/cc_all.json"))
    hk = [f"nu_hetero_g{g}" for g in range(len(hn))]; fh = np.array([col[k]["n"] for k in hk], float); fh /= fh.sum()
    out[ds] = dict(hetero=dict(names=hn, n=[col[k]["n"] for k in hk], res=[col[k]["fsc"]["masked"] for k in hk]), rows={})
    for m in METH:
        for K in range(2, 9):
            ck = [f"nu_{m}_K{K}_g{i}" for i in range(K)]
            if not all(k in col and k in cc for k in ck): continue
            n = [col[k]["n"] for k in ck]; q = np.array(n, float) / sum(n); C = np.array([[cc[c][h] for h in hk] for c in ck]); a = C.argmax(1)
            p = np.array([q[a == h].sum() for h in range(len(hk))]); r_ = np.array([fh[C.argmax(0) == c].sum() for c in range(K)]); l0, l1 = labels(ds, f"start_{m}", K), labels(ds, f"start_{m}_s1", K)
            out[ds]["rows"][f"{m}_K{K}"] = r = dict(m=m, K=K, n=n, res=[col[k]["fsc"]["masked"] for k in ck], C=C.round(3).tolist(), match=a.tolist(), p=p.round(3).tolist(),
                                                     V_cov=round(float(fh @ C.max(0)), 3), V_prec=round(float(q @ C.max(1)), 3), S=round(float(np.minimum(p, fh).sum()), 3), S_rev=round(float(np.minimum(r_, q).sum()), 3),
                                                     R=None if l0 is None or l1 is None else round(ari(l0, l1), 3))
            print(ds, m, K, r["V_cov"], r["V_prec"], r["S"], r["R"])
json.dump(out, open(f"{MAPS}/variant_scores.json", "w"), indent=0)
KSEL = {ds: json.load(open(f"{WORK}/pipe/{ds}/start_ica/mc/MP.json"))["model"]["elbow"] for ds in out}
vsr = lambda r: [(r["V_cov"] + r["V_prec"]) / 2, r["S"], r["R"]]
tab = {m: dict(all=np.mean([vsr(r) for ds in out for r in out[ds]["rows"].values() if r["m"] == m and r["R"] is not None], 0).round(3).tolist(),
               elbow=np.mean([vsr(out[ds]["rows"][f"{m}_K{K}"]) for ds, K in KSEL.items()], 0).round(3).tolist()) for m in METH}
json.dump(tab, open(f"{MAPS}/variant_table.json", "w"), indent=0)
for m, t in sorted(tab.items(), key=lambda x: -sum(x[1]["elbow"])): print(f"{m:8s} K2-8 {t['all']}  chosen K {t['elbow']}")

"""Label-free K rules for every variant and seed (no heteroref input), collected for comparison"""
import json, os, sys
WORK = os.environ["WORK"]; MAPS = os.environ.get("MAPS", WORK + "/purify"); SD = os.environ.get("SETS_DIR", WORK + "/od")
METH = ["free", "vq", "diffmap", "mlp", "ica", "gmm", "umap"]; RULES = {"elbow": "elbow", "offblend": "offblend_halving", "cvmin": "cv_min"}
gate = json.load(open(f"{SD}/variant_gate.json"))["rows"] if os.path.exists(f"{SD}/variant_gate.json") else {}
mp = lambda ds, run: json.load(open(f"{WORK}/pipe/{ds}/{run}/mc/MP.json"))["model"] if os.path.exists(f"{WORK}/pipe/{ds}/{run}/mc/MP.json") else None
out = {}
for ds in sys.argv[1:]:
    for m in METH:
        s0, s1 = mp(ds, f"start_{m}"), mp(ds, f"start_{m}_s1")
        if not s0: continue
        r = out[f"{ds}/{m}"] = {k: s0[v] for k, v in RULES.items()} | {k + "_s1": s1[v] for k, v in RULES.items() if s1} | dict(within=s0["within"])
        r.update({k: gate.get(f"{m}/{ds}", {}).get(k) for k in ("K_rep", "keep_rounds")})
        print(ds, m, "  ".join(f"{k} {r[k]}/{r.get(k + '_s1')}" for k in RULES), "K_rep", r["K_rep"])
    pf = f"{MAPS}/{ds}_full/phys/domfit.json"
    if os.path.exists(pf):
        d = json.load(open(pf)); out[f"{ds}/phys"] = {k: dict(calB=v[str(round(d["ktg_B"], 3))], g1=v[str(d["ktg_gamma1"])]) for k, v in d["count"].items()}
for k in RULES:
    pairs = [(v[k], v[k + "_s1"]) for v in out.values() if k + "_s1" in v]
    print(f"{k}: same K on both seeds in {sum(a == b for a, b in pairs)}/{len(pairs)} runs")
os.makedirs(f"{WORK}/select", exist_ok=True); json.dump(out, open(f"{WORK}/select/krules.json", "w"), indent=0)

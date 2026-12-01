"""PDB model fitted into each consensus map (placement from 1_envelope/fit_pdb.py), domains coloured, long axis vertical.
  python pdbfit_render.py prep           -> $OUT/<DS>_fit.pdb, <DS>_cons64.mrc, place.json
  chimerax --nogui --offscreen --script pdbfit_render.py   -> $OUT/<DS>_fit.png (model + map), <DS>_model.png"""
import json, os, re, sys
import numpy as np
WORK = os.environ.get("WORK", ""); O = os.environ.get("OUT", "/tmp/fit") + "/"; PDB = os.path.join(os.path.dirname(os.path.abspath(sys.argv[0])), "../../reference/pdb/")
MODEL = {"vshape": PDB + "D1557_fitT.pdb", "6msm": PDB + "6msm_protein.pdb"}
DOM = [("1-380", "#4C78A8"), ("381-645", "#F58518"), ("646-839", "#9D9D9D"), ("840-1172", "#54A24B"), ("1173-1480", "#E45756")]

if sys.argv[-1] == "prep":
    import mrcfile
    os.makedirs(O, exist_ok=True); place = {}
    for DS in ["J4001", "J4624", "J2708", "J399"]:
        E = f"{WORK}/env/{DS}/"; A = float(open(E + "apix.txt").read())
        fits = re.findall(r"MODEL (\S+) HAND (\d) CORR (\[.*?\]) POS (\[\[.*?\]\]) MPOS", open(E + "fit_out.txt").read())
        model, hand, corr, T = max(((m, int(h), json.loads(c)[0], np.array(json.loads(p))) for m, h, c, p in fits), key=lambda x: x[2])
        L = [l for l in open(MODEL[model]) if l.startswith("ATOM")]; ch = {l[21] for l in L}; L = [l for l in L if l[21] == "A"] if "A" in ch and len(ch) > 1 else L
        xyz = np.array([[float(l[30:38]), float(l[38:46]), float(l[46:54])] for l in L]) @ T[:, :3].T + T[:, 3]
        if hand: xyz[:, 2] = 63 * A - xyz[:, 2]
        res = np.array([int(l[22:26]) for l in L]); cen = xyz.mean(0); ax = np.linalg.svd(xyz - cen)[2]
        up = ax[0] * -np.sign((xyz[((res >= 381) & (res <= 645)) | (res >= 1173)].mean(0) - cen) @ ax[0])   # NBDs down
        r2 = ax[1] - up * (ax[1] @ up); r2 /= np.linalg.norm(r2)
        with open(f"{O}{DS}_fit.pdb", "w") as f: f.writelines(f"{l[:30]}{p[0]:8.3f}{p[1]:8.3f}{p[2]:8.3f}{l[54:]}" for l, p in zip(L, xyz))
        with mrcfile.new(f"{O}{DS}_cons64.mrc", overwrite=True) as m: m.set_data(np.load(E + "consensus64.npy").astype(np.float32)); m.voxel_size = A
        place[DS] = dict(rot=[r2.tolist(), up.tolist(), np.cross(r2, up).tolist()], cen=cen.tolist()); print(DS, model, hand, corr)
    json.dump(place, open(O + "place.json", "w"))
else:
    from chimerax.core.commands import run
    from chimerax.geometry import Place
    for c in ("set bgColor white", "lighting soft", "graphics silhouettes true width 1.5"): run(session, c)
    for DS, p in json.load(open(O + "place.json")).items():
        rot, cen = np.array(p["rot"]), np.array(p["cen"]); pl = Place(matrix=[[*rot[i], -(rot[i] @ cen)] for i in range(3)])
        m = run(session, f"open {O}{DS}_fit.pdb")[0]; m.position = pl; run(session, f"hide #{m.id_string} atoms; show #{m.id_string} cartoons")
        for r, c in DOM: run(session, f"color #{m.id_string}:{r} {c} target c")
        v = run(session, f"open {O}{DS}_cons64.mrc")[0]; run(session, f"volume #{v.id_string} originIndex 0,0,0"); v.position = pl
        run(session, f"volume #{v.id_string} style surface sdLevel 3.0 color #B8BEC6 transparency 0.65")
        run(session, "view matrix camera 1,0,0,0,0,1,0,0,0,0,1,400; view; zoom 0.95")
        run(session, f"save {O}{DS}_fit.png width 700 height 900 supersample 3 transparentBackground true")
        run(session, f"volume #{v.id_string} hide; save {O}{DS}_model.png width 700 height 900 supersample 3 transparentBackground true")
        run(session, f"close #{m.id_string},{v.id_string}")

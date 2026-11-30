"""ChimeraX (2026-11-27): renders of the class maps of one dataset.  env D = $MAPS/<DS><TAG>/render (from render_prep.py).  All maps share the consensus-pose
frame, so one camera serves the whole dataset: long axis of the consensus vertical, two side views 90 degrees apart.  Surface at a fixed enclosed volume (env VOL, A^3),
coloured by (class - consensus): blue = less density, red = more.  -> D/<key>_v1.png, <key>_v2.png, consensus_v1/2.png"""
import json, os
import numpy as np
from chimerax.core.commands import run
from chimerax.geometry import Place
L = os.environ["D"].rstrip("/") + "/"; R = json.load(open(L + "render.json")); VOL = float(os.environ.get("VOL", "150000")); x = 2.5 * R["diff_sd"]
up = np.array(R["up"]); right = np.array(R["right"]); right = right - up * (right @ up); right /= np.linalg.norm(right); out = np.cross(right, up); cen = np.array(R["center"])
rot = np.array([right, up, out]); P = Place(axes=rot.T.tolist()).inverse() if False else Place(matrix=[[*rot[0], -(rot[0] @ cen)], [*rot[1], -(rot[1] @ cen)], [*rot[2], -(rot[2] @ cen)]])
run(session, "set bgColor white"); run(session, "lighting full multiShadow 256"); run(session, "graphics silhouettes true width 1.2")
ref = run(session, f"open {L}consensus.mrc")[0]; ref.position = P
run(session, f"volume #{ref.id_string} step 1 style surface"); run(session, f"volume #{ref.id_string} encloseVolume {VOL}"); run(session, "view"); run(session, "zoom 0.95")
def shots(m, name):
    run(session, f"save {L}{name}_v1.png width 700 height 700 supersample 3 transparentBackground true"); run(session, "turn y 90")
    run(session, f"save {L}{name}_v2.png width 700 height 700 supersample 3 transparentBackground true"); run(session, "turn y -90")
run(session, f"volume #{ref.id_string} color #B8BEC6"); run(session, f"surface dust #{ref.id_string} size 8"); shots(ref, "consensus"); run(session, f"volume #{ref.id_string} hide")
for n in R["names"]:
    if os.path.exists(f"{L}{n}_v2.png") and os.path.getmtime(f"{L}{n}_v2.png") > os.path.getmtime(f"{L}{n}.mrc"): continue
    m = run(session, f"open {L}{n}.mrc")[0]; m.position = P; d = run(session, f"open {L}{n}_diff.mrc")[0]; d.position = P; run(session, f"volume #{d.id_string} hide")
    run(session, f"volume #{m.id_string} step 1 style surface"); run(session, f"volume #{m.id_string} encloseVolume {VOL}"); run(session, f"surface dust #{m.id_string} size 8")
    run(session, f"color sample #{m.id_string} map #{d.id_string} palette {-x},#2C6FB7:0,#ECEDEE:{x},#C8382B"); shots(m, n); print("RENDER", n, flush=True); run(session, f"close #{m.id_string},{d.id_string}")

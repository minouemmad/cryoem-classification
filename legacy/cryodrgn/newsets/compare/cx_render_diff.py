"""ChimeraX (2026-11-08): difference density over the consensus, deck camera (presentation_v7 maskedT/class_P8 view)"""
import os
from chimerax.core.commands import run
L = os.environ["D"]; V7 = "/data/hCFTR/mae2183/cryoem-classification/results_cryodrgn/J4001_gP25_WT/candidate_groups_epoch50/presentation_v7"
lev = float(os.environ.get("LEVEL", "4"))
run(session, "set bgColor white"); run(session, "lighting full multiShadow 512"); run(session, "graphics silhouettes true width 1.2")
ref = run(session, f"open {V7}/maskedT/class_P8.mrc")[0]
run(session, f"volume #{ref.id_string} step 1"); run(session, f"volume #{ref.id_string} fastEncloseVolume 35000")
run(session, "view orient"); run(session, f"view #{ref.id_string}")
run(session, f"turn x 90 center #{ref.id_string}"); run(session, f"turn y 90 center #{ref.id_string}")
run(session, "zoom 0.8"); run(session, f"volume #{ref.id_string} hide")
c = run(session, f"open {L}/maskedT/{os.environ['CONS']}.mrc")[0]
run(session, f"volume #{c.id_string} step 1"); run(session, f"volume #{c.id_string} fastEncloseVolume 35000")
run(session, f"surface dust #{c.id_string} size 6"); run(session, f"volume #{c.id_string} color #BFC3C8 transparency 0.7")
os.makedirs(f"{L}/renders", exist_ok=True)
for n in os.environ["NAMES"].split():
    d = run(session, f"open {L}/diff/{n}.mrc")[0]
    run(session, f"volume #{d.id_string} step 1 level {lev} color #C8382B")
    dn = run(session, f"volume scale #{d.id_string} factor -1")
    run(session, f"volume #{dn.id_string} step 1 level {lev} color #2C6FB7")
    run(session, f"volume #{d.id_string} show")
    run(session, f"surface dust #{d.id_string},{dn.id_string} size 6")
    run(session, f"save {L}/renders/diff_{n}.png width 700 height 700 supersample 3 transparentBackground true")
    print("RENDER", n, flush=True)
    run(session, f"close #{d.id_string},{dn.id_string}")

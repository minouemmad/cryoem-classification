"""ChimeraX: one view for all maps in env D; each class map is contoured to the enclosed volume of the true map of the same state."""
import os
import numpy as np
from chimerax.core.commands import run

D = os.environ["D"]
read = lambda f: np.fromfile(f, np.float32, offset=1024 + int(np.fromfile(f, np.int32, 24)[23]))
T = [read(f"{D}truth_{s}.mrc") for s in range(16)]
level = float(np.sort(np.mean(T, 0))[-9000]); voxels = [int((t > level).sum()) for t in T]
run(session, "set bgColor white"); run(session, "lighting soft"); run(session, "graphics silhouettes true width 1.2")
ref = run(session, f"open {D}truth_{int(np.argmax(voxels))}.mrc")[0]
run(session, f"volume #{ref.id_string} style surface step 1 level {level}"); run(session, "view"); run(session, "zoom 0.95")
run(session, f"volume #{ref.id_string} hide")
for kind, colour in (("truth", "#B8BEC6"), ("rpc", "#2A9D8F")):
    for s in range(16):
        f = f"{D}{kind}_{s}.mrc"; m = run(session, f"open {f}")[0]; m.position = ref.position
        run(session, f"volume #{m.id_string} style surface step 1 level {float(np.sort(read(f))[-voxels[s]])} color {colour}")
        run(session, f"surface dust #{m.id_string} size 10")
        run(session, f"save {D}{kind}_{s}.png width 500 height 500 supersample 3 transparentBackground true"); run(session, f"close #{m.id_string}")

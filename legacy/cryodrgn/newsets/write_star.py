"""NAME_particles.cs -> NAME_particles.star (RELION 3.1 layout of scripts/cryodrgn/cs2star.py, no poses: the homogeneous"""
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from datasets import R

name = sys.argv[1]
N = Path(R) / name / "nu_consensus"
cs = np.load(N / f"{name}_particles.cs")
keys = list(zip([os.path.basename(p.decode()) for p in cs["blob/path"]], cs["blob/idx"].tolist()))
assert len(set(keys)) == len(keys), "(stack basename, idx) not unique"
grp = cs["ctf/exp_group_id"].astype(int)
ug = np.unique(grp)
gmap = {g: i + 1 for i, g in enumerate(ug)}
c0 = cs[0]
with open(N / f"{name}_particles.star", "w") as f:
    f.write("\ndata_optics\n\nloop_\n")
    for i, k in enumerate(["rlnVoltage", "rlnImagePixelSize", "rlnSphericalAberration", "rlnAmplitudeContrast",
                           "rlnOpticsGroup", "rlnImageSize", "rlnImageDimensionality", "rlnOpticsGroupName"]):
        f.write(f"_{k} #{i + 1} \n")
    for g in ug:
        r = cs[grp == g][0]
        f.write(f"{r['ctf/accel_kv']:.6f} {r['blob/psize_A']:.6f} {r['ctf/cs_mm']:.6f} {r['ctf/amp_contrast']:.6f} "
                f"{gmap[g]} {r['blob/shape'][0]} 2 opticsGroup{gmap[g]}\n")
    f.write("\n\ndata_particles\n\nloop_\n")
    for i, k in enumerate(["rlnImageName", "rlnDefocusU", "rlnDefocusV", "rlnDefocusAngle", "rlnPhaseShift",
                           "rlnCtfBfactor", "rlnOpticsGroup"]):
        f.write(f"_{k} #{i + 1} \n")
    for c, g in zip(cs, grp):
        f.write(f"{c['blob/idx'] + 1:06d}@{c['blob/path'].decode()} {c['ctf/df1_A']:.6f} {c['ctf/df2_A']:.6f} "
                f"{np.degrees(c['ctf/df_angle_rad']):.6f} {np.degrees(c['ctf/phase_shift_rad']):.6f} {c['ctf/bfactor']:.6f} "
                f"{gmap[g]}\n")
    f.write("\n")
print(name, len(cs), "particles,", len(ug), "optics groups ->", N / f"{name}_particles.star")

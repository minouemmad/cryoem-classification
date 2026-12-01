"""Class averages of a cryoSPARC 2D classification job and the particle count per class.
Usage: cls2d.py JOBDIR OUT.npz"""
import sys, glob, numpy as np
J, out = sys.argv[1].rstrip("/"), sys.argv[2]
mrc = sorted(glob.glob(J + "/*_class_averages.mrc"))[-1]
h = np.fromfile(mrc, np.int32, 256); nx, ny, nz, nsym = h[0], h[1], h[2], h[23]
img = np.fromfile(mrc, np.float32, offset=1024 + nsym).reshape(nz, ny, nx); psize = float(np.fromfile(mrc, np.float32, 256)[10]) / nx
cls = np.load(mrc.replace("_class_averages.mrc", "_particles.cs"), mmap_mode="r")["alignments2D/class"]
cnt = np.bincount(cls, minlength=nz)[:nz]
np.savez_compressed(out, img=img, n=cnt, psize=psize, src=mrc); print(mrc, img.shape, psize, cnt.sum())

"""(2026-11-08) 10 A difference maps between aligned NU maps, in noise units, for rendering over the consensus"""
import os, sys, json
import numpy as np, mrcfile
from numpy.fft import fftn, ifftn, fftshift, ifftshift
from scipy.ndimage import gaussian_filter, binary_dilation, zoom
A = sys.argv[1]; na, nb = sys.argv[2].split(","); pairs = [p.split(",") for p in sys.argv[3:]]
O = os.path.join(os.path.dirname(A), "diff"); os.makedirs(O, exist_ok=True)
names = sorted({na, nb} | {x for p in pairs for x in p})
with mrcfile.open(f"{A}/{names[0]}.mrc") as m:
    apix = float(m.voxel_size.x); n0 = m.data.shape[0]
N = 120; SIG = 10 / (2.355 * apix * 2)
def lo(v):
    F = fftshift(fftn(v)); c, h = v.shape[0] // 2, N // 2
    return zoom(gaussian_filter(np.real(ifftn(ifftshift(F[c - h:c + h, c - h:c + h, c - h:c + h]))), SIG), n0 / N, order=1)
L = {k: lo(mrcfile.read(f"{A}/{k}.mrc").astype(np.float64)) for k in names}
mc = np.mean(list(L.values()), 0)
env = gaussian_filter(binary_dilation(mc > mc.mean() + 1.5 * mc.std(), iterations=3).astype(float), 1.5); s = env > 0.5
Z = {k: (v - v[s].mean()) / v[s].std() * env for k, v in L.items()}
sd = float((Z[nb] - Z[na])[s].std())
def save(a, n):
    with mrcfile.new(f"{O}/{n}.mrc", overwrite=True) as o: o.set_data(a[::-1].astype(np.float32)); o.voxel_size = apix
for a, b in pairs + [[na, nb]]:
    d = (Z[b] - Z[a]) / sd; save(d, f"{b}_minus_{a}")
    print(f"{b}-{a}: max |diff| {np.abs(d[s]).max():.1f} noise sd, voxels > 4 sd: {(np.abs(d[s]) > 4).sum()}")
json.dump(dict(noise_sd_z=sd, noise=[na, nb]), open(f"{O}/diff.json", "w"))

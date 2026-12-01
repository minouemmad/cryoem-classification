"""Pose-based 2D averages, for display when the original 2D jobs are unreadable: cluster the consensus viewing directions,
then for the most populated directions undo each particle's shift and in-plane angle, phase-flip with its CTF and average.
Usage: avg2d.py STACK POSES CTF OUT.npz [NCLS=40] [NPER=800]"""
import sys, pickle, numpy as np, mrcfile, torch
from scipy.ndimage import rotate, shift
from sklearn.cluster import KMeans
from cryodrgn import ctf as C
stk, pp, cp, out = sys.argv[1:5]; NC = int(sys.argv[5]) if len(sys.argv) > 5 else 40; NP = int(sys.argv[6]) if len(sys.argv) > 6 else 800
X = mrcfile.mmap(stk, "r").data; D = X.shape[-1]; R, T = pickle.load(open(pp, "rb")); ctf = np.asarray(pickle.load(open(cp, "rb")), np.float32)
apix = float(ctf[0, 1]) * ctf[0, 0] / D; rng = np.random.default_rng(0)
f = np.fft.fftshift(np.fft.fftfreq(D, d=apix)); fx, fy = np.meshgrid(f, f); freqs = torch.tensor(np.stack([fx.ravel(), fy.ravel()], 1), dtype=torch.float32)


def avg(idx, ref):
    acc = np.zeros((D, D))
    for i in idx:
        Rr = R[i] @ ref.T; psi = np.degrees(np.arctan2(Rr[1, 0], Rr[0, 0]))
        sgn = np.sign(C.compute_ctf(freqs, *[torch.tensor(x) for x in ctf[i, 2:]]).numpy().reshape(D, D))
        im = np.real(np.fft.ifft2(np.fft.ifftshift(np.fft.fftshift(np.fft.fft2(X[i].astype(np.float64))) * sgn)))
        acc += rotate(shift(im, (-T[i, 1] * D, -T[i, 0] * D), order=1), psi, reshape=False, order=1)
    return acc / len(idx)


V = R[:, 2, :]; km = KMeans(NC, n_init=3, random_state=0).fit(V[rng.choice(len(V), min(60000, len(V)), replace=False)])
lab = km.predict(V); cnt = np.bincount(lab, minlength=NC); imgs = []
for k in np.argsort(-cnt)[:12]:
    sel = rng.choice(np.flatnonzero(lab == k), min(NP, cnt[k]), replace=False)
    imgs.append(avg(sel, R[sel[np.argmin(np.linalg.norm(V[sel] - km.cluster_centers_[k], axis=1))]]))
np.savez_compressed(out, img=np.array(imgs, np.float32), n=np.sort(cnt)[::-1][:12], psize=apix, src=stk)

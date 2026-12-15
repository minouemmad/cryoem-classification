#!/usr/bin/env python
"""Pose-aware focused signal subtraction in cryoDRGN's own forward model.

For every particle, subtract the CTF-modulated projection (through that particle's pose) of the consensus density
outside the focus mask, with a per-particle least-squares scale. Train cryoDRGN on the residual stack with the same
poses.pkl / ctf.pkl; labels from its latent apply to the original particles. Mask + consensus: focus_mask.py.
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import torch
import torch.nn.functional as F

from cryodrgn import ctf as ctf_mod
from cryodrgn.fft import ht2_center, symmetrize_ht, iht2_center, htn_center
from cryodrgn.lattice import Lattice
from cryodrgn.mrcfile import parse_mrc, write_mrc, MRCHeader
from cryodrgn.source import ImageSource
from cryodrgn.utils import load_pkl


def build_ht3(vol: torch.Tensor) -> torch.Tensor:
    """(D,D,D) real volume -> (1,1,D+1,D+1,D+1) symmetrised Hartley for grid_sample"""
    ht = htn_center(vol)
    D = ht.shape[-1]
    s = torch.empty((D + 1, D + 1, D + 1), dtype=ht.dtype)
    s[:D, :D, :D] = ht
    s[-1, :, :] = s[0, :, :]
    s[:, -1, :] = s[:, 0, :]
    s[:, :, -1] = s[:, :, 0]
    return s[None, None]


def extract_slices(ht3: torch.Tensor, coords: torch.Tensor,
                   rot: torch.Tensor) -> torch.Tensor:
    """Central-slice a symmetrised 3D Hartley at rotated lattice coords"""
    B = rot.shape[0]
    N = coords.shape[0]
    cc = torch.matmul(coords.unsqueeze(0).expand(B, -1, -1), rot)
    g = 2.0 * cc
    grid = torch.stack([g[..., 0], g[..., 1], g[..., 2]], dim=-1)
    grid = grid.view(B, 1, 1, N, 3)
    out = F.grid_sample(ht3.expand(B, -1, -1, -1, -1), grid,
                        mode="bilinear", align_corners=True,
                        padding_mode="zeros")
    return out.view(B, N)


def compute_ctf_batch(freqs2d: torch.Tensor, ctf_params: torch.Tensor) -> torch.Tensor:
    """freqs2d (N,2) cycles/pixel ; ctf_params (B,8)=[Apix,dfu,dfv,dfang,kV,cs,w,ph]"""
    B = ctf_params.shape[0]
    N = freqs2d.shape[0]
    apix = ctf_params[:, 0].view(B, 1, 1)
    freqs = freqs2d.unsqueeze(0).expand(B, N, 2) / apix
    c = ctf_mod.compute_ctf(freqs, *torch.split(ctf_params[:, 1:], 1, 1))
    return c.view(B, N)


def subtract_batch(x, rot, trans, ctf_params, ht3, L, coords, fitmask, device):
    """Return residual real-space images (B,D,D) after focused subtraction"""
    B, D, _ = x.shape
    Ds = D + 1
    y = symmetrize_ht(ht2_center(x)).view(B, -1)
    slc = extract_slices(ht3, coords, rot)
    c = compute_ctf_batch(L.freqs2d, ctf_params)
    proj = c * slc

    t = trans.unsqueeze(1)
    yc = L.translate_ht(y, t).view(B, -1)
    m = fitmask
    num = (yc[:, m] * proj[:, m]).sum(1)
    den = (proj[:, m] * proj[:, m]).sum(1) + 1e-8
    alpha = (num / den).view(B, 1)
    proj_raw = L.translate_ht((alpha * proj), (-trans).unsqueeze(1)).view(B, -1)
    resid = (y - proj_raw).view(B, Ds, Ds)
    resid = resid[:, :D, :D].contiguous()
    return iht2_center(resid), alpha.view(B)


def run(args):
    device = torch.device(args.device if args.device else
                          ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"[dev] {device}")

    V0, _ = parse_mrc(args.consensus)
    V0 = np.asarray(V0, dtype=np.float32)
    D = V0.shape[-1]
    M, _ = parse_mrc(args.mask)
    M = np.asarray(M, dtype=np.float32)
    if M.shape != V0.shape:
        raise SystemExit(f"mask {M.shape} != consensus {V0.shape}")
    M = np.clip(M, 0.0, 1.0)
    if args.invert_mask:
        V_out = V0 * M
    else:
        V_out = V0 * (1.0 - M)
    ht3 = build_ht3(torch.from_numpy(V_out)).to(device)
    print(f"[vol] box {D}, subtracting {'inside' if args.invert_mask else 'outside'} "
          f"mask density (mask covers {(M>0.5).mean()*100:.1f}% of box)")

    L = Lattice(D + 1, extent=0.5, device=device)
    coords = L.coords
    fitmask = L.get_circular_mask(D // 2).to(device)

    poses = load_pkl(args.poses)
    if isinstance(poses, tuple):
        rots_np = np.asarray(poses[0], dtype=np.float32)
        trans_np = np.asarray(poses[1], dtype=np.float32) if len(poses) > 1 else None
    else:
        rots_np, trans_np = np.asarray(poses, dtype=np.float32), None
    src = ImageSource.from_file(args.particles, lazy=True, datadir=args.datadir)
    N = src.n
    if trans_np is None:
        trans_np = np.zeros((N, 2), dtype=np.float32)
    if len(rots_np) != N or len(trans_np) != N:
        raise SystemExit(f"poses ({len(rots_np)}) != particles ({N})")

    ctf_params = ctf_mod.load_ctf_for_training(D, args.ctf)
    ctf_params = np.asarray(ctf_params, dtype=np.float32)
    if len(ctf_params) != N:
        raise SystemExit(f"ctf ({len(ctf_params)}) != particles ({N})")

    idx = np.arange(N)
    if args.first:
        idx = idx[: args.first]
        N = len(idx)
        print(f"[lim] processing first {N} particles only")

    header = MRCHeader.make_default_header(nz=N, ny=D, nx=D, dtype=np.float32,
                                           is_vol=False, Apix=float(ctf_params[0, 0]))
    f = open(args.o, "wb")
    header.write(f)
    alphas = []

    bs = args.batch_size
    for i in range(0, N, bs):
        j = min(i + bs, N)
        bidx = idx[i:j]
        x = src.images(bidx).to(device).float()
        rot = torch.from_numpy(rots_np[bidx]).to(device)
        trans = torch.from_numpy(trans_np[bidx]).to(device)
        cp = torch.from_numpy(ctf_params[bidx]).to(device)
        with torch.no_grad():
            resid, alpha = subtract_batch(x, rot, trans, cp, ht3, L, coords, fitmask, device)
        f.write(resid.cpu().numpy().astype(np.float32).tobytes())
        alphas.append(alpha.cpu().numpy())
        if (i // bs) % 20 == 0:
            print(f"  {j}/{N}  ({j/N*100:.0f}%)  mean|scale|={np.abs(alpha.cpu().numpy()).mean():.3g}")
    f.close()
    alphas = np.concatenate(alphas)
    print(f"[out] {args.o}  ({N} residual particles, box {D})")
    print(f"[fit] per-particle scale: mean {alphas.mean():.3g}  "
          f"sd {alphas.std():.3g}  (sign absorbs invert/normalisation)")
    print("Next: train_vae on this residual stack with the SAME poses.pkl/ctf.pkl "
          "(point PARTICLES at it), then cluster + score as usual.")


def self_test(D=64, B=32, seed=0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device("cpu")

    ax = torch.arange(D) - D // 2
    zz, yy, xx = torch.meshgrid(ax, ax, ax, indexing="ij")

    def blob(cz, cy, cx, s, a):
        return a * torch.exp(-((zz-cz)**2 + (yy-cy)**2 + (xx-cx)**2) / (2*s*s))
    core = blob(0, 0, 0, 9, 1.0) + blob(0, 8, -6, 6, 0.8)
    mobile = blob(-2, -12, 10, 4, 0.7)
    V = (core + mobile).float()
    Mmask = (blob(-2, -12, 10, 6, 1.0) > 0.15).float()

    L = Lattice(D + 1, extent=0.5, device=dev)
    coords = L.coords
    fitmask = L.get_circular_mask(D // 2)

    A = torch.randn(B, 3, 3)
    Q, R = torch.linalg.qr(A)
    Q = Q * torch.sign(torch.diagonal(R, dim1=1, dim2=2)).unsqueeze(1)
    dets = torch.linalg.det(Q)
    Q[dets < 0, :, 0] *= -1
    rot = Q
    trans = (torch.rand(B, 2) - 0.5) * 4.0

    apix = 3.0
    cp = torch.tensor([[apix, 12000., 12000., 0., 300., 2.7, 0.1, 0.]]).repeat(B, 1)

    ht3_full = build_ht3(V)
    slc = extract_slices(ht3_full, coords, rot)
    c = compute_ctf_batch(L.freqs2d, cp)
    proj = c * slc
    y_raw = L.translate_ht(proj, (-trans).unsqueeze(1)).view(B, (D+1), (D+1))
    x = iht2_center(y_raw[:, :D, :D].contiguous())

    def energy(t):
        return (t.view(B, -1) ** 2).sum(1)

    ht3_all = build_ht3(V)
    r_all, a_all = subtract_batch(x, rot, trans, cp, ht3_all, L, coords, fitmask, dev)
    ratio_all = (energy(r_all) / energy(x)).mean().item()

    ht3_out = build_ht3(V * (1 - Mmask))
    r_out, a_out = subtract_batch(x, rot, trans, cp, ht3_out, L, coords, fitmask, dev)
    ratio_out = (energy(r_out) / energy(x)).mean().item()

    ht3_mob = build_ht3(V * Mmask)
    proj_mob = compute_ctf_batch(L.freqs2d, cp) * extract_slices(ht3_mob, coords, rot)
    ymob = L.translate_ht(proj_mob, (-trans).unsqueeze(1)).view(B, (D+1), (D+1))
    xmob = iht2_center(ymob[:, :D, :D].contiguous())
    corr = torch.mean(torch.stack([
        torch.corrcoef(torch.stack([r_out[i].flatten(), xmob[i].flatten()]))[0, 1]
        for i in range(B)])).item()

    print("=== focused-subtraction self-test ===")
    print(f"(1) subtract WHOLE volume  -> residual/particle energy = {ratio_all:.4f}  "
          f"(want << 1, ideally < 0.05)")
    print(f"(2) subtract OUTSIDE mask   -> residual/particle energy = {ratio_out:.4f}  "
          f"(should retain the mobile signal)")
    print(f"    residual (2) vs true mobile-only projection: corr = {corr:.3f}  "
          f"(want close to 1)")
    ok = ratio_all < 0.08 and corr > 0.9
    print("RESULT:", "PASS - geometry/CTF/pose/scale consistent" if ok else
          "CHECK - residual not vanishing; axis-order or convention needs a look")
    return ok


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--self-test", action="store_true",
                    help="run the synthetic geometry validation and exit")
    ap.add_argument("--particles", help="input particle .mrcs (training box)")
    ap.add_argument("--poses", help="poses.pkl (same as training)")
    ap.add_argument("--ctf", help="ctf.pkl (same as training)")
    ap.add_argument("--consensus", help="consensus.mrc from make_focus_mask.py")
    ap.add_argument("--mask", help="focus_mask.mrc (mobile region) from make_focus_mask.py")
    ap.add_argument("--invert-mask", action="store_true",
                    help="subtract INSIDE the mask instead of outside (rarely wanted)")
    ap.add_argument("--datadir", default=None, help="image datadir if particles is .star/.txt")
    ap.add_argument("--first", type=int, default=0, help="only process first N (sanity)")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--device", default=None)
    ap.add_argument("-o", help="output residual .mrcs")
    args = ap.parse_args()

    if args.self_test:
        raise SystemExit(0 if self_test() else 1)
    missing = [k for k in ("particles", "poses", "ctf", "consensus", "mask", "o")
               if not getattr(args, k)]
    if missing:
        ap.error("missing required args: " + ", ".join("--" + m for m in missing))
    run(args)


if __name__ == "__main__":
    main()

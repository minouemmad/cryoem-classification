#!/usr/bin/env python
"""Slide 3 evidence (2026-11-07): the same cryoDRGN VAE (same images, CTF, architecture, seed) trained on homogeneous-"""
import argparse
import json
import subprocess
from types import SimpleNamespace

import numpy as np
import torch

import pe_tests as T

W = "/data/hCFTR/mae2183/cryoem-classification/results_cryodrgn/J4001_gP25_WT"
MODELS = {"homo": (f"{W}/train_fullset_128", f"{W}/inputs/poses.pkl"),
          "nu": (f"{W}/train_fullset_128_nuposes", f"{W}/inputs/nu_consensus/poses.pkl")}
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pe-run", required=True)
    p.add_argument("-o", required=True)
    p.add_argument("--n", type=int, default=20000)
    a = p.parse_args()
    base = json.load(open(f"{a.pe_run}/results.json"))["args"]
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    mse, mse0, zmean = {}, None, {}
    for k, (run, poses) in MODELS.items():
        args = SimpleNamespace(**base); args.run, args.poses = run, poses
        ctx = T.Ctx(args, dev)
        ids = np.sort(np.random.default_rng(5).choice(ctx.data.N, a.n, replace=False))
        m, m0 = [], []
        with torch.no_grad():
            for mb in T.loader(ctx, ids, 128, False):
                ind, y, rot, c = ctx.batch(mb)
                s = T.slices(ctx.R0.decoder, ctx.coords, rot, ctx.z[ind])
                m.append(((s * c - y) ** 2).mean(1).cpu().numpy()); m0.append((y ** 2).mean(1).cpu().numpy())
        mse[k] = np.concatenate(m); mse0 = np.concatenate(m0)
        zmean[k] = ctx.z.mean(0).cpu().numpy()
        print(k, "image variance explained %.3f %%" % (100 * (1 - mse[k].mean() / mse0.mean())), flush=True)
        del ctx; torch.cuda.empty_cache()
    out = dict(n=a.n, expl={k: float(1 - v.mean() / mse0.mean()) for k, v in mse.items()},
               nu_better_frac=float((mse["nu"] < mse["homo"]).mean()),
               dmse_ci95=float(1.96 * (mse["nu"] - mse["homo"]).std() / np.sqrt(a.n)), mse0=float(mse0.mean()))
    out["expl_gain_rel"] = out["expl"]["nu"] / out["expl"]["homo"] - 1
    for k, (run, _) in MODELS.items():
        np.savetxt(f"{a.o}/zmean_{k}.txt", zmean[k][None])
        subprocess.run(["/home/mae2183/miniconda3/envs/cryodrgn/bin/cryodrgn", "eval_vol", f"{run}/weights.50.pkl", "-c", f"{run}/config.yaml",
                        "--zfile", f"{a.o}/zmean_{k}.txt", "-o", f"{a.o}/dec_{k}", "--Apix", "2.075"], check=True, capture_output=True)
    json.dump(out, open(f"{a.o}/fit.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

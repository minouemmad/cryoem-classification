"""Re-extract the first particle stack of J4001 (the 2D-selected picks, before any 3D classification) from the"""
import os
import sys
from multiprocessing import Pool

import mrcfile
import numpy as np

P = "/mnt/nfs_HuntLabSynologyDS1621CryoEM/hCFTR/Movies/24sep20b/24sep20b/rawdata/CS-24sep20b-wt-control-white-from-january"
BOX, BIN = 320, 2
out = sys.argv[1]
nw = int(sys.argv[2]) if len(sys.argv) > 2 else 24
lim = int(sys.argv[3]) if len(sys.argv) > 3 else 0
os.makedirs(f"{out}/stacks", exist_ok=True)


def load():
    parts = [np.load(f"{P}/{j}/{j}_passthrough_particles_selected.cs") for j in ("J53", "J66")]
    return np.concatenate(parts)


def crop(img):
    f = np.fft.fftshift(np.fft.fft2(img))
    n, m = BOX // BIN, BOX // BIN
    s = (BOX - n) // 2
    f = f[s:s + n, s:s + m] / BIN ** 2
    return np.real(np.fft.ifft2(np.fft.ifftshift(f))).astype(np.float32)


def work(args):
    mid, rows, path = args
    mic = mrcfile.mmap(f"{P}/{path}", permissive=True).data
    H, W = mic.shape
    yy, xx = np.mgrid[:BOX, :BOX]
    bg = np.hypot(yy - BOX / 2, xx - BOX / 2) > BOX / 2 * 0.9
    stack = np.empty((len(rows), BOX // BIN, BOX // BIN), np.float32)
    for k, (fx, fy) in enumerate(rows):
        x0, y0 = int(round(fx * W - BOX / 2)), int(round(fy * H - BOX / 2))
        x0, y0 = min(max(x0, 0), W - BOX), min(max(y0, 0), H - BOX)
        b = np.array(mic[y0:y0 + BOX, x0:x0 + BOX], np.float32)
        b = -(b - b[bg].mean()) / (b[bg].std() + 1e-8)
        stack[k] = crop(b)
    name = f"{out}/stacks/{mid}.mrcs"
    with mrcfile.new(name, overwrite=True) as m:
        m.set_data(stack)
        m.voxel_size = 0.83 * BIN
    return mid


if __name__ == "__main__":
    cs = load()
    path = np.array([p.decode() for p in cs["location/micrograph_path"]])
    mids, inv = np.unique(cs["location/micrograph_uid"], return_inverse=True)
    if lim:
        mids = mids[:lim]
    jobs, order = [], []
    for i, m in enumerate(mids):
        idx = np.where(inv == i)[0]
        jobs.append((int(m), [(cs["location/center_x_frac"][j], cs["location/center_y_frac"][j]) for j in idx], path[idx[0]]))
        order.append(idx)
    if not os.environ.get("CS_ONLY"):
        with Pool(nw) as pool:
            for n, _ in enumerate(pool.imap_unordered(work, jobs, chunksize=4)):
                if n % 500 == 0:
                    print(n, len(jobs), flush=True)
    sel = np.concatenate(order)
    cs = cs[sel]
    idx = np.concatenate([np.arange(len(o)) for o in order])
    paths = np.array([f"{out}/stacks/{int(m)}.mrcs" for o, m in zip(order, mids) for _ in o])
    n = BOX // BIN
    new = [("blob/path", f"S{max(map(len, paths)) + 1}"), ("blob/idx", "u4"), ("blob/shape", "u4", (2,)), ("blob/psize_A", "f4"), ("blob/sign", "f4")]
    res = np.zeros(len(cs), dtype=cs.dtype.descr + new)
    for f in cs.dtype.names:
        res[f] = cs[f]
    res["blob/path"], res["blob/idx"], res["blob/shape"] = paths, idx, n
    res["blob/psize_A"], res["blob/sign"] = 0.83 * BIN, 1
    cs = res
    with open(f"{out}/RAW_particles.cs", "wb") as fh:
        np.save(fh, cs)
    print("done", len(cs), "particles,", len(mids), "micrographs")

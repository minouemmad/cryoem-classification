"""Per-micrograph 160 px stacks (extract_raw.py) -> one 128 px stack in RAW_particles.cs order (Fourier crop), for cryoDRGN-style inputs"""
import sys
from multiprocessing import Pool

import mrcfile
import numpy as np

cs = np.load(sys.argv[1])
N, D0, D = len(cs), int(cs["blob/shape"][0][0]), 128
paths = [p.decode() for p in cs["blob/path"]]
idx = cs["blob/idx"].astype(int)
order = {}
for i, p in enumerate(paths):
    order.setdefault(p, []).append(i)


def crop(a):
    f = np.fft.fftshift(np.fft.fft2(a), axes=(-2, -1))
    s = (D0 - D) // 2
    f = f[:, s:s + D, s:s + D] * (D / D0) ** 2
    return np.real(np.fft.ifft2(np.fft.ifftshift(f, axes=(-2, -1)))).astype(np.float32)


def work(item):
    p, rows = item
    return rows, crop(np.asarray(mrcfile.mmap(p, permissive=True).data)[idx[rows]])


if __name__ == "__main__":
    with mrcfile.new_mmap(sys.argv[2], shape=(N, D, D), mrc_mode=2, overwrite=True) as out:
        out.voxel_size = 0.83 * 320 / D
        with Pool(int(sys.argv[3]) if len(sys.argv) > 3 else 16) as pool:
            for k, (rows, a) in enumerate(pool.imap_unordered(work, list(order.items()), chunksize=8)):
                out.data[rows] = a
                if k % 1000 == 0:
                    print(k, len(order), flush=True)
    print("done", N)

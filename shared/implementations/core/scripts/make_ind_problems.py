#!/usr/bin/env python3
"""Generate the two indefinite 3D convection-diffusion-reaction problems used by the memory study."""

import argparse
import hashlib
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import scipy.sparse as sp

GRID = 129
FIELD_POINTS = 256
ELL = 0.15
SEED_G, SEED_Q = 5010, 5011
MU = {"ind_m6": "92.21174777661717", "ind_m8": "123.38106743850142"}
FORCING = "bump 0.444306 0.416369 0.563807 0.143550 1.0\nbump 0.337477 0.803386 0.277546 0.145200 1.0\n"
FLAGS = [
    "--cells",
    "64",
    "--mode",
    "full",
    "--grid",
    str(GRID),
    "--coef-mode",
    "log",
    "--a0",
    "1.0",
    "--gamma",
    "1.151292546497023",
    "--delta",
    "0.8181818181818182",
    "--eta",
    "3.0",
    "--rot-y",
    "0.7853981633974483",
    "--rot-z",
    "0.5235987755982988",
    "--beta-x",
    "0.0",
    "--beta-y",
    "0.0",
    "--beta-z",
    "0.0",
    "--supg",
    "0",
    "--supg-residual",
    "full",
    "--coords",
    "0",
]
ROOT = Path(__file__).resolve().parents[1]
ASSEMBLER = ROOT / ".native-deps/mfem-4.8/install/autopcg/bin/atsolver-mfem-cdr3d"
SHA256 = {
    "ind_m6/A.mtx": "2263317846400dbcab841fd75cce644dd671469c5a78bdda9b7bc042473c23f9",
    "ind_m8/A.mtx": "8c974550648b04b6e99c89c3c6ea2a2cd5c6ae7969bda73794f7ffe5c153d355",
    "ind_m6/b.txt": "19d6eb79f9f87aae7256361a714b0b23428d17b9666f5f1df16185e31e39e91e",
    "ind_m8/b.txt": "19d6eb79f9f87aae7256361a714b0b23428d17b9666f5f1df16185e31e39e91e",
    "ind_m6/b1.txt": "b4bc931edbe21fc0e2bbb3e7eedcf80bd3b7896c401c120d06c67ac9fa580d35",
    "ind_m8/b1.txt": "b4bc931edbe21fc0e2bbb3e7eedcf80bd3b7896c401c120d06c67ac9fa580d35",
}


def random_field(seed):
    n = FIELD_POINTS
    white = np.random.default_rng(seed).standard_normal((n, n, n))
    k = 2.0 * np.pi * np.fft.fftfreq(n, d=2.0 / n)
    k2 = k[:, None, None] ** 2 + k[None, :, None] ** 2 + k[None, None, :] ** 2
    field = np.real(np.fft.ifftn(np.fft.fftn(white) * np.exp(-0.25 * k2 * ELL**2)))
    field = (field - field.mean()) / field.std()
    return np.ascontiguousarray(np.transpose(field[:GRID, :GRID, :GRID], (2, 1, 0)))


def write_mtx(path, a):
    a = a.tocoo()
    with open(path, "w", newline="\n") as f:
        f.write(f"%%MatrixMarket matrix coordinate real general\n%\n{a.shape[0]} {a.shape[1]} {a.nnz}\n")
        f.writelines(
            f"{i} {j} {v:.16e}\n"
            for i, j, v in zip((a.row + 1).tolist(), (a.col + 1).tolist(), a.data.tolist())
        )


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--assembler", default=str(ASSEMBLER))
    ap.add_argument("--output", default=str(ROOT / "data/ind"))
    args = ap.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        tmp = Path(tmp)
        for seed in (SEED_G, SEED_Q):
            random_field(seed).tofile(tmp / f"field_{seed}.f64")
        (tmp / "forcing.txt").write_text(FORCING)
        for name, mu in MU.items():
            work = tmp / name
            subprocess.run(
                [
                    args.assembler,
                    "--output",
                    str(work),
                    "--mu",
                    mu,
                    *FLAGS,
                    "--field-g",
                    str(tmp / f"field_{SEED_G}.f64"),
                    "--field-q",
                    str(tmp / f"field_{SEED_Q}.f64"),
                    "--forcing",
                    str(tmp / "forcing.txt"),
                ],
                check=True,
                env={**os.environ, "OMP_NUM_THREADS": "1"},
            )
            indptr = np.fromfile(work / "indptr.bin", dtype=np.int64)
            n = indptr.size - 1
            a = sp.csr_matrix(
                (
                    np.fromfile(work / "data.bin", dtype=np.float64),
                    np.fromfile(work / "indices.bin", dtype=np.int64),
                    indptr,
                ),
                shape=(n, n),
            )
            a.sort_indices()
            rhs = np.fromfile(work / "rhs.bin", dtype=np.float64).reshape(-1, n)
            dest = out / name
            dest.mkdir(exist_ok=True)
            write_mtx(dest / "A.mtx", a)
            np.savetxt(dest / "b.txt", rhs[0], fmt="%.17g")
            np.savetxt(dest / "b1.txt", rhs[1], fmt="%.17g")
    status = 0
    for rel, expected in SHA256.items():
        same = sha256(out / rel) == expected
        status |= not same
        print(rel, "sha256", "ok" if same else "DIFFERS")
    return status


if __name__ == "__main__":
    sys.exit(main())

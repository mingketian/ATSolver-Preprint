#!/usr/bin/env python3
"""Explore-memory study (2026-11-14): inputs manifest for m6 / m8 (RHS column 0, last night's files) and
m6r1 / m8r1 (same operators, RHS column 1 of the same deploy block), for the same-problem memory case.

The operator files A.mtx are the exact copies used last night (hashes checked against the source arrays here);
b1.txt is written from deploy.npy column 1 with %.17g and checked for an exact round trip.
Usage: python make_inputs.py <user-tree run_ATSolver root>
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import scipy.io
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[2]
EXP = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from agentic_solver.formal_protocol.fingerprints import numeric_array_fingerprint, sparse_matrix_fingerprint  # noqa: E402

SOURCES = {"m6": "outputs/hard-pool/workloads/hp-ind-L1-r0", "m8": "outputs/ind-casestudy/workloads/hpx-ind-m8-f5010"}
CASES = {"m6": ("m6", 0), "m8": ("m8", 0), "m6r1": ("m6", 1), "m8r1": ("m8", 1)}


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    src_root = Path(sys.argv[1]).resolve()
    manifest = {}
    ops = {}
    for op, rel in SOURCES.items():
        d = src_root / rel
        z = np.load(d / "operator.npz")
        A = sp.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(int(x) for x in z["shape"]))
        A.sort_indices()
        mtx = EXP / "inputs" / op / "A.mtx"
        A2 = scipy.io.mmread(mtx, spmatrix=True).tocsr()
        A2.sort_indices()
        if A.shape != A2.shape or A.nnz != A2.nnz or abs(A - A2).nnz != 0:
            raise SystemExit(f"{op}: A.mtx does not match the source operator")
        ops[op] = (d, A, json.loads((d / "meta.json").read_text()))
    for label, (op, col) in CASES.items():
        d, A, meta = ops[op]
        b = np.ascontiguousarray(np.load(d / "deploy.npy", mmap_mode="r")[:, col], dtype=np.float64)
        rhs = EXP / "inputs" / op / ("b.txt" if col == 0 else f"b{col}.txt")
        if not rhs.exists():
            np.savetxt(rhs, b, fmt="%.17g")
        if not np.array_equal(b, np.loadtxt(rhs, dtype=float).reshape(-1)):
            raise SystemExit(f"{label}: RHS round trip not exact")
        mtx = EXP / "inputs" / op / "A.mtx"
        manifest[label] = {
            "operator": op, "source_workload": SOURCES[op], "source_operator_sha256": sha(d / "operator.npz"),
            "source_deploy_sha256": sha(d / "deploy.npy"), "rhs_column": col,
            "matrix_file": str(mtx.relative_to(ROOT)), "matrix_file_sha256": sha(mtx),
            "rhs_file": str(rhs.relative_to(ROOT)), "rhs_file_sha256": sha(rhs),
            "matrix_sha256": sparse_matrix_fingerprint(A), "rhs_sha256": numeric_array_fingerprint(b, domain="rhs"),
            "n": int(A.shape[0]), "nnz": int(A.nnz), "rhs_norm2": float(np.linalg.norm(b)),
            "generator": meta.get("generator", {}).get("generator"), "m": meta.get("workload", {}).get("m"),
            "mu": meta.get("generator", {}).get("mu"), "seed_g": meta.get("workload", {}).get("seed_g"),
            "seed_q": meta.get("workload", {}).get("seed_q"),
            "legal_class": meta.get("certification", {}).get("legal_class"), "round_trip_exact": True}
        print(label, manifest[label]["matrix_file_sha256"][:16], manifest[label]["rhs_file_sha256"][:16], flush=True)
    (EXP / "inputs" / "inputs_manifest.json").write_text(json.dumps(manifest, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

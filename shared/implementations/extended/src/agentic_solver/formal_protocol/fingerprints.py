"""Deterministic private fingerprints for formal matrix lifecycle checks."""

from __future__ import annotations

import hashlib
import json

import numpy as np
from scipy import sparse


def sparse_matrix_fingerprint(A) -> str:
    matrix = A.tocsr(copy=True) if hasattr(A, "tocsr") else sparse.csr_matrix(np.asarray(A))
    digest = hashlib.sha256()
    digest.update(b"matrix-fingerprint-v2\0")
    digest.update(json.dumps(list(matrix.shape), separators=(",", ":")).encode("ascii"))
    matrix.sum_duplicates()
    matrix.sort_indices()
    digest.update(np.asarray(matrix.indptr, dtype="<i8").tobytes())
    digest.update(np.asarray(matrix.indices, dtype="<i8").tobytes())
    digest.update(np.asarray(matrix.data, dtype="<f8").tobytes())
    return digest.hexdigest()


def numeric_array_fingerprint(value, *, domain: str = "array") -> str:
    """Hash a numeric array independently of platform byte order and strides."""
    array = np.asarray(value, dtype="<f8", order="C")
    digest = hashlib.sha256()
    digest.update(f"{domain}-fingerprint-v1\0".encode("ascii"))
    digest.update(json.dumps(list(array.shape), separators=(",", ":")).encode("ascii"))
    digest.update(array.tobytes())
    return digest.hexdigest()

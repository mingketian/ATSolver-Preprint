from __future__ import annotations

import hashlib
import json
from typing import Any

import numpy as np
import scipy.sparse as sp


LEGAL_CLASSES: tuple[str, ...] = (
    "assembled_spd",
    "assembled_symmetric_indefinite",
    "assembled_nonsymmetric",
    "matrix_free_spd",
    "matrix_free_nonsymmetric",
)


class HashingError(ValueError):
    pass


def _canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(_canonical_json_bytes(value)).hexdigest()


def canonical_csr_sha256(value: Any) -> str:

    matrix = sp.csr_matrix(value)
    if np.iscomplexobj(matrix.data):
        if np.any(np.asarray(matrix.data).imag != 0):
            raise HashingError("v3 canonical CSR does not support complex values")
        matrix.data = np.asarray(matrix.data).real
    matrix = matrix.astype(np.dtype("<f8"), copy=False)
    matrix.sum_duplicates()
    matrix.eliminate_zeros()
    matrix.sort_indices()
    if not np.all(np.isfinite(matrix.data)):
        raise HashingError("v3 canonical CSR contains non-finite values")
    digest = hashlib.sha256()
    digest.update(b"atsolver-canonical-csr-v1\0")
    digest.update(np.asarray(matrix.shape, dtype="<i8").tobytes(order="C"))
    digest.update(np.asarray(matrix.indptr, dtype="<i8").tobytes(order="C"))
    digest.update(np.asarray(matrix.indices, dtype="<i8").tobytes(order="C"))
    digest.update(np.asarray(matrix.data, dtype="<f8").tobytes(order="C"))
    return digest.hexdigest()


def canonical_array_sha256(value: Any) -> str:
    array = np.asarray(value)
    if np.iscomplexobj(array):
        if np.any(array.imag != 0):
            raise HashingError("v3 canonical array does not support complex values")
        array = array.real
    array = np.ascontiguousarray(array, dtype=np.dtype("<f8"))
    if not np.all(np.isfinite(array)):
        raise HashingError("v3 canonical array contains non-finite values")
    digest = hashlib.sha256()
    digest.update(b"atsolver-canonical-array-v1\0")
    digest.update(np.asarray(array.shape, dtype="<i8").tobytes(order="C"))
    digest.update(array.tobytes(order="C"))
    return digest.hexdigest()

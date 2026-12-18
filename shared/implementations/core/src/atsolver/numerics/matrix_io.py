from __future__ import annotations

import stat
from pathlib import Path

import numpy as np
import scipy.io
import scipy.sparse as sp


class MatrixInputError(ValueError):
    pass


def _regular_file(path: Path, *, label: str) -> None:
    try:
        info = path.lstat()
    except OSError as exc:
        raise MatrixInputError(f"{label} is unavailable") from exc
    if path.is_symlink() or not stat.S_ISREG(info.st_mode):
        raise MatrixInputError(f"{label} must be a regular non-symlink file")


def canonicalize_matrix(matrix: sp.spmatrix) -> sp.csr_matrix:
    if not sp.issparse(matrix):
        raise MatrixInputError("matrix must be sparse")
    if np.iscomplexobj(matrix.data):
        raise MatrixInputError("matrix must be real; complex data is unsupported")
    csr = matrix.tocsr(copy=True)
    if csr.ndim != 2 or csr.shape[0] != csr.shape[1] or csr.shape[0] < 1:
        raise MatrixInputError("matrix must be nonempty and square")
    if csr.shape[0] > np.iinfo(np.int32).max:
        raise MatrixInputError("matrix exceeds the v1 HYPRE row limit")
    if not np.issubdtype(csr.data.dtype, np.number):
        raise MatrixInputError("matrix data must be real numeric values")
    if (
        csr.indptr.shape != (csr.shape[0] + 1,)
        or csr.indices.ndim != 1
        or csr.data.ndim != 1
        or csr.indices.size != csr.data.size
        or csr.indptr[0] != 0
        or csr.indptr[-1] != csr.data.size
        or np.any(csr.indptr[1:] < csr.indptr[:-1])
        or np.any(csr.indices < 0)
        or np.any(csr.indices >= csr.shape[1])
    ):
        raise MatrixInputError("matrix CSR structure is invalid")
    csr = csr.astype(np.float64, copy=False)
    csr.sum_duplicates()
    csr.eliminate_zeros()
    csr.sort_indices()
    if csr.nnz < 1 or not np.all(np.isfinite(csr.data)):
        raise MatrixInputError("matrix must have finite nonzero entries")
    return csr


def load_matrix(path: Path) -> sp.csr_matrix:

    _regular_file(path, label="matrix input")
    suffix = path.suffix.lower()
    try:
        if suffix == ".mtx":
            matrix = scipy.io.mmread(path, spmatrix=True)
            if not sp.issparse(matrix):
                matrix = sp.coo_matrix(matrix)
            return canonicalize_matrix(matrix)
        if suffix == ".npz":
            with np.load(path, allow_pickle=False) as arrays:
                if set(arrays.files) != {"data", "indices", "indptr", "shape"}:
                    raise MatrixInputError("CSR NPZ must contain exactly data, indices, indptr, shape")
                shape_values = np.asarray(arrays["shape"])
                if shape_values.shape != (2,) or not np.issubdtype(shape_values.dtype, np.integer):
                    raise MatrixInputError("CSR NPZ shape is invalid")
                shape = tuple(int(value) for value in shape_values)
                data_value = np.asarray(arrays["data"])
                indices_value = np.asarray(arrays["indices"])
                indptr_value = np.asarray(arrays["indptr"])
                if (
                    data_value.ndim != 1
                    or np.iscomplexobj(data_value)
                    or not np.issubdtype(data_value.dtype, np.number)
                ):
                    raise MatrixInputError("CSR NPZ data must be a one-dimensional real numeric array")
                if (
                    indices_value.ndim != 1
                    or not np.issubdtype(indices_value.dtype, np.integer)
                    or indptr_value.ndim != 1
                    or not np.issubdtype(indptr_value.dtype, np.integer)
                ):
                    raise MatrixInputError(
                        "CSR NPZ indices and indptr must be one-dimensional integer arrays"
                    )
                rows, columns = shape
                if (
                    rows < 1
                    or rows != columns
                    or rows > np.iinfo(np.int32).max
                    or indices_value.size != data_value.size
                    or indptr_value.shape != (rows + 1,)
                    or indptr_value[0] != 0
                    or indptr_value[-1] != data_value.size
                    or np.any(indptr_value[1:] < indptr_value[:-1])
                    or np.any(indptr_value < 0)
                    or np.any(indptr_value > data_value.size)
                    or np.any(indices_value < 0)
                    or np.any(indices_value >= columns)
                ):
                    raise MatrixInputError("CSR NPZ structure is invalid")
                data = np.asarray(data_value, dtype=np.float64)
                indices = np.asarray(indices_value, dtype=np.int64)
                indptr = np.asarray(indptr_value, dtype=np.int64)
            return canonicalize_matrix(sp.csr_matrix((data, indices, indptr), shape=shape))
    except MatrixInputError:
        raise
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise MatrixInputError("matrix input cannot be decoded") from exc
    raise MatrixInputError("matrix input must use .npz or .mtx")

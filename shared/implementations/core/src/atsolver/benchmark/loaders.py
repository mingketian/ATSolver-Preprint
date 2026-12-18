from __future__ import annotations

from pathlib import Path

import numpy as np

from atsolver.benchmark.case import MatrixCase
from atsolver.schemas import ProblemMetadata


def _load_rhs(rhs_path: Path | None, n: int) -> np.ndarray:
    if rhs_path is None:
        return np.ones(n, dtype=float)
    if not rhs_path.exists():
        raise FileNotFoundError(f"RHS path does not exist: {rhs_path}")
    rhs = np.loadtxt(rhs_path, dtype=float).reshape(-1)
    if rhs.shape[0] != n:
        raise ValueError(f"RHS length {rhs.shape[0]} does not match matrix dimension {n}")
    return rhs


def load_matrix_market(
    case_id: str,
    matrix_path: Path,
    rhs_path: Path | None = None,
    metadata: ProblemMetadata | None = None,
) -> MatrixCase:
    from scipy.io import mmread
    import scipy.sparse as sp

    if not matrix_path.exists():
        raise FileNotFoundError(f"Matrix path does not exist: {matrix_path}")
    matrix = mmread(matrix_path, spmatrix=True)
    A = matrix.tocsr() if sp.issparse(matrix) else sp.csr_matrix(matrix)
    b = _load_rhs(rhs_path, A.shape[0])
    return MatrixCase(
        case_id=case_id,
        A=A,
        b=b,
        metadata=metadata or ProblemMetadata(source=str(matrix_path), family="matrix_market"),
    )


def load_suitesparse_mat(
    case_id: str,
    matrix_path: Path,
    rhs_path: Path | None = None,
    metadata: ProblemMetadata | None = None,
) -> MatrixCase:

    import scipy.io
    import scipy.sparse as sp

    if not matrix_path.exists():
        raise FileNotFoundError(f"Matrix path does not exist: {matrix_path}")
    try:
        payload = scipy.io.loadmat(matrix_path)
        problem = payload["Problem"][0, 0]
        matrix = problem["A"]
    except NotImplementedError:
        try:
            import h5py
        except ImportError as exc:
            raise ValueError(f"{matrix_path} is MATLAB v7.3; install h5py to read it") from exc
        with h5py.File(matrix_path, "r") as handle:
            group = handle["Problem"]["A"]
            n_rows = int(group.attrs["MATLAB_sparse"])
            n_cols = group["jc"].shape[0] - 1
            matrix = sp.csc_matrix(
                (group["data"][:], group["ir"][:], group["jc"][:]),
                shape=(n_rows, n_cols),
            )
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise ValueError(f"SuiteSparse file does not contain Problem.A: {matrix_path}") from exc

    if np.iscomplexobj(matrix):
        raise ValueError("the native study supports real SuiteSparse matrices only")
    A = sp.csr_matrix(matrix, dtype=np.float64)
    A.sum_duplicates()
    A.sort_indices()
    if A.shape[0] != A.shape[1]:
        raise ValueError(f"SuiteSparse matrix must be square: {A.shape}")
    if not np.all(np.isfinite(A.data)):
        raise ValueError("SuiteSparse matrix contains nonfinite values")
    b = _load_rhs(rhs_path, A.shape[0])
    return MatrixCase(
        case_id=case_id,
        A=A,
        b=b,
        metadata=metadata or ProblemMetadata(source=str(matrix_path), family="suite_sparse"),
    )

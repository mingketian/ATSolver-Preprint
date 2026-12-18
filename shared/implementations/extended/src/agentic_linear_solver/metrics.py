from __future__ import annotations

import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.sparse.csgraph import connected_components

from .problems import LinearProblem

SYMMETRY_GATE = 1e-10
STRUCTURE_CERT_MIN_N = 100_000
STRUCTURE_CERT_REL_TOL = 1e-12


def stable_l2_norm(value: np.ndarray) -> float:
    """Return a scale-safe Euclidean norm for finite dense vectors."""

    array = np.asarray(value)
    if array.size == 0:
        return 0.0
    absolute = np.abs(array).ravel()
    scale = float(np.max(absolute))
    if scale == 0.0:
        return 0.0
    return float(scale * np.sqrt(np.sum((absolute / scale) ** 2)))


def relative_residual(A: sp.spmatrix, x: np.ndarray, b: np.ndarray) -> float:
    numerator = stable_l2_norm(np.asarray(A @ x - b))
    rhs_norm = stable_l2_norm(np.asarray(b))
    denominator = rhs_norm if rhs_norm > 0.0 else 1e-30
    return float(numerator / denominator)


def relative_error(x: np.ndarray, x_true: np.ndarray) -> float:
    true_norm = stable_l2_norm(np.asarray(x_true))
    denominator = true_norm if true_norm > 0.0 else 1e-30
    return float(stable_l2_norm(np.asarray(x - x_true)) / denominator)


def normalized_backward_error(A: sp.spmatrix, x: np.ndarray, b: np.ndarray) -> float:
    numerator = np.linalg.norm(A @ x - b)
    denominator = max(
        float(sp.linalg.norm(A)) * float(np.linalg.norm(x)) + float(np.linalg.norm(b)),
        1e-30,
    )
    return float(numerator / denominator)


def annotate_workload_features(
    features: dict[str, object],
    *,
    scenario: str,
    rhs_seeds: list[int] | None,
) -> dict[str, object]:
    """Make the workload shape visible to policies/prompts (features are RHS-blind otherwise)."""
    if scenario == "multi_rhs_same_A":
        features["scenario"] = scenario
        features["rhs_count"] = len(rhs_seeds or [])
        features["setup_reuse"] = True
    return features


def _symmetric_m_matrix_certificate(
    A: sp.spmatrix, diagonal: np.ndarray
) -> dict[str, object] | None:
    """Certify common PDE matrices without an expensive extremal eigensolve."""

    csr = A.tocsr()
    if csr.nnz and not np.all(np.isfinite(csr.data)):
        return None
    scale = max(
        float(np.max(np.abs(csr.data))) if csr.nnz else 0.0,
        1.0,
    )
    tolerance = STRUCTURE_CERT_REL_TOL * scale
    diagonal = np.asarray(diagonal, dtype=float)
    if (
        diagonal.size == 0
        or not np.all(np.isfinite(diagonal))
        or float(np.min(diagonal)) <= tolerance
    ):
        return None

    off_diagonal = csr.copy()
    off_diagonal.setdiag(0.0)
    off_diagonal.eliminate_zeros()
    if off_diagonal.nnz and float(np.max(off_diagonal.data)) > tolerance:
        return None

    off_diagonal_abs_sum = np.asarray(
        np.abs(off_diagonal).sum(axis=1)
    ).ravel()
    dominance_margin = diagonal - off_diagonal_abs_sum
    if float(np.min(dominance_margin)) < -10.0 * tolerance:
        return None

    component_count = int(
        connected_components(off_diagonal, directed=False, return_labels=False)
    )
    if component_count != 1:
        return None

    strict_row_count = int(np.count_nonzero(dominance_margin > tolerance))
    max_abs_row_sum = float(
        np.max(np.abs(np.asarray(csr.sum(axis=1)).ravel()))
    )
    if strict_row_count:
        kind = "spd"
        source = "symmetric_m_matrix"
    elif max_abs_row_sum <= 10.0 * tolerance:
        kind = "spsd"
        source = "graph_laplacian"
    else:
        return None
    return {
        "kind": kind,
        "source": source,
        "component_count": component_count,
        "strict_row_count": strict_row_count,
        "max_abs_row_sum": max_abs_row_sum,
        "tolerance": tolerance,
    }


def matrix_features(problem: LinearProblem) -> dict[str, object]:
    started = time.perf_counter()
    A = problem.A
    b = problem.b
    n = A.shape[0]
    density = float(A.nnz / max(n * n, 1))
    norm_a = max(float(sp.linalg.norm(A)), 1e-30)
    symmetry_error = float(sp.linalg.norm(A - A.T) / norm_a)
    is_symmetric = symmetry_error < SYMMETRY_GATE
    is_structurally_symmetric = bool((A != A.T).nnz == 0)
    diagonal = A.diagonal()
    abs_diag = np.abs(diagonal)
    row_abs = np.asarray(np.abs(A).sum(axis=1)).ravel()
    off_diag = row_abs - abs_diag
    dominance_margin = float(np.min(abs_diag - off_diag))
    features: dict[str, object] = {
        "n": n,
        "nnz": int(A.nnz),
        "density": density,
        "rhs_norm": float(np.linalg.norm(b)),
        "matrix_free": problem.spec.matrix_free,
        "allow_direct": problem.spec.allow_direct,
        "suites": list(problem.spec.suites),
        "tags": list(problem.spec.tags),
        "metadata": problem.spec.metadata,
        "symmetry_error": symmetry_error,
        "is_structurally_symmetric": is_structurally_symmetric,
        "symmetry_gate": SYMMETRY_GATE,
        "diag_min_abs": float(np.min(abs_diag)),
        "diag_max_abs": float(np.max(abs_diag)),
        "diag_dominance_margin_min": dominance_margin,
        "suggested_solver_hint": "cg_or_amg" if is_symmetric else "gmres_or_bicgstab",
        "lambda_min_estimate": None,
        "spd_by_dense_eig": None,
        "spd_by_sparse_probe": None,
        "spd_by_structure_certificate": None,
        "spsd_certified": None,
        "structure_certificate": None,
        "spd_probe_status": "not_symmetric" if not is_symmetric else "not_checked",
        "spd_certification_source": (
            "not_symmetric" if not is_symmetric else "not_checked"
        ),
    }
    semidefinite_tagged = "semidefinite" in problem.spec.tags
    if n <= 200:
        dense = A.toarray()
        try:
            features["dense_condition_number"] = float(np.linalg.cond(dense))
        except np.linalg.LinAlgError:
            features["dense_condition_number"] = None
        if is_symmetric:
            try:
                eigvals = np.linalg.eigvalsh(dense)
                features["lambda_min"] = float(eigvals[0])
                features["lambda_max"] = float(eigvals[-1])
                features["lambda_min_estimate"] = float(eigvals[0])
                features["spd_by_dense_eig"] = bool(eigvals[0] > 0)
                features["spd_probe_status"] = "dense_eig"
                features["spd_certification_source"] = "dense_eig"
                if semidefinite_tagged:
                    spsd_tol = 1e-8 * max(abs(float(eigvals[-1])), 1.0)
                    features["spsd_certified"] = bool(float(eigvals[0]) >= -spsd_tol)
                    if features["spsd_certified"] and not features["spd_by_dense_eig"]:
                        features["spd_certification_source"] = "semidefinite_probe"
            except np.linalg.LinAlgError:
                features["spd_by_dense_eig"] = None
                features["spd_probe_status"] = "dense_eig_failed"
                if semidefinite_tagged:
                    features["spsd_certified"] = True
                    features["spd_certification_source"] = "semidefinite_tag"
                else:
                    features["spd_certification_source"] = (
                        "metadata_tag" if "spd" in problem.spec.tags else "none"
                    )
    elif is_symmetric:
        structure_certificate = (
            _symmetric_m_matrix_certificate(A, diagonal)
            if n >= STRUCTURE_CERT_MIN_N and is_structurally_symmetric
            else None
        )
        if structure_certificate is not None:
            certificate_kind = str(structure_certificate["kind"])
            features["spd_by_structure_certificate"] = certificate_kind == "spd"
            features["spsd_certified"] = certificate_kind == "spsd"
            features["structure_certificate"] = structure_certificate
            features["spd_probe_status"] = "structure_certificate"
            features["spd_certification_source"] = structure_certificate["source"]
            features["matrix_feature_sec"] = time.perf_counter() - started
            return features
        v0 = np.linspace(1.0, 2.0, n, dtype=float)
        v0 /= max(float(np.linalg.norm(v0)), 1e-30)
        try:
            eigvals = spla.eigsh(
                A,
                k=1,
                which="SA",
                maxiter=200,
                tol=1e-3,
                v0=v0,
                return_eigenvectors=False,
            )
            lambda_min = float(np.min(eigvals))
            features["lambda_min_estimate"] = lambda_min
            features["spd_by_sparse_probe"] = bool(lambda_min > 0.0)
            features["spd_probe_status"] = "sparse_eigsh"
            features["spd_certification_source"] = "sparse_eigsh"
            if semidefinite_tagged:
                spsd_tol = 1e-8 * max(norm_a, 1.0)
                features["spsd_certified"] = bool(lambda_min >= -spsd_tol)
                if features["spsd_certified"] and not features["spd_by_sparse_probe"]:
                    features["spd_certification_source"] = "semidefinite_sparse_probe"
        except spla.ArpackNoConvergence as exc:
            eigvals = getattr(exc, "eigenvalues", None)
            if eigvals is not None and len(eigvals):
                lambda_min = float(np.min(eigvals))
                features["lambda_min_estimate"] = lambda_min
                features["spd_by_sparse_probe"] = bool(lambda_min > 0.0)
                features["spd_certification_source"] = "sparse_eigsh"
                if semidefinite_tagged:
                    spsd_tol = 1e-8 * max(norm_a, 1.0)
                    features["spsd_certified"] = bool(lambda_min >= -spsd_tol)
                    if (
                        features["spsd_certified"]
                        and not features["spd_by_sparse_probe"]
                    ):
                        features["spd_certification_source"] = (
                            "semidefinite_sparse_probe"
                        )
            elif semidefinite_tagged:
                features["spsd_certified"] = True
                features["spd_certification_source"] = "semidefinite_tag"
            else:
                features["spd_certification_source"] = (
                    "metadata_tag" if "spd" in problem.spec.tags else "none"
                )
            features["spd_probe_status"] = "sparse_eigsh_no_convergence"
        except Exception as exc:
            features["spd_probe_status"] = "sparse_eigsh_failed"
            if semidefinite_tagged:
                features["spsd_certified"] = True
                features["spd_certification_source"] = "semidefinite_tag"
            else:
                features["spd_certification_source"] = (
                    "metadata_tag" if "spd" in problem.spec.tags else "none"
                )
            features["spd_probe_error_type"] = type(exc).__name__
    features["matrix_feature_sec"] = time.perf_counter() - started
    return features

from __future__ import annotations

from collections import OrderedDict
import hashlib
import json
from typing import Any

import numpy as np

from agentic_solver.dependencies import scipy_available
from agentic_solver.matrix_cases.case import MatrixCase
from agentic_solver.schemas import MatrixProfile

EPS = 1e-15
SYMMETRY_TOL = 1e-10
NEAR_ZERO_DIAGONAL_TOL = 1e-14
SPECTRAL_DENSE_LIMIT = 160
PROFILE_CACHE_MAX_ENTRIES = 256
PROFILE_CACHE_MAX_PAYLOAD_BYTES = 25_000_000

_PROFILE_CACHE: OrderedDict[str, MatrixProfile] = OrderedDict()


def profile_matrix(case: MatrixCase) -> MatrixProfile:
    """Profile a matrix case with a content-addressed in-process cache.

    Profiling is deterministic and can be requested multiple times by analysis,
    policy validation, reporting, and workload execution. The cache key includes
    the case id, matrix payload, RHS payload, and metadata, so cached profiles do
    not cross incompatible problem instances. Callers receive a deep copy to keep
    the cached evidence immutable.
    """
    cache_key = _profile_cache_key(case)
    if cache_key is not None:
        cached = _PROFILE_CACHE.get(cache_key)
        if cached is not None:
            _PROFILE_CACHE.move_to_end(cache_key)
            return cached.model_copy(deep=True)
    profile = _compute_matrix_profile(case)
    if cache_key is not None:
        _PROFILE_CACHE[cache_key] = profile.model_copy(deep=True)
        _PROFILE_CACHE.move_to_end(cache_key)
        while len(_PROFILE_CACHE) > PROFILE_CACHE_MAX_ENTRIES:
            _PROFILE_CACHE.popitem(last=False)
    return profile


def _compute_matrix_profile(case: MatrixCase) -> MatrixProfile:
    A = case.A
    n_rows, n_cols = A.shape
    nnz = _nnz(A)
    symmetry_error = _symmetry_error(A)
    graph_features, graph_warnings = _graph_features(A)
    spectral_features, spectral_warnings = _spectral_features(A, symmetry_error)
    structural_features, structural_warnings = _structural_rhs_compatibility_features(A, case.b)
    compatibility_features, compatibility_warnings = _rhs_compatibility_features(A, case.b)
    metadata_conflicts = _metadata_conflicts(
        case, symmetry_error, spectral_features, compatibility_features
    )
    diagonal_values = _diagonal_values(A)
    diagonal_features = _diagonal_features(diagonal_values)
    row_norms = _row_norms(A)
    col_norms = _col_norms(A)
    row_norm_stats = _norm_stats(row_norms)
    col_norm_stats = _norm_stats(col_norms)
    row_norm_ratio = _stats_ratio(row_norm_stats)
    col_norm_ratio = _stats_ratio(col_norm_stats)
    return MatrixProfile(
        case_id=case.case_id,
        n_rows=int(n_rows),
        n_cols=int(n_cols),
        nnz=int(nnz),
        sparsity=float(nnz / max(n_rows * n_cols, 1)),
        symmetry_error=float(symmetry_error),
        diagonal_dominance_score=float(_diagonal_dominance_score(A)),
        zero_diagonal_count=diagonal_features["zero_diagonal_count"],
        near_zero_diagonal_fraction=diagonal_features["near_zero_diagonal_fraction"],
        diagonal_min_abs=diagonal_features["diagonal_min_abs"],
        diagonal_sign_pattern=diagonal_features["diagonal_sign_pattern"],
        row_norm_stats=row_norm_stats,
        col_norm_stats=col_norm_stats,
        row_norm_ratio=row_norm_ratio,
        col_norm_ratio=col_norm_ratio,
        scaling_severity=max(row_norm_ratio, col_norm_ratio),
        condition_estimate=spectral_features["condition_estimate"],
        eig_min_estimate=spectral_features["eig_min_estimate"],
        eig_max_estimate=spectral_features["eig_max_estimate"],
        rank_estimate=compatibility_features["rank_estimate"],
        augmented_rank_estimate=compatibility_features["augmented_rank_estimate"],
        numerical_nullity_estimate=compatibility_features["numerical_nullity_estimate"],
        zero_row_count=structural_features["zero_row_count"],
        zero_row_nonzero_rhs_count=structural_features["zero_row_nonzero_rhs_count"],
        structural_rhs_compatibility_status=structural_features["structural_rhs_compatibility_status"],
        rhs_compatibility_residual=compatibility_features["rhs_compatibility_residual"],
        rhs_compatibility_status=compatibility_features["rhs_compatibility_status"],
        graph_component_count=graph_features["graph_component_count"],
        graph_largest_component_fraction=graph_features["graph_largest_component_fraction"],
        graph_degree_stats=graph_features["graph_degree_stats"],
        spd_confidence=_spd_confidence(case, symmetry_error, metadata_conflicts, spectral_features),
        metadata_conflicts=metadata_conflicts,
        profile_warnings=[
            *graph_warnings,
            *spectral_warnings,
            *structural_warnings,
            *compatibility_warnings,
            *(
                ["declared_nullspace_unverified_dense_rank_check_skipped"]
                if case.metadata.has_nullspace is True
                and compatibility_features["numerical_nullity_estimate"] is None
                else []
            ),
        ],
    )


def _profile_cache_key(case: MatrixCase) -> str | None:
    """Build a deterministic cache key when hashing is cheaper than profiling.

    Extremely large payloads skip caching to avoid turning a fast structural-only
    profile into a full memory scan. This keeps the optimization conservative.
    """
    try:
        A_payload = _matrix_payload_for_hash(case.A)
        b = np.asarray(case.b, dtype=float).reshape(-1)
        b_payload = np.ascontiguousarray(b).view(np.uint8)
        payload_bytes = int(A_payload["payload_bytes"]) + int(b_payload.nbytes)
        if payload_bytes > PROFILE_CACHE_MAX_PAYLOAD_BYTES:
            return None
        metadata_json = json.dumps(case.metadata.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        digest = hashlib.sha256()
        digest.update(case.case_id.encode("utf-8"))
        digest.update(metadata_json.encode("utf-8"))
        digest.update(str(A_payload["shape"]).encode("utf-8"))
        digest.update(str(A_payload["dtype"]).encode("utf-8"))
        for chunk in A_payload["chunks"]:
            digest.update(chunk)
        digest.update(str(b.shape).encode("utf-8"))
        digest.update(str(b.dtype).encode("utf-8"))
        digest.update(b_payload)
        return digest.hexdigest()
    except Exception:
        return None


def _matrix_payload_for_hash(A: Any) -> dict[str, Any]:
    if _is_sparse_like(A):
        csr = A.tocsr()
        chunks = (
            np.ascontiguousarray(csr.data).view(np.uint8),
            np.ascontiguousarray(csr.indices).view(np.uint8),
            np.ascontiguousarray(csr.indptr).view(np.uint8),
        )
        payload_bytes = sum(int(chunk.nbytes) for chunk in chunks)
        return {
            "shape": tuple(csr.shape),
            "dtype": csr.dtype,
            "chunks": chunks,
            "payload_bytes": payload_bytes,
        }
    dense = np.ascontiguousarray(np.asarray(A))
    payload = dense.view(np.uint8)
    return {
        "shape": tuple(dense.shape),
        "dtype": dense.dtype,
        "chunks": (payload,),
        "payload_bytes": int(payload.nbytes),
    }


def _is_sparse_like(A: Any) -> bool:
    return hasattr(A, "nnz") and hasattr(A, "tocsr")


def _nnz(A: Any) -> int:
    if _is_sparse_like(A):
        return int(A.nnz)
    return int(np.count_nonzero(np.asarray(A)))


def _fro_norm(A: Any) -> float:
    if _is_sparse_like(A):
        return float(np.sqrt(A.multiply(A).sum()))
    return float(np.linalg.norm(np.asarray(A), ord="fro"))


def _symmetry_error(A: Any) -> float:
    if A.shape[0] != A.shape[1]:
        return float("inf")
    diff = A - A.T
    return _fro_norm(diff) / max(_fro_norm(A), EPS)


def _diagonal_dominance_score(A: Any) -> float:
    n = A.shape[0]
    if n == 0:
        return 0.0
    if _is_sparse_like(A):
        abs_A = abs(A).tocsr()
        diag = np.abs(A.diagonal())
        row_sum = np.asarray(abs_A.sum(axis=1)).reshape(-1)
    else:
        dense = np.asarray(A)
        diag = np.abs(np.diag(dense))
        row_sum = np.sum(np.abs(dense), axis=1)
    off_diag_sum = row_sum - diag
    return float(np.mean(diag + EPS >= off_diag_sum))


def _diagonal_values(A: Any) -> np.ndarray:
    """Return available diagonal values as a dense vector for profiling features."""
    if A.shape[0] == 0 or A.shape[1] == 0:
        return np.array([], dtype=float)
    if _is_sparse_like(A):
        return np.asarray(A.diagonal(), dtype=float)
    return np.asarray(np.diag(np.asarray(A)), dtype=float)


def _diagonal_features(diagonal: np.ndarray) -> dict[str, float | int | str | None]:
    """Compute diagonal risk features consumed by learned ranking policies."""
    if diagonal.size == 0:
        return {
            "zero_diagonal_count": 0,
            "near_zero_diagonal_fraction": 0.0,
            "diagonal_min_abs": None,
            "diagonal_sign_pattern": "empty",
        }
    abs_diag = np.abs(diagonal)
    near_zero = abs_diag <= NEAR_ZERO_DIAGONAL_TOL
    positive = diagonal > NEAR_ZERO_DIAGONAL_TOL
    negative = diagonal < -NEAR_ZERO_DIAGONAL_TOL
    if bool(np.any(near_zero)):
        sign_pattern = "contains_zero"
    elif bool(np.all(positive)):
        sign_pattern = "all_positive"
    elif bool(np.all(negative)):
        sign_pattern = "all_negative"
    else:
        sign_pattern = "mixed_sign"
    return {
        "zero_diagonal_count": int(np.count_nonzero(near_zero)),
        "near_zero_diagonal_fraction": float(np.mean(near_zero)),
        "diagonal_min_abs": float(np.min(abs_diag)),
        "diagonal_sign_pattern": sign_pattern,
    }


def _row_norms(A: Any) -> np.ndarray:
    if _is_sparse_like(A):
        return np.sqrt(np.asarray(A.multiply(A).sum(axis=1)).reshape(-1))
    return np.linalg.norm(np.asarray(A), axis=1)


def _col_norms(A: Any) -> np.ndarray:
    if _is_sparse_like(A):
        return np.sqrt(np.asarray(A.multiply(A).sum(axis=0)).reshape(-1))
    return np.linalg.norm(np.asarray(A), axis=0)


def _norm_stats(values: np.ndarray) -> dict[str, float]:
    if values.size == 0:
        return {"min": 0.0, "max": 0.0, "mean": 0.0}
    return {
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "mean": float(np.mean(values)),
    }


def _stats_ratio(stats: dict[str, float]) -> float:
    """Compute a finite max/min ratio suitable for JSON artifacts and policies."""
    minimum = float(stats.get("min", 0.0) or 0.0)
    maximum = float(stats.get("max", 0.0) or 0.0)
    if maximum <= EPS:
        return 1.0
    if minimum <= EPS:
        return 1e15
    return float(maximum / minimum)


def _graph_features(A: Any) -> tuple[dict[str, Any], list[str]]:
    warnings: list[str] = []
    default = {
        "graph_component_count": None,
        "graph_largest_component_fraction": None,
        "graph_degree_stats": {},
    }
    try:
        if _is_sparse_like(A):
            if not scipy_available():
                warnings.append("graph_features_skipped_scipy_missing")
                return default, warnings
            import scipy.sparse as sp
            from scipy.sparse.csgraph import connected_components

            adjacency = A.copy().tocsr()
            adjacency.data = np.ones_like(adjacency.data, dtype=float)
            adjacency.setdiag(0.0)
            adjacency.eliminate_zeros()
            adjacency = adjacency + adjacency.T
            adjacency.data = np.ones_like(adjacency.data, dtype=float)
            adjacency.eliminate_zeros()
            component_count, labels = connected_components(adjacency, directed=False, return_labels=True)
            degrees = np.asarray(adjacency.sum(axis=1)).reshape(-1)
            if not sp.issparse(adjacency):
                degrees = np.asarray(adjacency).sum(axis=1)
        else:
            adjacency_dense = np.asarray(A) != 0
            np.fill_diagonal(adjacency_dense, False)
            adjacency_dense = np.logical_or(adjacency_dense, adjacency_dense.T)
            component_count, labels = _dense_connected_components(adjacency_dense)
            degrees = adjacency_dense.sum(axis=1).astype(float)

        component_sizes = np.bincount(np.asarray(labels, dtype=int)) if len(labels) else np.array([], dtype=int)
        largest_fraction = float(np.max(component_sizes) / max(A.shape[0], 1)) if component_sizes.size else 0.0
        return {
            "graph_component_count": int(component_count),
            "graph_largest_component_fraction": largest_fraction,
            "graph_degree_stats": _norm_stats(np.asarray(degrees, dtype=float)),
        }, warnings
    except Exception as exc:
        warnings.append(f"graph_features_failed:{type(exc).__name__}")
        return default, warnings


def _structural_rhs_compatibility_features(A: Any, b: Any) -> tuple[dict[str, Any], list[str]]:
    """Cheap row-level contradiction check for Ax=b.

    If a row of A is exactly zero while the corresponding RHS entry is nonzero,
    the equation contains 0 = b_i and is mathematically inconsistent. This check
    is cheap enough for large sparse matrices and complements dense least-squares
    checks used only on small/medium matrices.
    """
    default = {
        "zero_row_count": None,
        "zero_row_nonzero_rhs_count": None,
        "structural_rhs_compatibility_status": "unknown",
    }
    warnings: list[str] = []
    try:
        b_vec = np.asarray(b, dtype=float).reshape(-1)
        if A.shape[0] != b_vec.shape[0]:
            warnings.append("structural_rhs_dimension_mismatch")
            return default, warnings
        if _is_sparse_like(A):
            row_nnz = np.diff(A.tocsr().indptr)
            zero_rows = row_nnz == 0
        else:
            dense_A = np.asarray(A, dtype=float)
            zero_rows = np.linalg.norm(dense_A, axis=1) <= EPS
        zero_row_count = int(np.count_nonzero(zero_rows))
        zero_rhs_mismatch = zero_rows & (np.abs(b_vec) > NEAR_ZERO_DIAGONAL_TOL)
        zero_row_nonzero_rhs_count = int(np.count_nonzero(zero_rhs_mismatch))
        status = "inconsistent" if zero_row_nonzero_rhs_count > 0 else "compatible"
        if zero_row_nonzero_rhs_count > 0:
            warnings.append(f"structural_zero_row_nonzero_rhs:{zero_row_nonzero_rhs_count}")
        elif zero_row_count > 0:
            warnings.append(f"structural_zero_row_zero_rhs:{zero_row_count}")
        return {
            "zero_row_count": zero_row_count,
            "zero_row_nonzero_rhs_count": zero_row_nonzero_rhs_count,
            "structural_rhs_compatibility_status": status,
        }, warnings
    except Exception as exc:
        warnings.append(f"structural_rhs_compatibility_failed:{type(exc).__name__}")
        return default, warnings


def _rhs_compatibility_features(A: Any, b: Any) -> tuple[dict[str, Any], list[str]]:
    """Estimate whether Ax=b is compatible before recommending solvers.

    For small and medium systems we solve the dense least-squares problem and
    compute min_x ||Ax-b|| / ||b||. If that lower bound is already large, no
    solver/preconditioner choice can pass the deterministic true-residual
    validator. Large systems are skipped to keep matrix analysis inexpensive.
    """
    default = {
        "rank_estimate": None,
        "augmented_rank_estimate": None,
        "numerical_nullity_estimate": None,
        "rhs_compatibility_residual": None,
        "rhs_compatibility_status": "unknown",
    }
    warnings: list[str] = []
    if A.shape[0] != A.shape[1]:
        warnings.append("rhs_compatibility_skipped_nonsquare_matrix")
        return default, warnings
    if A.shape[0] > SPECTRAL_DENSE_LIMIT:
        warnings.append("rhs_compatibility_skipped_large_matrix")
        return default, warnings
    try:
        dense_A = A.toarray() if _is_sparse_like(A) else np.asarray(A, dtype=float)
        b_vec = np.asarray(b, dtype=float).reshape(-1)
        if dense_A.shape[0] != b_vec.shape[0]:
            warnings.append("rhs_compatibility_dimension_mismatch")
            return {
                **default,
                "rhs_compatibility_status": "inconsistent",
                "rhs_compatibility_residual": float("inf"),
            }, warnings
        if not np.all(np.isfinite(dense_A)) or not np.all(np.isfinite(b_vec)):
            warnings.append("rhs_compatibility_nonfinite_input")
            return default, warnings
        rank = int(np.linalg.matrix_rank(dense_A))
        augmented = np.column_stack([dense_A, b_vec])
        augmented_rank = int(np.linalg.matrix_rank(augmented))
        nullity = int(max(dense_A.shape[1] - rank, 0))
        solution, *_ = np.linalg.lstsq(dense_A, b_vec, rcond=None)
        if not np.all(np.isfinite(solution)):
            warnings.append("rhs_compatibility_nonfinite_solution")
            return default, warnings
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            residual = b_vec - dense_A @ solution
            relative_residual = float(
                np.linalg.norm(residual) / max(np.linalg.norm(b_vec), EPS)
            )
        if not np.all(np.isfinite(residual)) or not np.isfinite(relative_residual):
            warnings.append("rhs_compatibility_nonfinite_residual")
            return default, warnings
        hard_inconsistent_threshold = 1e-6
        borderline_threshold = 1e-10
        status = "inconsistent" if relative_residual > hard_inconsistent_threshold else "compatible"
        if status == "inconsistent":
            warnings.append(f"rhs_inconsistent_min_relative_residual:{relative_residual:.6e}")
        elif relative_residual > borderline_threshold:
            warnings.append(f"rhs_compatibility_borderline_min_relative_residual:{relative_residual:.6e}")
        elif nullity > 0:
            warnings.append("rhs_compatible_but_solution_not_unique")
        return {
            "rank_estimate": rank,
            "augmented_rank_estimate": augmented_rank,
            "numerical_nullity_estimate": nullity,
            "rhs_compatibility_residual": relative_residual,
            "rhs_compatibility_status": status,
        }, warnings
    except Exception as exc:
        warnings.append(f"rhs_compatibility_failed:{type(exc).__name__}")
        return default, warnings


def _dense_connected_components(adjacency: np.ndarray) -> tuple[int, np.ndarray]:
    n = adjacency.shape[0]
    labels = -np.ones(n, dtype=int)
    component_id = 0
    for start in range(n):
        if labels[start] != -1:
            continue
        stack = [start]
        labels[start] = component_id
        while stack:
            node = stack.pop()
            for neighbor in np.flatnonzero(adjacency[node]):
                if labels[neighbor] == -1:
                    labels[neighbor] = component_id
                    stack.append(int(neighbor))
        component_id += 1
    return component_id, labels


def _spectral_features(A: Any, symmetry_error: float) -> tuple[dict[str, float | None], list[str]]:
    warnings: list[str] = []
    features: dict[str, float | None] = {
        "condition_estimate": None,
        "eig_min_estimate": None,
        "eig_max_estimate": None,
    }
    n_rows, n_cols = A.shape
    if n_rows != n_cols:
        warnings.append("spectral_features_skipped_nonsquare")
        return features, warnings
    if n_rows > SPECTRAL_DENSE_LIMIT:
        warnings.append("spectral_features_skipped_large_matrix")
        return features, warnings

    try:
        dense = A.toarray() if _is_sparse_like(A) else np.asarray(A)
        condition_estimate = float(np.linalg.cond(dense))
        if np.isfinite(condition_estimate):
            features["condition_estimate"] = condition_estimate
        else:
            warnings.append("condition_estimate_nonfinite")

        if symmetry_error <= SYMMETRY_TOL:
            eigenvalues = np.linalg.eigvalsh(dense)
            eig_min = float(np.min(eigenvalues))
            eig_max = float(np.max(eigenvalues))
            if np.isfinite(eig_min) and np.isfinite(eig_max):
                features["eig_min_estimate"] = eig_min
                features["eig_max_estimate"] = eig_max
            else:
                warnings.append("eigenvalue_estimate_nonfinite")
        else:
            warnings.append("eigenvalue_estimate_skipped_nonsymmetric")
    except Exception as exc:
        warnings.append(f"spectral_features_failed:{type(exc).__name__}")
    return features, warnings


def _metadata_conflicts(
    case: MatrixCase,
    symmetry_error: float,
    spectral_features: dict[str, float | None],
    compatibility_features: dict[str, Any] | None = None,
) -> list[str]:
    conflicts: list[str] = []
    if case.metadata.is_symmetric is True and symmetry_error > SYMMETRY_TOL:
        conflicts.append("metadata_symmetric_but_matrix_nonsymmetric")
    if case.metadata.is_spd is True and symmetry_error > SYMMETRY_TOL:
        conflicts.append("metadata_spd_but_matrix_nonsymmetric")
    eig_min = spectral_features.get("eig_min_estimate")
    if case.metadata.is_spd is True and eig_min is not None and eig_min <= SYMMETRY_TOL:
        conflicts.append("metadata_spd_but_matrix_has_nonpositive_eigenvalue")
    if case.metadata.is_symmetric is False and symmetry_error <= SYMMETRY_TOL:
        conflicts.append("metadata_nonsymmetric_but_matrix_symmetric")
    conflicts.extend(_nullspace_conflicts(case, compatibility_features))
    return conflicts


def _nullspace_conflicts(
    case: MatrixCase,
    compatibility_features: dict[str, Any] | None,
) -> list[str]:
    """Cross-check a declared null space against the measured nullity.

    ``has_nullspace`` is published to the model as a public metadata claim, so it
    is checked like the other published claims. The rank estimate only exists
    below :data:`SPECTRAL_DENSE_LIMIT`; above it an unverifiable claim is neither
    confirmed nor contradicted, and the caller reports that separately.
    """
    declared = case.metadata.has_nullspace
    if declared is None or compatibility_features is None:
        return []
    nullity = compatibility_features.get("numerical_nullity_estimate")
    if nullity is None:
        return []
    if declared is True and nullity == 0:
        return ["metadata_nullspace_but_matrix_full_rank"]
    if declared is False and nullity > 0:
        return ["metadata_full_rank_but_matrix_singular"]
    return []


def _spd_confidence(
    case: MatrixCase,
    symmetry_error: float,
    metadata_conflicts: list[str],
    spectral_features: dict[str, float | None],
) -> str:
    if metadata_conflicts:
        return "low"
    eig_min = spectral_features.get("eig_min_estimate")
    if eig_min is not None and eig_min <= SYMMETRY_TOL:
        return "low"
    if case.metadata.is_spd is True and symmetry_error <= SYMMETRY_TOL:
        return "high"
    if case.metadata.is_spd is False:
        return "low"
    if symmetry_error <= SYMMETRY_TOL:
        return "medium"
    return "low"

from __future__ import annotations
import hashlib
from pathlib import Path
from typing import Any, Literal
from pydantic import Field
from atsolver.config import get_project_paths
from atsolver.benchmark.case import MatrixCase
from atsolver.benchmark.loaders import load_matrix_market, load_suitesparse_mat
from atsolver.schemas import ProblemMetadata, StrictModel


class BenchmarkCaseSpec(StrictModel):
    case_id: str
    generator: Literal["matrix_market", "mfem_assembly"]
    params: dict[str, Any] = Field(default_factory=dict)


def materialize_case(spec: BenchmarkCaseSpec) -> MatrixCase:
    if spec.generator == "matrix_market":
        matrix_path = _resolve_project_path(str(spec.params["matrix_path"]))
        expected_sha256 = spec.params.get("file_sha256")
        if expected_sha256 is not None:
            observed_sha256 = compute_sha256(matrix_path)
            if observed_sha256 != expected_sha256:
                raise ValueError(
                    f"matrix file SHA-256 mismatch: {matrix_path}: "
                    f"expected={expected_sha256}, observed={observed_sha256}"
                )
        rhs_param = spec.params.get("rhs_path")
        rhs_path = _resolve_project_path(str(rhs_param)) if rhs_param else None
        metadata_payload = dict(spec.params.get("metadata", {}))
        metadata_payload.setdefault("source", str(matrix_path))
        metadata_payload.setdefault("family", "matrix_market")
        loader = load_suitesparse_mat if matrix_path.suffix == ".mat" else load_matrix_market
        return _apply_declared_rhs(
            _apply_operator_variant(
                _apply_metadata_overlay(
                    loader(
                        spec.case_id,
                        matrix_path=matrix_path,
                        rhs_path=rhs_path,
                        metadata=ProblemMetadata(**metadata_payload),
                    ),
                    spec.params.get("metadata"),
                ),
                spec.params,
            ),
            spec.params,
        )
    if spec.generator == "mfem_assembly":
        from atsolver.benchmark.mfem_inputs import load_prepared_mfem_case

        return _apply_declared_rhs(
            _apply_operator_variant(
                _apply_metadata_overlay(
                    load_prepared_mfem_case(
                        case_id=spec.case_id,
                        family=str(spec.params["family"]),
                        cells=int(spec.params["cells"]),
                        coefficients=dict(spec.params.get("coefficients") or {}),
                        expected_file_sha256s=(
                            dict(spec.params["expected_file_sha256s"])
                            if spec.params.get("expected_file_sha256s")
                            else None
                        ),
                    ),
                    spec.params.get("metadata"),
                ),
                spec.params,
            ),
            spec.params,
        )
    raise ValueError(f"unsupported case generator: {spec.generator}")


def _apply_metadata_overlay(case: MatrixCase, metadata: Any) -> MatrixCase:
    if not metadata:
        return case
    payload = case.metadata.model_dump(exclude_none=True)
    payload.update(dict(metadata))
    case.metadata = ProblemMetadata(**payload)
    return case


def _apply_declared_rhs(case: MatrixCase, params: dict[str, Any]) -> MatrixCase:

    protocol = params.get("rhs_protocol")
    if protocol != "seeded_gaussian":
        return case
    from atsolver.benchmark.rhs import case_with_rhs_seed

    return case_with_rhs_seed(
        case,
        int(params["rhs_seed"]),
        suffix=f"rhs_seed{int(params['rhs_seed'])}",
    )


def _apply_operator_variant(case: MatrixCase, params: dict[str, Any]) -> MatrixCase:

    import numpy as np

    relative = params.get("operator_diagonal_shift_relative")
    if relative is None:
        return case
    relative = float(relative)
    if not np.isfinite(relative) or relative < 0.0:
        raise ValueError("operator_diagonal_shift_relative must be finite and nonnegative")

    import scipy.sparse as sp

    matrix = sp.csr_matrix(case.A, dtype=np.float64)
    diagonal = np.asarray(matrix.diagonal(), dtype=np.float64)
    scale = float(np.max(np.abs(diagonal))) if diagonal.size else 0.0
    if scale == 0.0 and matrix.nnz:
        scale = float(np.max(np.abs(matrix.data)))
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError("cannot scale an operator variant from an all-zero matrix")
    shifted = matrix + (relative * scale) * sp.identity(matrix.shape[0], format="csr", dtype=np.float64)
    shifted.sum_duplicates()
    shifted.sort_indices()
    return MatrixCase(
        case_id=case.case_id,
        A=shifted,
        b=np.asarray(case.b, dtype=np.float64).copy(),
        metadata=case.metadata,
    )


def _resolve_project_path(path: str) -> Path:
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    return get_project_paths().root / candidate


def compute_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

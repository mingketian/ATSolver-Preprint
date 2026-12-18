"""Executable user-input normalization into the single formal workload path."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Literal
from urllib.parse import unquote, urlparse

import numpy as np
from pydantic import Field, model_validator

from agentic_solver.benchmark.cases import BenchmarkCaseSpec, list_suite
from agentic_solver.formal_protocol.schemas import FormalWorkload, Regime, WorkloadContract
from agentic_solver.schemas import ProblemMetadata, StrictModel


class FormalUserInput(StrictModel):
    """Serializable input accepted by the production and benchmark controller."""

    input_id: str
    source_type: Literal["benchmark", "matrix_market", "sparse_npz"]
    benchmark_suite: str | None = None
    benchmark_case_ids: list[str] = Field(default_factory=list)
    matrix_uris: list[str] = Field(default_factory=list)
    rhs_uris: list[str] = Field(default_factory=list)
    metadata: list[ProblemMetadata] = Field(default_factory=list)
    natural_language_context: str | None = None
    regime_hint: Regime | None = None
    contract: WorkloadContract

    @model_validator(mode="after")
    def validate_source(self) -> "FormalUserInput":
        if self.source_type == "benchmark":
            if not self.benchmark_suite or not self.benchmark_case_ids:
                raise ValueError("benchmark source requires a suite and one or more case IDs")
            if self.matrix_uris:
                raise ValueError("benchmark source cannot also declare matrix URIs")
        elif not self.matrix_uris:
            raise ValueError("file-backed source requires one or more matrix URIs")
        if self.metadata and len(self.metadata) not in {1, self.contract.system_count}:
            raise ValueError("metadata must be empty, shared, or aligned with sequence systems")
        return self


def build_formal_workload(problem: FormalUserInput) -> FormalWorkload:
    """Resolve a user source without exposing source identity to the LLM card."""
    case_specs = (
        _benchmark_specs(problem)
        if problem.source_type == "benchmark"
        else _file_specs(problem)
    )
    inferred = _infer_regime(len(case_specs), problem.contract.rhs_count)
    if problem.regime_hint is not None and problem.regime_hint != inferred:
        raise ValueError(
            f"regime hint {problem.regime_hint} conflicts with data-derived regime {inferred}"
        )
    if problem.contract.regime != inferred:
        raise ValueError(
            f"contract regime {problem.contract.regime} conflicts with data-derived regime {inferred}"
        )
    expected_systems = len(case_specs) if inferred == "Q" else 1
    if problem.contract.system_count != expected_systems:
        raise ValueError("contract system_count conflicts with the materialized matrix sequence")
    rhs_paths = [_local_path(uri) for uri in problem.rhs_uris]
    expected_members = problem.contract.system_count * problem.contract.rhs_count
    if rhs_paths and len(rhs_paths) != expected_members:
        raise ValueError("explicit RHS inputs must align with every system/RHS member")
    provenance = (
        [
            hashlib.sha256(spec.model_dump_json().encode("utf-8")).hexdigest()
            for spec in case_specs
        ]
        if problem.source_type == "benchmark"
        else [_sha256_file(_matrix_path_from_spec(spec)) for spec in case_specs]
    )
    return FormalWorkload(
        workload_id=f"user_{hashlib.sha256(problem.input_id.encode('utf-8')).hexdigest()[:16]}",
        contract=problem.contract,
        case_specs=case_specs,
        rhs_seeds=(
            list(range(problem.contract.rhs_count))
            if inferred == "M" and not rhs_paths
            else [0]
        ),
        rhs_paths=[str(path) for path in rhs_paths],
        provenance_sha256s=provenance,
        rhs_provenance_sha256s=[_sha256_file(path) for path in rhs_paths],
        natural_language_context=problem.natural_language_context,
    )


def persist_direct_sparse_input(
    *,
    input_id: str,
    matrices: list[Any],
    rhs_by_system: list[Any],
    contract: WorkloadContract,
    artifact_dir: Path,
    metadata: list[ProblemMetadata] | None = None,
    natural_language_context: str | None = None,
) -> FormalUserInput:
    """Persist in-memory A/B into hashable NPZ/NPY artifacts before isolation."""
    if len(matrices) != contract.system_count or len(rhs_by_system) != contract.system_count:
        raise ValueError("direct matrices and RHS blocks must align with contract.system_count")
    from scipy.sparse import csr_matrix, save_npz

    artifact_dir.mkdir(parents=True, exist_ok=True)
    matrix_paths: list[str] = []
    rhs_paths: list[str] = []
    for system_index, (matrix, rhs_block) in enumerate(
        zip(matrices, rhs_by_system, strict=True)
    ):
        matrix_path = artifact_dir / f"matrix_{system_index}.npz"
        save_npz(matrix_path, csr_matrix(matrix))
        matrix_paths.append(str(matrix_path.resolve()))
        rhs_array = np.asarray(rhs_block, dtype=float)
        if rhs_array.ndim == 1:
            rhs_array = rhs_array.reshape(-1, 1)
        if rhs_array.ndim != 2 or rhs_array.shape[1] != contract.rhs_count:
            raise ValueError("each direct RHS block must have shape (n, contract.rhs_count)")
        if rhs_array.shape[0] != matrices[system_index].shape[0]:
            raise ValueError("direct RHS row count does not match matrix dimension")
        for rhs_index in range(contract.rhs_count):
            rhs_path = artifact_dir / f"rhs_{system_index}_{rhs_index}.npy"
            np.save(rhs_path, rhs_array[:, rhs_index], allow_pickle=False)
            rhs_paths.append(str(rhs_path.resolve()))
    return FormalUserInput(
        input_id=input_id,
        source_type="sparse_npz",
        matrix_uris=matrix_paths,
        rhs_uris=rhs_paths,
        metadata=list(metadata or []),
        natural_language_context=natural_language_context,
        regime_hint=contract.regime,
        contract=contract,
    )


def _benchmark_specs(problem: FormalUserInput) -> list[BenchmarkCaseSpec]:
    suite = {spec.case_id: spec for spec in list_suite(str(problem.benchmark_suite))}
    missing = [case_id for case_id in problem.benchmark_case_ids if case_id not in suite]
    if missing:
        raise ValueError(f"unknown benchmark cases: {missing}")
    return [suite[case_id] for case_id in problem.benchmark_case_ids]


def _file_specs(problem: FormalUserInput) -> list[BenchmarkCaseSpec]:
    generator = "matrix_market" if problem.source_type == "matrix_market" else "sparse_npz"
    specs = []
    for index, uri in enumerate(problem.matrix_uris):
        path = _local_path(uri)
        metadata = (
            problem.metadata[index if len(problem.metadata) > 1 else 0]
            if problem.metadata
            else ProblemMetadata(source="user_file")
        )
        specs.append(
            BenchmarkCaseSpec(
                case_id=f"user_matrix_{index}",
                generator=generator,
                params={
                    "matrix_path": str(path),
                    "metadata": metadata.model_dump(exclude_none=True),
                },
            )
        )
    return specs


def _infer_regime(matrix_count: int, rhs_count: int) -> Regime:
    if matrix_count > 1:
        return "Q"
    return "M" if rhs_count > 1 else "S"


def _local_path(uri: str) -> Path:
    parsed = urlparse(uri)
    if parsed.scheme not in {"", "file"}:
        raise ValueError(
            "remote URI execution is fail-closed; download, checksum, and freeze the file first"
        )
    path = Path(unquote(parsed.path) if parsed.scheme == "file" else uri).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"input artifact does not exist: {path}")
    return path


def _matrix_path_from_spec(spec: BenchmarkCaseSpec) -> Path:
    value = spec.params.get("matrix_path")
    if value is None:
        raise ValueError("file-backed formal input is missing matrix_path")
    return Path(str(value))


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

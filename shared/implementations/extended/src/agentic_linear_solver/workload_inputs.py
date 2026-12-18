"""Trusted construction and binding of same-matrix RHS workloads.

This module is the only convenience layer that turns numerical arrays into the
strict common workload contract.  It computes anonymous matrix/RHS summaries
from the exact canonical arrays, binds private hashes, and never accepts a
model-supplied feature or resource limit.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import os
from pathlib import Path
import stat
from typing import Any, Mapping

import numpy as np
import scipy.io
import scipy.sparse as sp

from .hypredrive_backend import load_matrix
from .metrics import stable_l2_norm
from .v3_design import canonical_array_sha256, canonical_csr_sha256
from .workload_contract import (
    PUBLIC_PROBLEM_SCHEMA,
    CoverageRule,
    WorkloadBudget,
    WorkloadContractError,
    WorkloadDescriptor,
    canonical_json,
    canonical_sha256,
)


WORKLOAD_INPUT_BUILDER_SCHEMA = "autopcg-workload-input-builder-v1"
LEGAL_CLASSES = {
    "assembled_spd",
    "assembled_symmetric_indefinite",
    "assembled_nonsymmetric",
    "assembled_unknown",
}
_PREVALIDATED_CANONICAL_TOKEN = object()


class WorkloadInputError(ValueError):
    """Numerical inputs or their trusted structural declaration are invalid."""


def _sha256_fd(descriptor: int) -> str:
    digest = hashlib.sha256()
    try:
        os.lseek(descriptor, 0, os.SEEK_SET)
        while True:
            chunk = os.read(descriptor, 1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
        os.lseek(descriptor, 0, os.SEEK_SET)
    except OSError as exc:
        raise WorkloadInputError("trusted input file cannot be hashed") from exc
    return digest.hexdigest()


@dataclass(frozen=True)
class _TrustedInputFileBinding:
    """Stable identity for a file decoded by the isolated trusted worker."""

    label: str
    requested_path: Path
    resolved_path: Path
    device: int
    inode: int
    size: int
    sha256: str

    @classmethod
    def bind(cls, path: Path, *, label: str) -> "_TrustedInputFileBinding":
        requested = path.absolute()
        try:
            before = requested.lstat()
        except OSError as exc:
            raise WorkloadInputError(f"{label} is unavailable") from exc
        if requested.is_symlink() or not stat.S_ISREG(before.st_mode):
            raise WorkloadInputError(
                f"{label} must be a regular non-symlink file"
            )
        if before.st_size < 1:
            raise WorkloadInputError(f"{label} must be nonempty")
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        try:
            descriptor = os.open(requested, flags)
        except OSError as exc:
            raise WorkloadInputError(f"{label} cannot be opened safely") from exc
        try:
            opened = os.fstat(descriptor)
            if not stat.S_ISREG(opened.st_mode) or (
                opened.st_dev,
                opened.st_ino,
                opened.st_size,
            ) != (before.st_dev, before.st_ino, before.st_size):
                raise WorkloadInputError(f"{label} changed while being bound")
            digest = _sha256_fd(descriptor)
        finally:
            os.close(descriptor)
        return cls(
            label=label,
            requested_path=requested,
            resolved_path=requested.resolve(strict=True),
            device=int(before.st_dev),
            inode=int(before.st_ino),
            size=int(before.st_size),
            sha256=digest,
        )

    def verify(self) -> None:
        try:
            current = self.requested_path.lstat()
            if self.requested_path.is_symlink() or not stat.S_ISREG(
                current.st_mode
            ):
                raise OSError("file kind changed")
            if self.requested_path.resolve(strict=True) != self.resolved_path:
                raise OSError("resolved path changed")
            if (current.st_dev, current.st_ino, current.st_size) != (
                self.device,
                self.inode,
                self.size,
            ):
                raise OSError("file identity or size changed")
            descriptor = os.open(
                self.requested_path,
                os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0),
            )
            try:
                opened = os.fstat(descriptor)
                if (
                    opened.st_dev,
                    opened.st_ino,
                    opened.st_size,
                ) != (self.device, self.inode, self.size):
                    raise OSError("opened file identity changed")
                if _sha256_fd(descriptor) != self.sha256:
                    raise OSError("file content changed")
            finally:
                os.close(descriptor)
        except OSError as exc:
            raise WorkloadInputError(
                f"{self.label} changed after trusted decoding"
            ) from exc


def _finite_nonnegative(value: Any, *, label: str) -> float:
    if type(value) not in {int, float}:
        raise WorkloadInputError(f"{label} must be numeric")
    result = float(value)
    if not math.isfinite(result) or result < 0.0:
        raise WorkloadInputError(f"{label} must be finite and nonnegative")
    return result


def canonicalize_rhs_values(value: Any, *, n: int) -> np.ndarray:
    """Return a finite real Fortran-order ``(n, K)`` RHS matrix."""

    if sp.issparse(value):
        value = value.toarray()
    raw = np.asarray(value)
    if np.iscomplexobj(raw) or not np.issubdtype(raw.dtype, np.number):
        raise WorkloadInputError("RHS values must be real numeric values")
    if raw.ndim == 1:
        raw = raw.reshape(n, 1) if raw.shape == (n,) else raw
    if raw.ndim != 2 or raw.shape[0] != n or raw.shape[1] < 1:
        raise WorkloadInputError("RHS values must have exact shape (n, K), K>=1")
    output = np.array(raw, dtype=np.float64, order="F", copy=True)
    if not np.all(np.isfinite(output)):
        raise WorkloadInputError("RHS values must be finite")
    output.setflags(write=False)
    return output


def _validate_canonical_shared_arrays(
    matrix: Any,
    rhs_values: Any,
    *,
    require_readonly: bool,
) -> tuple[sp.csr_matrix, np.ndarray]:
    """Validate the exact no-copy representation used inside the worker."""

    if not sp.isspmatrix_csr(matrix):
        raise WorkloadInputError("shared matrix must be an exact CSR matrix")
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or matrix.shape[0] < 1:
        raise WorkloadInputError("shared matrix must be nonempty and square")
    if matrix.data.dtype != np.dtype(np.float64):
        raise WorkloadInputError("shared matrix data must use native float64")
    if (
        matrix.data.ndim != 1
        or matrix.indices.ndim != 1
        or matrix.indptr.ndim != 1
        or not np.issubdtype(matrix.indices.dtype, np.integer)
        or not np.issubdtype(matrix.indptr.dtype, np.integer)
        or not matrix.data.flags.c_contiguous
        or not matrix.indices.flags.c_contiguous
        or not matrix.indptr.flags.c_contiguous
        or matrix.indptr.shape != (matrix.shape[0] + 1,)
        or matrix.indices.shape != (matrix.nnz,)
        or matrix.data.shape != (matrix.nnz,)
        or matrix.indptr[0] != 0
        or matrix.indptr[-1] != matrix.nnz
        or np.any(matrix.indptr[1:] < matrix.indptr[:-1])
        or np.any(matrix.indices < 0)
        or np.any(matrix.indices >= matrix.shape[1])
    ):
        raise WorkloadInputError("shared matrix CSR structure is invalid")
    if matrix.nnz < 1 or np.any(matrix.data == 0.0) or not np.all(
        np.isfinite(matrix.data)
    ):
        raise WorkloadInputError(
            "shared matrix must contain finite canonical nonzeros"
        )
    for row in range(matrix.shape[0]):
        start = int(matrix.indptr[row])
        stop = int(matrix.indptr[row + 1])
        if stop - start > 1 and np.any(
            matrix.indices[start + 1 : stop] <= matrix.indices[start : stop - 1]
        ):
            raise WorkloadInputError(
                "shared matrix indices must be sorted and duplicate-free"
            )
    if not matrix.has_sorted_indices or not matrix.has_canonical_format:
        raise WorkloadInputError("shared matrix is not canonical CSR")

    rhs = rhs_values
    if type(rhs) is not np.ndarray:
        raise WorkloadInputError("shared RHS must be an exact dense array")
    if (
        rhs.dtype != np.dtype(np.float64)
        or rhs.ndim != 2
        or rhs.shape[0] != matrix.shape[0]
        or rhs.shape[1] < 1
        or not rhs.flags.f_contiguous
        or not np.all(np.isfinite(rhs))
    ):
        raise WorkloadInputError(
            "shared RHS must be finite native float64 Fortran-order (n,K)"
        )
    if require_readonly and (
        matrix.data.flags.writeable
        or matrix.indices.flags.writeable
        or matrix.indptr.flags.writeable
        or rhs.flags.writeable
    ):
        raise WorkloadInputError("shared matrix and RHS buffers must be read-only")
    return matrix, rhs


def _freeze_canonical_shared_arrays(
    matrix: sp.csr_matrix, rhs_values: np.ndarray
) -> None:
    for array in (matrix.data, matrix.indices, matrix.indptr, rhs_values):
        try:
            array.setflags(write=False)
        except ValueError as exc:
            raise WorkloadInputError(
                "canonical shared input buffers cannot be made read-only"
            ) from exc


def _canonical_shared_csr_sha256(matrix: sp.csr_matrix) -> str:
    """Hash already-canonical CSR without mutating or cloning its buffers."""

    digest = hashlib.sha256()
    digest.update(b"atsolver-canonical-csr-v1\0")

    def update_array(value: Any, dtype: str) -> None:
        raw = np.asarray(value)
        for start in range(0, raw.size, 131072):
            block = np.ascontiguousarray(
                raw[start : start + 131072], dtype=np.dtype(dtype)
            )
            digest.update(memoryview(block).cast("B"))

    update_array(np.asarray(matrix.shape), "<i8")
    update_array(matrix.indptr, "<i8")
    update_array(matrix.indices, "<i8")
    update_array(matrix.data, "<f8")
    return digest.hexdigest()


def load_rhs_values(path: Path, *, n: int) -> np.ndarray:
    """Load a dense RHS vector/block without guessing orientation."""

    try:
        info = path.lstat()
    except OSError as exc:
        raise WorkloadInputError("RHS input is unavailable") from exc
    if path.is_symlink() or not path.is_file() or info.st_size < 1:
        raise WorkloadInputError("RHS input must be a nonempty regular file")
    try:
        if path.suffix.lower() == ".npy":
            raw = np.load(path, allow_pickle=False)
        elif path.suffix.lower() == ".mtx":
            raw = scipy.io.mmread(path, spmatrix=True)
        else:
            raw = np.loadtxt(path, dtype=np.float64)
    except (OSError, ValueError, TypeError) as exc:
        raise WorkloadInputError("RHS input cannot be decoded") from exc
    return canonicalize_rhs_values(raw, n=n)


def _structurally_symmetric(matrix: sp.csr_matrix) -> bool:
    pattern = matrix.copy()
    pattern.data = np.ones(pattern.nnz, dtype=np.int8)
    difference = (pattern - pattern.T).tocsr()
    difference.eliminate_zeros()
    return difference.nnz == 0


def _public_problem_card(
    matrix: sp.csr_matrix,
    *,
    trusted_legal_class: str,
    trusted_spd_certified: bool,
    symmetry_gate: float,
) -> dict[str, Any]:
    if trusted_legal_class not in LEGAL_CLASSES:
        raise WorkloadInputError("trusted legal class is unsupported")
    if type(trusted_spd_certified) is not bool:
        raise WorkloadInputError("trusted_spd_certified must be boolean")
    if trusted_spd_certified != (trusted_legal_class == "assembled_spd"):
        raise WorkloadInputError(
            "only assembled_spd may carry the trusted SPD certificate"
        )
    n = int(matrix.shape[0])
    row_counts = np.diff(matrix.indptr).astype(np.float64)
    quantiles = np.quantile(
        row_counts, [0.0, 0.25, 0.5, 0.75, 1.0], method="linear"
    )
    diagonal = np.asarray(matrix.diagonal(), dtype=np.float64)
    absolute_diagonal = np.abs(diagonal)
    nonzero_diagonal = absolute_diagonal[absolute_diagonal > 0.0]
    if nonzero_diagonal.size:
        min_nonzero = float(np.min(nonzero_diagonal))
        max_abs = float(np.max(nonzero_diagonal))
        dynamic_range = max_abs / min_nonzero
        saturated = not math.isfinite(dynamic_range)
        if saturated:
            dynamic_range = float(np.finfo(np.float64).max)
    else:
        min_nonzero = None
        max_abs = 0.0
        dynamic_range = None
        saturated = False

    frobenius = stable_l2_norm(matrix.data)
    row_abs_sums = np.asarray(np.abs(matrix).sum(axis=1)).reshape(-1)
    infinity = float(np.max(row_abs_sums))
    difference = (matrix - matrix.T).tocsr()
    difference.eliminate_zeros()
    symmetry_error = stable_l2_norm(difference.data) / max(frobenius, 1.0e-30)
    structural = _structurally_symmetric(matrix)
    if not all(math.isfinite(value) for value in (frobenius, infinity, symmetry_error)):
        raise WorkloadInputError("matrix summaries are non-finite")
    declared_symmetric = trusted_legal_class in {
        "assembled_spd",
        "assembled_symmetric_indefinite",
    }
    if declared_symmetric and (not structural or symmetry_error > symmetry_gate):
        raise WorkloadInputError(
            "trusted symmetric class disagrees with the canonical matrix"
        )
    if trusted_legal_class == "assembled_nonsymmetric" and (
        structural and symmetry_error <= symmetry_gate
    ):
        raise WorkloadInputError(
            "trusted nonsymmetric class disagrees with the canonical matrix"
        )

    return {
        "schema_version": PUBLIC_PROBLEM_SCHEMA,
        "n": n,
        "ncols": n,
        "nnz": int(matrix.nnz),
        "storage_proxy_bytes": int(
            matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes
        ),
        "row_nnz": {
            "min": int(quantiles[0]),
            "q25": float(quantiles[1]),
            "median": float(quantiles[2]),
            "q75": float(quantiles[3]),
            "max": int(quantiles[4]),
            "mean": float(matrix.nnz / n),
        },
        "trusted_symmetry": {
            "relative_error": float(symmetry_error),
            "structurally_symmetric": structural,
            "legal_class": trusted_legal_class,
            "spd_certified": trusted_spd_certified,
        },
        "diagonal": {
            "zero_count": int(np.count_nonzero(diagonal == 0.0)),
            "min_nonzero_abs": min_nonzero,
            "max_abs": max_abs,
            "dynamic_range": dynamic_range,
            "dynamic_range_saturated": saturated,
        },
        "operator_norms": {
            "frobenius_norm": float(frobenius),
            "infinity_norm": infinity,
        },
    }


def _rhs_statistics(
    rhs_values: np.ndarray, *, near_zero_threshold: float
) -> tuple[tuple[float, ...], tuple[float | None, ...], tuple[float | None, ...]]:
    norms = tuple(
        float(stable_l2_norm(rhs_values[:, index]))
        for index in range(rhs_values.shape[1])
    )
    if any(not math.isfinite(value) for value in norms):
        raise WorkloadInputError("RHS norms are non-finite")
    cosines: list[float | None] = []
    differences: list[float | None] = []
    for index in range(1, rhs_values.shape[1]):
        left_norm = norms[index - 1]
        right_norm = norms[index]
        if left_norm <= near_zero_threshold or right_norm <= near_zero_threshold:
            cosines.append(None)
            differences.append(None)
            continue
        left = rhs_values[:, index - 1]
        right = rhs_values[:, index]
        cosine = float(np.dot(left / left_norm, right / right_norm))
        if not math.isfinite(cosine) or cosine < -1.0 - 1.0e-12 or cosine > 1.0 + 1.0e-12:
            raise WorkloadInputError("RHS cosine similarity is numerically invalid")
        cosine = min(1.0, max(-1.0, cosine))
        pair_scale = max(left_norm, right_norm)
        difference = float(stable_l2_norm((left - right) / pair_scale))
        if not math.isfinite(difference):
            raise WorkloadInputError("RHS normalized difference is non-finite")
        cosines.append(cosine)
        differences.append(difference)
    return norms, tuple(cosines), tuple(differences)


@dataclass(frozen=True)
class BoundWorkloadInputs:
    """Private canonical arrays paired with their immutable public contract."""

    matrix: sp.csr_matrix
    rhs_values: np.ndarray
    descriptor: WorkloadDescriptor

    def __post_init__(self) -> None:
        self.revalidate()

    @classmethod
    def _from_builder(
        cls,
        matrix: sp.csr_matrix,
        rhs_values: np.ndarray,
        descriptor: WorkloadDescriptor,
    ) -> "BoundWorkloadInputs":
        """Avoid repeating work just completed by the trusted builder."""

        value = object.__new__(cls)
        object.__setattr__(value, "matrix", matrix)
        object.__setattr__(value, "rhs_values", rhs_values)
        object.__setattr__(value, "descriptor", descriptor)
        return value

    def revalidate(self) -> None:
        """Recompute hashes and every public numerical summary from bound arrays."""

        if canonical_csr_sha256(self.matrix.copy()) != self.descriptor.operator_sha256:
            raise WorkloadInputError("bound matrix hash disagrees with descriptor")
        hashes = tuple(
            canonical_array_sha256(self.rhs_values[:, index])
            for index in range(self.rhs_values.shape[1])
        )
        if hashes != self.descriptor.rhs_sha256:
            raise WorkloadInputError("bound RHS hashes disagree with descriptor")
        declared_symmetry = self.descriptor.public_problem["trusted_symmetry"]
        recomputed_problem = _public_problem_card(
            self.matrix,
            trusted_legal_class=str(declared_symmetry["legal_class"]),
            trusted_spd_certified=bool(declared_symmetry["spd_certified"]),
            symmetry_gate=self.descriptor.trusted_symmetry_gate,
        )
        if canonical_json(recomputed_problem) != canonical_json(
            self.descriptor.public_problem
        ):
            raise WorkloadInputError(
                "bound matrix summaries disagree with descriptor public_problem"
            )
        norms, cosines, differences = _rhs_statistics(
            self.rhs_values,
            near_zero_threshold=self.descriptor.rhs_near_zero_threshold,
        )
        if (
            canonical_json(list(norms))
            != canonical_json(list(self.descriptor.rhs_l2_norms))
            or canonical_json(list(cosines))
            != canonical_json(
                list(self.descriptor.rhs_adjacent_cosine_similarities)
            )
            or canonical_json(list(differences))
            != canonical_json(
                list(self.descriptor.rhs_adjacent_normalized_l2_differences)
            )
        ):
            raise WorkloadInputError(
                "bound RHS summaries disagree with descriptor"
            )


@dataclass(frozen=True)
class _PrevalidatedSharedWorkloadInputs:
    """Worker-only, immutable numerical inputs shared by backend factories.

    This object is deliberately not part of the package's public API.  It is
    produced only after the isolated worker has bound both source files,
    decoded them once, recomputed the complete descriptor, and frozen every
    numerical buffer.  Factories still recheck the cheap representation,
    hashes, descriptor dimensions, and file identities before using it.
    """

    matrix: sp.csr_matrix
    rhs_values: np.ndarray
    descriptor: WorkloadDescriptor
    matrix_binding: _TrustedInputFileBinding
    rhs_binding: _TrustedInputFileBinding

    def __post_init__(self) -> None:
        self.revalidate()

    def revalidate(self) -> None:
        self.matrix_binding.verify()
        self.rhs_binding.verify()
        if (
            self.matrix_binding.device,
            self.matrix_binding.inode,
        ) == (self.rhs_binding.device, self.rhs_binding.inode):
            raise WorkloadInputError(
                "matrix and RHS must be distinct bound input files"
            )
        matrix, rhs = _validate_canonical_shared_arrays(
            self.matrix, self.rhs_values, require_readonly=True
        )
        if matrix.shape[0] != self.descriptor.public_problem["n"]:
            raise WorkloadInputError(
                "shared matrix shape disagrees with workload descriptor"
            )
        if rhs.shape[1] != self.descriptor.rhs_count:
            raise WorkloadInputError(
                "shared RHS shape disagrees with workload descriptor"
            )
        if _canonical_shared_csr_sha256(matrix) != self.descriptor.operator_sha256:
            raise WorkloadInputError(
                "shared matrix hash disagrees with workload descriptor"
            )
        rhs_hashes = tuple(
            canonical_array_sha256(rhs[:, index])
            for index in range(rhs.shape[1])
        )
        if rhs_hashes != self.descriptor.rhs_sha256:
            raise WorkloadInputError(
                "shared RHS hashes disagree with workload descriptor"
            )


def build_bound_workload(
    *,
    workload_id: str,
    matrix: sp.spmatrix,
    rhs_values: Any,
    trusted_legal_class: str,
    trusted_spd_certified: bool,
    structure_authority_sha256: str,
    arrival_mode: str,
    initially_available_rhs: int,
    expose_total_rhs: bool,
    policy_mode: str,
    coverage: CoverageRule,
    budget: WorkloadBudget,
    target_rtol: float,
    target_atol: float,
    coordinate_system_sha256: str | None = None,
    rhs_near_zero_threshold: float = 1.0e-30,
    symmetry_gate: float = 1.0e-10,
    execution_contract: Mapping[str, Any] | None = None,
    _canonical_input_token: object | None = None,
) -> BoundWorkloadInputs:
    """Canonicalize numerical inputs and construct one hash-bound descriptor."""

    if _canonical_input_token is _PREVALIDATED_CANONICAL_TOKEN:
        canonical_matrix, rhs = _validate_canonical_shared_arrays(
            matrix, rhs_values, require_readonly=False
        )
        _freeze_canonical_shared_arrays(canonical_matrix, rhs)
        _validate_canonical_shared_arrays(
            canonical_matrix, rhs, require_readonly=True
        )
    elif _canonical_input_token is None:
        canonical_matrix = matrix.tocsr(copy=True) if sp.issparse(matrix) else None
        if canonical_matrix is None:
            raise WorkloadInputError("matrix must be sparse")
        if np.iscomplexobj(canonical_matrix.data):
            raise WorkloadInputError("matrix must be real")
        canonical_matrix = canonical_matrix.astype(np.float64, copy=False)
        canonical_matrix.sum_duplicates()
        canonical_matrix.eliminate_zeros()
        canonical_matrix.sort_indices()
        if (
            canonical_matrix.ndim != 2
            or canonical_matrix.shape[0] != canonical_matrix.shape[1]
            or canonical_matrix.shape[0] < 1
            or canonical_matrix.nnz < 1
            or not np.all(np.isfinite(canonical_matrix.data))
        ):
            raise WorkloadInputError("matrix must be finite, nonempty, and square")
        rhs = canonicalize_rhs_values(rhs_values, n=canonical_matrix.shape[0])
    else:
        raise WorkloadInputError("private canonical-input authorization is invalid")
    threshold = _finite_nonnegative(
        rhs_near_zero_threshold, label="rhs_near_zero_threshold"
    )
    if threshold <= 0.0:
        raise WorkloadInputError("rhs_near_zero_threshold must be positive")
    gate = _finite_nonnegative(symmetry_gate, label="symmetry_gate")
    public_problem = _public_problem_card(
        canonical_matrix,
        trusted_legal_class=trusted_legal_class,
        trusted_spd_certified=trusted_spd_certified,
        symmetry_gate=gate,
    )
    norms, cosines, differences = _rhs_statistics(
        rhs, near_zero_threshold=threshold
    )
    if (
        type(structure_authority_sha256) is not str
        or len(structure_authority_sha256) != 64
        or any(
            character not in "0123456789abcdef"
            for character in structure_authority_sha256
        )
    ):
        raise WorkloadInputError(
            "structure_authority_sha256 must be a lowercase SHA-256 digest"
        )
    private_execution_contract = {
        "schema_version": WORKLOAD_INPUT_BUILDER_SCHEMA,
        "structure_authority_sha256": structure_authority_sha256,
        "trusted_legal_class": trusted_legal_class,
        "trusted_spd_certified": trusted_spd_certified,
        "symmetry_gate": gate,
        "rhs_near_zero_threshold": threshold,
        "contract": dict(execution_contract or {}),
        "coverage": coverage.metadata(),
        "budget": budget.metadata(),
        "target": {"rtol": target_rtol, "atol": target_atol},
    }
    try:
        execution_contract_sha256 = canonical_sha256(private_execution_contract)
    except WorkloadContractError as exc:
        raise WorkloadInputError("execution contract is not finite JSON") from exc
    descriptor = WorkloadDescriptor(
        workload_id=workload_id,
        operator_sha256=(
            _canonical_shared_csr_sha256(canonical_matrix)
            if _canonical_input_token is _PREVALIDATED_CANONICAL_TOKEN
            else canonical_csr_sha256(canonical_matrix.copy())
        ),
        rhs_sha256=tuple(
            canonical_array_sha256(rhs[:, index])
            for index in range(rhs.shape[1])
        ),
        execution_contract_sha256=execution_contract_sha256,
        arrival_mode=arrival_mode,
        initially_available_rhs=initially_available_rhs,
        expose_total_rhs=expose_total_rhs,
        policy_mode=policy_mode,
        coverage=coverage,
        budget=budget,
        target_rtol=target_rtol,
        target_atol=target_atol,
        public_problem=public_problem,
        coordinate_system_sha256=coordinate_system_sha256,
        trusted_symmetry_gate=gate,
        rhs_l2_norms=norms,
        rhs_adjacent_cosine_similarities=cosines,
        rhs_adjacent_normalized_l2_differences=differences,
        rhs_near_zero_threshold=threshold,
    )
    if _canonical_input_token is _PREVALIDATED_CANONICAL_TOKEN:
        return BoundWorkloadInputs._from_builder(canonical_matrix, rhs, descriptor)
    return BoundWorkloadInputs(canonical_matrix, rhs, descriptor)


def _build_bound_workload_from_prevalidated_canonical_inputs(
    **kwargs: Any,
) -> BoundWorkloadInputs:
    """Worker-only no-copy counterpart of :func:`build_bound_workload`."""

    return build_bound_workload(
        **kwargs,
        _canonical_input_token=_PREVALIDATED_CANONICAL_TOKEN,
    )


def load_bound_workload(
    *, matrix_path: Path, rhs_path: Path, **kwargs: Any
) -> BoundWorkloadInputs:
    """Load exact files, then delegate to :func:`build_bound_workload`."""

    matrix = load_matrix(matrix_path)
    rhs = load_rhs_values(rhs_path, n=matrix.shape[0])
    return build_bound_workload(matrix=matrix, rhs_values=rhs, **kwargs)


__all__ = [
    "BoundWorkloadInputs",
    "WorkloadInputError",
    "build_bound_workload",
    "canonicalize_rhs_values",
    "load_bound_workload",
    "load_rhs_values",
]

"""Fail-closed bridge from canonical sparse inputs to SuperLU_MT.

The numerical kernel is the native C helper. This module validates and binds
inputs, launches exactly one direct solve, independently verifies the returned
solution on the original system, and writes the stable benchmark artifact.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import stat
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import scipy.io
import scipy.sparse as sp

from .metrics import stable_l2_norm
from .v3_design import canonical_array_sha256, canonical_csr_sha256
from .v3_inputs import operator_image_rhs


SUPERLU_MT_PLAN_SCHEMA = "autopcg-superlu-mt-plan-v1"
SUPERLU_MT_BACKEND_SCHEMA = "autopcg-superlu-mt-result-v1"
SUPERLU_MT_NATIVE_RESULT_SCHEMA = "autopcg-superlu-mt-native-result-v2"
SUPERLU_MT_BACKEND_VERSION = "autopcg-superlu-mt-backend-v1"
SUPERLU_MT_VERSION = "4.0.0"
SUPERLU_MT_TAG = "v4.0.0"
SUPERLU_MT_COMMIT = "c6dfbd441ae7f9b82927e8903a39d79788a3131a"
DEFAULT_RTOL = 1.0e-8
DEFAULT_ATOL = 0.0
DEFAULT_TIMEOUT_SEC = 3600.0
MAX_JSON_BYTES = 1024 * 1024
_INT32_MAX = np.iinfo(np.int32).max
_NATIVE_INPUT_MAGIC = b"AUTOPCGSLUMTIN01"
_COLUMN_ORDERINGS = frozenset(
    {"natural", "mmd_ata", "mmd_at_plus_a", "colamd"}
)
_PLAN_KEYS = {
    "schema_version",
    "backend",
    "solver",
    "preconditioner",
    "options",
}
_OPTION_KEYS = {
    "threads",
    "column_ordering",
    "equilibration",
    "symmetric_mode",
    "diagonal_pivot_threshold",
    "panel_size",
    "relax",
}
_NATIVE_RESULT_KEYS = {
    "peak_rss_bytes",
    "schema_version",
    "native_status",
    "superlu_info",
    "setup_time_sec",
    "solve_time_sec",
    "solution_length",
    "solution_file",
    "factor_nnz_l",
    "factor_nnz_u",
    "factor_nnz_l_plus_u",
    "fill_ratio",
    "factor_memory_bytes",
    "total_memory_bytes",
    "reciprocal_pivot_growth",
    "reciprocal_condition_number",
    "forward_error",
    "backward_error",
    "memory_expansions",
    "threads_requested",
    "openmp_threads_observed",
    "openmp_version_macro",
    "superlu_mt_version",
    "threading_backend",
    "blas_backend",
    "index_width_bits",
}


class SuperLUBackendError(ValueError):
    """A backend input, native result, or verification check failed."""


def _strict_object_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key, item in pairs:
        if key in value:
            raise SuperLUBackendError(f"duplicate JSON key: {key}")
        value[key] = item
    return value


def _regular_file(path: Path, *, label: str) -> None:
    try:
        info = path.lstat()
    except OSError as exc:
        raise SuperLUBackendError(f"{label} is unavailable") from exc
    if path.is_symlink() or not stat.S_ISREG(info.st_mode):
        raise SuperLUBackendError(
            f"{label} must be a regular non-symlink file"
        )


def _finite_float(
    value: Any,
    *,
    label: str,
    minimum: float = 0.0,
    maximum: float | None = None,
) -> float:
    if type(value) not in {int, float}:
        raise SuperLUBackendError(f"{label} must be a number")
    result = float(value)
    if (
        not math.isfinite(result)
        or result < minimum
        or (maximum is not None and result > maximum)
    ):
        bounds = f"[{minimum}, {maximum}]" if maximum is not None else f">= {minimum}"
        raise SuperLUBackendError(f"{label} must be finite and {bounds}")
    return result


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _assert_input_hashes(
    paths: Mapping[str, Path], expected: Mapping[str, str]
) -> None:
    for label, path in paths.items():
        _regular_file(path, label=label)
        if _sha256(path) != expected[label]:
            raise SuperLUBackendError(f"{label} changed during execution")


def canonicalize_matrix(matrix: sp.spmatrix) -> sp.csr_matrix:
    """Return the unique real float64 CSR representation accepted by v1."""

    if not sp.issparse(matrix):
        raise SuperLUBackendError("matrix must be sparse")
    if np.iscomplexobj(matrix.data):
        raise SuperLUBackendError("matrix must be real; complex data is unsupported")
    csr = matrix.tocsr(copy=True)
    if csr.ndim != 2 or csr.shape[0] != csr.shape[1] or csr.shape[0] < 1:
        raise SuperLUBackendError("matrix must be nonempty and square")
    if csr.shape[0] > np.iinfo(np.int32).max:
        raise SuperLUBackendError("matrix exceeds the v1 SuperLU row limit")
    if not np.issubdtype(csr.data.dtype, np.number):
        raise SuperLUBackendError("matrix data must be real numeric values")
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
        raise SuperLUBackendError("matrix CSR structure is invalid")
    csr = csr.astype(np.float64, copy=False)
    csr.sum_duplicates()
    csr.eliminate_zeros()
    csr.sort_indices()
    if (
        csr.nnz < 1
        or csr.nnz > np.iinfo(np.int32).max
        or not np.all(np.isfinite(csr.data))
    ):
        raise SuperLUBackendError(
            "matrix must have finite nonzeros within the v1 SuperLU index limit"
        )
    return csr


def load_matrix(path: Path) -> sp.csr_matrix:
    """Load Matrix Market or the repository's canonical CSR NPZ format."""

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
                    raise SuperLUBackendError(
                        "CSR NPZ must contain exactly data, indices, indptr, shape"
                    )
                shape_values = np.asarray(arrays["shape"])
                if shape_values.shape != (2,) or not np.issubdtype(
                    shape_values.dtype, np.integer
                ):
                    raise SuperLUBackendError("CSR NPZ shape is invalid")
                shape = tuple(int(value) for value in shape_values)
                data_value = np.asarray(arrays["data"])
                indices_value = np.asarray(arrays["indices"])
                indptr_value = np.asarray(arrays["indptr"])
                if (
                    data_value.ndim != 1
                    or np.iscomplexobj(data_value)
                    or not np.issubdtype(data_value.dtype, np.number)
                ):
                    raise SuperLUBackendError(
                        "CSR NPZ data must be a one-dimensional real numeric array"
                    )
                if (
                    indices_value.ndim != 1
                    or not np.issubdtype(indices_value.dtype, np.integer)
                    or indptr_value.ndim != 1
                    or not np.issubdtype(indptr_value.dtype, np.integer)
                ):
                    raise SuperLUBackendError(
                        "CSR NPZ indices and indptr must be one-dimensional "
                        "integer arrays"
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
                    raise SuperLUBackendError("CSR NPZ structure is invalid")
                data = np.asarray(data_value, dtype=np.float64)
                indices = np.asarray(indices_value, dtype=np.int64)
                indptr = np.asarray(indptr_value, dtype=np.int64)
            return canonicalize_matrix(
                sp.csr_matrix((data, indices, indptr), shape=shape)
            )
    except SuperLUBackendError:
        raise
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise SuperLUBackendError("matrix input cannot be decoded") from exc
    raise SuperLUBackendError("matrix input must use .npz or .mtx")


def load_vector(path: Path, *, expected_length: int, label: str) -> np.ndarray:
    _regular_file(path, label=label)
    try:
        if path.suffix.lower() == ".npy":
            value = np.load(path, allow_pickle=False)
        elif path.suffix.lower() == ".mtx":
            value = scipy.io.mmread(path, spmatrix=True)
        else:
            value = np.loadtxt(path, dtype=np.float64)
    except (OSError, ValueError, TypeError) as exc:
        raise SuperLUBackendError(f"{label} cannot be decoded") from exc
    if sp.issparse(value):
        value = value.toarray()
    raw = np.asarray(value)
    if np.iscomplexobj(raw) or not np.issubdtype(raw.dtype, np.number):
        raise SuperLUBackendError(f"{label} must contain real numeric values")
    array = np.asarray(raw, dtype=np.float64).reshape(-1)
    if array.shape != (expected_length,) or not np.all(np.isfinite(array)):
        raise SuperLUBackendError(
            f"{label} must contain {expected_length} finite real values"
        )
    return np.ascontiguousarray(array, dtype=np.float64)


def load_plan(path: Path) -> dict[str, Any]:
    """Load the exact, intentionally small v1 SuperLU_MT plan."""

    _regular_file(path, label="SuperLU_MT plan")
    if path.stat().st_size > MAX_JSON_BYTES:
        raise SuperLUBackendError("SuperLU_MT plan is oversized")
    try:
        value = json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=_strict_object_pairs,
        )
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SuperLUBackendError(
            "SuperLU_MT plan is not valid UTF-8 JSON"
        ) from exc
    if not isinstance(value, dict) or set(value) != _PLAN_KEYS:
        raise SuperLUBackendError(
            "SuperLU_MT plan has an unexpected top-level schema"
        )
    if value["schema_version"] != SUPERLU_MT_PLAN_SCHEMA:
        raise SuperLUBackendError("SuperLU_MT plan schema version is unsupported")
    if value["backend"] != "superlu_mt":
        raise SuperLUBackendError("SuperLU_MT plan backend must be 'superlu_mt'")
    if value["solver"] != {"family": "direct", "driver": "pdgssvx"}:
        raise SuperLUBackendError("v1 solver must be exactly direct/pdgssvx")
    if value["preconditioner"] != {"family": "none"}:
        raise SuperLUBackendError(
            "v1 direct solver must use the explicit none preconditioner"
        )
    options = value["options"]
    if not isinstance(options, dict) or set(options) != _OPTION_KEYS:
        raise SuperLUBackendError("SuperLU_MT options have an unexpected schema")
    if type(options["threads"]) is not int or not 1 <= options["threads"] <= 1024:
        raise SuperLUBackendError("SuperLU_MT threads must be in [1, 1024]")
    if (
        type(options["column_ordering"]) is not str
        or options["column_ordering"] not in _COLUMN_ORDERINGS
    ):
        raise SuperLUBackendError("SuperLU_MT column_ordering is unsupported")
    if type(options["equilibration"]) is not bool:
        raise SuperLUBackendError("SuperLU_MT equilibration must be boolean")
    if type(options["symmetric_mode"]) is not bool:
        raise SuperLUBackendError("SuperLU_MT symmetric_mode must be boolean")
    _finite_float(
        options["diagonal_pivot_threshold"],
        label="diagonal_pivot_threshold",
        maximum=1.0,
    )
    for key in ("panel_size", "relax"):
        if type(options[key]) is not int or not 1 <= options[key] <= 1024:
            raise SuperLUBackendError(f"SuperLU_MT {key} must be in [1, 1024]")
    return {
        "schema_version": SUPERLU_MT_PLAN_SCHEMA,
        "backend": "superlu_mt",
        "solver": {"family": "direct", "driver": "pdgssvx"},
        "preconditioner": {"family": "none"},
        "options": {
            "threads": options["threads"],
            "column_ordering": options["column_ordering"],
            "equilibration": options["equilibration"],
            "symmetric_mode": options["symmetric_mode"],
            "diagonal_pivot_threshold": float(
                options["diagonal_pivot_threshold"]
            ),
            "panel_size": options["panel_size"],
            "relax": options["relax"],
        },
    }


def _validate_operational_envelope(
    matrix: sp.csr_matrix, options: Mapping[str, Any]
) -> None:
    """Reject sizes that overflow pinned SuperLU_MT 4.0.0 int_t arithmetic.

    The upstream allocation expressions are evaluated in signed 32-bit
    ``int_t`` before they reach malloc.  These checks deliberately mirror the
    largest initial-fill and per-thread workspace formulas instead of trusting
    a later allocation failure to be safe.
    """

    rows = int(matrix.shape[0])
    nnz = int(matrix.nnz)
    panel = int(options["panel_size"])
    threads = int(options["threads"])
    if nnz < 1 or 50 * nnz > _INT32_MAX:
        raise SuperLUBackendError(
            "matrix nnz exceeds the safe pinned SuperLU_MT initial-fill envelope"
        )
    if 3 * rows + 2 > _INT32_MAX or 9 * rows + 5 > _INT32_MAX:
        raise SuperLUBackendError(
            "matrix order exceeds the safe pinned SuperLU_MT integer envelope"
        )

    # pdgstrf_WorkInit / superlu_dTempSpace use these exact regular-build
    # constants: NO_MARKER=3, maxsuper=200, rowblk=200, sizeof(int_t)=4,
    # sizeof(double)=8.  Check every intermediate as well as the final int_t
    # return used by the memory query.
    integer_workspace = (2 * panel + 8) * rows * 4
    temporary_vectors = max(2 * rows, 400 * panel)
    double_elements = rows * panel + temporary_vectors
    double_workspace = double_elements * 8
    global_workspace = 14 * rows * 4
    expressions = (
        rows * panel,
        integer_workspace,
        double_elements,
        double_workspace,
        global_workspace,
        global_workspace + threads * (integer_workspace + double_workspace),
    )
    if any(value > _INT32_MAX for value in expressions):
        raise SuperLUBackendError(
            "matrix/options exceed the safe pinned SuperLU_MT workspace envelope"
        )

    ordering = options["column_ordering"]
    if ordering == "colamd":
        # Conservative closed-form bound for COLAMD_recommended on a square
        # regular-int build.  Upstream stores its result back into int_t.
        colamd_length_bound = 2 * nnz + nnz // 5 + 12 * rows + 64
        if colamd_length_bound >= _INT32_MAX:
            raise SuperLUBackendError(
                "matrix exceeds the safe pinned COLAMD workspace envelope"
            )
    elif ordering == "mmd_ata":
        # getata accumulates the A^T A pattern count in int_t.  Sum of squared
        # row degrees is a safe structural upper bound on that count.
        row_degrees = np.diff(matrix.indptr).astype(np.int64, copy=False)
        ata_work = sum(int(degree) * int(degree) for degree in row_degrees)
        if ata_work > _INT32_MAX:
            raise SuperLUBackendError(
                "matrix exceeds the safe pinned MMD_ATA structural envelope"
            )


def _write_native_input(
    path: Path, *, matrix: sp.csr_matrix, rhs: np.ndarray
) -> None:
    csc = matrix.tocsc(copy=True)
    csc.sum_duplicates()
    csc.eliminate_zeros()
    csc.sort_indices()
    with path.open("wb") as handle:
        handle.write(
            struct.pack(
                "<16sQQ", _NATIVE_INPUT_MAGIC, csc.shape[0], csc.nnz
            )
        )
        handle.write(np.asarray(csc.indptr, dtype="<i8").tobytes(order="C"))
        handle.write(np.asarray(csc.indices, dtype="<i8").tobytes(order="C"))
        handle.write(np.asarray(csc.data, dtype="<f8").tobytes(order="C"))
        handle.write(np.asarray(rhs, dtype="<f8").tobytes(order="C"))
        handle.flush()
        os.fsync(handle.fileno())


def _optional_nonnegative_float(value: Any, *, label: str) -> float | None:
    if value is None:
        return None
    return _finite_float(value, label=label)


def _optional_nonnegative_int(value: Any, *, label: str) -> int | None:
    if value is None:
        return None
    if type(value) is not int or value < 0:
        raise SuperLUBackendError(f"{label} must be null or a nonnegative integer")
    return value


def _parse_native_result(
    path: Path,
    *,
    expected_solution: Path,
    expected_length: int,
    expected_nnz: int,
    expected_threads: int,
) -> dict[str, Any]:
    _regular_file(path, label="native result")
    if path.stat().st_size > MAX_JSON_BYTES:
        raise SuperLUBackendError("native result is oversized")
    try:
        value = json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=_strict_object_pairs,
        )
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SuperLUBackendError("native result is not valid UTF-8 JSON") from exc
    if not isinstance(value, dict) or set(value) != _NATIVE_RESULT_KEYS:
        raise SuperLUBackendError("native result has an unexpected schema")
    if value["schema_version"] != SUPERLU_MT_NATIVE_RESULT_SCHEMA:
        raise SuperLUBackendError("native result schema version is unsupported")
    if (
        type(value["native_status"]) is not str
        or value["native_status"] not in {"success", "singular", "memory_failure"}
    ):
        raise SuperLUBackendError("native status is unsupported")
    if type(value["superlu_info"]) is not int or value["superlu_info"] < 0:
        raise SuperLUBackendError("native SuperLU info code is invalid")
    if type(value["solution_length"]) is not int or value["solution_length"] < 0:
        raise SuperLUBackendError("native solution length is invalid")
    if type(value["peak_rss_bytes"]) is not int or value["peak_rss_bytes"] <= 0:
        raise SuperLUBackendError("native peak RSS is invalid")
    if value["solution_file"] != str(expected_solution):
        raise SuperLUBackendError("native result points to an unexpected solution")
    if value["superlu_mt_version"] != SUPERLU_MT_VERSION:
        raise SuperLUBackendError("native SuperLU_MT version is inconsistent")
    if value["threading_backend"] != "openmp":
        raise SuperLUBackendError("native threading backend is inconsistent")
    if value["blas_backend"] != "bundled-c-no-vendor-blas":
        raise SuperLUBackendError("native BLAS backend is inconsistent")
    if value["index_width_bits"] != 32:
        raise SuperLUBackendError("native index width is inconsistent")
    if type(value["openmp_version_macro"]) is not int or value[
        "openmp_version_macro"
    ] < 200805:
        raise SuperLUBackendError("native OpenMP provenance is invalid")
    for key in ("threads_requested", "openmp_threads_observed"):
        if type(value[key]) is not int or value[key] < 1:
            raise SuperLUBackendError(f"native {key} is invalid")
    if (
        value["threads_requested"] != expected_threads
        or value["openmp_threads_observed"] != expected_threads
    ):
        raise SuperLUBackendError("native OpenMP thread provenance is inconsistent")
    for key in ("setup_time_sec", "solve_time_sec"):
        value[key] = _finite_float(value[key], label=key)

    integer_metrics = (
        "factor_nnz_l",
        "factor_nnz_u",
        "factor_nnz_l_plus_u",
        "memory_expansions",
    )
    float_metrics = (
        "fill_ratio",
        "factor_memory_bytes",
        "total_memory_bytes",
        "reciprocal_pivot_growth",
        "reciprocal_condition_number",
    )
    solve_float_metrics = ("forward_error", "backward_error")
    for key in integer_metrics:
        value[key] = _optional_nonnegative_int(value[key], label=key)
    for key in float_metrics + solve_float_metrics:
        value[key] = _optional_nonnegative_float(value[key], label=key)
    factor_presence = [value[key] is not None for key in integer_metrics + float_metrics]
    solve_presence = [value[key] is not None for key in solve_float_metrics]
    if any(factor_presence) and not all(factor_presence):
        raise SuperLUBackendError("native factor metrics are only partially present")
    if any(solve_presence) and not all(solve_presence):
        raise SuperLUBackendError("native solve metrics are only partially present")
    if all(factor_presence):
        expected_factor_nnz = (
            value["factor_nnz_l"] + value["factor_nnz_u"] - expected_length
        )
        if value["factor_nnz_l_plus_u"] != expected_factor_nnz:
            raise SuperLUBackendError("native factor nonzero counts are inconsistent")
        expected_fill = expected_factor_nnz / expected_nnz
        if not math.isclose(
            value["fill_ratio"], expected_fill, rel_tol=1.0e-12, abs_tol=0.0
        ):
            raise SuperLUBackendError("native fill ratio is inconsistent")
        if value["total_memory_bytes"] < value["factor_memory_bytes"]:
            raise SuperLUBackendError("native factor memory metrics are inconsistent")
    if value["native_status"] == "success":
        if (
            value["solution_length"] != expected_length
            or not all(factor_presence)
            or not all(solve_presence)
        ):
            raise SuperLUBackendError("successful native result is incomplete")
    elif value["solution_length"] != 0:
        raise SuperLUBackendError("failed native result must not claim a solution")
    return value


def _atomic_write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (
        json.dumps(
            dict(value),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        )
        + "\n"
    ).encode("ascii")
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _validated_output_path(path: Path, *, protected: Sequence[Path]) -> Path:
    if path.is_symlink():
        raise SuperLUBackendError("output must not be a symlink")
    resolved = path.resolve()
    if resolved.exists():
        info = resolved.lstat()
        if not stat.S_ISREG(info.st_mode):
            raise SuperLUBackendError("existing output must be a regular file")
    for protected_path in protected:
        protected_resolved = protected_path.resolve(strict=True)
        aliases_input = resolved == protected_resolved
        if resolved.exists() and not aliases_input:
            try:
                aliases_input = os.path.samefile(resolved, protected_resolved)
            except OSError as exc:
                raise SuperLUBackendError("output/input alias check failed") from exc
        if aliases_input:
            raise SuperLUBackendError("output must be disjoint from every input")
    return resolved


def run_superlu_mt(
    *,
    matrix_path: Path,
    plan_path: Path,
    output_path: Path,
    executable: Path,
    rhs_path: Path | None = None,
    rhs_seed: int = 0,
    rtol: float = DEFAULT_RTOL,
    atol: float = DEFAULT_ATOL,
    timeout_sec: float | None = DEFAULT_TIMEOUT_SEC,
) -> dict[str, Any]:
    """Run SuperLU_MT pdgssvx and independently verify its solution."""

    if type(rhs_seed) is not int or rhs_seed < 0:
        raise SuperLUBackendError("rhs_seed must be a nonnegative integer")
    target_rtol = _finite_float(rtol, label="rtol")
    target_atol = _finite_float(atol, label="atol")
    if target_rtol == 0.0 and target_atol == 0.0:
        raise SuperLUBackendError("rtol and atol cannot both be zero")
    if timeout_sec is not None:
        timeout_sec = _finite_float(
            timeout_sec, label="timeout_sec", minimum=0.001
        )
    _regular_file(executable, label="native SuperLU_MT executable")
    if not os.access(executable, os.X_OK):
        raise SuperLUBackendError(
            "native SuperLU_MT executable is not executable"
        )

    bound_inputs = {
        "matrix input": matrix_path,
        "SuperLU_MT plan": plan_path,
        "native SuperLU_MT executable": executable,
    }
    if rhs_path is not None:
        bound_inputs["RHS input"] = rhs_path
    for label, path in bound_inputs.items():
        _regular_file(path, label=label)
    input_hashes = {label: _sha256(path) for label, path in bound_inputs.items()}

    matrix = load_matrix(matrix_path)
    plan = load_plan(plan_path)
    _validate_operational_envelope(matrix, plan["options"])
    if rhs_path is None:
        rhs, _ = operator_image_rhs(matrix, seed=rhs_seed)
        rhs_source = "operator_image"
    else:
        rhs = load_vector(rhs_path, expected_length=matrix.shape[0], label="RHS")
        rhs_source = "file"
    rhs = np.ascontiguousarray(rhs, dtype=np.float64)
    rhs_norm = stable_l2_norm(rhs)
    if not math.isfinite(rhs_norm) or rhs_norm <= 0.0:
        raise SuperLUBackendError("RHS norm must be finite and positive")
    _assert_input_hashes(bound_inputs, input_hashes)

    protected_paths = [matrix_path, plan_path, executable]
    if rhs_path is not None:
        protected_paths.append(rhs_path)
    output_path = _validated_output_path(output_path, protected=protected_paths)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    options = plan["options"]
    with tempfile.TemporaryDirectory(
        prefix=".superlu-mt-", dir=output_path.parent
    ) as temporary_name:
        temporary = Path(temporary_name)
        native_input = temporary / "input.slumtbin"
        native_result = temporary / "native-result.json"
        native_solution = temporary / "solution.npy"
        _write_native_input(native_input, matrix=matrix, rhs=rhs)
        command = [
            str(executable.resolve()),
            "--input",
            str(native_input),
            "--result",
            str(native_result),
            "--solution",
            str(native_solution),
            "--threads",
            str(options["threads"]),
            "--column-ordering",
            options["column_ordering"],
            "--equilibration",
            "1" if options["equilibration"] else "0",
            "--symmetric-mode",
            "1" if options["symmetric_mode"] else "0",
            "--diagonal-pivot-threshold",
            repr(options["diagonal_pivot_threshold"]),
            "--panel-size",
            str(options["panel_size"]),
            "--relax",
            str(options["relax"]),
        ]
        child_environment = os.environ.copy()
        child_environment.update(
            {
                "OMP_NUM_THREADS": str(options["threads"]),
                "OMP_DYNAMIC": "FALSE",
                "OMP_MAX_ACTIVE_LEVELS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "MKL_DYNAMIC": "FALSE",
                "BLIS_NUM_THREADS": "1",
            }
        )
        wall_start = time.monotonic()
        with tempfile.TemporaryFile(mode="w+b") as stderr_log:
            try:
                completed = subprocess.run(
                    command,
                    check=False,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=stderr_log,
                    text=False,
                    timeout=timeout_sec,
                    env=child_environment,
                )
            except subprocess.TimeoutExpired as exc:
                raise SuperLUBackendError(
                    f"native SuperLU_MT execution exceeded {timeout_sec:g} seconds"
                ) from exc
            native_wall_time_sec = time.monotonic() - wall_start
            if completed.returncode != 0:
                stderr_log.flush()
                stderr_log.seek(0, os.SEEK_END)
                stderr_log.seek(max(0, stderr_log.tell() - 4096), os.SEEK_SET)
                tail = stderr_log.read(4096).decode("utf-8", errors="replace")
                raise SuperLUBackendError(
                    f"native SuperLU_MT execution failed ({completed.returncode}): "
                    f"{tail}"
                )
        native = _parse_native_result(
            native_result,
            expected_solution=native_solution,
            expected_length=matrix.shape[0],
            expected_nnz=matrix.nnz,
            expected_threads=options["threads"],
        )
        timing_tolerance = max(0.01, 0.02 * native_wall_time_sec)
        if (
            native["setup_time_sec"] + native["solve_time_sec"]
            > native_wall_time_sec + timing_tolerance
        ):
            raise SuperLUBackendError(
                "native setup/solve timings exceed the measured child wall time"
            )
        solution: np.ndarray | None = None
        if native["native_status"] == "success":
            solution = load_vector(
                native_solution,
                expected_length=matrix.shape[0],
                label="native solution",
            )

    _assert_input_hashes(bound_inputs, input_hashes)
    threshold = max(target_atol, target_rtol * rhs_norm)
    residual_norm: float | None = None
    true_relative_residual: float | None = None
    verified_converged = False
    if solution is not None:
        residual = np.asarray(matrix @ solution - rhs, dtype=np.float64)
        residual_norm = stable_l2_norm(residual)
        true_relative_residual = residual_norm / rhs_norm
        if not math.isfinite(true_relative_residual):
            raise SuperLUBackendError("independent residual is not finite")
        verified_converged = bool(residual_norm <= threshold)
        status = "success" if verified_converged else "nonconvergence"
        verification_source = "independent_true_residual"
    elif native["native_status"] == "singular":
        status = "singular"
        verification_source = "not_available_native_singular"
    else:
        status = "resource_exhausted"
        verification_source = "not_available_native_memory_failure"

    expected_info = {0, matrix.shape[0] + 1}
    if native["native_status"] == "success" and native["superlu_info"] not in expected_info:
        raise SuperLUBackendError(
            "successful native SuperLU_MT info code is inconsistent"
        )
    if (
        native["native_status"] == "singular"
        and not 1 <= native["superlu_info"] <= matrix.shape[0]
    ):
        raise SuperLUBackendError(
            "singular native SuperLU_MT info code is inconsistent"
        )
    if (
        native["native_status"] == "memory_failure"
        and native["superlu_info"] <= matrix.shape[0] + 1
    ):
        raise SuperLUBackendError(
            "memory-failure native SuperLU_MT info code is inconsistent"
        )

    result = {
        "schema_version": SUPERLU_MT_BACKEND_SCHEMA,
        "backend_version": SUPERLU_MT_BACKEND_VERSION,
        "backend": "superlu_mt",
        "status": status,
        "native_status": native["native_status"],
        "verified_converged": verified_converged,
        "verification_source": verification_source,
        "true_residual_norm": residual_norm,
        "true_relative_residual": true_relative_residual,
        "rhs_norm": rhs_norm,
        "target_atol": target_atol,
        "target_rtol": target_rtol,
        "target_residual_norm": threshold,
        "setup_time_sec": native["setup_time_sec"],
        "solve_time_sec": native["solve_time_sec"],
        "native_wall_time_sec": native_wall_time_sec,
        "superlu_info": native["superlu_info"],
        "numerical_warning": (
            "near_singular_to_working_precision"
            if native["superlu_info"] == matrix.shape[0] + 1
            else None
        ),
        "factor_nnz_l": native["factor_nnz_l"],
        "factor_nnz_u": native["factor_nnz_u"],
        "factor_nnz_l_plus_u": native["factor_nnz_l_plus_u"],
        "fill_ratio": native["fill_ratio"],
        "factor_memory_bytes": native["factor_memory_bytes"],
        "total_memory_bytes": native["total_memory_bytes"],
        # Same definition as the HYPRE lane's field, so the two are comparable.
        "peak_rss_bytes": native["peak_rss_bytes"],
        "memory_expansions": native["memory_expansions"],
        "reciprocal_pivot_growth": native["reciprocal_pivot_growth"],
        "reciprocal_condition_number": native[
            "reciprocal_condition_number"
        ],
        "forward_error": native["forward_error"],
        "backward_error": native["backward_error"],
        "shape": [matrix.shape[0], matrix.shape[1]],
        "nnz": int(matrix.nnz),
        "canonical_operator_sha256": canonical_csr_sha256(matrix),
        "rhs_sha256": canonical_array_sha256(rhs),
        "rhs_source": rhs_source,
        "rhs_seed": rhs_seed if rhs_path is None else None,
        "matrix_input_sha256": input_hashes["matrix input"],
        "plan_sha256": input_hashes["SuperLU_MT plan"],
        "rhs_input_sha256": input_hashes.get("RHS input"),
        "native_executable_sha256": input_hashes[
            "native SuperLU_MT executable"
        ],
        "effective_plan": plan,
        "effective_overrides": {
            "condition_number": True,
            "pivot_growth": True,
            "iterative_refinement": True,
            "print_statistics_requested": False,
            "native_stdout_discarded": True,
            "transpose": "notrans",
            "drop_tolerance": 0.0,
        },
        "execution": {
            "implementation_language": "c",
            "mpi_enabled": False,
            "processes": 1,
            "threading_runtime": "openmp",
            "threads_requested": native["threads_requested"],
            "openmp_threads_observed": native["openmp_threads_observed"],
            "openmp_thread_check_scope": "runtime_probe_before_solver",
            "omp_dynamic": False,
            "openmp_version_macro": native["openmp_version_macro"],
            "blas": native["blas_backend"],
            "blas_threads": 1,
            "precision": "real-double",
        },
        "superlu_mt_version": SUPERLU_MT_VERSION,
        "superlu_mt_tag": SUPERLU_MT_TAG,
        "superlu_mt_commit": SUPERLU_MT_COMMIT,
        "build_provenance": {
            "source_repository": "https://github.com/xiaoyeli/superlu_mt",
            "source_tag": SUPERLU_MT_TAG,
            "source_commit": SUPERLU_MT_COMMIT,
            "threading_backend": native["threading_backend"],
            "openmp_version_macro": native["openmp_version_macro"],
            "index_width_bits": native["index_width_bits"],
            "blas_backend": native["blas_backend"],
        },
    }
    _atomic_write_json(output_path, result)
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a canonical sparse system through SuperLU_MT pdgssvx"
    )
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--executable", type=Path, required=True)
    parser.add_argument("--rhs", type=Path)
    parser.add_argument("--rhs-seed", type=int, default=0)
    parser.add_argument("--rtol", type=float, default=DEFAULT_RTOL)
    parser.add_argument("--atol", type=float, default=DEFAULT_ATOL)
    parser.add_argument("--timeout-sec", type=float, default=DEFAULT_TIMEOUT_SEC)
    parser.add_argument(
        "--no-timeout",
        action="store_true",
        help="disable the optional parent watchdog",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        result = run_superlu_mt(
            matrix_path=args.matrix,
            plan_path=args.plan,
            output_path=args.output,
            executable=args.executable,
            rhs_path=args.rhs,
            rhs_seed=args.rhs_seed,
            rtol=args.rtol,
            atol=args.atol,
            timeout_sec=None if args.no_timeout else args.timeout_sec,
        )
    except SuperLUBackendError as exc:
        print(f"superlu_mt backend error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Persistent, block-RHS serial SuperLU 7.0.0 execution backend.

The existing single-RHS bridge intentionally remains the simple baseline.  This
module adds an isolated session protocol for lifecycle experiments: a decision
may cover several right-hand sides, a factorization may live across several
decisions, and each native ``dgssvx(FACTORED)`` call may solve a separate dense
RHS block.  The low-level session class is reusable by the platform scheduler;
the batch runner below is only a deterministic reference scheduler.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import select
import stat
import struct
import sys
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import scipy.io
import scipy.sparse as sp

from .metrics import stable_l2_norm
from .native_resource_guard import (
    NativeResourceGuard,
    NativeResourceGuardError,
    NativeResourceLimits,
    NativeResourceSnapshot,
    NativeResourceWatchdog,
)
from .native_session import (
    BackendCapabilities,
    BlockSolveResult,
    CONFIGURATION_CONTRACT_SCHEMA,
    EXECUTION_PROFILE_SCHEMA,
    NativeSessionError,
    RHSResult,
    SetupBuildResult,
    VerifiedSolutionHandle,
    rhs_typed_evidence_sha256,
)
from .v3_design import canonical_array_sha256, canonical_csr_sha256
from .v3_inputs import operator_image_rhs
from .workload_contract import (
    WorkloadContractError,
    WorkloadDescriptor,
    canonical_sha256,
)
from .workload_inputs import (
    WorkloadInputError,
    _PrevalidatedSharedWorkloadInputs,
)
from .exec_descriptor import exec_path_for_descriptor
from .native_resource_guard import DEVELOPMENT_RSS_POLLING_METRIC


PLAN_SCHEMA = "autopcg-superlu-serial-session-plan-v1"
RESULT_SCHEMA = "autopcg-superlu-serial-session-result-v1"
BACKEND_VERSION = "autopcg-superlu-serial-session-backend-v1"
RECEIPT_SCHEMA = "autopcg-superlu-serial-session-build-receipt-v2"
IDENTITY_SCHEMA = "autopcg-superlu-serial-session-identity-v1"
HELLO_SCHEMA = "autopcg-superlu-serial-session-hello-v1"
SUPERLU_SERIAL_COMMIT = "9c2665629b1fcc003726c87118dd1ccb895d94f8"
SUPERLU_SERIAL_VERSION = "7.0.0"

DEFAULT_RTOL = 1.0e-8
DEFAULT_ATOL = 0.0
DEFAULT_RHS_NEAR_ZERO_THRESHOLD = 1.0e-30
DEFAULT_TIMEOUT_SEC = 3600.0
MAX_JSON_BYTES = 1024 * 1024
INT32_MAX = (1 << 31) - 1
INT64_MAX = (1 << 63) - 1

_MATRIX_MAGIC = b"AUTOPCGSLUSRMA01"
_FRAME_MAGIC = b"APSLUSE2"
_FRAME_VERSION = 2
_FRAME = struct.Struct("<8sIIQQII32s")
_SETUP = struct.Struct("<IIIIIIIId")
_SOLVE_PREFIX = struct.Struct("<QII")
_PHASE = struct.Struct("<IIQQII")
_BLOCK_PREFIX = struct.Struct("<IiQQIIdQddQQ")

_COMMAND_SETUP = 1
_COMMAND_SOLVE_BLOCK = 2
_COMMAND_DROP = 3
_COMMAND_CLOSE = 4
_EVENT_HELLO = 101
_EVENT_PHASE = 102
_EVENT_SETUP_RESULT = 103
_EVENT_BLOCK_RESULT = 104
_EVENT_DROPPED = 105
_EVENT_CLOSED = 106
_EVENT_ERROR = 199

_OPERATIONS = {"build": 0, "reuse": 1, "rebuild": 2}
_ORDERINGS = {
    "natural": 0,
    "mmd_ata": 1,
    "mmd_at_plus_a": 2,
    "colamd": 3,
}
_PLAN_KEYS = {
    "schema_version",
    "backend",
    "solver",
    "preconditioner",
    "options",
    "lifecycle",
}
_OPTION_KEYS = {
    "column_ordering",
    "equilibration",
    "symmetric_mode",
    "diagonal_pivot_threshold",
}
_LIFECYCLE_KEYS = {
    "decision_span_rhs",
    "setup_reuse_span_rhs",
    "native_block_size_rhs",
}
_RECEIPT_KEYS = {
    "schema_version",
    "superlu_serial_commit",
    "superlu_serial_version",
    "executable",
    "sources",
    "build_script",
    "toolchain",
    "superlu_source_checkout",
    "superlu_archive",
    "cblas_archive",
    "superlu_public_header",
    "compile_configuration",
    "runtime_linkage",
    "build_recipe_sha256",
    "receipt_sha256",
}


class SuperLUSerialSessionError(ValueError):
    """A plan, provenance, protocol, native, or verification check failed."""


class SuperLUSerialResourceTermination(SuperLUSerialSessionError):
    """The common resource guard terminated the native process group."""

    def __init__(
        self,
        message: str,
        *,
        failure_type: str,
        snapshot: NativeResourceSnapshot | None,
    ) -> None:
        super().__init__(message)
        self.failure_type = failure_type
        self.snapshot = snapshot


@dataclass(frozen=True)
class NativeBlockResult:
    status: str
    info: int
    generation: int
    rhs_start: int
    count: int
    solve_time_sec: float
    peak_rss_bytes: int
    reciprocal_pivot_growth: float
    reciprocal_condition_number: float
    forward_errors: np.ndarray
    backward_errors: np.ndarray
    solutions: np.ndarray | None


@dataclass(frozen=True)
class _ResidualEvidence:
    true_residual_norm: float
    rhs_scale_norm: float
    true_relative_residual: float
    target_residual_norm: float
    quality_ratio: float


def _residual_evidence(
    *,
    true_residual_norm: float,
    rhs_l2_norm: float,
    rhs_near_zero_threshold: float,
    target_rtol: float,
    target_atol: float,
) -> _ResidualEvidence:
    """Apply the frozen paper acceptance rule without dividing by raw ``||b||``."""

    values = (
        true_residual_norm,
        rhs_l2_norm,
        rhs_near_zero_threshold,
        target_rtol,
        target_atol,
    )
    if any(not math.isfinite(value) or value < 0.0 for value in values):
        raise SuperLUSerialSessionError(
            "independent residual evidence must be finite and nonnegative"
        )
    rhs_scale = max(rhs_l2_norm, rhs_near_zero_threshold)
    target = max(target_rtol * rhs_scale, target_atol)
    if rhs_scale <= 0.0 or not math.isfinite(target) or target <= 0.0:
        raise SuperLUSerialSessionError(
            "residual contract must produce positive finite RHS and target scales"
        )
    relative = true_residual_norm / rhs_scale
    quality = true_residual_norm / target
    if not math.isfinite(relative) or not math.isfinite(quality):
        raise SuperLUSerialSessionError(
            "independent normalized residual evidence is non-finite"
        )
    return _ResidualEvidence(
        true_residual_norm=true_residual_norm,
        rhs_scale_norm=rhs_scale,
        true_relative_residual=relative,
        target_residual_norm=target,
        quality_ratio=quality,
    )


def _strict_object_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise SuperLUSerialSessionError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _regular_file(path: Path, *, label: str, executable: bool = False) -> None:
    try:
        info = path.lstat()
    except OSError as exc:
        raise SuperLUSerialSessionError(f"{label} is unavailable") from exc
    if path.is_symlink() or not stat.S_ISREG(info.st_mode):
        raise SuperLUSerialSessionError(f"{label} must be a regular non-symlink file")
    if executable and not os.access(path, os.X_OK):
        raise SuperLUSerialSessionError(f"{label} is not executable")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_fd(descriptor: int) -> str:
    digest = hashlib.sha256()
    offset = 0
    while True:
        chunk = os.pread(descriptor, 1024 * 1024, offset)
        if not chunk:
            break
        digest.update(chunk)
        offset += len(chunk)
    return digest.hexdigest()


def canonicalize_matrix(matrix: sp.spmatrix) -> sp.csr_matrix:
    """Return the unique real float64 CSR representation accepted here."""

    if not sp.issparse(matrix):
        raise SuperLUSerialSessionError("matrix must be sparse")
    if np.iscomplexobj(matrix.data):
        raise SuperLUSerialSessionError("matrix must be real")
    csr = matrix.tocsr(copy=True)
    if csr.ndim != 2 or csr.shape[0] != csr.shape[1] or csr.shape[0] < 1:
        raise SuperLUSerialSessionError("matrix must be nonempty and square")
    if csr.shape[0] > INT32_MAX:
        raise SuperLUSerialSessionError("matrix exceeds the serial SuperLU row limit")
    if not np.issubdtype(csr.data.dtype, np.number):
        raise SuperLUSerialSessionError("matrix data must be real numeric values")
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
        raise SuperLUSerialSessionError("matrix CSR structure is invalid")
    csr = csr.astype(np.float64, copy=False)
    csr.sum_duplicates()
    csr.eliminate_zeros()
    csr.sort_indices()
    if csr.nnz < 1 or csr.nnz > INT32_MAX or not np.all(np.isfinite(csr.data)):
        raise SuperLUSerialSessionError(
            "matrix must have finite nonzeros within the serial SuperLU index limit"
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
                    raise SuperLUSerialSessionError(
                        "CSR NPZ must contain exactly data, indices, indptr, shape"
                    )
                shape_values = np.asarray(arrays["shape"])
                if shape_values.shape != (2,) or not np.issubdtype(
                    shape_values.dtype, np.integer
                ):
                    raise SuperLUSerialSessionError("CSR NPZ shape is invalid")
                shape = tuple(int(value) for value in shape_values)
                data_value = np.asarray(arrays["data"])
                indices_value = np.asarray(arrays["indices"])
                indptr_value = np.asarray(arrays["indptr"])
                if (
                    data_value.ndim != 1
                    or np.iscomplexobj(data_value)
                    or not np.issubdtype(data_value.dtype, np.number)
                ):
                    raise SuperLUSerialSessionError(
                        "CSR NPZ data must be a one-dimensional real numeric array"
                    )
                if (
                    indices_value.ndim != 1
                    or not np.issubdtype(indices_value.dtype, np.integer)
                    or indptr_value.ndim != 1
                    or not np.issubdtype(indptr_value.dtype, np.integer)
                ):
                    raise SuperLUSerialSessionError(
                        "CSR NPZ indices and indptr must be one-dimensional integers"
                    )
                rows, columns = shape
                if (
                    rows < 1
                    or rows != columns
                    or rows > INT32_MAX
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
                    raise SuperLUSerialSessionError("CSR NPZ structure is invalid")
                data = np.asarray(data_value, dtype=np.float64)
                indices = np.asarray(indices_value, dtype=np.int64)
                indptr = np.asarray(indptr_value, dtype=np.int64)
            return canonicalize_matrix(
                sp.csr_matrix((data, indices, indptr), shape=shape)
            )
    except SuperLUSerialSessionError:
        raise
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise SuperLUSerialSessionError("matrix input cannot be decoded") from exc
    raise SuperLUSerialSessionError("matrix input must use .npz or .mtx")


def _open_bound_executable(path: Path) -> int:
    _regular_file(path, label="session executable", executable=True)
    try:
        descriptor = os.open(
            path,
            os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0),
        )
    except OSError as exc:
        raise SuperLUSerialSessionError("cannot open bound session executable") from exc
    try:
        opened = os.fstat(descriptor)
        named = path.lstat()
        if (
            not stat.S_ISREG(opened.st_mode)
            or (opened.st_dev, opened.st_ino, opened.st_size)
            != (named.st_dev, named.st_ino, named.st_size)
        ):
            raise SuperLUSerialSessionError(
                "session executable changed while opening its descriptor"
            )
    except Exception:
        os.close(descriptor)
        raise
    return descriptor


def _query_bound_executable_identity(path: Path) -> tuple[bytes, str]:
    descriptor = _open_bound_executable(path)
    try:
        before = os.fstat(descriptor)
        executable_sha = _sha256_fd(descriptor)
        completed = subprocess.run(
            [exec_path_for_descriptor(descriptor), "--identity-json"],
            check=False,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            pass_fds=(descriptor,),
            timeout=10.0,
        )
        after = os.fstat(descriptor)
        if (
            completed.returncode != 0
            or len(completed.stdout) > MAX_JSON_BYTES
            or (before.st_dev, before.st_ino, before.st_size)
            != (after.st_dev, after.st_ino, after.st_size)
            or _sha256_fd(descriptor) != executable_sha
        ):
            raise SuperLUSerialSessionError(
                "session executable identity query or descriptor binding failed"
            )
        return completed.stdout, executable_sha
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise SuperLUSerialSessionError("cannot query session executable identity") from exc
    finally:
        os.close(descriptor)


def _finite_float(
    value: Any, *, label: str, minimum: float = 0.0, maximum: float | None = None
) -> float:
    if type(value) not in {int, float}:
        raise SuperLUSerialSessionError(f"{label} must be numeric")
    converted = float(value)
    if (
        not math.isfinite(converted)
        or converted < minimum
        or (maximum is not None and converted > maximum)
    ):
        raise SuperLUSerialSessionError(f"{label} is outside its finite range")
    return converted


def _positive_int(value: Any, *, label: str, maximum: int) -> int:
    if type(value) is not int or not 1 <= value <= maximum:
        raise SuperLUSerialSessionError(f"{label} must be an integer in [1, {maximum}]")
    return value


def _read_json_file(path: Path, *, label: str) -> dict[str, Any]:
    _regular_file(path, label=label)
    if path.stat().st_size > MAX_JSON_BYTES:
        raise SuperLUSerialSessionError(f"{label} is oversized")
    try:
        value = json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=_strict_object_pairs,
        )
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SuperLUSerialSessionError(f"{label} is not valid UTF-8 JSON") from exc
    if not isinstance(value, dict):
        raise SuperLUSerialSessionError(f"{label} must contain a JSON object")
    return value


def load_session_plan(path: Path) -> dict[str, Any]:
    """Load and normalize the exact enhanced-session plan schema."""

    value = _read_json_file(path, label="SuperLU session plan")
    if set(value) != _PLAN_KEYS:
        raise SuperLUSerialSessionError("session plan has an unexpected top-level schema")
    if value["schema_version"] != PLAN_SCHEMA:
        raise SuperLUSerialSessionError("session plan schema version is unsupported")
    if value["backend"] != "superlu_serial_session":
        raise SuperLUSerialSessionError("session plan backend must be superlu_serial_session")
    if value["solver"] != {"family": "direct", "driver": "dgssvx"}:
        raise SuperLUSerialSessionError("session solver must be direct/dgssvx")
    if value["preconditioner"] != {"family": "none"}:
        raise SuperLUSerialSessionError("direct session must use no preconditioner")

    options = value["options"]
    if not isinstance(options, dict) or set(options) != _OPTION_KEYS:
        raise SuperLUSerialSessionError("session options have an unexpected schema")
    ordering = options["column_ordering"]
    if type(ordering) is not str or ordering not in _ORDERINGS:
        raise SuperLUSerialSessionError("column_ordering is unsupported")
    if type(options["equilibration"]) is not bool:
        raise SuperLUSerialSessionError("equilibration must be boolean")
    if type(options["symmetric_mode"]) is not bool:
        raise SuperLUSerialSessionError("symmetric_mode must be boolean")
    pivot = _finite_float(
        options["diagonal_pivot_threshold"],
        label="diagonal_pivot_threshold",
        maximum=1.0,
    )

    lifecycle = value["lifecycle"]
    if not isinstance(lifecycle, dict) or set(lifecycle) != _LIFECYCLE_KEYS:
        raise SuperLUSerialSessionError("session lifecycle has an unexpected schema")
    normalized_lifecycle = {
        key: _positive_int(lifecycle[key], label=key, maximum=INT64_MAX)
        for key in sorted(_LIFECYCLE_KEYS)
    }
    return {
        "schema_version": PLAN_SCHEMA,
        "backend": "superlu_serial_session",
        "solver": {"family": "direct", "driver": "dgssvx"},
        "preconditioner": {"family": "none"},
        "options": {
            "column_ordering": ordering,
            "equilibration": options["equilibration"],
            "symmetric_mode": options["symmetric_mode"],
            "diagonal_pivot_threshold": pivot,
        },
        "lifecycle": normalized_lifecycle,
    }


def validate_session_envelope(
    matrix: sp.csr_matrix, plan: Mapping[str, Any], *, rhs_count: int
) -> None:
    """Mirror audited signed-32-bit arithmetic before starting native code."""

    n = int(matrix.shape[0])
    nnz = int(matrix.nnz)
    options = plan["options"]
    lifecycle = plan["lifecycle"]
    if n < 1 or 9 * n + 5 > INT32_MAX or 3 * n + 2 > INT32_MAX:
        raise SuperLUSerialSessionError("matrix order exceeds audited SuperLU bounds")
    if nnz < 1 or nnz > INT32_MAX:
        raise SuperLUSerialSessionError("matrix nnz exceeds audited SuperLU bounds")
    ordering = options["column_ordering"]
    if ordering == "mmd_ata":
        row_degrees = np.diff(matrix.indptr)
        ata_bound = sum(int(value) * int(value) for value in row_degrees)
        if ata_bound > INT32_MAX:
            raise SuperLUSerialSessionError("MMD_ATA structural bound exceeds int32")
    elif ordering == "mmd_at_plus_a" and 2 * nnz > INT32_MAX:
        raise SuperLUSerialSessionError("MMD_AT_PLUS_A structural bound exceeds int32")
    elif ordering == "colamd":
        colamd_bound = 2 * nnz + nnz // 5 + 12 * n + 64
        if colamd_bound >= INT32_MAX:
            raise SuperLUSerialSessionError("COLAMD workspace bound exceeds int32")
    _positive_int(rhs_count, label="rhs_count", maximum=INT64_MAX)
    largest_block = min(rhs_count, int(lifecycle["native_block_size_rhs"]))
    if n * largest_block > INT32_MAX:
        raise SuperLUSerialSessionError("n*native_block_size_rhs exceeds dgstrs int32")


def _load_rhs_matrix(path: Path, *, n: int) -> np.ndarray:
    _regular_file(path, label="RHS matrix")
    try:
        if path.suffix.lower() == ".npy":
            raw = np.load(path, allow_pickle=False)
        elif path.suffix.lower() == ".mtx":
            raw = scipy.io.mmread(path, spmatrix=True)
        else:
            raw = np.loadtxt(path, dtype=np.float64)
    except (OSError, ValueError, TypeError) as exc:
        raise SuperLUSerialSessionError("RHS matrix cannot be decoded") from exc
    if sp.issparse(raw):
        raw = raw.toarray()
    value = np.asarray(raw)
    if np.iscomplexobj(value) or not np.issubdtype(value.dtype, np.number):
        raise SuperLUSerialSessionError("RHS matrix must be real numeric")
    if value.ndim == 1:
        value = value.reshape(n, 1)
    if value.ndim != 2 or value.shape[0] != n or value.shape[1] < 1:
        raise SuperLUSerialSessionError(f"RHS matrix must have shape ({n}, K), K >= 1")
    result = np.asarray(value, dtype=np.float64, order="F")
    if not np.all(np.isfinite(result)):
        raise SuperLUSerialSessionError("RHS matrix contains non-finite values")
    return result


def _generated_rhs_matrix(matrix: sp.csr_matrix, *, count: int, seed: int) -> np.ndarray:
    _positive_int(count, label="rhs_count", maximum=INT64_MAX)
    if type(seed) is not int or seed < 0 or seed + count - 1 > INT64_MAX:
        raise SuperLUSerialSessionError("RHS seed range is invalid")
    result = np.empty((matrix.shape[0], count), dtype=np.float64, order="F")
    for offset in range(count):
        rhs, _ = operator_image_rhs(matrix, seed=seed + offset)
        result[:, offset] = rhs
    return result


def _write_matrix_wire(path: Path, matrix: sp.csr_matrix) -> None:
    csc = matrix.tocsc(copy=True)
    csc.sum_duplicates()
    csc.eliminate_zeros()
    csc.sort_indices()
    with path.open("wb") as handle:
        handle.write(struct.pack("<16sQQ", _MATRIX_MAGIC, csc.shape[0], csc.nnz))
        handle.write(np.asarray(csc.indptr, dtype="<i8").tobytes(order="C"))
        handle.write(np.asarray(csc.indices, dtype="<i8").tobytes(order="C"))
        handle.write(np.asarray(csc.data, dtype="<f8").tobytes(order="C"))
        handle.flush()
        os.fsync(handle.fileno())


def _deadline(timeout_sec: float | None) -> float | None:
    return None if timeout_sec is None else time.monotonic() + timeout_sec


def _remaining(deadline: float | None) -> float | None:
    if deadline is None:
        return None
    remaining = deadline - time.monotonic()
    if remaining <= 0.0:
        raise SuperLUSerialSessionError("native session deadline expired")
    return remaining


def _read_exact(
    fd: int,
    size: int,
    *,
    deadline: float | None,
    checkpoint: Callable[[], None] | None = None,
    checkpoint_interval: float = 0.02,
) -> bytes:
    chunks: list[bytes] = []
    complete = 0
    while complete < size:
        timeout = _remaining(deadline)
        if checkpoint is not None:
            timeout = checkpoint_interval if timeout is None else min(timeout, checkpoint_interval)
        ready, _, _ = select.select([fd], [], [], timeout)
        if not ready:
            if checkpoint is not None:
                checkpoint()
                continue
            raise SuperLUSerialSessionError("native session event read timed out")
        chunk = os.read(fd, min(size - complete, 1024 * 1024))
        if not chunk:
            raise SuperLUSerialSessionError("native session event channel closed")
        chunks.append(chunk)
        complete += len(chunk)
    return b"".join(chunks)


def _write_exact(
    fd: int,
    data: bytes,
    *,
    deadline: float | None,
    checkpoint: Callable[[], None] | None = None,
    checkpoint_interval: float = 0.02,
) -> None:
    view = memoryview(data)
    complete = 0
    while complete < len(view):
        timeout = _remaining(deadline)
        if checkpoint is not None:
            timeout = checkpoint_interval if timeout is None else min(timeout, checkpoint_interval)
        _, ready, _ = select.select([], [fd], [], timeout)
        if not ready:
            if checkpoint is not None:
                checkpoint()
                continue
            raise SuperLUSerialSessionError("native session command write timed out")
        try:
            wrote = os.write(fd, view[complete : complete + 1024 * 1024])
        except BrokenPipeError as exc:
            raise SuperLUSerialSessionError("native session command channel closed") from exc
        if wrote <= 0:
            raise SuperLUSerialSessionError("native session command write failed")
        complete += wrote


def _encode_frame(frame_type: int, sequence: int, payload: bytes) -> bytes:
    digest = hashlib.sha256(payload).digest()
    return _FRAME.pack(
        _FRAME_MAGIC,
        _FRAME_VERSION,
        frame_type,
        sequence,
        len(payload),
        0,
        0,
        digest,
    ) + payload


def _read_frame(
    fd: int,
    *,
    deadline: float | None,
    maximum_payload: int,
    checkpoint: Callable[[], None] | None = None,
    checkpoint_interval: float = 0.02,
) -> tuple[int, int, bytes]:
    header = _read_exact(
        fd,
        _FRAME.size,
        deadline=deadline,
        checkpoint=checkpoint,
        checkpoint_interval=checkpoint_interval,
    )
    magic, version, frame_type, sequence, size, flags, reserved, digest = _FRAME.unpack(
        header
    )
    if magic != _FRAME_MAGIC or version != _FRAME_VERSION or flags != 0 or reserved != 0:
        raise SuperLUSerialSessionError("native session returned an invalid frame header")
    if size > maximum_payload:
        raise SuperLUSerialSessionError("native session frame exceeds its expected bound")
    payload = _read_exact(
        fd,
        size,
        deadline=deadline,
        checkpoint=checkpoint,
        checkpoint_interval=checkpoint_interval,
    )
    if hashlib.sha256(payload).digest() != digest:
        raise SuperLUSerialSessionError("native session frame digest mismatch")
    return frame_type, sequence, payload


def _parse_json_payload(payload: bytes, *, label: str) -> dict[str, Any]:
    if len(payload) > MAX_JSON_BYTES:
        raise SuperLUSerialSessionError(f"{label} JSON is oversized")
    try:
        value = json.loads(payload.decode("utf-8"), object_pairs_hook=_strict_object_pairs)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SuperLUSerialSessionError(f"{label} is not valid JSON") from exc
    if not isinstance(value, dict):
        raise SuperLUSerialSessionError(f"{label} must be a JSON object")
    return value


def _require_sha256(value: Any, *, label: str) -> str:
    if (
        type(value) is not str
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise SuperLUSerialSessionError(f"{label} is not a lowercase SHA-256 digest")
    return value


def _tool_version_output_sha256(path: Path) -> str:
    try:
        completed = subprocess.run(
            [str(path.resolve(strict=True)), "--version"],
            check=False,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=30.0,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise SuperLUSerialSessionError("cannot query build tool identity") from exc
    if completed.returncode != 0 or len(completed.stdout) > MAX_JSON_BYTES:
        raise SuperLUSerialSessionError("cannot query build tool identity")
    return hashlib.sha256(completed.stdout).hexdigest()


def _git_checkout_value(path: Path, *arguments: str) -> str:
    try:
        completed = subprocess.run(
            ["git", "-C", str(path.resolve(strict=True)), *arguments],
            check=False,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=30.0,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise SuperLUSerialSessionError("cannot inspect pinned SuperLU checkout") from exc
    if completed.returncode != 0:
        raise SuperLUSerialSessionError("cannot inspect pinned SuperLU checkout")
    return completed.stdout.strip()


def _build_recipe_bytes(receipt: Mapping[str, Any]) -> bytes:
    code_root = Path(__file__).resolve().parents[2]
    source = code_root / "native/superlu_serial_session/main.c"
    cmake = code_root / "native/superlu_serial_session/CMakeLists.txt"
    sources = receipt["sources"]
    values = (
        ("source_sha256", sources[str(source.resolve(strict=True))]),
        ("cmake_sha256", sources[str(cmake.resolve(strict=True))]),
        ("script_sha256", receipt["build_script"]["sha256"]),
        ("superlu_serial_commit", receipt["superlu_serial_commit"]),
        (
            "compiler_version_sha256",
            receipt["toolchain"]["compiler"]["version_output_sha256"],
        ),
        (
            "cmake_version_sha256",
            receipt["toolchain"]["cmake"]["version_output_sha256"],
        ),
        ("compiler_binary_sha256", receipt["toolchain"]["compiler"]["sha256"]),
        ("cmake_binary_sha256", receipt["toolchain"]["cmake"]["sha256"]),
        ("superlu_library_sha256", receipt["superlu_archive"]["sha256"]),
        ("cblas_library_sha256", receipt["cblas_archive"]["sha256"]),
        ("public_header_sha256", receipt["superlu_public_header"]["sha256"]),
        ("build_type", "Release"),
        ("index_width_bits", "32"),
        ("threading_backend", "none"),
        ("blas_backend", "bundled-c-no-vendor-blas"),
    )
    return "".join(f"{key}={value}\n" for key, value in values).encode("ascii")


def _wrapper_source_sha256(receipt: Mapping[str, Any]) -> str:
    source = (
        Path(__file__).resolve().parents[2]
        / "native/superlu_serial_session/main.c"
    ).resolve(strict=True)
    return str(receipt["sources"][str(source)])


def _verify_receipt_and_identity(
    executable: Path, receipt_path: Path
) -> tuple[dict[str, Any], dict[str, Any], str]:
    _regular_file(executable, label="session executable", executable=True)
    _regular_file(receipt_path, label="session build receipt")
    receipt_hash_before = _sha256_file(receipt_path)
    receipt = _read_json_file(receipt_path, label="session build receipt")
    if _sha256_file(receipt_path) != receipt_hash_before:
        raise SuperLUSerialSessionError("session build receipt changed while it was read")
    if set(receipt) != _RECEIPT_KEYS or receipt.get("schema_version") != RECEIPT_SCHEMA:
        raise SuperLUSerialSessionError("session build receipt schema is invalid")
    try:
        if (
            receipt["superlu_serial_commit"] != SUPERLU_SERIAL_COMMIT
            or receipt["superlu_serial_version"] != SUPERLU_SERIAL_VERSION
        ):
            raise SuperLUSerialSessionError(
                "session build receipt dependency identity is inconsistent"
            )
        compile_configuration = receipt["compile_configuration"]
        if compile_configuration != {
            "build_type": "Release",
            "precision": "real-double",
            "index_width_bits": 32,
            "threading_backend": "none",
            "blas_backend": "bundled-c-no-vendor-blas",
        }:
            raise SuperLUSerialSessionError(
                "session build receipt compile configuration is inconsistent"
            )

        code_root = Path(__file__).resolve().parents[2]
        expected_sources = (
            code_root / "native/superlu_serial_session/main.c",
            code_root / "native/superlu_serial_session/CMakeLists.txt",
            code_root / "src/agentic_linear_solver/superlu_serial_session_backend.py",
            code_root / "src/agentic_linear_solver/exec_descriptor.py",
            code_root / "scripts/build_superlu_serial_session_backend.sh",
            code_root / "scripts/write_superlu_serial_session_build_receipt.py",
        )
        expected_source_map = {
            str(path.resolve(strict=True)): _sha256_file(path)
            for path in expected_sources
        }
        if receipt["sources"] != expected_source_map:
            raise SuperLUSerialSessionError("session build receipt source closure drifted")
        build_script = code_root / "scripts/build_superlu_serial_session_backend.sh"
        if receipt["build_script"] != {
            "resolved_path": str(build_script.resolve(strict=True)),
            "sha256": _sha256_file(build_script),
        }:
            raise SuperLUSerialSessionError("session build script binding drifted")

        executable_row = receipt["executable"]
        identity_payload, executable_sha = _query_bound_executable_identity(
            executable
        )
        if executable_row != {
            "resolved_path": str(executable.resolve(strict=True)),
            "sha256": executable_sha,
        }:
            raise SuperLUSerialSessionError(
                "session executable does not match its build receipt"
            )

        toolchain = receipt["toolchain"]
        if not isinstance(toolchain, dict) or set(toolchain) != {"cmake", "compiler"}:
            raise SuperLUSerialSessionError("session build toolchain schema is invalid")
        for row in toolchain.values():
            if not isinstance(row, dict) or set(row) != {
                "resolved_path",
                "sha256",
                "version_output_sha256",
            }:
                raise SuperLUSerialSessionError("session build tool row is invalid")
            path = Path(row["resolved_path"])
            _regular_file(path, label="session build tool", executable=True)
            if (
                _sha256_file(path) != _require_sha256(
                    row["sha256"], label="build tool SHA-256"
                )
                or _tool_version_output_sha256(path)
                != _require_sha256(
                    row["version_output_sha256"],
                    label="build tool version SHA-256",
                )
            ):
                raise SuperLUSerialSessionError("session build tool identity drifted")

        for name in ("superlu_archive", "cblas_archive", "superlu_public_header"):
            row = receipt[name]
            if not isinstance(row, dict) or set(row) != {"resolved_path", "sha256"}:
                raise SuperLUSerialSessionError(f"session {name} receipt row is invalid")
            path = Path(row["resolved_path"])
            _regular_file(path, label=name)
            if _sha256_file(path) != _require_sha256(
                row["sha256"], label=f"{name} SHA-256"
            ):
                raise SuperLUSerialSessionError(f"session {name} bytes drifted")

        checkout = receipt["superlu_source_checkout"]
        if not isinstance(checkout, dict) or set(checkout) != {
            "resolved_path",
            "commit",
            "tree",
        }:
            raise SuperLUSerialSessionError("SuperLU checkout receipt row is invalid")
        checkout_path = Path(checkout["resolved_path"])
        if (
            checkout["commit"] != SUPERLU_SERIAL_COMMIT
            or _git_checkout_value(checkout_path, "rev-parse", "HEAD")
            != SUPERLU_SERIAL_COMMIT
            or _git_checkout_value(checkout_path, "rev-parse", "HEAD^{tree}")
            != checkout["tree"]
            or _git_checkout_value(checkout_path, "status", "--porcelain=v1")
        ):
            raise SuperLUSerialSessionError("pinned SuperLU checkout drifted")

        if receipt["runtime_linkage"] != _runtime_linkage(executable):
            raise SuperLUSerialSessionError("session runtime dependency closure drifted")
        build_recipe_sha = hashlib.sha256(_build_recipe_bytes(receipt)).hexdigest()
        if build_recipe_sha != _require_sha256(
            receipt["build_recipe_sha256"], label="build recipe SHA-256"
        ):
            raise SuperLUSerialSessionError("session embedded build recipe drifted")
        unsigned = {
            key: value for key, value in receipt.items() if key != "receipt_sha256"
        }
        if canonical_sha256(unsigned) != _require_sha256(
            receipt["receipt_sha256"], label="receipt SHA-256"
        ):
            raise SuperLUSerialSessionError("session build receipt self-hash drifted")
    except (KeyError, OSError, TypeError, ValueError) as exc:
        raise SuperLUSerialSessionError(
            f"session build receipt verification failed: {exc}"
        ) from exc
    identity = _parse_json_payload(identity_payload, label="session identity")
    required = {
        "schema_version",
        "blas_backend",
        "index_width_bits",
        "protocol_version",
        "recipe_sha256",
        "source_commit",
        "source_sha256",
        "superlu_serial_version",
        "threading_backend",
    }
    if set(identity) != required or identity.get("schema_version") != IDENTITY_SCHEMA:
        raise SuperLUSerialSessionError("session executable identity schema is invalid")
    if (
        identity["recipe_sha256"] != receipt["build_recipe_sha256"]
        or identity["source_sha256"] != _wrapper_source_sha256(receipt)
        or identity["source_commit"] != SUPERLU_SERIAL_COMMIT
        or identity["superlu_serial_version"] != SUPERLU_SERIAL_VERSION
        or identity["protocol_version"] != _FRAME_VERSION
        or identity["threading_backend"] != "none"
        or identity["blas_backend"] != "bundled-c-no-vendor-blas"
        or identity["index_width_bits"] != 32
    ):
        raise SuperLUSerialSessionError("session executable identity is inconsistent")
    if _sha256_file(receipt_path) != receipt_hash_before:
        raise SuperLUSerialSessionError("session build receipt changed during verification")
    if _sha256_file(executable) != executable_sha:
        raise SuperLUSerialSessionError("session executable changed during verification")
    return receipt, identity, executable_sha


def _runtime_linkage(executable: Path) -> list[dict[str, str]]:
    """Hash the exact dynamic runtime closure used by the native executable."""

    try:
        completed = subprocess.run(
            (["otool", "-L"] if sys.platform == "darwin" else ["ldd"]) + [str(executable.resolve())],
            check=False,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=10.0,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise SuperLUSerialSessionError("cannot inspect native runtime linkage") from exc
    if completed.returncode != 0 or len(completed.stdout) > MAX_JSON_BYTES:
        raise SuperLUSerialSessionError("native runtime linkage query failed")
    records: list[dict[str, str]] = []
    for raw_line in completed.stdout.splitlines():
        tokens = raw_line.strip().split()
        if not tokens:
            continue
        if len(tokens) == 1 and tokens[0].endswith(":"):
            # otool -L echoes the inspected binary on its first line.
            continue
        if "=>" in tokens:
            marker = tokens.index("=>")
            if marker + 1 >= len(tokens) or tokens[marker + 1] == "not":
                raise SuperLUSerialSessionError("native runtime dependency is unresolved")
            candidate = tokens[marker + 1]
            soname = tokens[0]
        elif tokens[0].startswith("/"):
            candidate = tokens[0]
            soname = Path(candidate).name
        else:
            # linux-vdso is a kernel mapping, not a hashable filesystem object.
            continue
        if sys.platform == "darwin" and not Path(candidate).exists():
            # macOS keeps the system libraries in the dyld shared cache, where
            # they have no on-disk file to open or hash.  The marker below is
            # emitted identically by the receipt writer and by every re-check,
            # so the remaining dependencies still compare by digest.
            records.append(
                {
                    "soname": soname,
                    "resolved_path": candidate,
                    "sha256": "dyld-shared-cache-not-hashable",
                }
            )
            continue
        path = Path(candidate).resolve(strict=True)
        _regular_file(path, label=f"runtime dependency {soname}")
        records.append(
            {
                "soname": soname,
                "resolved_path": str(path),
                "sha256": _sha256_file(path),
            }
        )
    if not records:
        raise SuperLUSerialSessionError("native runtime dependency closure is empty")
    return sorted(records, key=lambda value: (value["soname"], value["resolved_path"]))


def _verified_build_identity_sha256(
    *,
    receipt: Mapping[str, Any],
    identity: Mapping[str, Any],
    executable_sha256: str,
    runtime_linkage: Sequence[Mapping[str, str]],
) -> str:
    """Bind the executable, build receipt, embedded identity, and runtime DSOs."""

    return canonical_sha256(
        {
            "backend": BACKEND_VERSION,
            "executable_sha256": executable_sha256,
            "receipt": dict(receipt),
            "embedded_identity": dict(identity),
            "runtime_linkage": [dict(item) for item in runtime_linkage],
        }
    )


class SuperLUSerialSession:
    """One persistent native process and one matrix/factorization state.

    ``pid``, ``current_phase``, and ``wall_time_sec`` are intentionally public
    so the platform's common resource guard can supervise this worker without
    the numerical backend owning a second watchdog implementation.
    """

    def __init__(
        self,
        *,
        matrix_wire: Path,
        n: int,
        nnz: int,
        executable: Path,
        receipt_path: Path,
        threads: int,
        timeout_sec: float | None,
        phase_callback: Callable[[Mapping[str, Any]], None] | None = None,
        resource_guard: NativeResourceGuard | None = None,
        pre_exec_launcher: Path | None = None,
        expected_pre_exec_launcher_sha256: str | None = None,
        outer_resource_managed: bool = False,
    ) -> None:
        self.receipt, self.identity, self.executable_sha256 = (
            _verify_receipt_and_identity(executable, receipt_path)
        )
        self.executable_path = executable.resolve(strict=True)
        self.runtime_linkage = _runtime_linkage(executable)
        self.n = n
        self.nnz = nnz
        if threads != 1:
            raise SuperLUSerialSessionError(
                "serial SuperLU session requires exactly one process thread"
            )
        self.threads = 1
        self.current_phase: dict[str, Any] = {"name": "starting"}
        self.phase_callback = phase_callback
        self.resource_guard = resource_guard
        if type(outer_resource_managed) is not bool:
            raise SuperLUSerialSessionError(
                "outer_resource_managed must be boolean"
            )
        if outer_resource_managed and resource_guard is not None:
            raise SuperLUSerialSessionError(
                "outer-managed resources cannot also use an internal guard"
            )
        if outer_resource_managed and pre_exec_launcher is not None:
            raise SuperLUSerialSessionError(
                "outer-managed resources inherit scope and do not use a launcher"
            )
        self.outer_resource_managed = outer_resource_managed
        self.resource_watchdog: NativeResourceWatchdog | None = None
        self.resource_snapshot: NativeResourceSnapshot | None = None
        self.resource_termination: dict[str, Any] | None = None
        self._guard_closed = False
        self.pre_exec_launcher_sha256: str | None = None
        self.pre_exec_launcher_path: Path | None = None
        if (pre_exec_launcher is None) != (
            expected_pre_exec_launcher_sha256 is None
        ):
            raise SuperLUSerialSessionError(
                "pre-exec launcher path and expected SHA-256 must be supplied together"
            )
        if resource_guard is not None and resource_guard.formal and (
            pre_exec_launcher is None
            or expected_pre_exec_launcher_sha256 is None
        ):
            raise SuperLUSerialSessionError(
                "formal resources require a hash-bound pre-exec launcher"
            )
        if pre_exec_launcher is not None:
            _regular_file(
                pre_exec_launcher,
                label="pre-exec resource launcher",
                executable=True,
            )
            if (
                type(expected_pre_exec_launcher_sha256) is not str
                or len(expected_pre_exec_launcher_sha256) != 64
                or any(
                    value not in "0123456789abcdef"
                    for value in expected_pre_exec_launcher_sha256
                )
            ):
                raise SuperLUSerialSessionError(
                    "expected pre-exec launcher SHA-256 is invalid"
                )
            observed_launcher_sha256 = _sha256_file(pre_exec_launcher)
            if observed_launcher_sha256 != expected_pre_exec_launcher_sha256:
                raise SuperLUSerialSessionError(
                    "pre-exec resource launcher hash mismatch"
                )
            self.pre_exec_launcher_sha256 = observed_launcher_sha256
            self.pre_exec_launcher_path = pre_exec_launcher.resolve(strict=True)
        self._action_limit_failure_type: str | None = None
        self.started_monotonic = time.monotonic()
        self.deadline = _deadline(timeout_sec)
        self._sequence = 1
        self._closed = False
        self._stderr = tempfile.TemporaryFile(mode="w+b")
        executable_fd = _open_bound_executable(executable)
        if _sha256_fd(executable_fd) != self.executable_sha256:
            os.close(executable_fd)
            self._stderr.close()
            raise SuperLUSerialSessionError(
                "session executable changed before its bound launch"
            )
        try:
            matrix_fd = os.open(
                matrix_wire,
                os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0),
            )
        except OSError as exc:
            os.close(executable_fd)
            self._stderr.close()
            raise SuperLUSerialSessionError("cannot open bound matrix input") from exc
        command_read, command_write = os.pipe()
        event_read, event_write = os.pipe()
        launch_read = -1
        launch_write = -1
        launcher_fd = -1
        environment = os.environ.copy()
        environment.update(
            {
                "OMP_NUM_THREADS": "1",
                "OMP_DYNAMIC": "FALSE",
                "OMP_MAX_ACTIVE_LEVELS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "MKL_DYNAMIC": "FALSE",
                "BLIS_NUM_THREADS": "1",
            }
        )
        target_command = [
            exec_path_for_descriptor(executable_fd),
            "--session",
            "--matrix-fd",
            str(matrix_fd),
            "--command-fd",
            str(command_read),
            "--event-fd",
            str(event_write),
        ]
        pass_descriptors = [executable_fd, matrix_fd, command_read, event_write]
        if pre_exec_launcher is None:
            command = target_command
        else:
            try:
                launcher_fd = _open_bound_executable(pre_exec_launcher)
                if _sha256_fd(launcher_fd) != self.pre_exec_launcher_sha256:
                    raise SuperLUSerialSessionError(
                        "pre-exec resource launcher changed before its bound launch"
                    )
                launch_read, launch_write = os.pipe()
            except (OSError, SuperLUSerialSessionError) as exc:
                for descriptor in (
                    executable_fd,
                    matrix_fd,
                    command_read,
                    command_write,
                    event_read,
                    event_write,
                    launcher_fd,
                ):
                    if descriptor >= 0:
                        os.close(descriptor)
                self._stderr.close()
                raise SuperLUSerialSessionError(
                    "pre-exec resource launcher changed before its bound launch"
                ) from exc
            pass_descriptors.extend((launcher_fd, launch_read))
            command = [
                exec_path_for_descriptor(launcher_fd),
                "--launch-gate-fd",
                str(launch_read),
                "--",
                *target_command,
            ]
        if self.resource_guard is not None:
            try:
                self.resource_guard.prepare()
            except NativeResourceGuardError as exc:
                for descriptor in (
                    executable_fd,
                    matrix_fd,
                    command_read,
                    command_write,
                    event_read,
                    event_write,
                    launch_read,
                    launch_write,
                    launcher_fd,
                ):
                    if descriptor >= 0:
                        os.close(descriptor)
                self._stderr.close()
                raise SuperLUSerialSessionError(
                    "cannot prepare native resource guard"
                ) from exc
        try:
            self.process = subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=self._stderr,
                pass_fds=tuple(pass_descriptors),
                env=environment,
                start_new_session=not self.outer_resource_managed,
            )
        except OSError as exc:
            for descriptor in (
                executable_fd,
                matrix_fd,
                command_read,
                command_write,
                event_read,
                event_write,
                launch_read,
                launch_write,
                launcher_fd,
            ):
                if descriptor >= 0:
                    os.close(descriptor)
            self._stderr.close()
            self._close_guard()
            raise SuperLUSerialSessionError("cannot start native session") from exc
        os.close(executable_fd)
        os.close(matrix_fd)
        os.close(command_read)
        os.close(event_write)
        if launch_read >= 0:
            os.close(launch_read)
            launch_read = -1
        if launcher_fd >= 0:
            os.close(launcher_fd)
            launcher_fd = -1
        self._command_fd = command_write
        self._event_fd = event_read
        try:
            if self.resource_guard is not None:
                self.resource_guard.attach(self.process)
                self.resource_snapshot = self.resource_guard.sample()
                baseline_violation = self.resource_guard.violation(
                    self.resource_snapshot
                )
                if baseline_violation is not None:
                    self.resource_guard.terminate(self.process)
                    self.resource_termination = {
                        "failure_type": baseline_violation.kind,
                        "violation": baseline_violation.to_dict(),
                        "snapshot": self.resource_snapshot.to_dict(),
                        "phase": dict(self.current_phase),
                    }
                    raise SuperLUSerialResourceTermination(
                        "native resource limit exceeded before gate release",
                        failure_type=baseline_violation.kind,
                        snapshot=self.resource_snapshot,
                    )
                self.resource_watchdog = NativeResourceWatchdog(
                    self.resource_guard, self.process
                )
                self.resource_watchdog.start()
            if launch_write >= 0:
                _write_exact(launch_write, b"L", deadline=self.deadline)
                os.close(launch_write)
                launch_write = -1
            # Release the native allocation gate only after guard attachment.
            _write_exact(self._command_fd, b"\xa5", deadline=self.deadline)
            event_type, sequence, payload = _read_frame(
                self._event_fd,
                deadline=self.deadline,
                maximum_payload=MAX_JSON_BYTES,
            )
            if event_type != _EVENT_HELLO or sequence != 0:
                raise SuperLUSerialSessionError("native session did not begin with hello")
            self.hello = _parse_json_payload(payload, label="session hello")
            self._validate_hello()
            self.current_phase = {"name": "idle", "generation": 0}
        except Exception:
            if launch_write >= 0:
                os.close(launch_write)
            self.abort()
            raise

    @property
    def pid(self) -> int:
        return self.process.pid

    @property
    def wall_time_sec(self) -> float:
        return time.monotonic() - self.started_monotonic

    def _close_guard(self) -> None:
        if self.resource_guard is None or self._guard_closed:
            return
        try:
            if self.resource_watchdog is not None:
                self.resource_watchdog.close()
            else:
                self.resource_guard.close()
        finally:
            self._guard_closed = True

    def _watchdog_check(self) -> None:
        watchdog = self.resource_watchdog
        guard = self.resource_guard
        if watchdog is None or guard is None:
            return
        self.resource_snapshot = guard.last_snapshot
        if watchdog.monitor_error is not None:
            exc = watchdog.monitor_error
            self.resource_termination = {
                "failure_type": "resource_guard_failure",
                "message": str(exc),
                "phase": dict(self.current_phase),
            }
            raise SuperLUSerialResourceTermination(
                "native resource guard failed",
                failure_type="resource_guard_failure",
                snapshot=self.resource_snapshot,
            ) from exc
        violation = watchdog.violation
        if violation is None:
            return
        snapshot = guard.last_snapshot
        failure_type = (
            self._action_limit_failure_type
            if violation.kind == "action_timeout"
            and self._action_limit_failure_type is not None
            else violation.kind
        )
        self.resource_termination = {
            "failure_type": failure_type,
            "violation": violation.to_dict(),
            "snapshot": None if snapshot is None else snapshot.to_dict(),
            "phase": dict(self.current_phase),
        }
        raise SuperLUSerialResourceTermination(
            f"native resource limit exceeded: {violation.kind}",
            failure_type=failure_type,
            snapshot=snapshot,
        )

    def _synchronize_resource_snapshot(self) -> None:
        guard = self.resource_guard
        if guard is None:
            return
        self._watchdog_check()
        try:
            snapshot = guard.sample()
        except NativeResourceGuardError as exc:
            try:
                guard.terminate(self.process)
            except NativeResourceGuardError:
                pass
            self.resource_termination = {
                "failure_type": "resource_guard_failure",
                "message": str(exc),
                "phase": dict(self.current_phase),
            }
            raise SuperLUSerialResourceTermination(
                "native resource guard failed",
                failure_type="resource_guard_failure",
                snapshot=self.resource_snapshot,
            ) from exc
        self.resource_snapshot = snapshot
        violation = guard.violation(snapshot)
        if violation is None:
            self._watchdog_check()
            return
        failure_type = (
            self._action_limit_failure_type
            if violation.kind == "action_timeout"
            and self._action_limit_failure_type is not None
            else violation.kind
        )
        guard.terminate(self.process)
        self.resource_termination = {
            "failure_type": failure_type,
            "violation": violation.to_dict(),
            "snapshot": snapshot.to_dict(),
            "phase": dict(self.current_phase),
        }
        raise SuperLUSerialResourceTermination(
            f"native resource limit exceeded: {violation.kind}",
            failure_type=failure_type,
            snapshot=snapshot,
        )

    def begin_action(
        self,
        *,
        action_timeout_sec: float | None,
        workload_deadline_remaining_sec: float | None,
    ) -> None:
        if self.resource_watchdog is not None:
            candidates: list[tuple[str, float]] = []
            if action_timeout_sec is not None:
                candidates.append(("action_timeout", float(action_timeout_sec)))
            if workload_deadline_remaining_sec is not None:
                if workload_deadline_remaining_sec <= 0.0:
                    raise SuperLUSerialResourceTermination(
                        "workload deadline is exhausted before native action",
                        failure_type="workload_timeout",
                        snapshot=self.resource_snapshot,
                    )
                candidates.append(
                    ("workload_timeout", float(workload_deadline_remaining_sec))
                )
            failure_type, effective = (
                min(candidates, key=lambda value: value[1])
                if candidates
                else ("action_timeout", None)
            )
            try:
                self.resource_watchdog.begin_action(timeout_sec=effective)
                self._action_limit_failure_type = failure_type
            except NativeResourceGuardError as exc:
                raise SuperLUSerialSessionError(
                    "cannot begin native resource action deadline"
                ) from exc

    def end_action(self) -> None:
        if self.resource_watchdog is not None:
            try:
                self.resource_watchdog.end_action()
                self._watchdog_check()
                self._action_limit_failure_type = None
            except NativeResourceGuardError as exc:
                raise SuperLUSerialSessionError(
                    "cannot end native resource action deadline"
                ) from exc

    def stderr_tail(self, maximum: int = 4096) -> str:
        try:
            self._stderr.flush()
            self._stderr.seek(0, os.SEEK_END)
            length = self._stderr.tell()
            self._stderr.seek(max(0, length - maximum), os.SEEK_SET)
            return self._stderr.read(maximum).decode("utf-8", errors="replace")
        except (OSError, ValueError):
            return ""

    def _validate_hello(self) -> None:
        required = {
            "schema_version",
            "blas_backend",
            "index_width_bits",
            "n",
            "nnz",
            "protocol_version",
            "recipe_sha256",
            "source_commit",
            "source_sha256",
            "superlu_serial_version",
            "threading_backend",
        }
        hello = self.hello
        if set(hello) != required or hello.get("schema_version") != HELLO_SCHEMA:
            raise SuperLUSerialSessionError("native session hello schema is invalid")
        if (
            hello["n"] != self.n
            or hello["nnz"] != self.nnz
            or hello["recipe_sha256"] != self.receipt["build_recipe_sha256"]
            or hello["source_sha256"] != _wrapper_source_sha256(self.receipt)
            or hello["source_commit"] != SUPERLU_SERIAL_COMMIT
            or hello["protocol_version"] != _FRAME_VERSION
            or hello["superlu_serial_version"] != SUPERLU_SERIAL_VERSION
            or hello["threading_backend"] != "none"
            or hello["blas_backend"] != "bundled-c-no-vendor-blas"
            or hello["index_width_bits"] != 32
        ):
            raise SuperLUSerialSessionError("native session hello provenance is inconsistent")

    def _phase_event(self, payload: bytes) -> None:
        if len(payload) != _PHASE.size:
            raise SuperLUSerialSessionError("native phase event has the wrong length")
        phase, reserved0, generation, rhs_start, count, reserved1 = _PHASE.unpack(payload)
        if reserved0 != 0 or reserved1 != 0 or phase not in {1, 2}:
            raise SuperLUSerialSessionError("native phase event is invalid")
        self.current_phase = {
            "name": "setup" if phase == 1 else "solve_block",
            "generation": generation,
            "rhs_start": rhs_start,
            "rhs_count": count,
        }
        if self.phase_callback is not None:
            self.phase_callback(dict(self.current_phase))

    def _request(
        self,
        command_type: int,
        payload: bytes,
        *,
        expected_event: int,
        maximum_response_payload: int,
        synchronize_resource: bool = True,
    ) -> bytes:
        if self._closed:
            raise SuperLUSerialSessionError("native session is closed")
        sequence = self._sequence
        self._sequence += 1
        try:
            _write_exact(
                self._command_fd,
                _encode_frame(command_type, sequence, payload),
                deadline=self.deadline,
            )
            while True:
                event_type, event_sequence, event_payload = _read_frame(
                    self._event_fd,
                    deadline=self.deadline,
                    maximum_payload=maximum_response_payload,
                )
                if event_sequence != sequence:
                    raise SuperLUSerialSessionError("native event sequence is inconsistent")
                if event_type == _EVENT_PHASE:
                    self._phase_event(event_payload)
                    continue
                if event_type == _EVENT_ERROR:
                    detail = _parse_json_payload(event_payload, label="native error")
                    raise SuperLUSerialSessionError(f"native session error: {detail}")
                if event_type != expected_event:
                    raise SuperLUSerialSessionError("native session returned an unexpected event")
                if synchronize_resource:
                    self._synchronize_resource_snapshot()
                else:
                    self._watchdog_check()
                self.current_phase = {"name": "idle"}
                return event_payload
        except SuperLUSerialSessionError as exc:
            self._watchdog_check()
            if isinstance(exc, SuperLUSerialResourceTermination):
                raise
            if self.process.poll() is not None:
                tail = self.stderr_tail()
                raise SuperLUSerialSessionError(
                    f"native session exited {self.process.returncode}: {tail}"
                ) from exc
            raise

    def setup(self, operation: str, options: Mapping[str, Any]) -> dict[str, Any]:
        if operation not in _OPERATIONS:
            raise SuperLUSerialSessionError("unknown setup operation")
        payload = _SETUP.pack(
            _OPERATIONS[operation],
            _ORDERINGS[str(options["column_ordering"])],
            int(bool(options["equilibration"])),
            int(bool(options["symmetric_mode"])),
            0,
            0,
            0,
            0,
            float(options["diagonal_pivot_threshold"]),
        )
        response = self._request(
            _COMMAND_SETUP,
            payload,
            expected_event=_EVENT_SETUP_RESULT,
            maximum_response_payload=MAX_JSON_BYTES,
        )
        value = _parse_json_payload(response, label="native setup result")
        required = {
            "factor_memory_bytes",
            "factor_nnz_l",
            "factor_nnz_l_plus_u",
            "factor_nnz_u",
            "fill_ratio",
            "generation",
            "info",
            "memory_expansions",
            "operation",
            "peak_rss_bytes",
            "reciprocal_condition_number",
            "reciprocal_pivot_growth",
            "setup_time_sec",
            "status",
            "total_memory_bytes",
        }
        if set(value) != required or value["operation"] != operation:
            raise SuperLUSerialSessionError("native setup result schema is invalid")
        if value["status"] not in {"success", "singular", "memory_failure"}:
            raise SuperLUSerialSessionError("native setup status is invalid")
        for key in (
            "factor_memory_bytes",
            "fill_ratio",
            "reciprocal_condition_number",
            "reciprocal_pivot_growth",
            "setup_time_sec",
            "total_memory_bytes",
        ):
            value[key] = _finite_float(value[key], label=f"native {key}")
        for key in (
            "factor_nnz_l",
            "factor_nnz_l_plus_u",
            "factor_nnz_u",
            "generation",
            "info",
            "memory_expansions",
            "peak_rss_bytes",
        ):
            if type(value[key]) is not int or value[key] < 0:
                raise SuperLUSerialSessionError(f"native {key} is invalid")
        return value

    def solve_block(self, rhs_start: int, rhs: np.ndarray) -> NativeBlockResult:
        value = np.asarray(rhs, dtype=np.float64, order="F")
        if value.ndim != 2 or value.shape[0] != self.n or value.shape[1] < 1:
            raise SuperLUSerialSessionError("native RHS block dimensions are invalid")
        if not np.all(np.isfinite(value)):
            raise SuperLUSerialSessionError("native RHS block contains non-finite values")
        count = int(value.shape[1])
        if self.n * count > INT32_MAX:
            raise SuperLUSerialSessionError("native RHS block exceeds dgstrs int32 bound")
        payload = _SOLVE_PREFIX.pack(rhs_start, count, 0) + np.asarray(
            value, dtype="<f8", order="F"
        ).tobytes(order="F")
        maximum = _BLOCK_PREFIX.size + 16 * count + 8 * self.n * count
        response = self._request(
            _COMMAND_SOLVE_BLOCK,
            payload,
            expected_event=_EVENT_BLOCK_RESULT,
            maximum_response_payload=maximum,
        )
        if len(response) < _BLOCK_PREFIX.size:
            raise SuperLUSerialSessionError("native block result is truncated")
        (
            status_code,
            info,
            generation,
            returned_start,
            returned_count,
            reserved,
            solve_time,
            peak_rss,
            pivot_growth,
            condition_number,
            error_count,
            solution_count,
        ) = _BLOCK_PREFIX.unpack_from(response)
        if reserved != 0 or returned_start != rhs_start or returned_count != count:
            raise SuperLUSerialSessionError("native block result metadata is inconsistent")
        statuses = {0: "success", 1: "singular", 2: "memory_failure"}
        if status_code not in statuses or info < 0:
            raise SuperLUSerialSessionError("native block status is invalid")
        solve_time = _finite_float(solve_time, label="native block solve_time_sec")
        pivot_growth = _finite_float(pivot_growth, label="native pivot growth")
        condition_number = _finite_float(condition_number, label="native condition number")
        if peak_rss < 1:
            raise SuperLUSerialSessionError("native block peak RSS is invalid")
        status = statuses[status_code]
        expected_error_count = count if status == "success" else 0
        expected_solution_count = self.n * count if status == "success" else 0
        if error_count != expected_error_count or solution_count != expected_solution_count:
            raise SuperLUSerialSessionError("native block result counts are inconsistent")
        expected_length = _BLOCK_PREFIX.size + 16 * error_count + 8 * solution_count
        if len(response) != expected_length:
            raise SuperLUSerialSessionError("native block result length is inconsistent")
        offset = _BLOCK_PREFIX.size
        ferr = np.frombuffer(response, dtype="<f8", count=error_count, offset=offset).copy()
        offset += 8 * error_count
        berr = np.frombuffer(response, dtype="<f8", count=error_count, offset=offset).copy()
        offset += 8 * error_count
        solutions: np.ndarray | None = None
        if status == "success":
            solutions = np.frombuffer(
                response, dtype="<f8", count=solution_count, offset=offset
            ).reshape((self.n, count), order="F").copy(order="F")
        return NativeBlockResult(
            status=status,
            info=info,
            generation=generation,
            rhs_start=rhs_start,
            count=count,
            solve_time_sec=solve_time,
            peak_rss_bytes=peak_rss,
            reciprocal_pivot_growth=pivot_growth,
            reciprocal_condition_number=condition_number,
            forward_errors=ferr,
            backward_errors=berr,
            solutions=solutions,
        )

    def drop(self) -> None:
        payload = self._request(
            _COMMAND_DROP,
            b"",
            expected_event=_EVENT_DROPPED,
            maximum_response_payload=MAX_JSON_BYTES,
        )
        value = _parse_json_payload(payload, label="native drop result")
        if value != {"status": "dropped"}:
            raise SuperLUSerialSessionError("native drop result is invalid")

    def close(self) -> None:
        if self._closed:
            return
        try:
            self._watchdog_check()
            payload = self._request(
                _COMMAND_CLOSE,
                b"",
                expected_event=_EVENT_CLOSED,
                maximum_response_payload=MAX_JSON_BYTES,
                synchronize_resource=False,
            )
            value = _parse_json_payload(payload, label="native close result")
            if value != {"status": "closed"}:
                raise SuperLUSerialSessionError("native close result is invalid")
            remaining = _remaining(self.deadline)
            self.process.wait(timeout=remaining)
            if self.process.returncode != 0:
                raise SuperLUSerialSessionError(
                    f"native session close failed: {self.stderr_tail()}"
                )
            if self.resource_guard is not None and self.resource_guard.formal:
                try:
                    if self.resource_watchdog is not None:
                        self.resource_watchdog.stop()
                    self.resource_snapshot = self.resource_guard.sample(
                        after_attached_process_exit=True
                    )
                    final_violation = self.resource_guard.violation(
                        self.resource_snapshot
                    )
                except NativeResourceGuardError as exc:
                    raise SuperLUSerialSessionError(
                        "cannot capture final formal native resource peak"
                    ) from exc
                if final_violation is not None:
                    self.resource_termination = {
                        "failure_type": final_violation.kind,
                        "violation": final_violation.to_dict(),
                        "snapshot": self.resource_snapshot.to_dict(),
                        "phase": {"name": "close"},
                    }
                    raise SuperLUSerialResourceTermination(
                        f"native resource limit exceeded at close: {final_violation.kind}",
                        failure_type=final_violation.kind,
                        snapshot=self.resource_snapshot,
                    )
            if _sha256_file(self.executable_path) != self.executable_sha256:
                raise SuperLUSerialSessionError("session executable changed during execution")
            if _runtime_linkage(self.executable_path) != self.runtime_linkage:
                raise SuperLUSerialSessionError("native runtime linkage changed during execution")
            if (
                self.pre_exec_launcher_path is not None
                and _sha256_file(self.pre_exec_launcher_path)
                != self.pre_exec_launcher_sha256
            ):
                raise SuperLUSerialSessionError(
                    "pre-exec resource launcher changed during execution"
                )
        except subprocess.TimeoutExpired as exc:
            self.abort()
            raise SuperLUSerialSessionError("native session did not exit after close") from exc
        finally:
            self._closed = True
            for descriptor in (self._command_fd, self._event_fd):
                try:
                    os.close(descriptor)
                except OSError:
                    pass
            self._stderr.close()
            self._close_guard()

    def abort(self) -> None:
        if getattr(self, "process", None) is not None and self.process.poll() is None:
            if self.resource_guard is not None:
                try:
                    self.resource_guard.terminate(self.process)
                except NativeResourceGuardError:
                    self.process.kill()
            else:
                self.process.kill()
            try:
                self.process.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                pass
        for name in ("_command_fd", "_event_fd"):
            descriptor = getattr(self, name, None)
            if descriptor is not None:
                try:
                    os.close(descriptor)
                except OSError:
                    pass
        if getattr(self, "_stderr", None) is not None:
            try:
                self._stderr.close()
            except OSError:
                pass
        self._close_guard()
        self._closed = True

    def __enter__(self) -> "SuperLUSerialSession":
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        if exc_type is None:
            self.close()
        else:
            self.abort()


def _validate_session_configuration(
    configuration: Mapping[str, Any],
) -> dict[str, Any]:
    value = dict(configuration)
    if set(value) != _OPTION_KEYS:
        raise SuperLUSerialSessionError(
            "SuperLU session configuration has an unexpected schema"
        )
    ordering = value["column_ordering"]
    if type(ordering) is not str or ordering not in _ORDERINGS:
        raise SuperLUSerialSessionError("column_ordering is unsupported")
    if type(value["equilibration"]) is not bool:
        raise SuperLUSerialSessionError("equilibration must be boolean")
    if type(value["symmetric_mode"]) is not bool:
        raise SuperLUSerialSessionError("symmetric_mode must be boolean")
    _finite_float(
        value["diagonal_pivot_threshold"],
        label="diagonal_pivot_threshold",
        maximum=1.0,
    )
    # WorkloadSession requires validation to preserve the model's exact object.
    return value


def _session_configuration_contract() -> dict[str, Any]:
    return {
        "schema_version": CONFIGURATION_CONTRACT_SCHEMA,
        "parameters": {
            "column_ordering": {
                "type": "string",
                "required": True,
                "choices": sorted(_ORDERINGS),
                "description": "SuperLU column permutation strategy.",
            },
            "equilibration": {
                "type": "boolean",
                "required": True,
                "description": "Enable dgssvx row/column equilibration.",
            },
            "symmetric_mode": {
                "type": "boolean",
                "required": True,
                "description": "Enable SuperLU symmetric-mode factorization choices.",
            },
            "diagonal_pivot_threshold": {
                "type": "number",
                "required": True,
                "minimum": 0.0,
                "maximum": 1.0,
                "description": "Finite diagonal pivot threshold.",
            },
        },
        "conditional_constraints": [],
        "additional_parameters": False,
    }


def _resource_metadata(session: SuperLUSerialSession) -> dict[str, Any]:
    snapshot = session.resource_snapshot
    return {
        "guard_enabled": session.resource_guard is not None,
        "resource_management_mode": (
            "outer_inherited"
            if session.outer_resource_managed
            else "backend_guarded"
            if session.resource_guard is not None
            else "unmanaged_development"
        ),
        "workload_time_scope": (
            None
            if session.resource_guard is None
            else session.resource_guard.limits.workload_time_scope
        ),
        "measurement_scope": "native_solver_process_tree_only",
        "external_resource_evidence_included": False,
        "excluded_from_scope": [
            "python_controller",
            "python_matrix_and_rhs",
            "python_residual_verification_temporaries",
        ],
        "pre_exec_launcher_sha256": session.pre_exec_launcher_sha256,
        "snapshot": None if snapshot is None else snapshot.to_dict(),
        "termination": session.resource_termination,
    }


def _common_resource_evidence(
    session: SuperLUSerialSession,
) -> dict[str, Any] | None:
    """Return contract evidence only for this backend's own guarded scope."""

    if session.outer_resource_managed or session.resource_snapshot is None:
        return None
    snapshot = session.resource_snapshot
    formal = bool(snapshot.formal and session.pre_exec_launcher_sha256 is not None)
    return {
        "current_bytes": snapshot.current_memory_bytes,
        "peak_bytes": snapshot.peak_memory_bytes,
        "task_count": snapshot.process_count,
        "elapsed_wall_sec": snapshot.elapsed_wall_sec,
        "workload_accounted_sec": snapshot.workload_accounted_sec,
        "scope": "native_process_tree",
        "formal": formal,
        "method": snapshot.measurement_source,
        "metric_kind": (
            "cgroup_v2_memory_peak_charge"
            if formal
            else DEVELOPMENT_RSS_POLLING_METRIC
        ),
    }


def _translate_session_error(
    exc: SuperLUSerialSessionError, *, stage: str
) -> NativeSessionError:
    if isinstance(exc, SuperLUSerialResourceTermination):
        return NativeSessionError(
            str(exc),
            stage=stage,
            failure_type=exc.failure_type,
            infrastructure_failure=exc.failure_type == "resource_guard_failure",
        )
    return NativeSessionError(
        str(exc),
        stage=stage,
        failure_type="native_protocol_or_process_failure",
        infrastructure_failure=True,
    )


class _WorkloadSuperLUSerialSession:
    """BackendSession adapter around one live :class:`SuperLUSerialSession`."""

    def __init__(
        self,
        *,
        workload: WorkloadDescriptor,
        capabilities: BackendCapabilities,
        matrix: sp.csr_matrix,
        rhs_values: np.ndarray,
        executable: Path,
        receipt_path: Path,
        temporary_root: Path | None,
        resource_guard: NativeResourceGuard | None,
        session_timeout_sec: float | None,
        threads: int,
        pre_exec_launcher: Path | None,
        expected_pre_exec_launcher_sha256: str | None,
        outer_resource_managed: bool,
    ) -> None:
        self.workload = workload
        self.capabilities = capabilities
        self.matrix = matrix
        self.rhs_values = rhs_values
        self._temporary = tempfile.TemporaryDirectory(
            prefix=".superlu-serial-workload-",
            dir=None if temporary_root is None else str(temporary_root),
        )
        matrix_wire = Path(self._temporary.name) / "matrix.slusersession"
        _write_matrix_wire(matrix_wire, matrix)
        try:
            self.native = SuperLUSerialSession(
                matrix_wire=matrix_wire,
                n=matrix.shape[0],
                nnz=matrix.nnz,
                executable=executable,
                receipt_path=receipt_path,
                threads=threads,
                timeout_sec=session_timeout_sec,
                resource_guard=resource_guard,
                pre_exec_launcher=pre_exec_launcher,
                expected_pre_exec_launcher_sha256=(
                    expected_pre_exec_launcher_sha256
                ),
                outer_resource_managed=outer_resource_managed,
            )
            observed_build_identity = _verified_build_identity_sha256(
                receipt=self.native.receipt,
                identity=self.native.identity,
                executable_sha256=self.native.executable_sha256,
                runtime_linkage=self.native.runtime_linkage,
            )
            if observed_build_identity != capabilities.build_identity_sha256:
                self.native.abort()
                raise SuperLUSerialSessionError(
                    "native build identity changed between factory binding and launch"
                )
        except SuperLUSerialSessionError as exc:
            self._temporary.cleanup()
            raise _translate_session_error(exc, stage="bind") from exc
        self._active_configuration: dict[str, Any] | None = None
        self._active_fingerprint: str | None = None
        self._active_setup_id: str | None = None
        self._active_generation: int | None = None
        self._ever_built = False
        self._closed = False
        self._action_open = False
        self._block_count = 0
        self.setup_count = 0

    def begin_action(
        self,
        *,
        action_timeout_sec: float | None,
        workload_deadline_remaining_sec: float | None,
    ) -> None:
        if self._closed or self._action_open:
            raise NativeSessionError(
                "SuperLU action boundary state is invalid",
                stage="action_boundary",
                failure_type="session_state_error",
                infrastructure_failure=True,
            )
        try:
            self.native.begin_action(
                action_timeout_sec=action_timeout_sec,
                workload_deadline_remaining_sec=workload_deadline_remaining_sec,
            )
        except SuperLUSerialSessionError as exc:
            raise _translate_session_error(exc, stage="action_boundary") from exc
        self._action_open = True

    def end_action(self) -> None:
        if not self._action_open:
            return
        try:
            self.native.end_action()
        except SuperLUSerialSessionError as exc:
            raise _translate_session_error(exc, stage="action_boundary") from exc
        finally:
            self._action_open = False

    def build_setup(
        self,
        configuration: Mapping[str, Any],
        *,
        setup_fingerprint_sha256: str,
    ) -> SetupBuildResult:
        if self._closed or self._active_configuration is not None:
            raise NativeSessionError(
                "SuperLU setup state is invalid",
                stage="setup",
                failure_type="session_state_error",
                infrastructure_failure=True,
            )
        try:
            validated = _validate_session_configuration(configuration)
        except SuperLUSerialSessionError as exc:
            raise NativeSessionError(
                str(exc),
                stage="setup",
                failure_type="invalid_configuration",
            ) from exc
        operation = "rebuild" if self._ever_built else "build"
        try:
            result = self.native.setup(operation, validated)
        except SuperLUSerialSessionError as exc:
            raise _translate_session_error(exc, stage="setup") from exc
        if result["status"] != "success":
            raise NativeSessionError(
                f"SuperLU {operation} failed: {result['status']}",
                stage="setup",
                failure_type=f"numerical_setup_{result['status']}",
            )
        self._ever_built = True
        self.setup_count += 1
        self._active_configuration = validated
        self._active_fingerprint = setup_fingerprint_sha256
        self._active_generation = int(result["generation"])
        self._active_setup_id = (
            f"superlu-serial-g{result['generation']}-{setup_fingerprint_sha256[:16]}"
        )
        return SetupBuildResult(
            setup_id=self._active_setup_id,
            setup_time_sec=result["setup_time_sec"],
            peak_rss_bytes=result["peak_rss_bytes"],
            effective_configuration=validated,
            provenance={
                "native_operation": operation,
                "native_generation": result["generation"],
                "native_info": result["info"],
                "factor_nnz_l": result["factor_nnz_l"],
                "factor_nnz_u": result["factor_nnz_u"],
                "factor_nnz_l_plus_u": result["factor_nnz_l_plus_u"],
                "factor_memory_bytes": result["factor_memory_bytes"],
                "total_memory_bytes": result["total_memory_bytes"],
                "memory_expansions": result["memory_expansions"],
                "resource": _resource_metadata(self.native),
                "resource_evidence": _common_resource_evidence(self.native),
            },
        )

    def drop_setup(self) -> None:
        if self._closed:
            raise NativeSessionError(
                "SuperLU session is closed",
                stage="setup_drop",
                failure_type="session_state_error",
                infrastructure_failure=True,
            )
        if self._active_configuration is None:
            return
        try:
            self.native.drop()
        except SuperLUSerialSessionError as exc:
            raise _translate_session_error(exc, stage="setup_drop") from exc
        self._active_configuration = None
        self._active_fingerprint = None
        self._active_setup_id = None
        self._active_generation = None

    def solve_block(
        self,
        rhs_ordinals: Sequence[int],
        *,
        initial_guess_handles: Sequence[VerifiedSolutionHandle | None],
    ) -> BlockSolveResult:
        ordinals = tuple(rhs_ordinals)
        guesses = tuple(initial_guess_handles)
        if (
            self._closed
            or self._active_configuration is None
            or self._active_fingerprint is None
            or self._active_setup_id is None
            or self._active_generation is None
        ):
            raise NativeSessionError(
                "SuperLU solve requires an active setup",
                stage="solve",
                failure_type="session_state_error",
                infrastructure_failure=True,
            )
        if (
            not ordinals
            or len(ordinals) > self.capabilities.max_native_rhs_block_size
            or len(set(ordinals)) != len(ordinals)
            or any(type(value) is not int or not 0 <= value < self.workload.rhs_count for value in ordinals)
            or len(guesses) != len(ordinals)
            or any(value is not None for value in guesses)
        ):
            raise NativeSessionError(
                "SuperLU block request is invalid",
                stage="solve",
                failure_type="session_state_error",
                infrastructure_failure=True,
            )
        rhs = np.array(self.rhs_values[:, ordinals], dtype=np.float64, order="F", copy=True)
        try:
            native = self.native.solve_block(ordinals[0], rhs)
        except SuperLUSerialSessionError as exc:
            raise _translate_session_error(exc, stage="solve") from exc
        if native.generation != self._active_generation:
            raise NativeSessionError(
                "SuperLU solve used an unexpected setup generation",
                stage="protocol",
                failure_type="native_protocol_mismatch",
                infrastructure_failure=True,
            )
        if native.status != "success" or native.solutions is None:
            raise NativeSessionError(
                f"SuperLU block solve failed: {native.status}",
                stage="solve",
                failure_type=f"numerical_solve_{native.status}",
                infrastructure_failure=False,
            )
        self._block_count += 1
        block_identity = canonical_sha256(
            {
                "backend": "superlu_serial_session",
                "block_sequence": self._block_count,
                "setup_id": self._active_setup_id,
                "setup_fingerprint_sha256": self._active_fingerprint,
                "rhs_ordinals": list(ordinals),
                "native_generation": native.generation,
                "native_solve_time_sec": native.solve_time_sec,
            }
        )
        verify_start = time.monotonic()
        rhs_results: list[RHSResult] = []
        for offset, ordinal in enumerate(ordinals):
            solution = native.solutions[:, offset]
            rhs_vector = rhs[:, offset]
            forward_error = float(native.forward_errors[offset])
            backward_error = float(native.backward_errors[offset])
            solution_finite = bool(np.all(np.isfinite(solution)))
            forward_finite = math.isfinite(forward_error) and forward_error >= 0.0
            backward_finite = math.isfinite(backward_error) and backward_error >= 0.0
            if not (solution_finite and forward_finite and backward_finite):
                rhs_results.append(
                    RHSResult(
                        rhs_ordinal=ordinal,
                        status="nonfinite_native_output",
                        verified_converged=False,
                        true_residual_norm=None,
                        rhs_scale_norm=None,
                        true_relative_residual=None,
                        target_residual_norm=None,
                        quality_ratio=None,
                        iterations=0,
                        solution_handle=None,
                        diagnostics={
                            "shared_native_block_sha256": block_identity,
                            "shared_native_block_rhs_count": len(ordinals),
                            "timing_attribution": "reference_shared_block_cost_only",
                            "native_generation": native.generation,
                            "native_solution_finite": solution_finite,
                            "native_forward_error_finite_nonnegative": forward_finite,
                            "native_backward_error_finite_nonnegative": backward_finite,
                        },
                    )
                )
                continue
            with np.errstate(over="ignore", invalid="ignore"):
                residual_norm = stable_l2_norm(
                    self.matrix @ solution - rhs_vector
                )
            try:
                evidence = _residual_evidence(
                    true_residual_norm=residual_norm,
                    rhs_l2_norm=self.workload.rhs_l2_norms[ordinal],
                    rhs_near_zero_threshold=(
                        self.workload.rhs_near_zero_threshold
                    ),
                    target_rtol=self.workload.target_rtol,
                    target_atol=self.workload.target_atol,
                )
            except SuperLUSerialSessionError:
                rhs_results.append(
                    RHSResult(
                        rhs_ordinal=ordinal,
                        status="nonfinite_residual_evidence",
                        verified_converged=False,
                        true_residual_norm=None,
                        rhs_scale_norm=None,
                        true_relative_residual=None,
                        target_residual_norm=None,
                        quality_ratio=None,
                        iterations=0,
                        solution_handle=None,
                        diagnostics={
                            "shared_native_block_sha256": block_identity,
                            "shared_native_block_rhs_count": len(ordinals),
                            "timing_attribution": "reference_shared_block_cost_only",
                            "native_generation": native.generation,
                            "native_output_finite": True,
                            "independent_residual_finite": False,
                        },
                    )
                )
                continue
            accepted = evidence.quality_ratio <= 1.0
            solution_sha = canonical_array_sha256(solution)
            evidence_metadata = {
                "true_residual_norm": evidence.true_residual_norm,
                "rhs_scale_norm": evidence.rhs_scale_norm,
                "true_relative_residual": evidence.true_relative_residual,
                "target_residual_norm": evidence.target_residual_norm,
                "quality_ratio": evidence.quality_ratio,
            }
            status = "success" if accepted else "nonconvergence"
            diagnostics = {
                "shared_native_block_sha256": block_identity,
                "shared_native_block_rhs_count": len(ordinals),
                "timing_attribution": "reference_shared_block_cost_only",
                "solution_sha256": solution_sha,
                **evidence_metadata,
                "forward_error": forward_error,
                "backward_error": backward_error,
                "native_generation": native.generation,
            }
            source_receipt_sha = rhs_typed_evidence_sha256(
                rhs_ordinal=ordinal,
                status=status,
                verified_converged=accepted,
                true_residual_norm=evidence.true_residual_norm,
                rhs_scale_norm=evidence.rhs_scale_norm,
                true_relative_residual=evidence.true_relative_residual,
                target_residual_norm=evidence.target_residual_norm,
                quality_ratio=evidence.quality_ratio,
                iterations=0,
                diagnostics=diagnostics,
            )
            handle = (
                VerifiedSolutionHandle(
                    handle_id=f"superlu-x-{source_receipt_sha[:20]}",
                    rhs_ordinal=ordinal,
                    operator_sha256=self.workload.operator_sha256,
                    coordinate_system_sha256=str(
                        self.workload.coordinate_system_sha256
                    ),
                    source_receipt_sha256=source_receipt_sha,
                )
                if accepted
                else None
            )
            rhs_results.append(
                RHSResult(
                    rhs_ordinal=ordinal,
                    status=status,
                    verified_converged=accepted,
                    true_residual_norm=evidence.true_residual_norm,
                    rhs_scale_norm=evidence.rhs_scale_norm,
                    true_relative_residual=evidence.true_relative_residual,
                    target_residual_norm=evidence.target_residual_norm,
                    quality_ratio=evidence.quality_ratio,
                    iterations=0,
                    solution_handle=handle,
                    diagnostics=diagnostics,
                    private_solution_values=(solution if accepted else None),
                )
            )
        verify_time = time.monotonic() - verify_start
        return BlockSolveResult(
            rhs_results=tuple(rhs_results),
            solve_time_sec=native.solve_time_sec,
            verify_time_sec=verify_time,
            peak_rss_bytes=native.peak_rss_bytes,
            native_call_count=1,
            provenance={
                "shared_native_block_sha256": block_identity,
                "rhs_ordinals": list(ordinals),
                "timing_attribution": "one_cost_for_entire_native_block",
                "native_generation": native.generation,
                "native_info": native.info,
                "reciprocal_pivot_growth": native.reciprocal_pivot_growth,
                "reciprocal_condition_number": native.reciprocal_condition_number,
                "resource": _resource_metadata(self.native),
                "resource_evidence": _common_resource_evidence(self.native),
            },
        )

    def close(self) -> None:
        if self._closed:
            return
        try:
            if self._action_open:
                self.end_action()
            self.native.close()
        except SuperLUSerialSessionError as exc:
            raise _translate_session_error(exc, stage="close") from exc
        finally:
            self._closed = True
            self._active_configuration = None
            self._active_fingerprint = None
            self._active_setup_id = None
            self._active_generation = None
            self._temporary.cleanup()


class SuperLUSerialSessionFactory:
    """Concrete BackendFactory for the common WorkloadSession controller."""

    @classmethod
    def _from_prevalidated_shared_inputs(
        cls,
        shared_inputs: _PrevalidatedSharedWorkloadInputs,
        **kwargs: Any,
    ) -> "SuperLUSerialSessionFactory":
        """Construct the worker-owned factory without copying canonical A/B."""

        if type(shared_inputs) is not _PrevalidatedSharedWorkloadInputs:
            raise SuperLUSerialSessionError(
                "shared inputs must come from the trusted workload loader"
            )
        return cls(
            matrix=shared_inputs.matrix,
            rhs_values=shared_inputs.rhs_values,
            _prevalidated_shared_inputs=shared_inputs,
            **kwargs,
        )

    def __init__(
        self,
        *,
        matrix: sp.spmatrix,
        rhs_values: np.ndarray,
        executable: Path,
        receipt_path: Path | None = None,
        resource_limits: NativeResourceLimits | None = None,
        formal_resources: bool = False,
        cgroup_parent: Path | None = None,
        temporary_root: Path | None = None,
        session_timeout_sec: float | None = None,
        threads: int = 1,
        pre_exec_launcher: Path | None = None,
        expected_pre_exec_launcher_sha256: str | None = None,
        outer_resource_managed: bool = False,
        _prevalidated_shared_inputs: (
            _PrevalidatedSharedWorkloadInputs | None
        ) = None,
    ) -> None:
        if _prevalidated_shared_inputs is None:
            self.matrix = canonicalize_matrix(matrix)
            rhs = np.asarray(rhs_values)
            if rhs.ndim == 1:
                rhs = rhs.reshape(self.matrix.shape[0], 1)
            if (
                rhs.ndim != 2
                or rhs.shape[0] != self.matrix.shape[0]
                or rhs.shape[1] < 1
                or np.iscomplexobj(rhs)
            ):
                raise SuperLUSerialSessionError(
                    "factory RHS values must have shape (n,K)"
                )
            self.rhs_values = np.asarray(rhs, dtype=np.float64, order="F")
            if not np.all(np.isfinite(self.rhs_values)):
                raise SuperLUSerialSessionError("factory RHS values must be finite")
            self._prevalidated_shared_inputs = None
        else:
            shared = _prevalidated_shared_inputs
            if matrix is not shared.matrix or rhs_values is not shared.rhs_values:
                raise SuperLUSerialSessionError(
                    "shared factory inputs must be the exact prevalidated objects"
                )
            try:
                shared.revalidate()
            except WorkloadInputError as exc:
                raise SuperLUSerialSessionError(
                    "prevalidated shared matrix/RHS failed revalidation"
                ) from exc
            int_max = int(np.iinfo(np.int32).max)
            if (
                shared.matrix.shape[0] > int_max
                or shared.matrix.nnz > int_max
                or np.any(np.diff(shared.matrix.indptr) > int_max)
            ):
                raise SuperLUSerialSessionError(
                    "shared inputs exceed the pinned 32-bit SuperLU build"
                )
            self.matrix = shared.matrix
            self.rhs_values = shared.rhs_values
            self._prevalidated_shared_inputs = shared
        self.executable = executable
        self.receipt_path = receipt_path or Path(str(executable) + ".receipt.json")
        receipt, embedded_identity, executable_sha = _verify_receipt_and_identity(
            self.executable, self.receipt_path
        )
        self.build_receipt = receipt
        self.runtime_linkage = _runtime_linkage(self.executable)
        self.build_identity_sha256 = _verified_build_identity_sha256(
            receipt=receipt,
            identity=embedded_identity,
            executable_sha256=executable_sha,
            runtime_linkage=self.runtime_linkage,
        )
        self.resource_limits = resource_limits
        self.formal_resources = formal_resources
        self.cgroup_parent = cgroup_parent
        self.temporary_root = temporary_root
        self.session_timeout_sec = session_timeout_sec
        self.threads = _positive_int(threads, label="factory threads", maximum=1)
        self.pre_exec_launcher = pre_exec_launcher
        self.expected_pre_exec_launcher_sha256 = (
            expected_pre_exec_launcher_sha256
        )
        if type(outer_resource_managed) is not bool:
            raise SuperLUSerialSessionError(
                "outer_resource_managed must be boolean"
            )
        self.outer_resource_managed = outer_resource_managed
        self.last_session: _WorkloadSuperLUSerialSession | None = None
        if formal_resources and resource_limits is None:
            raise SuperLUSerialSessionError(
                "formal resources require explicit NativeResourceLimits"
            )
        if outer_resource_managed and (
            resource_limits is not None
            or formal_resources
            or cgroup_parent is not None
            or pre_exec_launcher is not None
            or expected_pre_exec_launcher_sha256 is not None
        ):
            raise SuperLUSerialSessionError(
                "outer-managed resources require no backend guard, cgroup, or launcher"
            )
        if formal_resources and (
            pre_exec_launcher is None
            or expected_pre_exec_launcher_sha256 is None
        ):
            raise SuperLUSerialSessionError(
                "formal resources require a hash-bound pre-exec launcher"
            )
        if (pre_exec_launcher is None) != (
            expected_pre_exec_launcher_sha256 is None
        ):
            raise SuperLUSerialSessionError(
                "pre-exec launcher path and expected SHA-256 must be supplied together"
            )
        if temporary_root is not None:
            temporary_root.mkdir(parents=True, exist_ok=True)
        max_block = INT32_MAX // self.matrix.shape[0]
        self.capabilities = BackendCapabilities(
            backend_id="superlu_serial_session",
            build_identity_sha256=self.build_identity_sha256,
            max_native_rhs_block_size=max_block,
            supported_initial_guesses=("not_applicable",),
            configuration_contract=_session_configuration_contract(),
            execution_profile={
                "schema_version": EXECUTION_PROFILE_SCHEMA,
                "method_class": "direct",
                "library": "SuperLU",
                "library_version": SUPERLU_SERIAL_VERSION,
                "process_model": "single_process",
                "mpi_ranks": 0,
                "omp_threads": 1,
                "device": "cpu",
                "scalar_type": "real_float64",
                "index_width_bits": 32,
                "memory_location": "host",
                "setup_artifact": "sparse_lu_factors",
                "tolerance_role": "verification_only",
                "iteration_reporting": "not_applicable",
                "native_iteration_limit": None,
                "thread_parallel_phases": [],
                "rhs_apply_mode": "native_dense_block",
                "setup_cost_semantics": "factorization",
                "supported_problem_classes": [
                    "assembled_spd",
                    "assembled_symmetric_indefinite",
                    "assembled_nonsymmetric",
                    "assembled_unknown",
                ],
            },
            supports_setup_reuse=True,
            supports_native_multi_rhs=True,
            legacy_single_rhs_only=False,
        )

    def validate_configuration(
        self, configuration: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        try:
            validated = _validate_session_configuration(configuration)
            plan = {
                "options": validated,
                "lifecycle": {"native_block_size_rhs": 1},
            }
            validate_session_envelope(self.matrix, plan, rhs_count=1)
        except SuperLUSerialSessionError as exc:
            raise WorkloadContractError(str(exc)) from exc
        return validated

    def open(self, workload: WorkloadDescriptor) -> _WorkloadSuperLUSerialSession:
        if self._prevalidated_shared_inputs is not None:
            try:
                self._prevalidated_shared_inputs.revalidate()
            except WorkloadInputError as exc:
                raise NativeSessionError(
                    "shared matrix/RHS changed before SuperLU session open",
                    stage="bind",
                    failure_type="input_identity_mismatch",
                    infrastructure_failure=True,
                ) from exc
        receipt, embedded_identity, executable_sha = _verify_receipt_and_identity(
            self.executable, self.receipt_path
        )
        runtime_linkage = _runtime_linkage(self.executable)
        observed_build_identity = _verified_build_identity_sha256(
            receipt=receipt,
            identity=embedded_identity,
            executable_sha256=executable_sha,
            runtime_linkage=runtime_linkage,
        )
        if observed_build_identity != self.build_identity_sha256:
            raise NativeSessionError(
                "SuperLU executable, receipt, or runtime changed after factory binding",
                stage="bind",
                failure_type="build_identity_mismatch",
                infrastructure_failure=True,
            )
        observed_operator_sha256 = (
            canonical_csr_sha256(self.matrix)
            if self._prevalidated_shared_inputs is None
            else self._prevalidated_shared_inputs.descriptor.operator_sha256
        )
        if workload.operator_sha256 != observed_operator_sha256:
            raise NativeSessionError(
                "workload operator hash does not match SuperLU factory matrix",
                stage="bind",
                failure_type="input_identity_mismatch",
                infrastructure_failure=True,
            )
        rhs_hashes = (
            tuple(
                canonical_array_sha256(self.rhs_values[:, index])
                for index in range(self.rhs_values.shape[1])
            )
            if self._prevalidated_shared_inputs is None
            else self._prevalidated_shared_inputs.descriptor.rhs_sha256
        )
        if workload.rhs_sha256 != rhs_hashes:
            raise NativeSessionError(
                "workload RHS hashes do not match SuperLU factory inputs",
                stage="bind",
                failure_type="input_identity_mismatch",
                infrastructure_failure=True,
            )
        observed_rhs_norms = tuple(
            stable_l2_norm(self.rhs_values[:, index])
            for index in range(self.rhs_values.shape[1])
        )
        if any(
            not math.isclose(
                observed,
                expected,
                rel_tol=1.0e-12,
                abs_tol=0.0,
            )
            for observed, expected in zip(
                observed_rhs_norms, workload.rhs_l2_norms, strict=True
            )
        ):
            raise NativeSessionError(
                "workload RHS norms do not match SuperLU factory inputs",
                stage="bind",
                failure_type="input_identity_mismatch",
                infrastructure_failure=True,
            )
        guard: NativeResourceGuard | None = None
        if self.resource_limits is not None:
            budget = workload.budget
            action_limit_matches = (
                budget.action_timeout_sec is None
                and self.resource_limits.action_time_limit_sec is None
            ) or (
                budget.action_timeout_sec is not None
                and self.resource_limits.action_time_limit_sec is not None
                and math.isclose(
                    budget.action_timeout_sec,
                    float(self.resource_limits.action_time_limit_sec),
                )
            )
            workload_limit_matches = (
                budget.workload_timeout_sec is None
                and self.resource_limits.wall_time_limit_sec is None
            ) or (
                budget.workload_timeout_sec is not None
                and self.resource_limits.wall_time_limit_sec is not None
                and math.isclose(
                    budget.workload_timeout_sec,
                    float(self.resource_limits.wall_time_limit_sec),
                )
            )
            mismatches = (
                budget.rss_limit_bytes
                != self.resource_limits.memory_limit_bytes,
                budget.rss_scope != "native_process_tree",
                not workload_limit_matches,
                budget.deadline_scope
                != self.resource_limits.workload_time_scope,
                not action_limit_matches,
            )
            if any(mismatches):
                raise NativeSessionError(
                    "workload budget and native resource guard limits differ",
                    stage="bind",
                    failure_type="resource_contract_mismatch",
                    infrastructure_failure=True,
                )
            guard = NativeResourceGuard(
                self.resource_limits,
                formal=self.formal_resources,
                cgroup_parent=self.cgroup_parent,
            )
        elif self.outer_resource_managed:
            if workload.budget.rss_scope != "trusted_workload_tree":
                raise NativeSessionError(
                    "outer-managed resources require trusted_workload_tree scope",
                    stage="bind",
                    failure_type="resource_contract_mismatch",
                    infrastructure_failure=True,
                )
        elif workload.budget.rss_limit_bytes is not None:
            raise NativeSessionError(
                "a declared memory limit requires an inner or outer resource guard",
                stage="bind",
                failure_type="resource_contract_mismatch",
                infrastructure_failure=True,
            )
        session = _WorkloadSuperLUSerialSession(
            workload=workload,
            capabilities=self.capabilities,
            matrix=self.matrix,
            rhs_values=self.rhs_values,
            executable=self.executable,
            receipt_path=self.receipt_path,
            temporary_root=self.temporary_root,
            resource_guard=guard,
            session_timeout_sec=self.session_timeout_sec,
            threads=self.threads,
            pre_exec_launcher=self.pre_exec_launcher,
            expected_pre_exec_launcher_sha256=(
                self.expected_pre_exec_launcher_sha256
            ),
            outer_resource_managed=self.outer_resource_managed,
        )
        self.last_session = session
        return session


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
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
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


def _write_solutions(path: Path, solutions: np.ndarray) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            np.save(handle, np.asarray(solutions, dtype=np.float64, order="F"), allow_pickle=False)
            handle.flush()
            os.fsync(handle.fileno())
        digest = _sha256_file(temporary)
        os.replace(temporary, path)
        return digest
    finally:
        if temporary.exists():
            temporary.unlink()


def _assert_distinct_outputs(paths: Sequence[Path], protected: Sequence[Path]) -> None:
    resolved = [path.resolve() for path in paths]
    if len(set(resolved)) != len(resolved):
        raise SuperLUSerialSessionError("result and solution outputs must be distinct")
    protected_resolved = {path.resolve(strict=True) for path in protected}
    for path, target in zip(paths, resolved, strict=True):
        if path.is_symlink() or target in protected_resolved:
            raise SuperLUSerialSessionError("output must not alias or replace an input")
        if target.exists() and not stat.S_ISREG(target.lstat().st_mode):
            raise SuperLUSerialSessionError("existing output must be a regular file")
        if target.exists():
            for protected_path in protected:
                try:
                    if os.path.samefile(target, protected_path):
                        raise SuperLUSerialSessionError(
                            "output must not hard-link alias an input"
                        )
                except OSError as exc:
                    raise SuperLUSerialSessionError("output alias check failed") from exc


def run_superlu_serial_session(
    *,
    matrix_path: Path,
    plan_path: Path,
    output_path: Path,
    executable: Path,
    receipt_path: Path | None = None,
    rhs_matrix_path: Path | None = None,
    rhs_count: int = 1,
    rhs_seed: int = 0,
    solutions_output_path: Path | None = None,
    rtol: float = DEFAULT_RTOL,
    atol: float = DEFAULT_ATOL,
    rhs_near_zero_threshold: float = DEFAULT_RHS_NEAR_ZERO_THRESHOLD,
    timeout_sec: float | None = DEFAULT_TIMEOUT_SEC,
    phase_callback: Callable[[Mapping[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Execute the deterministic three-scale reference schedule."""

    target_rtol = _finite_float(rtol, label="rtol")
    target_atol = _finite_float(atol, label="atol")
    rhs_scale_floor = _finite_float(
        rhs_near_zero_threshold,
        label="rhs_near_zero_threshold",
    )
    if target_rtol == 0.0 and target_atol == 0.0:
        raise SuperLUSerialSessionError("rtol and atol cannot both be zero")
    if timeout_sec is not None:
        timeout_sec = _finite_float(timeout_sec, label="timeout_sec", minimum=0.001)
    receipt_path = receipt_path or Path(str(executable) + ".receipt.json")
    solutions_output_path = solutions_output_path or output_path.with_name(
        output_path.name + ".solutions.npy"
    )
    protected = [matrix_path, plan_path, executable, receipt_path]
    if rhs_matrix_path is not None:
        protected.append(rhs_matrix_path)
    for path, label, executable_flag in (
        (matrix_path, "matrix input", False),
        (plan_path, "session plan", False),
        (executable, "session executable", True),
        (receipt_path, "session build receipt", False),
    ):
        _regular_file(path, label=label, executable=executable_flag)
    if rhs_matrix_path is not None:
        _regular_file(rhs_matrix_path, label="RHS matrix")
    _assert_distinct_outputs(
        [output_path, solutions_output_path],
        protected,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    solutions_output_path.parent.mkdir(parents=True, exist_ok=True)
    input_hashes = {str(path.resolve()): _sha256_file(path) for path in protected}

    matrix = load_matrix(matrix_path)
    matrix = canonicalize_matrix(matrix)
    plan = load_session_plan(plan_path)
    if rhs_matrix_path is None:
        rhs_values = _generated_rhs_matrix(matrix, count=rhs_count, seed=rhs_seed)
        rhs_source = "operator_image"
    else:
        rhs_values = _load_rhs_matrix(rhs_matrix_path, n=matrix.shape[0])
        rhs_count = int(rhs_values.shape[1])
        rhs_source = "file"
    validate_session_envelope(matrix, plan, rhs_count=rhs_count)
    rhs_norms = [stable_l2_norm(rhs_values[:, index]) for index in range(rhs_count)]
    if any(not math.isfinite(value) or value < 0.0 for value in rhs_norms):
        raise SuperLUSerialSessionError("every RHS must have a finite nonnegative norm")
    if any(
        max(value, rhs_scale_floor) <= 0.0
        or max(target_rtol * max(value, rhs_scale_floor), target_atol) <= 0.0
        for value in rhs_norms
    ):
        raise SuperLUSerialSessionError(
            "RHS scale and residual target must be positive"
        )

    lifecycle = plan["lifecycle"]
    decision_span = int(lifecycle["decision_span_rhs"])
    setup_span = int(lifecycle["setup_reuse_span_rhs"])
    block_span = int(lifecycle["native_block_size_rhs"])
    solutions = np.full((matrix.shape[0], rhs_count), np.nan, dtype=np.float64, order="F")
    per_rhs: list[dict[str, Any]] = []
    setup_records: list[dict[str, Any]] = []
    block_records: list[dict[str, Any]] = []
    cursor = 0
    decision_index = -1
    decision_end = 0
    setup_remaining = 0
    setup_generation = 0
    active = False
    solver_failure: str | None = None
    setup_time_total = 0.0
    solve_time_total = 0.0
    verification_time_total = 0.0
    peak_rss = 0
    session_wall = 0.0
    wall_start = time.monotonic()

    with tempfile.TemporaryDirectory(prefix=".superlu-serial-session-", dir=output_path.parent) as temporary_name:
        matrix_wire = Path(temporary_name) / "matrix.slusersession"
        _write_matrix_wire(matrix_wire, matrix)
        session = SuperLUSerialSession(
            matrix_wire=matrix_wire,
            n=matrix.shape[0],
            nnz=matrix.nnz,
            executable=executable,
            receipt_path=receipt_path,
            threads=1,
            timeout_sec=timeout_sec,
            phase_callback=phase_callback,
        )
        receipt = session.receipt
        identity = session.identity
        runtime_linkage = session.runtime_linkage
        try:
            while cursor < rhs_count:
                decision_started = cursor == decision_end
                if decision_started:
                    decision_index += 1
                    decision_end = min(rhs_count, cursor + decision_span)
                if not active or setup_remaining == 0:
                    operation = "build" if setup_generation == 0 else "rebuild"
                    setup = session.setup(operation, plan["options"])
                    setup_records.append(
                        {
                            **setup,
                            "decision_index": decision_index,
                            "rhs_cursor": cursor,
                        }
                    )
                    setup_time_total += setup["setup_time_sec"]
                    peak_rss = max(peak_rss, setup["peak_rss_bytes"])
                    setup_generation = setup["generation"]
                    if setup["status"] != "success":
                        solver_failure = setup["status"]
                        break
                    active = True
                    setup_remaining = setup_span
                elif decision_started:
                    setup = session.setup("reuse", plan["options"])
                    setup_records.append(
                        {
                            **setup,
                            "decision_index": decision_index,
                            "rhs_cursor": cursor,
                        }
                    )
                    peak_rss = max(peak_rss, setup["peak_rss_bytes"])
                    if setup["generation"] != setup_generation:
                        raise SuperLUSerialSessionError("reuse changed setup generation")

                count = min(
                    block_span,
                    decision_end - cursor,
                    setup_remaining,
                    rhs_count - cursor,
                )
                original_block = np.array(
                    rhs_values[:, cursor : cursor + count], dtype=np.float64, order="F", copy=True
                )
                native = session.solve_block(cursor, original_block)
                block_index = len(block_records)
                block_records.append(
                    {
                        "block_index": block_index,
                        "decision_index": decision_index,
                        "generation": native.generation,
                        "rhs_start": native.rhs_start,
                        "rhs_count": native.count,
                        "status": native.status,
                        "info": native.info,
                        "solve_time_sec": native.solve_time_sec,
                        "peak_rss_bytes": native.peak_rss_bytes,
                        "reciprocal_pivot_growth": native.reciprocal_pivot_growth,
                        "reciprocal_condition_number": native.reciprocal_condition_number,
                        "timing_attribution": "shared_native_block_not_divided_per_rhs",
                    }
                )
                solve_time_total += native.solve_time_sec
                peak_rss = max(peak_rss, native.peak_rss_bytes)
                if native.generation != setup_generation:
                    raise SuperLUSerialSessionError("block used an unexpected setup generation")
                if native.status != "success" or native.solutions is None:
                    solver_failure = native.status
                    for offset in range(count):
                        per_rhs.append(
                            {
                                "rhs_index": cursor + offset,
                                "decision_index": decision_index,
                                "setup_generation": setup_generation,
                                "block_index": block_index,
                                "status": native.status,
                                "accepted": False,
                                "solution_sha256": None,
                                "forward_error": None,
                                "backward_error": None,
                                "true_residual_norm": None,
                                "rhs_scale_norm": max(
                                    rhs_norms[cursor + offset], rhs_scale_floor
                                ),
                                "true_relative_residual": None,
                                "target_residual_norm": max(
                                    target_rtol
                                    * max(
                                        rhs_norms[cursor + offset], rhs_scale_floor
                                    ),
                                    target_atol,
                                ),
                                "quality_ratio": None,
                            }
                        )
                    cursor += count
                    break
                verify_start = time.monotonic()
                for offset in range(count):
                    index = cursor + offset
                    solution = native.solutions[:, offset]
                    forward_error = float(native.forward_errors[offset])
                    backward_error = float(native.backward_errors[offset])
                    rhs_scale = max(rhs_norms[index], rhs_scale_floor)
                    target = max(target_rtol * rhs_scale, target_atol)
                    if (
                        not np.all(np.isfinite(solution))
                        or not math.isfinite(forward_error)
                        or forward_error < 0.0
                        or not math.isfinite(backward_error)
                        or backward_error < 0.0
                    ):
                        per_rhs.append(
                            {
                                "rhs_index": index,
                                "decision_index": decision_index,
                                "setup_generation": setup_generation,
                                "block_index": block_index,
                                "status": "nonfinite_native_output",
                                "accepted": False,
                                "rhs_norm": rhs_norms[index],
                                "rhs_scale_norm": rhs_scale,
                                "target_residual_norm": target,
                                "quality_ratio": None,
                                "solution_sha256": None,
                                "forward_error": None,
                                "backward_error": None,
                                "true_residual_norm": None,
                                "true_relative_residual": None,
                                "timing_attribution": "native_time_is_shared_by_block_index",
                            }
                        )
                        continue
                    with np.errstate(over="ignore", invalid="ignore"):
                        residual_norm = stable_l2_norm(
                            matrix @ solution - original_block[:, offset]
                        )
                    try:
                        evidence = _residual_evidence(
                            true_residual_norm=residual_norm,
                            rhs_l2_norm=rhs_norms[index],
                            rhs_near_zero_threshold=rhs_scale_floor,
                            target_rtol=target_rtol,
                            target_atol=target_atol,
                        )
                    except SuperLUSerialSessionError:
                        per_rhs.append(
                            {
                                "rhs_index": index,
                                "decision_index": decision_index,
                                "setup_generation": setup_generation,
                                "block_index": block_index,
                                "status": "nonfinite_residual_evidence",
                                "accepted": False,
                                "rhs_norm": rhs_norms[index],
                                "rhs_scale_norm": rhs_scale,
                                "target_residual_norm": target,
                                "quality_ratio": None,
                                "solution_sha256": None,
                                "forward_error": forward_error,
                                "backward_error": backward_error,
                                "true_residual_norm": None,
                                "true_relative_residual": None,
                                "timing_attribution": "native_time_is_shared_by_block_index",
                            }
                        )
                        continue
                    accepted = evidence.quality_ratio <= 1.0
                    solutions[:, index] = solution
                    per_rhs.append(
                        {
                            "rhs_index": index,
                            "decision_index": decision_index,
                            "setup_generation": setup_generation,
                            "block_index": block_index,
                            "status": "success" if accepted else "nonconvergence",
                            "accepted": accepted,
                            "rhs_norm": rhs_norms[index],
                            "rhs_scale_norm": evidence.rhs_scale_norm,
                            "target_residual_norm": evidence.target_residual_norm,
                            "quality_ratio": evidence.quality_ratio,
                            "solution_sha256": canonical_array_sha256(solution),
                            "forward_error": forward_error,
                            "backward_error": backward_error,
                            "true_residual_norm": evidence.true_residual_norm,
                            "true_relative_residual": (
                                evidence.true_relative_residual
                            ),
                            "timing_attribution": "native_time_is_shared_by_block_index",
                        }
                    )
                verification_time_total += time.monotonic() - verify_start
                cursor += count
                setup_remaining -= count
            if cursor < rhs_count:
                for index in range(cursor, rhs_count):
                    per_rhs.append(
                        {
                            "rhs_index": index,
                            "decision_index": None,
                            "setup_generation": None,
                            "block_index": None,
                            "status": f"not_attempted_after_{solver_failure}",
                            "accepted": False,
                            "solution_sha256": None,
                            "forward_error": None,
                            "backward_error": None,
                            "true_residual_norm": None,
                            "rhs_scale_norm": max(
                                rhs_norms[index], rhs_scale_floor
                            ),
                            "true_relative_residual": None,
                            "target_residual_norm": max(
                                target_rtol
                                * max(rhs_norms[index], rhs_scale_floor),
                                target_atol,
                            ),
                            "quality_ratio": None,
                        }
                    )
            session.close()
            session_wall = session.wall_time_sec
        except Exception:
            session.abort()
            raise

    for path in protected:
        if _sha256_file(path) != input_hashes[str(path.resolve())]:
            raise SuperLUSerialSessionError("a bound input changed during execution")
    solution_file_sha = _write_solutions(solutions_output_path, solutions)
    accepted_count = sum(bool(item["accepted"]) for item in per_rhs)
    if solver_failure is not None:
        status = solver_failure
    elif accepted_count == rhs_count:
        status = "success"
    else:
        status = "nonconvergence"
    result = {
        "schema_version": RESULT_SCHEMA,
        "backend_version": BACKEND_VERSION,
        "backend": "superlu_serial_session",
        "status": status,
        "rhs_count": rhs_count,
        "rhs_accepted": accepted_count,
        "coverage": accepted_count / rhs_count,
        "rhs_source": rhs_source,
        "rhs_seed_start": rhs_seed if rhs_matrix_path is None else None,
        "canonical_operator_sha256": canonical_csr_sha256(matrix),
        "rhs_matrix_sha256": canonical_array_sha256(rhs_values),
        "shape": [matrix.shape[0], matrix.shape[1]],
        "nnz": int(matrix.nnz),
        "effective_plan": plan,
        "setup_records": setup_records,
        "block_records": block_records,
        "per_rhs": sorted(per_rhs, key=lambda value: value["rhs_index"]),
        "solutions_file": str(solutions_output_path.resolve()),
        "solutions_file_sha256": solution_file_sha,
        "solutions_layout": "n_by_K_float64_npy; failed_or_unattempted_columns_are_nan",
        "setup_time_sec": setup_time_total,
        "solve_time_sec": solve_time_total,
        "verification_time_sec": verification_time_total,
        "session_wall_time_sec": session_wall,
        "backend_wall_time_sec": time.monotonic() - wall_start,
        "peak_rss_bytes": peak_rss,
        "timing_semantics": {
            "setup": "sum of native build/rebuild dgssvx calls; reuse commands cost zero",
            "solve": "sum of FACTORED block dgssvx calls",
            "per_rhs": "no block time is divided or presented as an individual RHS time",
            "verification": "independent Python residual checks",
        },
        "execution": {
            "implementation_language": "c",
            "processes": 1,
            "mpi_enabled": False,
            "threads_requested": 1,
            "threading_runtime": "none",
            "blas": "bundled-c-no-vendor-blas",
            "precision": "real-double",
            "persistent_session": True,
        },
        "build_provenance": {
            "source_repository": "https://github.com/xiaoyeli/superlu",
            "source_commit": SUPERLU_SERIAL_COMMIT,
            "superlu_serial_version": SUPERLU_SERIAL_VERSION,
            "executable_sha256": receipt["executable"]["sha256"],
            "wrapper_source_sha256": _wrapper_source_sha256(receipt),
            "build_recipe_sha256": receipt["build_recipe_sha256"],
            "receipt_sha256": _sha256_file(receipt_path),
            "identity": identity,
            "runtime_linkage": runtime_linkage,
        },
        "input_sha256": {
            "matrix": input_hashes[str(matrix_path.resolve())],
            "plan": input_hashes[str(plan_path.resolve())],
            "rhs_matrix": (
                input_hashes[str(rhs_matrix_path.resolve())]
                if rhs_matrix_path is not None
                else None
            ),
        },
        "target_rtol": target_rtol,
        "target_atol": target_atol,
        "rhs_near_zero_threshold": rhs_scale_floor,
        "solver_failure": solver_failure,
    }
    _atomic_write_json(output_path, result)
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run persistent SuperLU factor/reuse/block-RHS experiments"
    )
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--solutions-output", type=Path)
    parser.add_argument("--executable", type=Path, required=True)
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--rhs-matrix", type=Path)
    parser.add_argument("--rhs-count", type=int, default=1)
    parser.add_argument("--rhs-seed", type=int, default=0)
    parser.add_argument("--rtol", type=float, default=DEFAULT_RTOL)
    parser.add_argument("--atol", type=float, default=DEFAULT_ATOL)
    parser.add_argument(
        "--rhs-near-zero-threshold",
        type=float,
        default=DEFAULT_RHS_NEAR_ZERO_THRESHOLD,
    )
    parser.add_argument("--timeout-sec", type=float, default=DEFAULT_TIMEOUT_SEC)
    parser.add_argument("--no-timeout", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        result = run_superlu_serial_session(
            matrix_path=args.matrix,
            plan_path=args.plan,
            output_path=args.output,
            solutions_output_path=args.solutions_output,
            executable=args.executable,
            receipt_path=args.receipt,
            rhs_matrix_path=args.rhs_matrix,
            rhs_count=args.rhs_count,
            rhs_seed=args.rhs_seed,
            rtol=args.rtol,
            atol=args.atol,
            rhs_near_zero_threshold=args.rhs_near_zero_threshold,
            timeout_sec=None if args.no_timeout else args.timeout_sec,
        )
    except SuperLUSerialSessionError as exc:
        print(f"superlu_serial_session backend error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

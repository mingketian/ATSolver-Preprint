"""Isolated trusted worker for one sparse same-matrix RHS workload.

The parent process in this module is deliberately only a controller.  A child
Python process loads the matrix and RHS values, owns :class:`WorkloadSession`,
verifies residuals, and launches the persistent native solvers.  In formal
runs the child is exec'd through the pinned pre-exec launcher after it has been
attached to a delegated cgroup-v2 scope.  Native descendants inherit that same
scope, so ``memory.peak`` covers the complete trusted workload tree rather
than only a solver subprocess.

Commands and events use dedicated inherited file descriptors.  Standard input
and standard output are never a protocol channel.  Each frame is an eight-byte
big-endian length followed by one canonical ASCII JSON object.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import select
import signal
import stat
import struct
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .native_resource_guard import (
    NativeResourceGuard,
    NativeResourceGuardError,
    NativeResourceLimits,
    NativeResourceSnapshot,
    NativeResourceViolation,
    NativeResourceWatchdog,
)
from .native_session import BackendFactory, VerifiedSolutionHandle
from .v3_design import canonical_array_sha256
from .workload_contract import (
    WORKLOAD_DESCRIPTOR_SCHEMA,
    CoverageRule,
    WorkloadBudget,
    WorkloadContractError,
    WorkloadDescriptor,
    canonical_json,
    canonical_sha256,
)
from .workload_inputs import (
    WORKLOAD_INPUT_BUILDER_SCHEMA,
    WorkloadInputError,
    _PrevalidatedSharedWorkloadInputs,
    _TrustedInputFileBinding,
    _build_bound_workload_from_prevalidated_canonical_inputs,
    load_rhs_values,
)
from .hypredrive_backend import load_matrix
from .workload_session import WorkloadSession, WorkloadSessionError
from .exec_descriptor import exec_path_for_descriptor
from .native_resource_guard import DEVELOPMENT_RSS_POLLING_METRIC


TRUSTED_WORKER_BOOTSTRAP_SCHEMA = "autopcg-trusted-worker-bootstrap-v1"
TRUSTED_WORKER_REQUEST_SCHEMA = "autopcg-trusted-worker-request-v1"
TRUSTED_WORKER_RESPONSE_SCHEMA = "autopcg-trusted-worker-response-v1"
TRUSTED_WORKER_READY_SCHEMA = "autopcg-trusted-worker-ready-v1"
TRUSTED_WORKER_AUDIT_SCHEMA = "autopcg-trusted-worker-audit-v1"
TRUSTED_WORKER_CONTROLLER_AUDIT_SCHEMA = (
    "autopcg-trusted-worker-controller-audit-v1"
)
TRUSTED_WORKER_FAILURE_AUDIT_SCHEMA = "autopcg-trusted-worker-failure-audit-v1"

_FRAME_LENGTH = struct.Struct("!Q")
_MAX_FRAME_BYTES = 64 * 1024 * 1024
_REQUEST_KEYS = frozenset({"schema_version", "request_id", "operation", "payload"})
_RESPONSE_KEYS = frozenset(
    {"schema_version", "request_id", "ok", "result", "error"}
)
_ERROR_KEYS = frozenset({"kind", "message"})
_OPERATIONS = frozenset(
    {
        "bootstrap",
        "public_card",
        "submit_action",
        "release_rhs",
        "end_of_stream",
        "result",
        "audit",
        "audit_anchor",
        "record_resource_evidence",
        "export_verified_solution_bundle",
        "advance_q_position",
        "close",
    }
)
_BOOTSTRAP_KEYS = frozenset(
    {
        "schema_version",
        "descriptor",
        "execution_contract",
        "structure_authority",
        "matrix_path",
        "rhs_path",
        "backends",
    }
)
_HYPRE_BACKEND_KEYS = frozenset(
    {
        "kind",
        "executable_path",
        "build_receipt_path",
    }
)
_SUPERLU_BACKEND_KEYS = frozenset(
    {
        "kind",
        "executable_path",
        "build_receipt_path",
        "session_timeout_sec",
        "temporary_root",
    }
)
_MAX_UNTRUSTED_ACTION_BYTES = 1024 * 1024
_UNSET = object()


class TrustedWorkloadWorkerError(RuntimeError):
    """Base failure for trusted worker construction or operation."""


class TrustedWorkloadProtocolError(TrustedWorkloadWorkerError):
    """The dedicated worker protocol was malformed or lost synchronization."""


class TrustedWorkloadRemoteError(TrustedWorkloadWorkerError):
    """The worker rejected a trusted-controller request."""

    def __init__(self, kind: str, message: str) -> None:
        super().__init__(f"trusted worker {kind}: {message}")
        self.kind = kind
        self.remote_message = message


class TrustedWorkloadResourceError(TrustedWorkloadWorkerError):
    """The outer worker tree exceeded a limit or its monitor failed."""


def _exact_mapping(
    value: Any, *, keys: frozenset[str] | None, label: str
) -> dict[str, Any]:
    if not isinstance(value, Mapping) or any(type(key) is not str for key in value):
        raise TrustedWorkloadProtocolError(f"{label} must be a string-keyed object")
    output = dict(value)
    if keys is not None and set(output) != keys:
        raise TrustedWorkloadProtocolError(f"{label} has an unexpected schema")
    return output


def _positive_int(value: Any, *, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise TrustedWorkloadProtocolError(f"{label} must be a positive integer")
    return int(value)


def _positive_float_or_none(value: Any, *, label: str) -> float | None:
    if value is None:
        return None
    if type(value) not in {int, float}:
        raise TrustedWorkloadProtocolError(f"{label} must be numeric or null")
    output = float(value)
    if not math.isfinite(output) or output <= 0.0:
        raise TrustedWorkloadProtocolError(f"{label} must be finite and positive")
    return output


def _absolute_path(value: Any, *, label: str, nullable: bool = False) -> Path | None:
    if value is None and nullable:
        return None
    if type(value) is not str or not value:
        raise TrustedWorkloadProtocolError(f"{label} must be a nonempty path")
    path = Path(value)
    if not path.is_absolute():
        raise TrustedWorkloadProtocolError(f"{label} must be absolute")
    return path


def _descriptor_from_metadata(value: Any) -> WorkloadDescriptor:
    """Reconstruct and fully validate a private descriptor metadata object."""

    keys = frozenset(
        {
            "schema_version",
            "workload_id",
            "operator_sha256",
            "rhs_sha256",
            "coordinate_system_sha256",
            "execution_contract_sha256",
            "arrival_mode",
            "initially_available_rhs",
            "expose_total_rhs",
            "policy_mode",
            "coverage",
            "budget",
            "target",
            "public_problem",
            "rhs_l2_norms",
            "rhs_adjacent_cosine_similarities",
            "rhs_adjacent_normalized_l2_differences",
            "rhs_near_zero_threshold",
            "trusted_symmetry_gate",
        }
    )
    raw = _exact_mapping(value, keys=keys, label="descriptor")
    if raw["schema_version"] != WORKLOAD_DESCRIPTOR_SCHEMA:
        raise TrustedWorkloadProtocolError("descriptor schema is unsupported")
    coverage = _exact_mapping(
        raw["coverage"], keys=frozenset({"weights", "threshold"}), label="coverage"
    )
    budget_keys = frozenset(
        {
            "proposal_limit",
            "action_limit",
            "rhs_attempt_limit",
            "setup_build_limit",
            "native_call_limit",
            "rss_limit_bytes",
            "rss_scope",
            "action_timeout_sec",
            "workload_timeout_sec",
            "deadline_scope",
        }
    )
    budget = _exact_mapping(raw["budget"], keys=budget_keys, label="budget")
    target = _exact_mapping(
        raw["target"], keys=frozenset({"rtol", "atol"}), label="target"
    )
    try:
        descriptor = WorkloadDescriptor(
            schema_version=raw["schema_version"],
            workload_id=raw["workload_id"],
            operator_sha256=raw["operator_sha256"],
            rhs_sha256=tuple(raw["rhs_sha256"]),
            coordinate_system_sha256=raw["coordinate_system_sha256"],
            execution_contract_sha256=raw["execution_contract_sha256"],
            arrival_mode=raw["arrival_mode"],
            initially_available_rhs=raw["initially_available_rhs"],
            expose_total_rhs=raw["expose_total_rhs"],
            policy_mode=raw["policy_mode"],
            coverage=CoverageRule(
                weights=tuple(coverage["weights"]), threshold=coverage["threshold"]
            ),
            budget=WorkloadBudget(**budget),
            target_rtol=target["rtol"],
            target_atol=target["atol"],
            public_problem=raw["public_problem"],
            rhs_l2_norms=tuple(raw["rhs_l2_norms"]),
            rhs_adjacent_cosine_similarities=tuple(
                raw["rhs_adjacent_cosine_similarities"]
            ),
            rhs_adjacent_normalized_l2_differences=tuple(
                raw["rhs_adjacent_normalized_l2_differences"]
            ),
            rhs_near_zero_threshold=raw["rhs_near_zero_threshold"],
            trusted_symmetry_gate=raw["trusted_symmetry_gate"],
        )
    except (TypeError, ValueError, WorkloadContractError) as exc:
        raise TrustedWorkloadProtocolError("descriptor is invalid") from exc
    if descriptor.private_metadata() != json.loads(canonical_json(raw)):
        raise TrustedWorkloadProtocolError("descriptor metadata is not canonical")
    return descriptor


def _validate_backend_spec(value: Any) -> dict[str, Any]:
    raw = _exact_mapping(value, keys=None, label="backend specification")
    kind = raw.get("kind")
    if kind == "hypre_native_session":
        raw = _exact_mapping(raw, keys=_HYPRE_BACKEND_KEYS, label="HYPRE backend")
        _absolute_path(raw["executable_path"], label="HYPRE executable")
        _absolute_path(
            raw["build_receipt_path"], label="HYPRE build receipt", nullable=True
        )
    elif kind in ("superlu_serial_session", "superlu_mt_session"):
        raw = _exact_mapping(raw, keys=_SUPERLU_BACKEND_KEYS, label="SuperLU backend")
        _absolute_path(raw["executable_path"], label="SuperLU executable")
        _absolute_path(raw["build_receipt_path"], label="SuperLU build receipt")
        if raw["session_timeout_sec"] is not None:
            raise TrustedWorkloadProtocolError(
                "outer-managed SuperLU session_timeout_sec must be null"
            )
        _absolute_path(
            raw["temporary_root"], label="SuperLU temporary root", nullable=True
        )
    else:
        raise TrustedWorkloadProtocolError("backend kind is unsupported")
    return json.loads(canonical_json(raw))


def validate_bootstrap(value: Any) -> dict[str, Any]:
    raw = _exact_mapping(value, keys=_BOOTSTRAP_KEYS, label="worker bootstrap")
    if raw["schema_version"] != TRUSTED_WORKER_BOOTSTRAP_SCHEMA:
        raise TrustedWorkloadProtocolError("worker bootstrap schema is unsupported")
    descriptor = _descriptor_from_metadata(raw["descriptor"])
    authority = _exact_mapping(
        raw["structure_authority"], keys=None, label="structure authority"
    )
    if not authority:
        raise TrustedWorkloadProtocolError("structure authority must be nonempty")
    execution_keys = frozenset(
        {
            "schema_version",
            "structure_authority_sha256",
            "trusted_legal_class",
            "trusted_spd_certified",
            "symmetry_gate",
            "rhs_near_zero_threshold",
            "contract",
            "coverage",
            "budget",
            "target",
        }
    )
    execution = _exact_mapping(
        raw["execution_contract"],
        keys=execution_keys,
        label="execution contract",
    )
    if execution["schema_version"] != WORKLOAD_INPUT_BUILDER_SCHEMA:
        raise TrustedWorkloadProtocolError("execution contract schema is unsupported")
    if canonical_sha256(authority) != execution["structure_authority_sha256"]:
        raise TrustedWorkloadProtocolError(
            "structure authority does not match its execution-contract digest"
        )
    if canonical_sha256(execution) != descriptor.execution_contract_sha256:
        raise TrustedWorkloadProtocolError(
            "execution contract does not match the workload descriptor"
        )
    symmetry_gate = execution["symmetry_gate"]
    if type(symmetry_gate) not in {int, float} or not math.isfinite(
        float(symmetry_gate)
    ) or float(symmetry_gate) < 0.0:
        raise TrustedWorkloadProtocolError("execution symmetry gate is invalid")
    _exact_mapping(execution["contract"], keys=None, label="execution payload")
    private_export = execution["contract"].get("private_solution_export_path")
    sequence_position = execution["contract"].get("sequence_position", 0)
    if (
        isinstance(sequence_position, bool)
        or not isinstance(sequence_position, int)
        or sequence_position < 0
    ):
        raise TrustedWorkloadProtocolError(
            "execution sequence_position must be a nonnegative integer"
        )
    if type(
        execution["contract"].get("q_cross_matrix_lifecycle_enabled", False)
    ) is not bool:
        raise TrustedWorkloadProtocolError(
            "q_cross_matrix_lifecycle_enabled must be boolean"
        )
    if private_export is not None:
        export_path = _absolute_path(
            private_export, label="private solution export path"
        )
        matrix_path = _absolute_path(raw["matrix_path"], label="matrix path")
        if export_path.parent != matrix_path.parent or export_path.is_symlink():
            raise TrustedWorkloadProtocolError(
                "private solution export must remain inside the bound input directory"
            )
    declared_symmetry = descriptor.public_problem["trusted_symmetry"]
    expected_bindings = (
        execution["trusted_legal_class"] == declared_symmetry["legal_class"],
        execution["trusted_spd_certified"] == declared_symmetry["spd_certified"],
        execution["symmetry_gate"] == descriptor.trusted_symmetry_gate,
        execution["rhs_near_zero_threshold"]
        == descriptor.rhs_near_zero_threshold,
        execution["coverage"] == descriptor.coverage.metadata(),
        execution["budget"] == descriptor.budget.metadata(),
        execution["target"]
        == {"rtol": descriptor.target_rtol, "atol": descriptor.target_atol},
    )
    if not all(expected_bindings):
        raise TrustedWorkloadProtocolError(
            "execution contract disagrees with the workload descriptor"
        )
    _absolute_path(raw["matrix_path"], label="matrix path")
    _absolute_path(raw["rhs_path"], label="RHS path")
    if type(raw["backends"]) is not list or not raw["backends"]:
        raise TrustedWorkloadProtocolError("backends must be a nonempty array")
    backends = [_validate_backend_spec(item) for item in raw["backends"]]
    kinds = [str(item["kind"]) for item in backends]
    if len(set(kinds)) != len(kinds):
        raise TrustedWorkloadProtocolError("backend specifications contain duplicates")
    if descriptor.budget.rss_scope != "trusted_workload_tree":
        raise TrustedWorkloadProtocolError(
            "outer worker requires rss_scope=trusted_workload_tree"
        )
    if descriptor.budget.rss_limit_bytes is None:
        raise TrustedWorkloadProtocolError("outer worker requires an RSS limit")
    if (
        descriptor.budget.workload_timeout_sec is None
        and descriptor.budget.deadline_scope != "no_time_budget"
    ):
        raise TrustedWorkloadProtocolError(
            "outer worker requires a workload timeout or explicit no_time_budget"
        )
    normalized = {
        **raw,
        "descriptor": descriptor.private_metadata(),
        "execution_contract": json.loads(canonical_json(execution)),
        "structure_authority": json.loads(canonical_json(authority)),
        "backends": backends,
    }
    return json.loads(canonical_json(normalized))


def _read_exact(fd: int, size: int) -> bytes:
    output = bytearray()
    while len(output) < size:
        try:
            chunk = os.read(fd, size - len(output))
        except InterruptedError:
            continue
        if not chunk:
            raise EOFError("protocol file descriptor reached EOF")
        output.extend(chunk)
    return bytes(output)


def _read_exact_until(fd: int, size: int, deadline: float) -> bytes:
    output = bytearray()
    while len(output) < size:
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            raise TimeoutError("trusted worker protocol deadline expired")
        readable, _, _ = select.select([fd], [], [], remaining)
        if not readable:
            raise TimeoutError("trusted worker protocol deadline expired")
        try:
            chunk = os.read(fd, size - len(output))
        except InterruptedError:
            continue
        if not chunk:
            raise EOFError("trusted worker protocol file descriptor reached EOF")
        output.extend(chunk)
    return bytes(output)


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        try:
            written = os.write(fd, view)
        except InterruptedError:
            continue
        if written <= 0:
            raise OSError("short write on trusted worker protocol")
        view = view[written:]


def _encode_frame(value: Mapping[str, Any]) -> bytes:
    payload = canonical_json(dict(value)).encode("ascii")
    if not payload or len(payload) > _MAX_FRAME_BYTES:
        raise TrustedWorkloadProtocolError("protocol payload size is invalid")
    return _FRAME_LENGTH.pack(len(payload)) + payload


def _decode_payload(payload: bytes, *, label: str) -> dict[str, Any]:
    try:
        text = payload.decode("ascii")
        value = json.loads(text)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise TrustedWorkloadProtocolError(f"{label} is not canonical ASCII JSON") from exc
    raw = _exact_mapping(value, keys=None, label=label)
    if canonical_json(raw).encode("ascii") != payload:
        raise TrustedWorkloadProtocolError(f"{label} is not canonically encoded")
    return raw


def _read_frame(fd: int) -> dict[str, Any]:
    (size,) = _FRAME_LENGTH.unpack(_read_exact(fd, _FRAME_LENGTH.size))
    if size < 2 or size > _MAX_FRAME_BYTES:
        raise TrustedWorkloadProtocolError("protocol frame length is invalid")
    return _decode_payload(_read_exact(fd, size), label="protocol frame")


def _read_frame_until(fd: int, *, deadline: float) -> dict[str, Any]:
    (size,) = _FRAME_LENGTH.unpack(
        _read_exact_until(fd, _FRAME_LENGTH.size, deadline)
    )
    if size < 2 or size > _MAX_FRAME_BYTES:
        raise TrustedWorkloadProtocolError("protocol frame length is invalid")
    return _decode_payload(
        _read_exact_until(fd, size, deadline), label="protocol frame"
    )


def _write_frame(fd: int, value: Mapping[str, Any]) -> None:
    _write_all(fd, _encode_frame(value))


def _parse_request(value: Any, *, expected_id: int) -> tuple[str, dict[str, Any]]:
    raw = _exact_mapping(value, keys=_REQUEST_KEYS, label="worker request")
    if raw["schema_version"] != TRUSTED_WORKER_REQUEST_SCHEMA:
        raise TrustedWorkloadProtocolError("worker request schema is unsupported")
    request_id = _positive_int(raw["request_id"], label="request_id")
    if request_id != expected_id:
        raise TrustedWorkloadProtocolError("worker request sequence is inconsistent")
    operation = raw["operation"]
    if type(operation) is not str or operation not in _OPERATIONS:
        raise TrustedWorkloadProtocolError("worker operation is unsupported")
    payload = _exact_mapping(raw["payload"], keys=None, label="request payload")
    return operation, payload


def _success_response(request_id: int, result: Any) -> dict[str, Any]:
    canonical_json(result)
    return {
        "schema_version": TRUSTED_WORKER_RESPONSE_SCHEMA,
        "request_id": request_id,
        "ok": True,
        "result": result,
        "error": None,
    }


def _error_response(request_id: int, *, kind: str, message: str) -> dict[str, Any]:
    return {
        "schema_version": TRUSTED_WORKER_RESPONSE_SCHEMA,
        "request_id": request_id,
        "ok": False,
        "result": None,
        "error": {"kind": kind, "message": message[:4096]},
    }


def _parse_response(value: Any, *, expected_id: int) -> Any:
    raw = _exact_mapping(value, keys=_RESPONSE_KEYS, label="worker response")
    if raw["schema_version"] != TRUSTED_WORKER_RESPONSE_SCHEMA:
        raise TrustedWorkloadProtocolError("worker response schema is unsupported")
    request_id = _positive_int(raw["request_id"], label="response request_id")
    if request_id != expected_id:
        raise TrustedWorkloadProtocolError("worker response sequence is inconsistent")
    if type(raw["ok"]) is not bool:
        raise TrustedWorkloadProtocolError("worker response ok must be boolean")
    if raw["ok"]:
        if raw["error"] is not None:
            raise TrustedWorkloadProtocolError("successful response contains an error")
        canonical_json(raw["result"])
        return raw["result"]
    if raw["result"] is not None:
        raise TrustedWorkloadProtocolError("failed response contains a result")
    error = _exact_mapping(raw["error"], keys=_ERROR_KEYS, label="worker error")
    if any(type(error[name]) is not str or not error[name] for name in _ERROR_KEYS):
        raise TrustedWorkloadProtocolError("worker error fields are invalid")
    raise TrustedWorkloadRemoteError(error["kind"], error["message"])


def _wait_for_start_gate(fd: int) -> None:
    byte = _read_exact(fd, 1)
    try:
        os.close(fd)
    except OSError:
        pass
    if byte != b"G":
        raise TrustedWorkloadProtocolError("worker start gate byte is invalid")


def _build_bound_inputs(
    bootstrap: Mapping[str, Any],
) -> _PrevalidatedSharedWorkloadInputs:
    descriptor = _descriptor_from_metadata(bootstrap["descriptor"])
    matrix_path = Path(str(bootstrap["matrix_path"]))
    rhs_path = Path(str(bootstrap["rhs_path"]))
    try:
        matrix_binding = _TrustedInputFileBinding.bind(
            matrix_path, label="matrix input"
        )
        rhs_binding = _TrustedInputFileBinding.bind(
            rhs_path, label="RHS input"
        )
        matrix = load_matrix(matrix_path)
        rhs = load_rhs_values(rhs_path, n=matrix.shape[0])
        matrix_binding.verify()
        rhs_binding.verify()
    except WorkloadInputError as exc:
        raise TrustedWorkloadProtocolError(
            "matrix/RHS source binding or decoding failed"
        ) from exc
    execution = bootstrap["execution_contract"]
    rebuilt = _build_bound_workload_from_prevalidated_canonical_inputs(
        workload_id=descriptor.workload_id,
        matrix=matrix,
        rhs_values=rhs,
        trusted_legal_class=execution["trusted_legal_class"],
        trusted_spd_certified=execution["trusted_spd_certified"],
        structure_authority_sha256=execution["structure_authority_sha256"],
        arrival_mode=descriptor.arrival_mode,
        initially_available_rhs=descriptor.initially_available_rhs,
        expose_total_rhs=descriptor.expose_total_rhs,
        policy_mode=descriptor.policy_mode,
        coverage=descriptor.coverage,
        budget=descriptor.budget,
        target_rtol=descriptor.target_rtol,
        target_atol=descriptor.target_atol,
        coordinate_system_sha256=descriptor.coordinate_system_sha256,
        rhs_near_zero_threshold=execution["rhs_near_zero_threshold"],
        symmetry_gate=execution["symmetry_gate"],
        execution_contract=execution["contract"],
    )
    derivable_bindings = (
        rebuilt.descriptor.operator_sha256 == descriptor.operator_sha256,
        rebuilt.descriptor.rhs_sha256 == descriptor.rhs_sha256,
        rebuilt.descriptor.coordinate_system_sha256
        == descriptor.coordinate_system_sha256,
        rebuilt.descriptor.execution_contract_sha256
        == descriptor.execution_contract_sha256,
        rebuilt.descriptor.trusted_symmetry_gate
        == descriptor.trusted_symmetry_gate,
        rebuilt.descriptor.public_problem == descriptor.public_problem,
        rebuilt.descriptor.rhs_l2_norms == descriptor.rhs_l2_norms,
        rebuilt.descriptor.rhs_adjacent_cosine_similarities
        == descriptor.rhs_adjacent_cosine_similarities,
        rebuilt.descriptor.rhs_adjacent_normalized_l2_differences
        == descriptor.rhs_adjacent_normalized_l2_differences,
    )
    if not all(derivable_bindings):
        raise TrustedWorkloadProtocolError(
            "matrix/RHS-derived workload card fields do not match trusted inputs"
        )
    try:
        return _PrevalidatedSharedWorkloadInputs(
            matrix=rebuilt.matrix,
            rhs_values=rebuilt.rhs_values,
            descriptor=descriptor,
            matrix_binding=matrix_binding,
            rhs_binding=rhs_binding,
        )
    except WorkloadInputError as exc:
        raise TrustedWorkloadProtocolError(
            "prevalidated shared matrix/RHS binding failed"
        ) from exc


def _build_backend_factories(
    bootstrap: Mapping[str, Any], bound: _PrevalidatedSharedWorkloadInputs
) -> tuple[BackendFactory, ...]:
    imported_verified_solutions = _load_verified_initial_guess_bundle(
        bootstrap, bound
    )
    factories: list[BackendFactory] = []
    for specification in bootstrap["backends"]:
        kind = specification["kind"]
        if kind == "hypre_native_session":
            from .hypre_native_session_backend import HypreNativeBackendFactory

            kwargs: dict[str, Any] = {
                "executable": Path(str(specification["executable_path"])),
                "trusted_spd": bool(
                    bound.descriptor.public_problem["trusted_symmetry"][
                        "spd_certified"
                    ]
                ),
                "receipt_path": (
                    None
                    if specification["build_receipt_path"] is None
                    else Path(str(specification["build_receipt_path"]))
                ),
                "formal_resources": False,
                "outer_resource_managed": True,
                "imported_verified_solutions": imported_verified_solutions,
                "initial_sequence_position": int(
                    bootstrap["execution_contract"]["contract"].get(
                        "sequence_position", 0
                    )
                ),
            }
            factories.append(
                HypreNativeBackendFactory._from_prevalidated_shared_inputs(
                    bound, **kwargs
                )
            )
        elif kind in ("superlu_serial_session", "superlu_mt_session"):
            if kind == "superlu_serial_session":
                from .superlu_serial_session_backend import (
                    SuperLUSerialSessionFactory as _SuperLUFactory,
                )
            else:
                from .superlu_mt_session_backend import (
                    SuperLUMTSessionFactory as _SuperLUFactory,
                )

            kwargs = {
                "executable": Path(str(specification["executable_path"])),
                "receipt_path": Path(str(specification["build_receipt_path"])),
                "resource_limits": None,
                "formal_resources": False,
                "temporary_root": (
                    None
                    if specification["temporary_root"] is None
                    else Path(str(specification["temporary_root"]))
                ),
                "session_timeout_sec": None,
                "threads": 1,
                "outer_resource_managed": True,
            }
            factories.append(
                _SuperLUFactory._from_prevalidated_shared_inputs(bound, **kwargs)
            )
        else:  # validate_bootstrap makes this unreachable.
            raise TrustedWorkloadProtocolError("backend kind is unsupported")
    return tuple(factories)


def _load_verified_initial_guess_bundle(
    bootstrap: Mapping[str, Any],
    bound: _PrevalidatedSharedWorkloadInputs,
) -> dict[int, tuple[VerifiedSolutionHandle, np.ndarray]]:
    raw = bootstrap["execution_contract"]["contract"].get(
        "verified_initial_guess_bundle"
    )
    if raw is None:
        return {}
    bundle = _exact_mapping(raw, keys=None, label="verified initial guess bundle")
    required = {
        "schema_version",
        "path",
        "file_sha256",
        "array_sha256",
        "shape",
        "accepted_mask",
        "source_receipt_sha256s",
        "source_operator_sha256",
        "source_coordinate_system_sha256",
        "source_sequence_position",
        "target_sequence_position",
    }
    if set(bundle) != required or bundle["schema_version"] != (
        "autopcg-private-q-warm-start-v1"
    ):
        raise TrustedWorkloadProtocolError(
            "verified initial guess bundle schema drifted"
        )
    path = _absolute_path(bundle["path"], label="verified initial guess path")
    matrix_path = Path(str(bootstrap["matrix_path"]))
    if path.parent != matrix_path.parent or path.is_symlink() or not path.is_file():
        raise TrustedWorkloadProtocolError(
            "verified initial guess must be a bound private sibling file"
        )
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != bundle["file_sha256"]:
        raise TrustedWorkloadProtocolError(
            "verified initial guess file hash drifted"
        )
    try:
        values = np.load(path, allow_pickle=False)
    except (OSError, ValueError) as exc:
        raise TrustedWorkloadProtocolError(
            "verified initial guess cannot be decoded"
        ) from exc
    values = np.asarray(values)
    expected_shape = (bound.descriptor.rhs_count, bound.matrix.shape[0])
    if (
        values.dtype != np.dtype(np.float64)
        or values.shape != expected_shape
        or list(values.shape) != bundle["shape"]
        or not np.all(np.isfinite(values))
        or canonical_array_sha256(values) != bundle["array_sha256"]
    ):
        raise TrustedWorkloadProtocolError(
            "verified initial guess array is incompatible"
        )
    mask = bundle["accepted_mask"]
    receipts = bundle["source_receipt_sha256s"]
    source_position = bundle["source_sequence_position"]
    target_position = bundle["target_sequence_position"]
    if (
        not isinstance(mask, list)
        or len(mask) != expected_shape[0]
        or any(type(item) is not bool for item in mask)
        or not isinstance(receipts, list)
        or len(receipts) != expected_shape[0]
        or isinstance(source_position, bool)
        or not isinstance(source_position, int)
        or isinstance(target_position, bool)
        or not isinstance(target_position, int)
        or source_position < 0
        or target_position != source_position + 1
        or bundle["source_coordinate_system_sha256"]
        != bound.descriptor.coordinate_system_sha256
    ):
        raise TrustedWorkloadProtocolError(
            "verified initial guess provenance is incompatible"
        )
    imported: dict[int, tuple[VerifiedSolutionHandle, np.ndarray]] = {}
    for ordinal, accepted in enumerate(mask):
        receipt = receipts[ordinal]
        if not accepted:
            if receipt is not None:
                raise TrustedWorkloadProtocolError(
                    "unaccepted initial guess has a verifier receipt"
                )
            continue
        if (
            not isinstance(receipt, str)
            or len(receipt) != 64
            or any(character not in "0123456789abcdef" for character in receipt)
        ):
            raise TrustedWorkloadProtocolError(
                "verified initial guess receipt is invalid"
            )
        vector = np.ascontiguousarray(values[ordinal], dtype=np.float64)
        vector.setflags(write=False)
        handle = VerifiedSolutionHandle(
            handle_id=f"q-import-{target_position}-{ordinal}-{receipt[:20]}",
            rhs_ordinal=ordinal,
            operator_sha256=bound.descriptor.operator_sha256,
            coordinate_system_sha256=str(
                bound.descriptor.coordinate_system_sha256
            ),
            source_receipt_sha256=receipt,
            source_operator_sha256=str(bundle["source_operator_sha256"]),
            source_sequence_position=source_position,
        )
        imported[ordinal] = (handle, vector)
    return imported


FactoryBuilder = Callable[
    [Mapping[str, Any], _PrevalidatedSharedWorkloadInputs],
    Sequence[BackendFactory],
]


def _execute_operation(
    session: WorkloadSession,
    operation: str,
    payload: Mapping[str, Any],
    *,
    factory_builder: FactoryBuilder = _build_backend_factories,
) -> tuple[Any, bool]:
    """Execute one trusted RPC; the bool requests worker shutdown."""

    if operation == "public_card":
        if payload:
            raise TrustedWorkloadProtocolError("public_card payload must be empty")
        return session.public_card(), False
    if operation == "submit_action":
        raw = _exact_mapping(payload, keys=frozenset({"action"}), label="action payload")
        return session.submit_action(raw["action"]), False
    if operation == "release_rhs":
        raw = _exact_mapping(
            payload, keys=frozenset({"count"}), label="release payload"
        )
        return session.release_rhs(_positive_int(raw["count"], label="release count")), False
    if operation == "end_of_stream":
        if payload:
            raise TrustedWorkloadProtocolError("end_of_stream payload must be empty")
        return session.end_of_stream(), False
    if operation == "result":
        if payload:
            raise TrustedWorkloadProtocolError("result payload must be empty")
        return session.result(), False
    if operation == "audit":
        if payload:
            raise TrustedWorkloadProtocolError("audit payload must be empty")
        return {
            "schema_version": TRUSTED_WORKER_AUDIT_SCHEMA,
            "audit_result": session.audit_result(),
            "private_receipts": list(session.private_receipts),
        }, False
    if operation == "export_verified_solution_bundle":
        if payload:
            raise TrustedWorkloadProtocolError(
                "export_verified_solution_bundle payload must be empty"
            )
        return session.export_verified_solution_bundle(), False
    if operation == "advance_q_position":
        raw = _exact_mapping(
            payload,
            keys=frozenset(
                {"bootstrap", "target_sequence_position", "recycle_dimension"}
            ),
            label="Q position advance payload",
        )
        next_bootstrap = validate_bootstrap(
            _exact_mapping(raw["bootstrap"], keys=None, label="next Q bootstrap")
        )
        bound = _build_bound_inputs(next_bootstrap)
        factories = tuple(factory_builder(next_bootstrap, bound))
        position = _positive_int(
            raw["target_sequence_position"], label="target_sequence_position"
        )
        recycle = raw["recycle_dimension"]
        if (
            isinstance(recycle, bool)
            or not isinstance(recycle, int)
            or recycle < 0
        ):
            raise TrustedWorkloadProtocolError(
                "recycle_dimension must be a nonnegative integer"
            )
        return session.advance_q_position(
            bound.descriptor,
            factories,
            target_sequence_position=position,
            recycle_dimension=recycle,
        ), False
    if operation == "audit_anchor":
        if payload:
            raise TrustedWorkloadProtocolError("audit_anchor payload must be empty")
        return session.audit_result(), False
    if operation == "record_resource_evidence":
        raw = _exact_mapping(
            payload,
            keys=frozenset(
                {
                    "current_bytes",
                    "peak_bytes",
                    "task_count",
                    "elapsed_wall_sec",
                    "workload_accounted_sec",
                    "scope",
                    "formal",
                    "method",
                    "metric_kind",
                }
            ),
            label="resource evidence payload",
        )
        return session.record_resource_evidence(
            current_bytes=raw["current_bytes"],
            peak_bytes=raw["peak_bytes"],
            task_count=raw["task_count"],
            elapsed_wall_sec=raw["elapsed_wall_sec"],
            workload_accounted_sec=raw["workload_accounted_sec"],
            scope=raw["scope"],
            formal=raw["formal"],
            method=raw["method"],
            metric_kind=raw["metric_kind"],
        ), False
    if operation == "close":
        if payload:
            raise TrustedWorkloadProtocolError("close payload must be empty")
        public_event = session.close()
        return {
            "public_event": public_event,
            "final_worker_audit": {
                "schema_version": TRUSTED_WORKER_AUDIT_SCHEMA,
                "audit_result": session.audit_result(),
                "private_receipts": list(session.private_receipts),
            },
        }, True
    if operation == "bootstrap":
        raise TrustedWorkloadProtocolError("bootstrap may only be the first request")
    raise TrustedWorkloadProtocolError("worker operation is unsupported")


def serve_worker(
    *,
    command_fd: int,
    event_fd: int,
    start_gate_fd: int,
    factory_builder: FactoryBuilder = _build_backend_factories,
) -> int:
    """Serve one workload until close/EOF; intended for the isolated child."""

    session: WorkloadSession | None = None
    expected_id = 1
    try:
        _wait_for_start_gate(start_gate_fd)
        request = _read_frame(command_fd)
        operation, payload = _parse_request(request, expected_id=expected_id)
        if operation != "bootstrap":
            raise TrustedWorkloadProtocolError("the first request must bootstrap")
        try:
            bootstrap = validate_bootstrap(payload)
            bound = _build_bound_inputs(bootstrap)
            factories = tuple(factory_builder(bootstrap, bound))
            private_export = bootstrap["execution_contract"]["contract"].get(
                "private_solution_export_path"
            )
            session = WorkloadSession(
                bound.descriptor,
                factories,
                private_solution_export_path=(
                    None if private_export is None else Path(str(private_export))
                ),
                initial_q_sequence_position=int(
                    bootstrap["execution_contract"]["contract"].get(
                        "sequence_position", 0
                    )
                ),
                enable_q_cross_matrix_reuse=bool(
                    bootstrap["execution_contract"]["contract"].get(
                        "q_cross_matrix_lifecycle_enabled", False
                    )
                ),
            )
            backend_kinds = tuple(
                str(item["kind"]) for item in bootstrap["backends"]
            )
            source_manifest = _critical_source_manifest(backend_kinds)
            ready = {
                "schema_version": TRUSTED_WORKER_READY_SCHEMA,
                "worker_pid": os.getpid(),
                "descriptor_sha256": bound.descriptor.descriptor_sha256,
                "public_card": session.public_card(),
                "source_manifest_sha256": canonical_sha256(source_manifest),
                "python_executable_sha256": _running_python_sha256(),
                "python_version": sys.version,
            }
            response = _success_response(expected_id, ready)
        except Exception as exc:
            response = _error_response(
                expected_id, kind="bootstrap_failed", message=str(exc)
            )
            _write_frame(event_fd, response)
            return 2
        _write_frame(event_fd, response)
        expected_id += 1

        while True:
            try:
                request = _read_frame(command_fd)
            except EOFError:
                break
            operation, payload = _parse_request(request, expected_id=expected_id)
            try:
                result, shutdown = _execute_operation(
                    session,
                    operation,
                    payload,
                    factory_builder=factory_builder,
                )
                response = _success_response(expected_id, result)
            except (WorkloadSessionError, WorkloadContractError) as exc:
                response = _error_response(
                    expected_id, kind="controller_misuse", message=str(exc)
                )
                shutdown = False
            _write_frame(event_fd, response)
            expected_id += 1
            if shutdown:
                session = None
                return 0
        return 0
    except (EOFError, OSError, TrustedWorkloadProtocolError):
        return 3
    finally:
        if session is not None:
            try:
                session.close()
            except Exception:
                pass
        for descriptor in (command_fd, event_fd, start_gate_fd):
            try:
                os.close(descriptor)
            except OSError:
                pass


def _sha256_file(path: Path, *, executable: bool) -> str:
    try:
        info = path.lstat()
    except OSError as exc:
        raise TrustedWorkloadWorkerError(f"cannot inspect {path}") from exc
    if path.is_symlink() or not stat.S_ISREG(info.st_mode):
        raise TrustedWorkloadWorkerError(f"{path} must be a regular non-symlink file")
    if executable and not os.access(path, os.X_OK):
        raise TrustedWorkloadWorkerError(f"{path} must be executable")
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as exc:
        raise TrustedWorkloadWorkerError(f"cannot hash {path}") from exc
    return digest.hexdigest()


def _sha256_fd(fd: int) -> str:
    digest = hashlib.sha256()
    try:
        os.lseek(fd, 0, os.SEEK_SET)
        while True:
            chunk = os.read(fd, 1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
        os.lseek(fd, 0, os.SEEK_SET)
    except OSError as exc:
        raise TrustedWorkloadWorkerError("cannot hash an executable descriptor") from exc
    return digest.hexdigest()


def _critical_source_manifest(backend_kinds: Sequence[str]) -> dict[str, str]:
    package = Path(__file__).resolve().parent
    names = {
        "hypredrive_backend.py",
        "metrics.py",
        "native_resource_guard.py",
        "native_session.py",
        "trusted_workload_worker.py",
        "v3_design.py",
        "workload_contract.py",
        "workload_inputs.py",
        "workload_session.py",
    }
    if "hypre_native_session" in backend_kinds:
        names.update({"hypre_native_backend.py", "hypre_native_session_backend.py"})
    if "superlu_serial_session" in backend_kinds:
        names.add("superlu_serial_session_backend.py")
    if "superlu_mt_session" in backend_kinds:
        names.add("superlu_mt_session_backend.py")
    return {
        name: _sha256_file(package / name, executable=False)
        for name in sorted(names)
    }


def _running_python_sha256() -> str:
    executable = Path(os.path.realpath(sys.executable))
    return _sha256_file(executable, executable=True)


class ManagedWorkloadWorker:
    """Parent-side owner of one isolated and continuously monitored worker."""

    def __init__(
        self,
        bootstrap: Mapping[str, Any],
        *,
        formal_resources: bool,
        cgroup_parent: Path | None = None,
        cgroup_scope_mode: str = "delegated",
        resource_launcher_path: Path | None = None,
        expected_resource_launcher_sha256: str | None = None,
        task_limit: int = 4096,
        poll_interval_sec: float = 0.02,
        startup_timeout_sec: float = 60.0,
        environment: Mapping[str, str] | None = None,
        _worker_command_override: Sequence[str] | None = None,
    ) -> None:
        if type(formal_resources) is not bool:
            raise TrustedWorkloadWorkerError("formal_resources must be boolean")
        self.bootstrap = validate_bootstrap(bootstrap)
        self.descriptor = _descriptor_from_metadata(self.bootstrap["descriptor"])
        budget = self.descriptor.budget
        if budget.rss_scope != "trusted_workload_tree":
            raise TrustedWorkloadWorkerError(
                "managed worker requires trusted_workload_tree memory scope"
            )
        if budget.rss_limit_bytes is None:
            raise TrustedWorkloadWorkerError(
                "managed worker requires an explicit memory limit"
            )
        if (
            budget.workload_timeout_sec is None
            and budget.deadline_scope != "no_time_budget"
        ):
            raise TrustedWorkloadWorkerError(
                "managed worker requires a workload timeout or explicit "
                "no_time_budget"
            )
        if task_limit != 4096:
            raise TrustedWorkloadWorkerError(
                "the trusted worker task safety ceiling is fixed at 4096"
            )
        self._task_limit = task_limit
        self.limits = NativeResourceLimits(
            memory_limit_bytes=budget.rss_limit_bytes,
            wall_time_limit_sec=budget.workload_timeout_sec,
            action_time_limit_sec=budget.action_timeout_sec,
            process_limit=task_limit,
            poll_interval_sec=poll_interval_sec,
            workload_time_scope=budget.deadline_scope,
        )
        self.formal_resources = formal_resources
        self.cgroup_parent = cgroup_parent
        self.cgroup_scope_mode = cgroup_scope_mode
        self.resource_launcher_path = resource_launcher_path
        self.expected_resource_launcher_sha256 = expected_resource_launcher_sha256
        self.startup_timeout_sec = _positive_float_or_none(
            startup_timeout_sec, label="startup_timeout_sec"
        )
        if self.startup_timeout_sec is None:
            raise TrustedWorkloadWorkerError("startup timeout must be explicit")
        if formal_resources and cgroup_parent is None:
            raise TrustedWorkloadWorkerError(
                "formal worker resources require a delegated cgroup parent"
            )
        if formal_resources and (
            resource_launcher_path is None
            or expected_resource_launcher_sha256 is None
        ):
            raise TrustedWorkloadWorkerError(
                "formal worker resources require a hash-bound pre-exec launcher"
            )
        if (resource_launcher_path is None) != (
            expected_resource_launcher_sha256 is None
        ):
            raise TrustedWorkloadWorkerError(
                "resource launcher path and expected hash must be supplied together"
            )
        if _worker_command_override is not None and formal_resources:
            raise TrustedWorkloadWorkerError(
                "formal execution forbids a custom worker command"
            )

        self._closed = False
        self._request_id = 1
        self._transcript: list[dict[str, Any]] = []
        self._inflight_request: dict[str, Any] | None = None
        self._logical_action_elapsed_sec = 0.0
        self._logical_action_timeout_sec = self.descriptor.budget.action_timeout_sec
        self._logical_action_waiting = False
        self._pending_action_violation: NativeResourceViolation | None = None
        self._last_public_card: dict[str, Any] | None = None
        self._last_public_event: dict[str, Any] | None = None
        self._last_public_result: dict[str, Any] | None = None
        self._last_audit_anchor: dict[str, Any] | None = None
        self._launcher_sha256: str | None = None
        self._final_audit: dict[str, Any] | None = None
        self._failure_audit: dict[str, Any] | None = None
        backend_kinds = tuple(
            str(item["kind"]) for item in self.bootstrap["backends"]
        )
        self._source_manifest = _critical_source_manifest(backend_kinds)
        self._source_manifest_sha256 = canonical_sha256(self._source_manifest)
        self._worker_source_sha256 = self._source_manifest[
            "trusted_workload_worker.py"
        ]
        self._python_executable_sha256 = _running_python_sha256()
        self._python_version = sys.version
        self._stderr = tempfile.TemporaryFile(mode="w+b")
        self._slurm_step_temporary: tempfile.TemporaryDirectory[str] | None = None
        self._slurm_step_paths: dict[str, Path] = {}
        if cgroup_scope_mode == "slurm_step_external":
            receipt_root_raw = os.environ.get(
                "ATSOLVER_SLURM_STEP_RECEIPT_ROOT"
            )
            if not receipt_root_raw:
                raise TrustedWorkloadWorkerError(
                    "slurm_step_external requires a shared receipt root"
                )
            receipt_root = Path(receipt_root_raw)
            if not receipt_root.is_absolute():
                raise TrustedWorkloadWorkerError(
                    "Slurm-step receipt root must be absolute"
                )
            try:
                receipt_root = receipt_root.resolve(strict=True)
                receipt_info = receipt_root.stat()
            except OSError as exc:
                raise TrustedWorkloadWorkerError(
                    "Slurm-step receipt root is unavailable"
                ) from exc
            if not receipt_root.is_dir() or receipt_info.st_mode & 0o077:
                raise TrustedWorkloadWorkerError(
                    "Slurm-step receipt root must be a private directory"
                )
            self._slurm_step_temporary = tempfile.TemporaryDirectory(
                prefix="atsolver-slurm-step-",
                dir=receipt_root,
            )
            temporary_root = Path(self._slurm_step_temporary.name)
            temporary_root.chmod(0o700)
            self._slurm_step_paths = {
                "startup_receipt": temporary_root / "startup.receipt",
                "final_receipt": temporary_root / "final.receipt",
                "attach_gate": temporary_root / "attach.fifo",
                "command_fifo": temporary_root / "command.fifo",
                "event_fifo": temporary_root / "event.fifo",
                "start_gate_fifo": temporary_root / "start.fifo",
            }
            for name in (
                "attach_gate",
                "command_fifo",
                "event_fifo",
                "start_gate_fifo",
            ):
                os.mkfifo(self._slurm_step_paths[name], 0o600)
        self._guard = NativeResourceGuard(
            self.limits,
            formal=formal_resources,
            cgroup_parent=cgroup_parent,
            cgroup_scope_mode=cgroup_scope_mode,
            slurm_step_startup_receipt=self._slurm_step_paths.get(
                "startup_receipt"
            ),
            slurm_step_final_receipt=self._slurm_step_paths.get("final_receipt"),
            slurm_step_attach_gate=self._slurm_step_paths.get("attach_gate"),
            slurm_step_startup_timeout_sec=self.startup_timeout_sec,
        )
        self._process: subprocess.Popen[Any] | None = None
        self._watchdog: NativeResourceWatchdog | None = None
        self._command_fd = -1
        self._event_fd = -1
        self._launch(
            environment=environment,
            worker_command_override=_worker_command_override,
        )

    @property
    def pid(self) -> int:
        if self._process is None:
            raise TrustedWorkloadWorkerError("worker process is unavailable")
        return int(self._guard.attached_pid or self._process.pid)

    @property
    def resource_snapshot(self) -> NativeResourceSnapshot | None:
        return self._guard.last_snapshot

    @property
    def public_initial_card(self) -> dict[str, Any]:
        if self._last_public_card is None:
            raise TrustedWorkloadWorkerError("worker has no initial public card")
        return json.loads(canonical_json(self._last_public_card))

    @property
    def final_audit(self) -> dict[str, Any]:
        """Private audit envelope including the post-exit cgroup peak."""

        if self._final_audit is None:
            raise TrustedWorkloadWorkerError(
                "final audit is available only after a clean close"
            )
        return json.loads(canonical_json(self._final_audit))

    @property
    def failure_audit(self) -> dict[str, Any]:
        """Private controller evidence retained after a fail-closed outcome."""

        if self._failure_audit is None:
            raise TrustedWorkloadWorkerError("there is no worker failure audit")
        return json.loads(canonical_json(self._failure_audit))

    def _launch(
        self,
        *,
        environment: Mapping[str, str] | None,
        worker_command_override: Sequence[str] | None,
    ) -> None:
        command_read = command_write = event_read = event_write = -1
        gate_read = gate_write = launch_read = launch_write = -1
        launcher_fd = -1
        python_fd = -1
        try:
            self._guard.prepare()
            slurm_step = self.cgroup_scope_mode == "slurm_step_external"
            if slurm_step:
                command_write = os.open(
                    self._slurm_step_paths["command_fifo"],
                    os.O_RDWR | getattr(os, "O_CLOEXEC", 0),
                )
                event_read = os.open(
                    self._slurm_step_paths["event_fifo"],
                    os.O_RDWR | getattr(os, "O_CLOEXEC", 0),
                )
                gate_write = os.open(
                    self._slurm_step_paths["start_gate_fifo"],
                    os.O_RDWR | getattr(os, "O_CLOEXEC", 0),
                )
                inherited: list[int] = []
                worker_command_fd = 100
                worker_event_fd = 101
                worker_gate_fd = 102
            else:
                command_read, command_write = os.pipe()
                event_read, event_write = os.pipe()
                gate_read, gate_write = os.pipe()
                inherited = [command_read, event_write, gate_read]
                worker_command_fd = command_read
                worker_event_fd = event_write
                worker_gate_fd = gate_read
            if worker_command_override is not None:
                target_prefix = list(worker_command_override)
            else:
                python_path = Path(sys.executable).resolve(strict=True)
                python_fd = os.open(
                    python_path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
                )
                python_info = os.fstat(python_fd)
                if not stat.S_ISREG(python_info.st_mode) or not os.access(
                    python_path, os.X_OK
                ):
                    raise TrustedWorkloadWorkerError(
                        "Python interpreter must be a regular executable"
                    )
                if _sha256_fd(python_fd) != self._python_executable_sha256:
                    raise TrustedWorkloadWorkerError(
                        "Python interpreter identity changed before launch"
                    )
                if slurm_step:
                    target_prefix = [
                        str(python_path),
                        "-m",
                        "agentic_linear_solver.trusted_workload_worker",
                        "--worker",
                    ]
                else:
                    inherited.append(python_fd)
                    target_prefix = [
                        exec_path_for_descriptor(python_fd),
                        "-m",
                        "agentic_linear_solver.trusted_workload_worker",
                        "--worker",
                    ]
            target_command = [
                *target_prefix,
                "--command-fd",
                str(worker_command_fd),
                "--event-fd",
                str(worker_event_fd),
                "--start-gate-fd",
                str(worker_gate_fd),
            ]
            if not target_command or any(
                type(item) is not str or not item for item in target_command
            ):
                raise TrustedWorkloadWorkerError("worker command is invalid")
            if self.resource_launcher_path is not None:
                launcher_path = self.resource_launcher_path
                launcher_fd = os.open(
                    launcher_path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
                )
                launcher_info = os.fstat(launcher_fd)
                if not stat.S_ISREG(launcher_info.st_mode) or not os.access(
                    launcher_path, os.X_OK
                ):
                    raise TrustedWorkloadWorkerError(
                        "resource launcher must be a regular executable"
                    )
                actual_sha = _sha256_fd(launcher_fd)
                if actual_sha != self.expected_resource_launcher_sha256:
                    raise TrustedWorkloadWorkerError("resource launcher hash mismatch")
                self._launcher_sha256 = actual_sha
                if slurm_step:
                    memory_bytes = self.limits.memory_limit_bytes
                    memory_mib, remainder = divmod(memory_bytes, 1024**2)
                    if remainder or memory_mib < 1:
                        raise TrustedWorkloadWorkerError(
                            "Slurm-step memory limit must be a positive whole MiB"
                        )
                    srun = os.environ.get("ATSOLVER_SLURM_STEP_SRUN", "srun")
                    command = [
                        srun,
                        "--exclusive",
                        "--ntasks=1",
                        "--nodes=1",
                        "--cpus-per-task=1",
                        f"--mem={memory_mib}M",
                        "--oom-kill-step=0",
                        "--kill-on-bad-exit=1",
                        "--wait=0",
                        str(launcher_path),
                        "--slurm-step-supervise",
                        "--startup-receipt",
                        str(self._slurm_step_paths["startup_receipt"]),
                        "--final-receipt",
                        str(self._slurm_step_paths["final_receipt"]),
                        "--attach-gate",
                        str(self._slurm_step_paths["attach_gate"]),
                        "--command-fifo",
                        str(self._slurm_step_paths["command_fifo"]),
                        "--event-fifo",
                        str(self._slurm_step_paths["event_fifo"]),
                        "--start-gate-fifo",
                        str(self._slurm_step_paths["start_gate_fifo"]),
                        "--",
                        *target_command,
                    ]
                else:
                    launch_read, launch_write = os.pipe()
                    inherited.extend((launcher_fd, launch_read))
                    command = [
                        exec_path_for_descriptor(launcher_fd),
                        "--launch-gate-fd",
                        str(launch_read),
                        "--",
                        *target_command,
                    ]
            else:
                command = target_command
            child_environment = os.environ.copy()
            if environment is not None:
                child_environment.update(dict(environment))
            if worker_command_override is None:
                trusted_import_root = str(Path(__file__).resolve().parents[1])
                inherited_python_path = child_environment.get("PYTHONPATH")
                import_roots = [trusted_import_root]
                import_roots.extend(
                    entry
                    for entry in sys.path
                    if type(entry) is str and entry and Path(entry).is_absolute()
                )
                if inherited_python_path:
                    import_roots.extend(inherited_python_path.split(os.pathsep))
                child_environment["PYTHONPATH"] = os.pathsep.join(
                    dict.fromkeys(import_roots)
                )
            self._process = subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=self._stderr,
                pass_fds=tuple(inherited),
                env=child_environment,
                start_new_session=True,
            )
            for descriptor in (
                command_read,
                event_write,
                gate_read,
                launch_read,
                launcher_fd,
                python_fd,
            ):
                if descriptor >= 0:
                    os.close(descriptor)
            command_read = event_write = gate_read = launch_read = launcher_fd = -1
            python_fd = -1
            self._command_fd = command_write
            self._event_fd = event_read
            command_write = event_read = -1
            self._guard.attach(self._process)
            baseline = self._guard.sample()
            violation = self._guard.violation(baseline)
            if violation is not None:
                self._guard.terminate(self._process)
                raise TrustedWorkloadResourceError(
                    f"resource limit failed before worker exec: {violation.kind}"
                )
            self._watchdog = NativeResourceWatchdog(self._guard, self._process)
            self._watchdog.start()
            if launch_write >= 0:
                _write_all(launch_write, b"L")
                os.close(launch_write)
                launch_write = -1
            _write_all(gate_write, b"G")
            os.close(gate_write)
            gate_write = -1
            ready = self._rpc_raw(
                "bootstrap",
                self.bootstrap,
                timeout_sec=self.startup_timeout_sec,
            )
            ready_raw = _exact_mapping(
                ready,
                keys=frozenset(
                    {
                        "schema_version",
                        "worker_pid",
                        "descriptor_sha256",
                        "public_card",
                        "source_manifest_sha256",
                        "python_executable_sha256",
                        "python_version",
                    }
                ),
                label="worker ready result",
            )
            if (
                ready_raw["schema_version"] != TRUSTED_WORKER_READY_SCHEMA
                or ready_raw["worker_pid"] != self.pid
                or ready_raw["descriptor_sha256"]
                != self.descriptor.descriptor_sha256
                or ready_raw["source_manifest_sha256"]
                != self._source_manifest_sha256
                or ready_raw["python_executable_sha256"]
                != self._python_executable_sha256
                or ready_raw["python_version"] != self._python_version
            ):
                raise TrustedWorkloadProtocolError("worker ready identity is invalid")
            self._last_public_card = _exact_mapping(
                ready_raw["public_card"], keys=None, label="initial public card"
            )
            self._sync_resource_evidence()
            # The ready card necessarily predates the controller-owned first
            # memory sample.  Fetch it again so the very first agent decision
            # sees current/peak usage and can compute remaining headroom.
            refreshed_card = self._rpc_raw(
                "public_card",
                {},
                timeout_sec=min(
                    10.0, self._rpc_timeout(action_segment=False)
                ),
            )
            self._last_public_card = _exact_mapping(
                refreshed_card,
                keys=None,
                label="resource-initialized public card",
            )
        except Exception:
            self._abort()
            raise
        finally:
            for descriptor in (
                command_read,
                command_write,
                event_read,
                event_write,
                gate_read,
                gate_write,
                launch_read,
                launch_write,
                launcher_fd,
                python_fd,
            ):
                if descriptor >= 0:
                    try:
                        os.close(descriptor)
                    except OSError:
                        pass

    def _stderr_tail(self) -> str:
        try:
            self._stderr.flush()
            self._stderr.seek(0, os.SEEK_END)
            size = self._stderr.tell()
            self._stderr.seek(max(0, size - 4096))
            return self._stderr.read().decode("utf-8", errors="replace")
        except OSError:
            return ""

    def _raise_process_failure(self, cause: BaseException) -> None:
        watchdog = self._watchdog
        process = self._process
        if process is not None and process.poll() is None:
            try:
                process.wait(timeout=0.1)
            except subprocess.TimeoutExpired:
                pass
        stop_error: NativeResourceGuardError | None = None
        if watchdog is not None:
            try:
                watchdog.stop()
            except NativeResourceGuardError as exc:
                stop_error = exc
        final_snapshot = self._guard.last_snapshot
        direct_violation = None
        final_sample_error: NativeResourceGuardError | None = None
        if self.formal_resources:
            try:
                final_snapshot = self._guard.sample(
                    after_attached_process_exit=bool(
                        process is not None and process.poll() is not None
                    )
                )
                direct_violation = self._guard.violation(final_snapshot)
            except NativeResourceGuardError as exc:
                final_sample_error = exc
        watchdog_violation = None if watchdog is None else watchdog.violation
        violation = direct_violation or watchdog_violation
        watchdog_error = None if watchdog is None else watchdog.monitor_error
        monitor_error = final_sample_error or watchdog_error or stop_error
        if violation is not None:
            error: TrustedWorkloadWorkerError = TrustedWorkloadResourceError(
                f"trusted workload limit exceeded: {violation.kind}; "
                f"observed={violation.observed}; limit={violation.limit}"
            )
        elif monitor_error is not None:
            launcher_stderr = self._stderr_tail().strip()
            stderr_suffix = (
                f"; launcher stderr: {launcher_stderr}" if launcher_stderr else ""
            )
            error = TrustedWorkloadResourceError(
                f"trusted workload monitor failed: {monitor_error}{stderr_suffix}"
            )
        else:
            returncode = None if self._process is None else self._process.poll()
            error = TrustedWorkloadProtocolError(
                f"trusted worker protocol/process failed (returncode={returncode}): "
                f"{self._stderr_tail()}"
            )
        self._record_failure_audit(
            type(error).__name__,
            str(error),
            snapshot_override=final_snapshot,
            violation_override=violation,
            monitor_error_override=monitor_error,
            resource_snapshot_after_worker_exit=bool(
                self.formal_resources
                and process is not None
                and process.poll() is not None
            ),
        )
        self._abort()
        raise error from cause

    def _record_failure_audit(
        self,
        kind: str,
        message: str,
        *,
        snapshot_override: NativeResourceSnapshot | None | object = _UNSET,
        violation_override: Any = _UNSET,
        monitor_error_override: Any = _UNSET,
        resource_snapshot_after_worker_exit: bool = False,
    ) -> None:
        snapshot = (
            self._guard.last_snapshot
            if snapshot_override is _UNSET
            else snapshot_override
        )
        watchdog = self._watchdog
        violation_value = (
            None if watchdog is None else watchdog.violation
        ) if violation_override is _UNSET else violation_override
        monitor_error_value = (
            None if watchdog is None else watchdog.monitor_error
        ) if monitor_error_override is _UNSET else monitor_error_override
        violation = (
            None
            if violation_value is None
            else violation_value.to_dict()
        )
        monitor_error = (
            None if monitor_error_value is None else str(monitor_error_value)
        )
        self._failure_audit = {
            "schema_version": TRUSTED_WORKER_FAILURE_AUDIT_SCHEMA,
            "failure": {"kind": kind, "message": message[:4096]},
            "controller": {
                "worker_pid": (
                    None if self._process is None else self.pid
                ),
                "bootstrap_sha256": canonical_sha256(self.bootstrap),
                "source_manifest_sha256": self._source_manifest_sha256,
                "python_executable_sha256": self._python_executable_sha256,
                "resource_launcher_sha256": self._launcher_sha256,
                "resource_scope": "trusted_workload_tree",
                "task_safety_ceiling": self._task_limit,
                "effective_action_timeout_sec": getattr(
                    self, "_logical_action_timeout_sec", None
                ),
                "resource_snapshot": (
                    None if snapshot is None else snapshot.to_dict()
                ),
                "resource_snapshot_timing": (
                    "post_worker_exit"
                    if resource_snapshot_after_worker_exit
                    else "last_observable"
                ),
                "violation": violation,
                "monitor_error": monitor_error,
                "inflight_request": self._inflight_request,
                "transcript": json.loads(canonical_json(self._transcript)),
            },
            "last_worker_audit_anchor": self._last_audit_anchor,
            "last_public_event": self._last_public_event,
            "last_public_result": self._last_public_result,
        }

    def _rpc_raw(
        self,
        operation: str,
        payload: Mapping[str, Any],
        *,
        timeout_sec: float | None,
    ) -> Any:
        if self._closed or self._process is None:
            raise TrustedWorkloadWorkerError("trusted worker is closed")
        if operation not in _OPERATIONS:
            raise TrustedWorkloadWorkerError("trusted worker operation is unsupported")
        request_id = self._request_id
        request = {
            "schema_version": TRUSTED_WORKER_REQUEST_SCHEMA,
            "request_id": request_id,
            "operation": operation,
            "payload": dict(payload),
        }
        request_sha = canonical_sha256(request)
        self._inflight_request = {
            "request_id": request_id,
            "operation": operation,
            "request_sha256": request_sha,
        }
        started = time.monotonic()
        try:
            _write_frame(self._command_fd, request)
            response = (
                _read_frame(self._event_fd)
                if timeout_sec is None
                else _read_frame_until(
                    self._event_fd,
                    deadline=started + max(0.001, timeout_sec),
                )
            )
            result = _parse_response(response, expected_id=request_id)
        except TrustedWorkloadRemoteError:
            self._transcript.append(
                {
                    "request_id": request_id,
                    "operation": operation,
                    "request_sha256": request_sha,
                    "response_sha256": canonical_sha256(response),
                    "controller_round_trip_sec": time.monotonic() - started,
                    "remote_ok": False,
                }
            )
            self._inflight_request = None
            self._request_id += 1
            raise
        except (OSError, EOFError, TimeoutError, TrustedWorkloadProtocolError) as exc:
            self._raise_process_failure(exc)
        self._request_id += 1
        self._transcript.append(
            {
                "request_id": request_id,
                "operation": operation,
                "request_sha256": request_sha,
                "response_sha256": canonical_sha256(response),
                "controller_round_trip_sec": time.monotonic() - started,
                "remote_ok": True,
            }
        )
        self._inflight_request = None
        return result

    def _rpc_timeout(self, *, action_segment: bool) -> float | None:
        action_limit = getattr(
            self, "_logical_action_timeout_sec", self.descriptor.budget.action_timeout_sec
        )
        if action_segment and action_limit is not None:
            remaining = (
                action_limit
                - self._logical_action_elapsed_sec
            )
            return max(0.001, remaining + 2.0)
        remaining_workload = self.descriptor.budget.workload_timeout_sec
        if remaining_workload is None:
            if action_segment:
                # With an explicit no-time-budget contract, a numerical action
                # has no controller-side read deadline.  The resource watchdog
                # remains active and continues enforcing memory and task limits.
                return None
            # Control-plane operations are expected to be immediate.  Keep a
            # separate infrastructure deadline so a broken worker protocol can
            # be diagnosed without turning it into a numerical timeout result.
            return self.startup_timeout_sec
        return max(1.0, remaining_workload + 2.0)

    def _run_action_segment(
        self, operation: str, payload: Mapping[str, Any], *, new_action: bool,
        timeout_sec: float | None = None,
    ) -> Any:
        if timeout_sec is not None and (
            isinstance(timeout_sec, bool)
            or not isinstance(timeout_sec, (int, float))
            or not math.isfinite(timeout_sec)
            or timeout_sec < 0
        ):
            raise TrustedWorkloadWorkerError("invalid controller action timeout")
        if new_action:
            self._logical_action_elapsed_sec = 0.0
            self._logical_action_waiting = False
            limits = [value for value in (
                self.descriptor.budget.action_timeout_sec, timeout_sec
            ) if value is not None]
            self._logical_action_timeout_sec = min(limits) if limits else None
        action_limit = getattr(
            self, "_logical_action_timeout_sec", self.descriptor.budget.action_timeout_sec
        )
        remaining: float | None = None
        if action_limit is not None:
            remaining = max(0.0, action_limit - self._logical_action_elapsed_sec)
            if remaining == 0.0:
                # The outer ledger can exhaust its budget between proposals.
                # Do not dispatch any additional numerical work in that case.
                self._pending_action_violation = NativeResourceViolation(
                    "action_timeout", self._logical_action_elapsed_sec, action_limit
                )
                self._enforce_pending_action_violation()
        started = time.monotonic()
        action_begun = False
        try:
            if self._watchdog is None:
                raise TrustedWorkloadProtocolError(
                    "trusted resource watchdog is unavailable during an action"
                )
            self._watchdog.begin_action(timeout_sec=remaining)
            action_begun = True
            result = self._rpc_raw(
                operation, payload, timeout_sec=self._rpc_timeout(action_segment=True)
            )
        finally:
            elapsed = time.monotonic() - started
            self._logical_action_elapsed_sec += max(0.0, elapsed)
            try:
                if action_begun and self._watchdog is not None:
                    self._watchdog.end_action()
            except NativeResourceGuardError as exc:
                raise TrustedWorkloadResourceError(
                    f"cannot close trusted action boundary: {exc}"
                ) from exc
        if (
            action_limit is not None
            and self._logical_action_elapsed_sec > action_limit
        ):
            # The child may finish between watchdog polls.  Persist the exact
            # controller-observed action duration before clearing the guard's
            # active clock, then enforce it after the completed public event
            # has been retained for the failure audit.
            self._pending_action_violation = NativeResourceViolation(
                "action_timeout",
                self._logical_action_elapsed_sec,
                action_limit,
            )
        if isinstance(result, Mapping):
            phase = result.get("phase")
            self._logical_action_waiting = phase == "waiting_for_rhs"
            if not self._logical_action_waiting:
                self._logical_action_elapsed_sec = 0.0
        return result

    def _enforce_pending_action_violation(self) -> None:
        violation = self._pending_action_violation
        if violation is None:
            return
        self._pending_action_violation = None
        snapshot: NativeResourceSnapshot | None = self._guard.last_snapshot
        monitor_error: NativeResourceGuardError | None = None
        try:
            snapshot = self._guard.sample()
        except NativeResourceGuardError as exc:
            monitor_error = exc
        if self._process is not None and self._process.poll() is None:
            self._guard.terminate(self._process)
        error = TrustedWorkloadResourceError(
            "trusted workload limit exceeded: action_timeout"
        )
        self._record_failure_audit(
            type(error).__name__,
            str(error),
            snapshot_override=snapshot,
            violation_override=violation,
            monitor_error_override=monitor_error,
        )
        self._abort()
        raise error

    def _sync_resource_evidence(self) -> None:
        if self._closed or self._process is None or self._process.poll() is not None:
            return
        try:
            snapshot = self._guard.sample()
            violation = self._guard.violation(snapshot)
            if violation is not None:
                self._guard.terminate(self._process)
                error = TrustedWorkloadResourceError(
                    f"trusted workload limit exceeded: {violation.kind}"
                )
                self._record_failure_audit(
                    type(error).__name__,
                    str(error),
                    snapshot_override=snapshot,
                    violation_override=violation,
                )
                self._abort()
                raise error
            formal = bool(
                snapshot.formal
                and self._launcher_sha256 is not None
                and self._launcher_sha256
                == self.expected_resource_launcher_sha256
            )
            method = (
                "outer_preexec_" + snapshot.measurement_source
                if self._launcher_sha256 is not None
                else "outer_" + snapshot.measurement_source
            )
            self._rpc_raw(
                "record_resource_evidence",
                {
                    "current_bytes": snapshot.current_memory_bytes,
                    "peak_bytes": snapshot.peak_memory_bytes,
                    "task_count": snapshot.process_count,
                    "elapsed_wall_sec": snapshot.elapsed_wall_sec,
                    "workload_accounted_sec": snapshot.workload_accounted_sec,
                    "scope": "trusted_workload_tree",
                    "formal": formal,
                    "method": method,
                    "metric_kind": (
                        "cgroup_v2_memory_peak_charge"
                        if snapshot.formal
                        else DEVELOPMENT_RSS_POLLING_METRIC
                    ),
                },
                timeout_sec=min(10.0, self._rpc_timeout(action_segment=False)),
            )
            self._last_audit_anchor = _exact_mapping(
                self._rpc_raw(
                    "audit_anchor",
                    {},
                    timeout_sec=min(10.0, self._rpc_timeout(action_segment=False)),
                ),
                keys=None,
                label="worker audit anchor",
            )
        except NativeResourceGuardError as exc:
            error = TrustedWorkloadResourceError(
                f"cannot sample trusted workload tree: {exc}"
            )
            self._record_failure_audit(
                type(error).__name__,
                str(error),
                monitor_error_override=exc,
            )
            self._abort()
            raise error from exc
        except (TrustedWorkloadRemoteError, TrustedWorkloadProtocolError) as exc:
            # These RPCs are generated only by the trusted controller.  A
            # rejection or malformed audit anchor therefore indicates a
            # contract/worker integrity failure, not an agent mistake that may
            # be retried inside the same workload.
            if self._closed:
                raise
            error = TrustedWorkloadProtocolError(
                f"trusted resource evidence synchronization failed: {exc}"
            )
            self._record_failure_audit(type(error).__name__, str(error))
            self._abort()
            raise error from exc

    def public_card(self) -> dict[str, Any]:
        result = self._rpc_raw(
            "public_card", {}, timeout_sec=self._rpc_timeout(action_segment=False)
        )
        self._last_public_card = _exact_mapping(
            result, keys=None, label="public card"
        )
        return json.loads(canonical_json(self._last_public_card))

    def submit_action(
        self, action: Any, *, timeout_sec: float | None = None
    ) -> dict[str, Any]:
        encoded = canonical_json(action).encode("ascii")
        if len(encoded) > _MAX_UNTRUSTED_ACTION_BYTES:
            raise TrustedWorkloadWorkerError("action exceeds the trusted input limit")
        result = self._run_action_segment(
            "submit_action", {"action": action}, new_action=True,
            timeout_sec=timeout_sec,
        )
        event = _exact_mapping(result, keys=None, label="public action event")
        self._last_public_event = json.loads(canonical_json(event))
        # Preserve the completed public event before sampling.  If the sample
        # discovers a limit violation and must kill the worker immediately,
        # the controller-owned failure audit still retains the last completed
        # numerical outcome.
        self._enforce_pending_action_violation()
        self._sync_resource_evidence()
        return event

    def release_rhs(self, count: int = 1) -> dict[str, Any]:
        if self._logical_action_waiting:
            result = self._run_action_segment(
                "release_rhs", {"count": count}, new_action=False
            )
        else:
            result = self._rpc_raw(
                "release_rhs",
                {"count": count},
                timeout_sec=self._rpc_timeout(action_segment=False),
            )
        event = _exact_mapping(result, keys=None, label="public release event")
        self._last_public_event = json.loads(canonical_json(event))
        self._enforce_pending_action_violation()
        self._sync_resource_evidence()
        return event

    def end_of_stream(self) -> dict[str, Any]:
        if self._logical_action_waiting:
            result = self._run_action_segment(
                "end_of_stream", {}, new_action=False
            )
        else:
            result = self._rpc_raw(
                "end_of_stream", {}, timeout_sec=self._rpc_timeout(action_segment=False)
            )
        event = _exact_mapping(result, keys=None, label="public end-of-stream event")
        self._last_public_event = json.loads(canonical_json(event))
        self._enforce_pending_action_violation()
        self._sync_resource_evidence()
        return event

    def result(self) -> dict[str, Any]:
        self._sync_resource_evidence()
        result = self._rpc_raw(
            "result", {}, timeout_sec=self._rpc_timeout(action_segment=False)
        )
        public_result = _exact_mapping(
            result, keys=None, label="public workload result"
        )
        self._last_public_result = json.loads(canonical_json(public_result))
        return public_result

    def audit(self) -> dict[str, Any]:
        self._sync_resource_evidence()
        worker_audit = self._rpc_raw(
            "audit", {}, timeout_sec=self._rpc_timeout(action_segment=False)
        )
        snapshot = self._guard.sample()
        return self._audit_envelope(
            worker_audit=worker_audit,
            snapshot=snapshot,
            final_after_worker_exit=False,
            resource_snapshot_after_worker_exit=False,
        )

    def export_verified_solution_bundle(self) -> dict[str, Any]:
        """Export private verified vectors without adding them to public evidence."""

        result = self._rpc_raw(
            "export_verified_solution_bundle",
            {},
            timeout_sec=self._rpc_timeout(action_segment=False),
        )
        return _exact_mapping(
            result, keys=None, label="private verified solution bundle"
        )

    def advance_q_position(
        self,
        bootstrap: Mapping[str, Any],
        *,
        target_sequence_position: int,
        recycle_dimension: int = 0,
        timeout_sec: float | None = None,
    ) -> dict[str, Any]:
        """Advance one live worker to the next compatible Q matrix.

        The next bootstrap is validated by both controller and worker.  It is
        used only to bind the new public descriptor and canonical matrix/RHS
        files; the already-running native process, setup object, accepted
        solution, and (when requested) verified Krylov basis stay private.
        """

        validated = validate_bootstrap(bootstrap)
        if (
            isinstance(target_sequence_position, bool)
            or not isinstance(target_sequence_position, int)
            or target_sequence_position < 1
        ):
            raise TrustedWorkloadWorkerError(
                "target_sequence_position must be a positive integer"
            )
        if (
            isinstance(recycle_dimension, bool)
            or not isinstance(recycle_dimension, int)
            or recycle_dimension < 0
        ):
            raise TrustedWorkloadWorkerError(
                "recycle_dimension must be a nonnegative integer"
            )
        payload = {
            "bootstrap": validated,
            "target_sequence_position": target_sequence_position,
            "recycle_dimension": recycle_dimension,
        }
        if timeout_sec is None:
            result = self._rpc_raw(
                "advance_q_position", payload,
                timeout_sec=self._rpc_timeout(action_segment=False),
            )
        else:
            # Retained-Q setup/recycling is numerical work too. The private
            # controller allowance must reach the same hard watchdog as solve.
            result = self._run_action_segment(
                "advance_q_position", payload, new_action=True,
                timeout_sec=timeout_sec,
            )
        event = _exact_mapping(result, keys=None, label="public Q advance event")
        self.bootstrap = validated
        self.descriptor = _descriptor_from_metadata(validated["descriptor"])
        self._last_public_event = json.loads(canonical_json(event))
        self._last_public_card = _exact_mapping(
            event.get("public_card"), keys=None, label="advanced public card"
        )
        self._enforce_pending_action_violation()
        self._sync_resource_evidence()
        return event

    def _audit_envelope(
        self,
        *,
        worker_audit: Any,
        snapshot: NativeResourceSnapshot,
        final_after_worker_exit: bool,
        resource_snapshot_after_worker_exit: bool,
    ) -> dict[str, Any]:
        return {
            "schema_version": TRUSTED_WORKER_CONTROLLER_AUDIT_SCHEMA,
            "worker": worker_audit,
            "controller": {
                "worker_pid": self.pid,
                "bootstrap_sha256": canonical_sha256(self.bootstrap),
                "worker_source_sha256": self._worker_source_sha256,
                "source_manifest_sha256": self._source_manifest_sha256,
                "source_manifest": dict(self._source_manifest),
                "resource_launcher_sha256": self._launcher_sha256,
                "python_executable_sha256": self._python_executable_sha256,
                "python_version": self._python_version,
                "resource_snapshot": snapshot.to_dict(),
                "resource_snapshot_timing": (
                    "post_worker_exit"
                    if resource_snapshot_after_worker_exit
                    else "last_observable_before_worker_exit"
                    if final_after_worker_exit
                    else "live"
                ),
                "resource_scope": "trusted_workload_tree",
                "task_safety_ceiling": self._task_limit,
                "task_limit_role": "nonexperimental_runaway_safety_ceiling",
                "effective_action_timeout_sec": getattr(
                    self, "_logical_action_timeout_sec", None
                ),
                "final_after_worker_exit": final_after_worker_exit,
                "transcript": json.loads(canonical_json(self._transcript)),
            },
        }

    def close(self) -> dict[str, Any] | None:
        if self._closed:
            return None
        result: dict[str, Any] | None = None
        try:
            self._sync_resource_evidence()
            raw = self._rpc_raw(
                "close", {}, timeout_sec=self._rpc_timeout(action_segment=False)
            )
            close_result = _exact_mapping(
                raw,
                keys=frozenset({"public_event", "final_worker_audit"}),
                label="worker close result",
            )
            result = _exact_mapping(
                close_result["public_event"],
                keys=None,
                label="public close event",
            )
            if self._process is not None:
                self._process.wait(timeout=10.0)
            if self._watchdog is not None:
                self._watchdog.stop()
            if self.formal_resources:
                final_snapshot = self._guard.sample(
                    after_attached_process_exit=True
                )
                resource_snapshot_after_worker_exit = True
                if final_snapshot.process_count != 0:
                    residual = NativeResourceViolation(
                        "residual_worker_tasks",
                        final_snapshot.process_count,
                        0,
                    )
                    if self._process is not None:
                        self._guard.terminate(self._process)
                    error = TrustedWorkloadResourceError(
                        "trusted workload left residual tasks after worker exit"
                    )
                    self._record_failure_audit(
                        type(error).__name__,
                        str(error),
                        snapshot_override=final_snapshot,
                        violation_override=residual,
                        resource_snapshot_after_worker_exit=True,
                    )
                    raise error
            else:
                resource_snapshot_after_worker_exit = False
                if self._worker_process_group_exists():
                    final_snapshot = self._guard.last_snapshot
                    residual = NativeResourceViolation(
                        "residual_worker_process_group",
                        1,
                        0,
                    )
                    if self._process is not None:
                        self._guard.terminate(self._process)
                    error = TrustedWorkloadResourceError(
                        "trusted workload left a residual process group after worker exit"
                    )
                    self._record_failure_audit(
                        type(error).__name__,
                        str(error),
                        snapshot_override=final_snapshot,
                        violation_override=residual,
                        resource_snapshot_after_worker_exit=False,
                    )
                    raise error
                final_snapshot = self._guard.last_snapshot
                if final_snapshot is None:
                    raise TrustedWorkloadResourceError(
                        "trusted worker has no final resource snapshot"
                    )
            final_violation = self._guard.violation(final_snapshot)
            if final_violation is not None:
                error = TrustedWorkloadResourceError(
                    "final trusted workload resource violation: "
                    f"{final_violation.kind}"
                )
                self._record_failure_audit(
                    type(error).__name__,
                    str(error),
                    snapshot_override=final_snapshot,
                    violation_override=final_violation,
                    resource_snapshot_after_worker_exit=(
                        resource_snapshot_after_worker_exit
                    ),
                )
                raise error
            self._final_audit = self._audit_envelope(
                worker_audit=close_result["final_worker_audit"],
                snapshot=final_snapshot,
                final_after_worker_exit=True,
                resource_snapshot_after_worker_exit=(
                    resource_snapshot_after_worker_exit
                ),
            )
        except subprocess.TimeoutExpired as exc:
            self._record_failure_audit(
                "TrustedWorkloadProtocolError", "trusted worker did not exit"
            )
            self._abort()
            raise TrustedWorkloadProtocolError("trusted worker did not exit") from exc
        except Exception:
            self._abort()
            raise
        self._closed = True
        self._cleanup_resources(strict=True)
        return result

    def _worker_process_group_exists(self) -> bool:
        process = self._process
        if process is None:
            return False
        try:
            os.killpg(process.pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        return True

    def _abort(self) -> None:
        process = self._process
        should_terminate = bool(
            process is not None
            and (
                process.poll() is None
                or self.formal_resources
                or self._worker_process_group_exists()
            )
        )
        if process is not None and should_terminate:
            try:
                self._guard.terminate(process)
            except NativeResourceGuardError:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        if self._watchdog is not None:
            try:
                self._watchdog.stop()
            except NativeResourceGuardError:
                pass
        if self._failure_audit is not None and self.formal_resources:
            try:
                final_snapshot = self._guard.sample(
                    after_attached_process_exit=bool(
                        process is not None and process.poll() is not None
                    )
                )
                final_violation = self._guard.violation(final_snapshot)
                controller = self._failure_audit["controller"]
                controller["resource_snapshot"] = final_snapshot.to_dict()
                controller["resource_snapshot_timing"] = (
                    "post_worker_exit"
                    if process is not None and process.poll() is not None
                    else "last_observable"
                )
                if final_violation is not None:
                    controller["violation"] = final_violation.to_dict()
            except NativeResourceGuardError as exc:
                self._failure_audit["controller"][
                    "post_exit_resource_sample_error"
                ] = str(exc)
        self._closed = True
        self._cleanup_resources(strict=False)

    def _cleanup_resources(self, *, strict: bool) -> None:
        errors: list[str] = []
        if self._watchdog is not None:
            try:
                self._watchdog.stop()
            except NativeResourceGuardError as exc:
                errors.append(str(exc))
            self._watchdog = None
        for name in ("_command_fd", "_event_fd"):
            descriptor = getattr(self, name, -1)
            if descriptor >= 0:
                try:
                    os.close(descriptor)
                except OSError:
                    pass
                setattr(self, name, -1)
        try:
            self._guard.close()
        except NativeResourceGuardError as exc:
            errors.append(str(exc))
        try:
            self._stderr.close()
        except OSError:
            errors.append("cannot close trusted worker stderr receipt")
        if self._slurm_step_temporary is not None:
            try:
                self._slurm_step_temporary.cleanup()
            except OSError:
                errors.append("cannot remove Slurm-step resource receipts")
            self._slurm_step_temporary = None
            self._slurm_step_paths = {}
        if strict and errors:
            error = TrustedWorkloadResourceError(
                "trusted worker cleanup failed: " + "; ".join(errors)
            )
            self._record_failure_audit(type(error).__name__, str(error))
            raise error

    def __enter__(self) -> "ManagedWorkloadWorker":
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        if exc_type is None:
            self.close()
        else:
            self._abort()


def _parse_fd(value: str) -> int:
    try:
        descriptor = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("file descriptor must be an integer") from exc
    if descriptor < 3:
        raise argparse.ArgumentTypeError("file descriptor must be at least 3")
    try:
        os.fstat(descriptor)
    except OSError as exc:
        raise argparse.ArgumentTypeError("file descriptor is not open") from exc
    return descriptor


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AutoPCG Trusted Workload Worker")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--command-fd", type=_parse_fd)
    parser.add_argument("--event-fd", type=_parse_fd)
    parser.add_argument("--start-gate-fd", type=_parse_fd)
    args = parser.parse_args(argv)
    if not args.worker or any(
        value is None
        for value in (args.command_fd, args.event_fd, args.start_gate_fd)
    ):
        parser.error("--worker and all three dedicated file descriptors are required")
    return serve_worker(
        command_fd=args.command_fd,
        event_fd=args.event_fd,
        start_gate_fd=args.start_gate_fd,
    )


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "ManagedWorkloadWorker",
    "TRUSTED_WORKER_BOOTSTRAP_SCHEMA",
    "TrustedWorkloadProtocolError",
    "TrustedWorkloadRemoteError",
    "TrustedWorkloadResourceError",
    "TrustedWorkloadWorkerError",
    "serve_worker",
    "validate_bootstrap",
]

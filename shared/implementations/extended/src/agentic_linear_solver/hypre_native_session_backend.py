"""Persistent direct-HYPRE backend for the common workload state machine.

The scalar HYPRE Krylov APIs still apply one RHS at a time.  This module keeps
the native process, assembled matrix, and active Krylov/preconditioner objects
alive across agent decisions, while setup leases remain owned by
``WorkloadSession`` rather than by the transport.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import stat
import struct
import sys
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import scipy.sparse as sp

from .hypre_native_backend import (
    AMG_COARSEN_TYPES,
    AMG_INTERP_TYPES,
    AMG_RELAX_COARSE,
    AMG_RELAX_DOWN,
    AMG_RELAX_UP,
    FSAI_ALGO_TYPES,
    HYPRE_COMMIT,
    HYPRE_NATIVE_BACKEND_VERSION,
    HYPRE_NATIVE_RESULT_SCHEMA,
    HYPRE_VERSION,
    ILU_TYPES,
    _PCG_AMG_COARSE,
    _BACKEND_STABLE_AMG_RELAX_COARSE,
    _PCG_AMG_RELAXATION_PAIRS,
    _command,
    load_matrix,
    load_rhs_matrix,
    normalize_configuration,
)
from .metrics import stable_l2_norm
from .native_resource_guard import (
    NativeResourceGuard,
    NativeResourceGuardError,
    NativeResourceLimits,
    NativeResourceWatchdog,
)
from .native_session import (
    CONFIGURATION_CONTRACT_SCHEMA,
    EXECUTION_PROFILE_SCHEMA,
    BackendCapabilities,
    BlockSolveResult,
    NativeSessionError,
    RHSResult,
    SetupBuildResult,
    VerifiedSolutionHandle,
    rhs_typed_evidence_sha256,
)
from .v3_design import canonical_array_sha256, canonical_csr_sha256
from .workload_contract import WorkloadDescriptor, canonical_sha256
from .workload_inputs import (
    WorkloadInputError,
    _PrevalidatedSharedWorkloadInputs,
)
from .exec_descriptor import exec_path_for_descriptor
from .native_resource_guard import DEVELOPMENT_RSS_POLLING_METRIC


SESSION_HELLO_SCHEMA = "autopcg-hypre-native-session-hello-v5"
SESSION_BUILD_SCHEMA = "autopcg-hypre-native-session-build-v5"
SESSION_SOLVE_SCHEMA = "autopcg-hypre-native-session-solve-v5"
SESSION_ERROR_SCHEMA = "autopcg-hypre-native-session-error-v5"
SESSION_MATRIX_ADVANCE_SCHEMA = "autopcg-hypre-native-session-matrix-advance-v5"
SESSION_MATRIX_SCHEMA = "AUTOPCGHYPMAT05"
SESSION_RHS_TRANSPORT_SCHEMA = "autopcg-hypre-rhs-frame-v5"
SESSION_PROTOCOL_VERSION = 5
SESSION_BACKEND_ID = "hypre_native_session"
MAX_JSON_BYTES = 16 * 1024 * 1024
BUILD_RECEIPT_SCHEMA = "autopcg-hypre-native-build-receipt-v3"
RESOURCE_LAUNCHER_SHA256 = (
    "4289d2a871779399bde22010eb5f37951c245db4aac73d81d49930d744ff59a9"
)

_AMG_PARAMETER_NAMES = (
    "preconditioner.amg.coarsen_type",
    "preconditioner.amg.interp_type",
    "preconditioner.amg.restriction_type",
    "preconditioner.amg.strong_threshold",
    "preconditioner.amg.trunc_factor",
    "preconditioner.amg.p_max",
    "preconditioner.amg.agg_levels",
    "preconditioner.amg.relax_down",
    "preconditioner.amg.relax_up",
    "preconditioner.amg.relax_coarse",
    "preconditioner.amg.num_sweeps",
    "preconditioner.amg.max_levels",
)
_ILU_PARAMETER_NAMES = (
    "preconditioner.ilu.type",
    "preconditioner.ilu.fill_level",
    "preconditioner.ilu.max_nnz_row",
    "preconditioner.ilu.drop_threshold",
    "preconditioner.ilu.reordering",
    "preconditioner.ilu.tri_solve",
    "preconditioner.ilu.lower_jacobi_iters",
    "preconditioner.ilu.upper_jacobi_iters",
    "preconditioner.ilu.schur_max_iter",
    "preconditioner.ilu.nsh_drop_threshold",
)
_FSAI_PARAMETER_NAMES = (
    "preconditioner.fsai.algo_type",
    "preconditioner.fsai.max_steps",
    "preconditioner.fsai.max_step_size",
    "preconditioner.fsai.max_nnz_row",
    "preconditioner.fsai.num_levels",
    "preconditioner.fsai.threshold",
    "preconditioner.fsai.kap_tolerance",
    "preconditioner.fsai.eig_max_iters",
)

_BASE_CONFIGURATION_CONTRACT = {
    "schema_version": CONFIGURATION_CONTRACT_SCHEMA,
    "parameters": {
        "solver.method": {
            "type": "string",
            "required": True,
            "choices": ["pcg", "gmres", "fgmres", "bicgstab"],
            "description": "Pinned scalar-RHS HYPRE Krylov method.",
        },
        "solver.max_iter": {
            "type": "integer",
            "required": True,
            "minimum": 1,
            "maximum": 2147483647,
            "description": (
                "Maximum Krylov iterations selected for this configuration; "
                "the upper bound is the pinned 32-bit HYPRE API ceiling."
            ),
        },
        "solver.krylov_dim": {
            "type": "integer",
            "required": False,
            "minimum": 1,
            "maximum": 1000,
            "description": "Restart dimension for GMRES and FGMRES only.",
        },
        "preconditioner.family": {
            "type": "string",
            "required": True,
            "choices": ["none", "amg", "ilu", "fsai"],
            "description": (
                "Pinned direct-HYPRE preconditioner family. 'none' uses the "
                "Krylov solver's identity action without creating or attaching "
                "a preconditioner object."
            ),
        },
        "preconditioner.amg.coarsen_type": {
            "type": "string", "required": False,
            "choices": sorted(AMG_COARSEN_TYPES),
        },
        "preconditioner.amg.interp_type": {
            "type": "string", "required": False,
            "choices": sorted(AMG_INTERP_TYPES),
        },
        "preconditioner.amg.restriction_type": {
            "type": "string", "required": False,
            "choices": ["p_transpose"],
        },
        "preconditioner.amg.strong_threshold": {
            "type": "number", "required": False, "minimum": 0.0, "maximum": 1.0,
        },
        "preconditioner.amg.trunc_factor": {
            "type": "number", "required": False, "minimum": 0.0, "maximum": 1.0,
        },
        "preconditioner.amg.p_max": {
            "type": "integer", "required": False, "minimum": 0, "maximum": 1000,
        },
        "preconditioner.amg.agg_levels": {
            "type": "integer", "required": False, "minimum": 0, "maximum": 25,
        },
        "preconditioner.amg.relax_down": {
            "type": "string", "required": False,
            "choices": sorted(AMG_RELAX_DOWN),
        },
        "preconditioner.amg.relax_up": {
            "type": "string", "required": False,
            "choices": sorted(AMG_RELAX_UP),
        },
        "preconditioner.amg.relax_coarse": {
            "type": "string", "required": False,
            "choices": sorted(_BACKEND_STABLE_AMG_RELAX_COARSE),
        },
        "preconditioner.amg.num_sweeps": {
            "type": "integer", "required": False, "minimum": 1, "maximum": 10,
        },
        "preconditioner.amg.max_levels": {
            "type": "integer", "required": False, "minimum": 1, "maximum": 100,
        },
        "preconditioner.ilu.type": {
            "type": "string", "required": False, "choices": sorted(ILU_TYPES),
        },
        "preconditioner.ilu.fill_level": {
            "type": "integer", "required": False, "minimum": 0, "maximum": 20,
        },
        "preconditioner.ilu.max_nnz_row": {
            "type": "integer", "required": False, "minimum": 1, "maximum": 5000,
        },
        "preconditioner.ilu.drop_threshold": {
            "type": "number", "required": False, "minimum": 0.0, "maximum": 1.0,
        },
        "preconditioner.ilu.reordering": {
            "type": "integer", "required": False, "choices": [0, 1],
        },
        "preconditioner.ilu.tri_solve": {
            "type": "integer", "required": False, "choices": [0, 1],
        },
        "preconditioner.ilu.lower_jacobi_iters": {
            "type": "integer", "required": False, "minimum": 1, "maximum": 50,
        },
        "preconditioner.ilu.upper_jacobi_iters": {
            "type": "integer", "required": False, "minimum": 1, "maximum": 50,
        },
        "preconditioner.ilu.schur_max_iter": {
            "type": "integer", "required": False, "minimum": 1, "maximum": 100,
        },
        "preconditioner.ilu.nsh_drop_threshold": {
            "type": "number", "required": False, "minimum": 0.0, "maximum": 1.0,
        },
        "preconditioner.fsai.algo_type": {
            "type": "string", "required": False,
            "choices": sorted(FSAI_ALGO_TYPES),
        },
        "preconditioner.fsai.max_steps": {
            "type": "integer", "required": False, "minimum": 1, "maximum": 30,
        },
        "preconditioner.fsai.max_step_size": {
            "type": "integer", "required": False, "minimum": 1, "maximum": 10,
        },
        "preconditioner.fsai.max_nnz_row": {
            "type": "integer", "required": False, "minimum": 1, "maximum": 500,
        },
        "preconditioner.fsai.num_levels": {
            "type": "integer", "required": False, "minimum": 1, "maximum": 10,
        },
        "preconditioner.fsai.threshold": {
            "type": "number", "required": False, "minimum": 0.0, "maximum": 1.0,
        },
        "preconditioner.fsai.kap_tolerance": {
            "type": "number", "required": False, "minimum": 0.0, "maximum": 1.0,
        },
        "preconditioner.fsai.eig_max_iters": {
            "type": "integer", "required": False, "minimum": 0, "maximum": 100,
        },
    },
    "conditional_constraints": [
        {
            "when": {"solver.method": "gmres"},
            "require": ["solver.krylov_dim"],
            "forbid": [],
            "description": "GMRES requires an explicit restart dimension.",
        },
        {
            "when": {"solver.method": "fgmres"},
            "require": ["solver.krylov_dim"],
            "forbid": [],
            "description": "FGMRES requires an explicit restart dimension.",
        },
        {
            "when": {"solver.method": "pcg"},
            "require": [],
            "forbid": ["solver.krylov_dim"],
            "description": "PCG has no restart dimension.",
        },
        {
            "when": {"solver.method": "bicgstab"},
            "require": [],
            "forbid": ["solver.krylov_dim"],
            "description": "BiCGSTAB has no restart dimension.",
        },
        {
            "when": {"preconditioner.family": "none"},
            "require": [],
            "forbid": list(
                _AMG_PARAMETER_NAMES + _ILU_PARAMETER_NAMES + _FSAI_PARAMETER_NAMES
            ),
            "description": (
                "Unpreconditioned Krylov carries no preconditioner parameters."
            ),
        },
        {
            "when": {"preconditioner.family": "amg"},
            "require": list(_AMG_PARAMETER_NAMES),
            "forbid": list(_ILU_PARAMETER_NAMES + _FSAI_PARAMETER_NAMES),
            "description": "AMG actions carry exactly the complete canonical AMG state.",
        },
        {
            "when": {"preconditioner.family": "ilu"},
            "require": list(_ILU_PARAMETER_NAMES),
            "forbid": list(_AMG_PARAMETER_NAMES + _FSAI_PARAMETER_NAMES),
            "description": "ILU actions carry exactly the complete canonical ILU state.",
        },
        {
            "when": {"preconditioner.family": "fsai"},
            "require": list(_FSAI_PARAMETER_NAMES),
            "forbid": list(_AMG_PARAMETER_NAMES + _ILU_PARAMETER_NAMES),
            "description": "FSAI actions carry exactly the complete canonical FSAI state.",
        },
    ],
    "additional_parameters": False,
}


def _configuration_contract(*, trusted_spd: bool) -> dict[str, Any]:
    """Return the exact configuration surface legal for this matrix trust state.

    The generic contract language can restrict leaf choices and field presence,
    but it has no compact primitive for a relation between two enum values.  We
    therefore publish the exact PCG/AMG value relation in its conditional rule,
    while ``normalize_configuration`` remains the final executable authority for
    that relation.
    """

    if type(trusted_spd) is not bool:
        raise HypreNativeSessionError(
            "trusted_spd must be boolean",
            stage="bind",
            failure_type="invalid_trust_metadata",
        )
    contract = json.loads(json.dumps(_BASE_CONFIGURATION_CONTRACT))
    parameters = contract["parameters"]
    constraints = contract["conditional_constraints"]
    if trusted_spd:
        parameters["solver.method"]["description"] = (
            "Pinned scalar-RHS HYPRE Krylov method. This factory has a trusted "
            "SPD certificate, so PCG is available subject to the compatibility "
            "rules below."
        )
        parameters["preconditioner.family"]["description"] = (
            "Pinned direct-HYPRE preconditioner family. This factory has a "
            "trusted SPD certificate, so FSAI is available; 'none' remains "
            "the identity-preconditioned Krylov option."
        )
        constraints.append(
            {
                "when": {
                    "solver.method": "pcg",
                    "preconditioner.family": "ilu",
                },
                "require": [],
                "forbid": list(_ILU_PARAMETER_NAMES),
                "description": (
                    "PCG cannot use standalone ILU. Every canonical ILU action "
                    "requires the forbidden ILU state, so this combination is "
                    "rejected by the public contract."
                ),
            }
        )
        pairs = ", ".join(
            f"{down}/{up}"
            for down, up in sorted(_PCG_AMG_RELAXATION_PAIRS)
        )
        coarse = ", ".join(sorted(_PCG_AMG_COARSE))
        constraints.append(
            {
                "when": {
                    "solver.method": "pcg",
                    "preconditioner.family": "amg",
                },
                "require": [
                    "preconditioner.amg.restriction_type",
                    "preconditioner.amg.relax_down",
                    "preconditioner.amg.relax_up",
                    "preconditioner.amg.relax_coarse",
                ],
                "forbid": [],
                "description": (
                    "PCG with AMG requires restriction_type=p_transpose; an "
                    f"allowed relax_down/relax_up pair ({pairs}); and an allowed "
                    f"relax_coarse value ({coarse}). The generic contract checks "
                    "the required fields and p_transpose choice; the native "
                    "normalizer checks the paired enum values."
                ),
            }
        )
    else:
        parameters["solver.method"]["choices"] = [
            "gmres",
            "fgmres",
            "bicgstab",
        ]
        parameters["solver.method"]["description"] = (
            "Pinned scalar-RHS HYPRE Krylov method. This factory has no trusted "
            "SPD certificate, so PCG is unavailable."
        )
        parameters["preconditioner.family"]["choices"] = ["none", "amg", "ilu"]
        parameters["preconditioner.family"]["description"] = (
            "Pinned direct-HYPRE preconditioner family. This factory has no "
            "trusted SPD certificate, so FSAI is unavailable; 'none' remains "
            "the identity-preconditioned Krylov option."
        )
        constraints[:] = [
            constraint
            for constraint in constraints
            if constraint["when"].get("solver.method") != "pcg"
            and constraint["when"].get("preconditioner.family") != "fsai"
        ]
    return contract

_FRAME_MAGIC = b"APHYPSE5"
_FRAME = struct.Struct("<8sIIQQ32s")
_I64_PAIR = struct.Struct("<qq")
_U32 = struct.Struct("<I")
_U64 = struct.Struct("<Q")
_SESSION_MATRIX_MAGIC = b"AUTOPCGHYPMAT05"
_SESSION_MATRIX_HEADER = struct.Struct("<16sIIQQ32s")
_RHS_FRAME_MAGIC = b"APHYPRH5"
_SOLVE_COMMAND = struct.Struct("<qqQQ32s")
_ADVANCE_MATRIX_COMMAND = struct.Struct("<qQQII32s")
_RHS_FRAME_HEADER = struct.Struct("<8sIIqQQ32s")

_COMMAND_BUILD = 1
_COMMAND_SOLVE = 2
_COMMAND_ACKNOWLEDGE = 3
_COMMAND_DROP = 4
_COMMAND_CLOSE = 5
_COMMAND_ADVANCE_MATRIX = 6
_EVENT_HELLO = 101
_EVENT_BUILD_RESULT = 102
_EVENT_SOLVE_RESULT = 103
_EVENT_ACKNOWLEDGED = 104
_EVENT_DROPPED = 105
_EVENT_CLOSED = 106
_EVENT_MATRIX_ADVANCED = 107
_EVENT_ERROR = 199


class HypreNativeSessionError(NativeSessionError):
    """Typed persistent-HYPRE failure consumed by ``WorkloadSession``."""


def _strict_object_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key, item in pairs:
        if key in value:
            raise ValueError(f"duplicate JSON key: {key}")
        value[key] = item
    return value


def _strict_json(payload: bytes, *, label: str) -> dict[str, Any]:
    if len(payload) > MAX_JSON_BYTES:
        raise HypreNativeSessionError(
            f"{label} is oversized",
            stage="protocol",
            failure_type="native_protocol_mismatch",
            infrastructure_failure=True,
        )
    try:
        value = json.loads(
            payload.decode("utf-8"),
            object_pairs_hook=_strict_object_pairs,
            parse_constant=lambda token: (_ for _ in ()).throw(
                ValueError(f"non-finite JSON token {token}")
            ),
        )
        _require_finite_json_tree(value)
    except (UnicodeDecodeError, ValueError, json.JSONDecodeError) as exc:
        raise HypreNativeSessionError(
            f"{label} is not strict finite UTF-8 JSON",
            stage="protocol",
            failure_type="native_protocol_mismatch",
            infrastructure_failure=True,
        ) from exc
    if not isinstance(value, dict):
        raise HypreNativeSessionError(
            f"{label} must be a JSON object",
            stage="protocol",
            failure_type="native_protocol_mismatch",
            infrastructure_failure=True,
        )
    return value


def _require_finite_json_tree(value: Any) -> None:
    if type(value) is float and not math.isfinite(value):
        raise ValueError("non-finite JSON number")
    if isinstance(value, dict):
        for item in value.values():
            _require_finite_json_tree(item)
    elif isinstance(value, list):
        for item in value:
            _require_finite_json_tree(item)


def _roundoff_gamma(operation_count: int, unit_roundoff: float) -> float:
    """Return Higham's gamma bound, or infinity when it is not informative."""

    product = float(operation_count) * float(unit_roundoff)
    if not math.isfinite(product) or product >= 1.0:
        return math.inf
    return product / (1.0 - product)


def _residual_norm_agreement_bound(
    *,
    operator_frobenius_norm: float,
    max_row_nnz: int,
    dimension: int,
    solution_norm: float,
    rhs_norm: float,
    python_residual_norm: float,
    native_residual_norm: float,
) -> float:
    """Bound double-CSR versus long-double CSR residual-norm disagreement.

    Both paths consume identical float64 A, x, and b. Their only intended
    difference is accumulation precision/order. The dot-product forward-error
    bound uses |||A||x|||_2 <= ||A||_F ||x||_2; norm-reduction roundoff is
    added separately. A non-finite bound is never treated as agreement.
    """

    float_u = float(np.finfo(np.float64).eps / 2.0)
    long_u = float(np.finfo(np.longdouble).eps / 2.0)
    dot_operations = max(2 * int(max_row_nnz) + 1, 1)
    dot_gamma = _roundoff_gamma(dot_operations, float_u) + _roundoff_gamma(
        dot_operations, long_u
    )
    evaluation_scale = (
        float(operator_frobenius_norm) * float(solution_norm) + float(rhs_norm)
    )
    evaluation_bound = dot_gamma * evaluation_scale

    norm_operations = max(5 * int(dimension) + 4, 1)
    norm_gamma = _roundoff_gamma(norm_operations, float_u) + _roundoff_gamma(
        norm_operations, long_u
    )
    norm_scale = max(
        float(python_residual_norm),
        float(native_residual_norm),
        float(evaluation_bound),
    )
    return float(
        evaluation_bound
        + norm_gamma * norm_scale
        + 8.0 * float_u * norm_scale
    )


def _residual_metrics_agree(
    *,
    operator_frobenius_norm: float,
    max_row_nnz: int,
    dimension: int,
    solution_norm: float,
    rhs_floor: float,
    python_residual_norm: float,
    python_rhs_norm: float,
    python_relative_residual: float,
    native_residual_norm: float,
    native_rhs_norm: float,
    native_relative_residual: float,
) -> bool:
    """Check independent residual evidence without weakening acceptance."""

    values = (
        operator_frobenius_norm,
        solution_norm,
        rhs_floor,
        python_residual_norm,
        python_rhs_norm,
        python_relative_residual,
        native_residual_norm,
        native_rhs_norm,
        native_relative_residual,
    )
    if (
        max_row_nnz < 0
        or dimension < 1
        or any(
            not math.isfinite(float(value)) or float(value) < 0.0
            for value in values
        )
    ):
        return False

    residual_bound = _residual_norm_agreement_bound(
        operator_frobenius_norm=operator_frobenius_norm,
        max_row_nnz=max_row_nnz,
        dimension=dimension,
        solution_norm=solution_norm,
        rhs_norm=python_rhs_norm,
        python_residual_norm=python_residual_norm,
        native_residual_norm=native_residual_norm,
    )
    if not math.isfinite(residual_bound):
        return False

    float_u = float(np.finfo(np.float64).eps / 2.0)
    long_u = float(np.finfo(np.longdouble).eps / 2.0)
    norm_operations = max(5 * int(dimension) + 4, 1)
    rhs_bound = (
        _roundoff_gamma(norm_operations, float_u)
        + _roundoff_gamma(norm_operations, long_u)
        + 8.0 * float_u
    ) * max(python_rhs_norm, native_rhs_norm)
    python_denominator = max(python_rhs_norm, rhs_floor)
    native_denominator = max(native_rhs_norm, rhs_floor)
    expected_python_relative = python_residual_norm / python_denominator
    expected_native_relative = native_residual_norm / native_denominator

    return bool(
        abs(native_residual_norm - python_residual_norm)
        <= max(residual_bound, 1.0e-300)
        and abs(native_rhs_norm - python_rhs_norm) <= max(rhs_bound, 1.0e-300)
        and math.isclose(
            python_relative_residual,
            expected_python_relative,
            rel_tol=1.0e-12,
            abs_tol=1.0e-15,
        )
        and math.isclose(
            native_relative_residual,
            expected_native_relative,
            rel_tol=1.0e-12,
            abs_tol=1.0e-15,
        )
    )


def _solve_acceptance(
    *, status: str, native_verified: bool, residual_verified: bool
) -> bool:
    """Accept only when both independent verifiers and native status agree."""

    return bool(status == "success" and native_verified and residual_verified)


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


@dataclass(frozen=True)
class _BoundFile:
    requested_path: Path
    resolved_path: Path
    device: int
    inode: int
    size: int
    sha256: str
    executable: bool

    @classmethod
    def bind(cls, path: Path, *, label: str, executable: bool = False) -> "_BoundFile":
        try:
            requested = path.absolute()
            info = requested.lstat()
        except OSError as exc:
            raise HypreNativeSessionError(
                f"{label} is unavailable",
                stage="bind",
                failure_type="input_binding_failure",
                infrastructure_failure=True,
            ) from exc
        if requested.is_symlink() or not stat.S_ISREG(info.st_mode):
            raise HypreNativeSessionError(
                f"{label} must be a regular non-symlink file",
                stage="bind",
                failure_type="input_binding_failure",
                infrastructure_failure=True,
            )
        if executable and not os.access(requested, os.X_OK):
            raise HypreNativeSessionError(
                f"{label} is not executable",
                stage="bind",
                failure_type="input_binding_failure",
                infrastructure_failure=True,
            )
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        descriptor = os.open(requested, flags)
        try:
            opened = os.fstat(descriptor)
            if not stat.S_ISREG(opened.st_mode) or (
                opened.st_dev,
                opened.st_ino,
            ) != (info.st_dev, info.st_ino):
                raise HypreNativeSessionError(
                    f"{label} changed while binding",
                    stage="bind",
                    failure_type="input_race",
                    infrastructure_failure=True,
                )
            digest = _sha256_fd(descriptor)
        finally:
            os.close(descriptor)
        return cls(
            requested_path=requested,
            resolved_path=requested.resolve(strict=True),
            device=int(info.st_dev),
            inode=int(info.st_ino),
            size=int(info.st_size),
            sha256=digest,
            executable=executable,
        )

    def verify(self, *, stage: str) -> None:
        label = self.requested_path.name
        try:
            info = self.requested_path.lstat()
            if self.requested_path.is_symlink() or not stat.S_ISREG(info.st_mode):
                raise OSError("file kind changed")
            if self.requested_path.resolve(strict=True) != self.resolved_path:
                raise OSError("resolved path changed")
            if (info.st_dev, info.st_ino, info.st_size) != (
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
                if (opened.st_dev, opened.st_ino, opened.st_size) != (
                    self.device,
                    self.inode,
                    self.size,
                ) or _sha256_fd(descriptor) != self.sha256:
                    raise OSError("file bytes changed")
            finally:
                os.close(descriptor)
        except OSError as exc:
            raise HypreNativeSessionError(
                f"bound file {label!r} changed at {stage}",
                stage=stage,
                failure_type="input_race",
                infrastructure_failure=True,
            ) from exc


def _assert_distinct_bindings(bindings: Sequence[_BoundFile]) -> None:
    identities = [(item.device, item.inode) for item in bindings]
    if len(set(identities)) != len(identities):
        raise HypreNativeSessionError(
            "matrix, RHS, executable, and receipt must not hard-link alias",
            stage="bind",
            failure_type="input_alias",
            infrastructure_failure=True,
        )


def _identity_probe(executable: _BoundFile) -> dict[str, Any]:
    executable.verify(stage="identity_precheck")
    environment = os.environ.copy()
    environment.update(
        {
            "OMP_NUM_THREADS": "1",
            "OMP_DYNAMIC": "FALSE",
            "OMP_THREAD_LIMIT": "1",
            "OMP_MAX_ACTIVE_LEVELS": "1",
        }
    )
    descriptor = os.open(
        executable.requested_path,
        os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0),
    )
    try:
        opened = os.fstat(descriptor)
        if (
            (opened.st_dev, opened.st_ino, opened.st_size)
            != (executable.device, executable.inode, executable.size)
            or _sha256_fd(descriptor) != executable.sha256
        ):
            raise OSError("executable changed while opening identity descriptor")
        completed = subprocess.run(
            [exec_path_for_descriptor(descriptor), "--identity-json"],
            check=False,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=30.0,
            env=environment,
            pass_fds=(descriptor,),
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise HypreNativeSessionError(
            "native identity probe failed",
            stage="identity",
            failure_type="build_identity_failure",
            infrastructure_failure=True,
        ) from exc
    finally:
        os.close(descriptor)
    executable.verify(stage="identity_postcheck")
    if completed.returncode != 0 or len(completed.stdout) > 16384:
        raise HypreNativeSessionError(
            "native identity probe returned an invalid process result",
            stage="identity",
            failure_type="build_identity_failure",
            infrastructure_failure=True,
        )
    identity = _strict_json(completed.stdout, label="native identity")
    expected = {
        "backend_version": HYPRE_NATIVE_BACKEND_VERSION,
        "hypre_commit": HYPRE_COMMIT,
        "hypre_version": HYPRE_VERSION,
        "input_schema": "AUTOPCGHYPNAT01",
        "native_result_schema": HYPRE_NATIVE_RESULT_SCHEMA,
    }
    if identity != expected:
        raise HypreNativeSessionError(
            "native identity does not match the pinned build",
            stage="identity",
            failure_type="build_identity_failure",
            infrastructure_failure=True,
        )
    return identity


def _sha256_path(path: Path) -> str:
    return _BoundFile.bind(path, label=f"receipt dependency {path.name}").sha256


def _tool_version_output_sha256(path: Path) -> str:
    completed = subprocess.run(
        [str(path), "--version"],
        check=False,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=30.0,
    )
    if completed.returncode != 0 or len(completed.stdout) > 1024 * 1024:
        raise ValueError("cannot query receipt tool version")
    return hashlib.sha256(completed.stdout).hexdigest()


def _runtime_linkage(executable: Path) -> list[dict[str, str]]:
    completed = subprocess.run(
        (["otool", "-L"] if sys.platform == "darwin" else ["ldd"]) + [str(executable)],
        check=False,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=30.0,
    )
    if completed.returncode != 0 or len(completed.stdout) > 1024 * 1024:
        raise ValueError("cannot inspect native runtime closure")
    output: list[dict[str, str]] = []
    for line in completed.stdout.splitlines():
        fields = line.strip().split()
        if not fields:
            continue
        if len(fields) == 1 and fields[0].endswith(":"):
            # otool -L echoes the inspected binary on its first line.
            continue
        if "=>" in fields:
            marker = fields.index("=>")
            if marker + 1 >= len(fields) or fields[marker + 1] == "not":
                raise ValueError("native runtime dependency is unresolved")
            soname = fields[0]
            candidate = fields[marker + 1]
        elif fields[0].startswith("/"):
            candidate = fields[0]
            soname = Path(candidate).name
        else:
            continue
        if sys.platform == "darwin" and not Path(candidate).exists():
            # macOS keeps the system libraries in the dyld shared cache, where
            # they have no on-disk file to open or hash.  The marker below is
            # emitted identically by the receipt writer and by every re-check,
            # so the remaining dependencies still compare by digest.
            output.append(
                {
                    "soname": soname,
                    "resolved_path": candidate,
                    "sha256": "dyld-shared-cache-not-hashable",
                }
            )
            continue
        path = Path(candidate).resolve(strict=True)
        output.append(
            {
                "soname": soname,
                "resolved_path": str(path),
                "sha256": _sha256_path(path),
            }
        )
    if not output:
        raise ValueError("native runtime dependency closure is empty")
    return sorted(output, key=lambda item: (item["soname"], item["resolved_path"]))


def _verify_build_receipt(
    receipt: _BoundFile, executable: _BoundFile
) -> dict[str, Any]:
    receipt.verify(stage="build_receipt_precheck")
    descriptor = os.open(
        receipt.requested_path,
        os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0),
    )
    try:
        opened = os.fstat(descriptor)
        if (
            (opened.st_dev, opened.st_ino, opened.st_size)
            != (receipt.device, receipt.inode, receipt.size)
            or _sha256_fd(descriptor) != receipt.sha256
        ):
            raise HypreNativeSessionError(
                "build receipt changed while opening its bound descriptor",
                stage="build_receipt",
                failure_type="input_race",
                infrastructure_failure=True,
            )
        chunks: list[bytes] = []
        offset = 0
        while True:
            chunk = os.pread(descriptor, 1024 * 1024, offset)
            if not chunk:
                break
            chunks.append(chunk)
            offset += len(chunk)
        value = _strict_json(b"".join(chunks), label="build receipt")
    finally:
        os.close(descriptor)
    keys = {
        "schema_version",
        "hypre_commit",
        "hypre_version",
        "executable",
        "sources",
        "build_script",
        "toolchain",
        "hypre_archive",
        "hypre_public_header",
        "compile_configuration",
        "session_protocol",
        "runtime_linkage",
        "recipe_sha256",
    }
    try:
        if set(value) != keys or value["schema_version"] != BUILD_RECEIPT_SCHEMA:
            raise ValueError("build receipt schema drifted")
        if (
            value["hypre_commit"] != HYPRE_COMMIT
            or value["hypre_version"] != HYPRE_VERSION
            or type(value["hypre_version"]) is not list
            or any(type(item) is not int for item in value["hypre_version"])
        ):
            raise ValueError("build receipt HYPRE identity drifted")
        executable_row = value["executable"]
        if (
            not isinstance(executable_row, dict)
            or set(executable_row) != {"resolved_path", "sha256"}
            or executable_row["resolved_path"] != str(executable.resolved_path)
            or executable_row["sha256"] != executable.sha256
        ):
            raise ValueError("build receipt executable binding drifted")
        code_root = Path(__file__).resolve().parents[2]
        expected_sources = (
            code_root / "native/hypre_native_solver/main.cpp",
            code_root / "native/hypre_native_solver/sha256.hpp",
            code_root / "native/hypre_native_solver/CMakeLists.txt",
            code_root / "src/agentic_linear_solver/hypre_native_backend.py",
            code_root / "src/agentic_linear_solver/hypre_native_session_backend.py",
            code_root / "src/agentic_linear_solver/exec_descriptor.py",
            code_root / "scripts/write_hypre_native_build_receipt.py",
        )
        expected_source_map = {
            str(path.resolve(strict=True)): _sha256_path(path)
            for path in expected_sources
        }
        if value["sources"] != expected_source_map:
            raise ValueError("build receipt source closure drifted")
        build_script = code_root / "scripts/build_hypre_native_backend.sh"
        if value["build_script"] != {
            "resolved_path": str(build_script.resolve(strict=True)),
            "sha256": _sha256_path(build_script),
        }:
            raise ValueError("build receipt script binding drifted")
        # The pinned build is deliberately serial: no MPI, no OpenMP.  Threading
        # is excluded so that native timings carry no thread-scheduling or
        # thread-count variance.  A receipt reporting anything else means the
        # library was rebuilt with a different configuration and must not be
        # silently accepted.
        if value["compile_configuration"] != {
            "build_type": "Release",
            "precision": "real-double",
            "mpi": False,
            "openmp": False,
            "bigint": False,
            "mixedint": False,
            "complex": False,
            "memory_location": "host",
            "gpu_backends": [],
        }:
            raise ValueError("build receipt compile configuration drifted")
        if value["session_protocol"] != {
            "version": SESSION_PROTOCOL_VERSION,
            "command_frame_magic": _FRAME_MAGIC.decode("ascii"),
            "frame_payload_digest": "sha256",
            "matrix_input_schema": SESSION_MATRIX_SCHEMA,
            "rhs_transport_schema": SESSION_RHS_TRANSPORT_SCHEMA,
            "bootstrap_rhs_resident_count": 0,
            "maximum_native_rhs_resident_capacity": 1,
        }:
            raise ValueError("build receipt session protocol drifted")
        toolchain = value["toolchain"]
        if not isinstance(toolchain, dict) or set(toolchain) != {"cmake", "compiler"}:
            raise ValueError("build receipt toolchain schema drifted")
        for row in toolchain.values():
            if not isinstance(row, dict) or set(row) != {
                "resolved_path",
                "sha256",
                "version_output_sha256",
            }:
                raise ValueError("build receipt tool row drifted")
            path = Path(row["resolved_path"])
            if (
                _sha256_path(path) != row["sha256"]
                or _tool_version_output_sha256(path)
                != row["version_output_sha256"]
            ):
                raise ValueError("build receipt toolchain bytes drifted")
        for name in ("hypre_archive", "hypre_public_header"):
            row = value[name]
            if not isinstance(row, dict) or set(row) != {"resolved_path", "sha256"}:
                raise ValueError(f"build receipt {name} schema drifted")
            if _sha256_path(Path(row["resolved_path"])) != row["sha256"]:
                raise ValueError(f"build receipt {name} bytes drifted")
        if value["runtime_linkage"] != _runtime_linkage(executable.resolved_path):
            raise ValueError("build receipt runtime closure drifted")
        unsigned = {key: item for key, item in value.items() if key != "recipe_sha256"}
        if canonical_sha256(unsigned) != value["recipe_sha256"]:
            raise ValueError("build receipt self-hash drifted")
    except (KeyError, OSError, TypeError, ValueError) as exc:
        raise HypreNativeSessionError(
            f"external build receipt verification failed: {exc}",
            stage="build_receipt",
            failure_type="build_receipt_invalid",
            infrastructure_failure=True,
        ) from exc
    receipt.verify(stage="build_receipt_postcheck")
    return dict(value)


def _encode_frame(command_type: int, sequence: int, payload: bytes) -> bytes:
    return _FRAME.pack(
        _FRAME_MAGIC,
        SESSION_PROTOCOL_VERSION,
        command_type,
        sequence,
        len(payload),
        hashlib.sha256(payload).digest(),
    ) + payload


def _write_exact(descriptor: int, payload: bytes) -> None:
    view = memoryview(payload)
    while view:
        try:
            count = os.write(descriptor, view)
        except InterruptedError:
            continue
        if count <= 0:
            raise OSError("native command pipe closed")
        view = view[count:]


def _write_file_exact(descriptor: int, path: Path) -> None:
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            _write_exact(descriptor, chunk)


def _read_exact(descriptor: int, count: int) -> bytes:
    chunks: list[bytes] = []
    remaining = count
    while remaining:
        try:
            chunk = os.read(descriptor, remaining)
        except InterruptedError:
            continue
        if not chunk:
            raise EOFError("native event pipe closed")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _encode_build_arguments(arguments: Sequence[str]) -> bytes:
    if not 2 <= len(arguments) <= 128:
        raise HypreNativeSessionError(
            "native build argument count is invalid",
            stage="setup",
            failure_type="configuration_encoding_failure",
            infrastructure_failure=True,
        )
    output = bytearray(_U32.pack(len(arguments)))
    for argument in arguments:
        encoded = argument.encode("utf-8")
        if not encoded or len(encoded) > 4096 or b"\x00" in encoded:
            raise HypreNativeSessionError(
                "native build argument is invalid",
                stage="setup",
                failure_type="configuration_encoding_failure",
                infrastructure_failure=True,
            )
        output.extend(_U32.pack(len(encoded)))
        output.extend(encoded)
    return bytes(output)


def _effective_native_configuration_sha256(
    configuration: Mapping[str, Any],
) -> str:
    digest = hashlib.sha256()
    digest.update(b"autopcg-hypre-effective-native-configuration-v1\0")

    def add_string(value: str) -> None:
        encoded = value.encode("utf-8")
        digest.update(struct.pack("<I", len(encoded)))
        digest.update(encoded)

    def add_int(value: int) -> None:
        digest.update(struct.pack("<i", value))

    def add_real(value: float) -> None:
        digest.update(struct.pack("<d", value))

    solver = configuration["solver"]
    method = solver["method"]
    add_string(method)
    add_int(solver["max_iter"])
    if method in {"gmres", "fgmres"}:
        add_int(solver["krylov_dim"])
    preconditioner = configuration["preconditioner"]
    family = preconditioner["family"]
    body = preconditioner.get(family, {})
    add_string(family)
    if family == "amg":
        for value in (
            AMG_COARSEN_TYPES[body["coarsen_type"]],
            AMG_INTERP_TYPES[body["interp_type"]],
            0,
            body["p_max"],
            body["agg_levels"],
            AMG_RELAX_DOWN[body["relax_down"]],
            AMG_RELAX_UP[body["relax_up"]],
            AMG_RELAX_COARSE[body["relax_coarse"]],
            body["num_sweeps"],
            body["max_levels"],
        ):
            add_int(value)
        add_real(body["strong_threshold"])
        add_real(body["trunc_factor"])
    elif family == "ilu":
        for value in (
            ILU_TYPES[body["type"]],
            body["fill_level"],
            body["max_nnz_row"],
            body["reordering"],
            body["tri_solve"],
            body["lower_jacobi_iters"],
            body["upper_jacobi_iters"],
            body["schur_max_iter"],
        ):
            add_int(value)
        add_real(body["drop_threshold"])
        add_real(body["nsh_drop_threshold"])
    elif family == "fsai":
        for value in (
            FSAI_ALGO_TYPES[body["algo_type"]],
            body["max_steps"],
            body["max_step_size"],
            body["max_nnz_row"],
            body["num_levels"],
            body["eig_max_iters"],
        ):
            add_int(value)
        add_real(body["threshold"])
        add_real(body["kap_tolerance"])
    return digest.hexdigest()


def _digest_bytes(value: str, *, label: str) -> bytes:
    if type(value) is not str or len(value) != 64:
        raise HypreNativeSessionError(
            f"{label} must be a lowercase SHA-256 digest",
            stage="protocol",
            failure_type="input_binding_failure",
            infrastructure_failure=True,
        )
    try:
        raw = bytes.fromhex(value)
    except ValueError as exc:
        raise HypreNativeSessionError(
            f"{label} must be a lowercase SHA-256 digest",
            stage="protocol",
            failure_type="input_binding_failure",
            infrastructure_failure=True,
        ) from exc
    if raw.hex() != value:
        raise HypreNativeSessionError(
            f"{label} must be a lowercase SHA-256 digest",
            stage="protocol",
            failure_type="input_binding_failure",
            infrastructure_failure=True,
        )
    return raw


def _write_session_matrix_input(
    path: Path,
    matrix: sp.csr_matrix,
    *,
    operator_sha256: str,
) -> None:
    """Write the persistent bootstrap image: canonical A, never any RHS."""

    digest_check = hashlib.sha256()
    digest_check.update(b"atsolver-canonical-csr-v1\0")
    for value, dtype in (
        (np.asarray(matrix.shape), "<i8"),
        (matrix.indptr, "<i8"),
        (matrix.indices, "<i8"),
        (matrix.data, "<f8"),
    ):
        raw = np.asarray(value)
        for start in range(0, raw.size, 131072):
            block = np.ascontiguousarray(
                raw[start : start + 131072], dtype=np.dtype(dtype)
            )
            digest_check.update(memoryview(block).cast("B"))
    if digest_check.hexdigest() != operator_sha256:
        raise HypreNativeSessionError(
            "session matrix bytes disagree with the workload operator digest",
            stage="session_prelaunch",
            failure_type="workload_binding_mismatch",
            infrastructure_failure=True,
        )
    digest = _digest_bytes(operator_sha256, label="operator_sha256")
    with path.open("wb") as handle:
        handle.write(
            _SESSION_MATRIX_HEADER.pack(
                _SESSION_MATRIX_MAGIC,
                SESSION_PROTOCOL_VERSION,
                0,
                matrix.shape[0],
                matrix.nnz,
                digest,
            )
        )
        handle.write(np.asarray(matrix.indptr, dtype="<i8").tobytes(order="C"))
        handle.write(np.asarray(matrix.indices, dtype="<i8").tobytes(order="C"))
        handle.write(np.asarray(matrix.data, dtype="<f8").tobytes(order="C"))
        handle.flush()
        os.fsync(handle.fileno())


def _canonical_rhs_wire_sha256(payload: bytes, *, element_count: int) -> str:
    digest = hashlib.sha256()
    digest.update(b"atsolver-canonical-array-v1\0")
    digest.update(struct.pack("<q", element_count))
    digest.update(payload)
    return digest.hexdigest()


def _encode_rhs_transfer(
    *,
    ordinal: int,
    source_ordinal: int,
    rhs: np.ndarray,
    expected_sha256: str,
    external_initial_guess: np.ndarray | None = None,
) -> tuple[bytes, bytes]:
    if (
        type(ordinal) is not int
        or not 0 <= ordinal <= np.iinfo(np.int32).max
        or type(source_ordinal) is not int
        or not -2 <= source_ordinal <= np.iinfo(np.int32).max
    ):
        raise HypreNativeSessionError(
            "RHS frame ordinals are outside HYPRE_Int",
            stage="solve",
            failure_type="invalid_rhs_request",
        )
    value = np.asarray(rhs)
    if (
        value.ndim != 1
        or value.size < 1
        or value.size > np.iinfo(np.int32).max
        or np.iscomplexobj(value)
    ):
        raise HypreNativeSessionError(
            "RHS frame must contain one real HYPRE_Int-sized vector",
            stage="solve",
            failure_type="invalid_rhs_request",
            infrastructure_failure=True,
        )
    snapshot = np.array(value, dtype=np.dtype("<f8"), order="C", copy=True)
    snapshot.setflags(write=False)
    if not np.all(np.isfinite(snapshot)):
        raise HypreNativeSessionError(
            "RHS frame contains a non-finite value",
            stage="solve",
            failure_type="input_binding_failure",
            infrastructure_failure=True,
        )
    rhs_payload = snapshot.tobytes(order="C")
    guess_payload = b""
    if source_ordinal == -2:
        guess = np.asarray(external_initial_guess)
        if (
            guess.dtype != np.dtype(np.float64)
            or guess.shape != snapshot.shape
            or not np.all(np.isfinite(guess))
        ):
            raise HypreNativeSessionError(
                "external verified initial guess is incompatible",
                stage="solve",
                failure_type="invalid_solution_handle",
                infrastructure_failure=True,
            )
        guess_payload = np.ascontiguousarray(guess, dtype="<f8").tobytes(order="C")
    elif external_initial_guess is not None:
        raise HypreNativeSessionError(
            "external initial guess requires its dedicated source sentinel",
            stage="solve",
            failure_type="invalid_solution_handle",
            infrastructure_failure=True,
        )
    payload = rhs_payload + guess_payload
    if len(rhs_payload) != snapshot.size * 8 or len(payload) not in {
        snapshot.size * 8,
        snapshot.size * 16,
    }:
        raise HypreNativeSessionError(
            "RHS frame byte length overflowed",
            stage="solve",
            failure_type="configuration_encoding_failure",
            infrastructure_failure=True,
        )
    observed_sha256 = _canonical_rhs_wire_sha256(
        rhs_payload, element_count=int(snapshot.size)
    )
    if observed_sha256 != expected_sha256:
        raise HypreNativeSessionError(
            "RHS snapshot disagrees with its workload digest",
            stage="solve",
            failure_type="workload_binding_mismatch",
            infrastructure_failure=True,
        )
    digest = _digest_bytes(expected_sha256, label="rhs_sha256")
    command = _SOLVE_COMMAND.pack(
        ordinal,
        source_ordinal,
        snapshot.size,
        len(payload),
        digest,
    )
    frame = _RHS_FRAME_HEADER.pack(
        _RHS_FRAME_MAGIC,
        SESSION_PROTOCOL_VERSION,
        0,
        ordinal,
        snapshot.size,
        len(payload),
        digest,
    ) + payload
    return command, frame


def _finite_nonnegative(value: Any, *, label: str) -> float:
    if type(value) not in {int, float}:
        raise ValueError(f"{label} must be numeric")
    result = float(value)
    if not math.isfinite(result) or result < 0.0:
        raise ValueError(f"{label} must be finite and nonnegative")
    return result


def _optional_finite_nonnegative(value: Any, *, label: str) -> float | None:
    if value is None:
        return None
    return _finite_nonnegative(value, label=label)


def _residual_crosscheck_tolerances(
    *,
    matrix: sp.csr_matrix,
    solution: np.ndarray,
    rhs_norm: float,
    denominator: float,
) -> tuple[float, float]:
    """Bound double-vs-extended-precision sparse residual roundoff.

    The native driver accumulates each sparse dot product in ``long double``;
    SciPy's independent verifier uses double-precision sparse matvec.  Comparing
    their already-cancelled residuals with a relative tolerance alone can turn
    harmless last-bit matvec differences into infrastructure failures.  This
    bound scales with the unreduced absolute dot-product magnitude and never
    changes the Python verifier's acceptance decision.
    """

    row_nnz = np.diff(matrix.indptr)
    maximum_terms = int(row_nnz.max()) if row_nnz.size else 0
    epsilon = float(np.finfo(np.float64).eps)
    rounding_product = (maximum_terms + 1) * epsilon
    gamma = rounding_product / max(1.0 - rounding_product, epsilon)
    with np.errstate(over="ignore", invalid="ignore"):
        absolute_product_norm = stable_l2_norm(
            np.asarray(abs(matrix) @ np.abs(solution), dtype=np.float64)
        )
    if not math.isfinite(absolute_product_norm):
        return 1.0e-14, 1.0e-14
    residual_atol = max(
        1.0e-14,
        8.0 * (gamma * absolute_product_norm + epsilon * rhs_norm),
    )
    relative_atol = residual_atol / max(denominator, np.finfo(np.float64).tiny)
    return residual_atol, relative_atol


def _validate_setter_receipts(value: Any, *, generation: int) -> list[dict[str, Any]]:
    if not isinstance(value, list) or not value:
        raise ValueError("setter receipts are missing")
    output: list[dict[str, Any]] = []
    keys = {
        "assurance",
        "field",
        "global_error",
        "readback",
        "return_code",
        "setup_generation",
        "symbol",
        "value",
    }
    for raw in value:
        if not isinstance(raw, dict) or set(raw) != keys:
            raise ValueError("setter receipt schema drifted")
        if (
            type(raw["setup_generation"]) is not int
            or raw["setup_generation"] != generation
            or type(raw["return_code"]) is not int
            or raw["return_code"] != 0
            or type(raw["global_error"]) is not int
            or raw["global_error"] != 0
            or raw["assurance"]
            not in {
                "public_getter_readback",
                "setter_acknowledged_no_public_readback",
            }
            or type(raw["field"]) is not str
            or type(raw["symbol"]) is not str
        ):
            raise ValueError("setter receipt acknowledgement is invalid")
        output.append(dict(raw))
    return output


class HypreNativeBackendSession:
    """One guarded native process with matrix, setup, and verified-handle state."""

    def __init__(
        self,
        *,
        factory: "HypreNativeBackendFactory",
        workload: WorkloadDescriptor,
    ) -> None:
        self.factory = factory
        self.workload = workload
        self._bound_factories = [factory]
        self._matrix_sequence_position = factory.initial_sequence_position
        self._prior_operator_sha256: str | None = None
        self._setup_source_operator_sha256: str | None = None
        self._active_recycle_dimension = 0
        self.capabilities = factory.capabilities
        self._closed = False
        self._sequence = 1
        self._setup_active = False
        self._active_configuration: dict[str, Any] | None = None
        self._generation = -1
        self._action_open = False
        self._started_monotonic = time.monotonic()
        self.guard: NativeResourceGuard | None = None
        self.watchdog: NativeResourceWatchdog | None = None
        self.resource_limits: NativeResourceLimits | None = None
        if factory.formal_resources and factory.resource_launcher is None:
            raise HypreNativeSessionError(
                "formal native execution requires a bound resource launcher",
                stage="session_prelaunch",
                failure_type="resource_launcher_missing_or_invalid",
                infrastructure_failure=True,
            )
        if (
            not factory.outer_resource_managed
            and workload.budget.rss_limit_bytes is None
        ):
            raise HypreNativeSessionError(
                "inner-managed native execution requires an explicit RSS limit",
                stage="session_prelaunch",
                failure_type="invalid_resource_contract",
                infrastructure_failure=True,
            )
        self._handle_sources: dict[str, int] = {}
        self._latest_handle_for_rhs: dict[int, str] = {}
        self._external_handle_values: dict[str, np.ndarray] = {}
        self._verified_solution_values: dict[str, np.ndarray] = {}
        for ordinal, (handle, values) in factory.imported_verified_solutions.items():
            self._handle_sources[handle.handle_id] = ordinal
            self._latest_handle_for_rhs[ordinal] = handle.handle_id
            self._external_handle_values[handle.handle_id] = values
            self._verified_solution_values[handle.handle_id] = values
        self._temporary = tempfile.TemporaryDirectory(prefix="autopcg-hypre-session-")
        root = Path(self._temporary.name)
        self._phase_path = root / "phase.json"
        self._input_path = root / "input.bin"
        self._matrix_update_path = root / "matrix-update.bin"
        _write_session_matrix_input(
            self._input_path,
            factory.matrix,
            operator_sha256=workload.operator_sha256,
        )

        for binding in factory.bound_inputs:
            binding.verify(stage="session_prelaunch")
        input_fd = os.open(
            self._input_path,
            os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0),
        )
        executable_fd = os.open(
            factory.executable.requested_path,
            os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0),
        )
        executable_info = os.fstat(executable_fd)
        if (
            (executable_info.st_dev, executable_info.st_ino, executable_info.st_size)
            != (
                factory.executable.device,
                factory.executable.inode,
                factory.executable.size,
            )
            or _sha256_fd(executable_fd) != factory.executable.sha256
        ):
            os.close(executable_fd)
            os.close(input_fd)
            raise HypreNativeSessionError(
                "native executable changed while opening its launch descriptor",
                stage="session_prelaunch",
                failure_type="input_race",
                infrastructure_failure=True,
            )
        command_read, command_write = os.pipe()
        matrix_read, matrix_write = os.pipe()
        rhs_read, rhs_write = os.pipe()
        event_read, event_write = os.pipe()
        gate_read, gate_write = os.pipe()
        launch_read, launch_write = (
            os.pipe() if factory.formal_resources else (-1, -1)
        )
        launcher_fd = -1
        self._stderr = tempfile.TemporaryFile(mode="w+b")
        environment = os.environ.copy()
        environment.update(
            {
                "OMP_NUM_THREADS": "1",
                "OMP_DYNAMIC": "FALSE",
                "OMP_THREAD_LIMIT": "1",
                "OMP_MAX_ACTIVE_LEVELS": "1",
            }
        )
        target_command = [
            exec_path_for_descriptor(executable_fd),
            "--session",
            "--input-fd",
            str(input_fd),
            "--matrix-fd",
            str(matrix_read),
            "--rhs-fd",
            str(rhs_read),
            "--command-fd",
            str(command_read),
            "--event-fd",
            str(event_write),
            "--gate-fd",
            str(gate_read),
            "--initial-sequence-position",
            str(factory.initial_sequence_position),
            "--phase-file",
            str(self._phase_path),
        ]
        if factory.formal_resources:
            resource_launcher = factory.resource_launcher
            if resource_launcher is None:
                raise HypreNativeSessionError(
                    "formal resource launcher binding disappeared before launch",
                    stage="session_prelaunch",
                    failure_type="resource_launcher_missing_or_invalid",
                    infrastructure_failure=True,
                )
            try:
                launcher_fd = os.open(
                    resource_launcher.requested_path,
                    os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0),
                )
                launcher_info = os.fstat(launcher_fd)
                if (
                    (launcher_info.st_dev, launcher_info.st_ino, launcher_info.st_size)
                    != (
                        resource_launcher.device,
                        resource_launcher.inode,
                        resource_launcher.size,
                    )
                    or _sha256_fd(launcher_fd) != RESOURCE_LAUNCHER_SHA256
                ):
                    raise OSError("pre-exec resource launcher binding changed")
            except OSError as exc:
                for descriptor in (
                    input_fd,
                    executable_fd,
                    launcher_fd,
                    command_read,
                    command_write,
                    matrix_read,
                    matrix_write,
                    rhs_read,
                    rhs_write,
                    event_read,
                    event_write,
                    gate_read,
                    gate_write,
                    launch_read,
                    launch_write,
                ):
                    try:
                        os.close(descriptor)
                    except OSError:
                        pass
                self._stderr.close()
                self._temporary.cleanup()
                raise HypreNativeSessionError(
                    "pre-exec resource launcher changed before launch",
                    stage="session_prelaunch",
                    failure_type="input_race",
                    infrastructure_failure=True,
                ) from exc
            command = [
                exec_path_for_descriptor(launcher_fd),
                "--launch-gate-fd",
                str(launch_read),
                "--",
                *target_command,
            ]
        else:
            command = target_command
        if not factory.outer_resource_managed:
            # Do not substitute development defaults: the guard must enforce the
            # descriptor exactly.  ``no_time_budget`` deliberately carries null
            # action/workload limits while retaining its RSS and PID limits.
            if workload.budget.rss_limit_bytes is None:
                raise HypreNativeSessionError(
                    "inner-managed native execution lost its RSS limit",
                    stage="session_prelaunch",
                    failure_type="invalid_resource_contract",
                    infrastructure_failure=True,
                )
            self.resource_limits = NativeResourceLimits(
                memory_limit_bytes=workload.budget.rss_limit_bytes,
                wall_time_limit_sec=workload.budget.workload_timeout_sec,
                action_time_limit_sec=workload.budget.action_timeout_sec,
                workload_time_scope=workload.budget.deadline_scope,
            )
            self.guard = NativeResourceGuard(
                self.resource_limits,
                formal=factory.formal_resources,
                cgroup_parent=factory.cgroup_parent,
            )
        try:
            if self.guard is not None:
                self.guard.prepare()
            inherited = [
                input_fd,
                executable_fd,
                command_read,
                matrix_read,
                rhs_read,
                event_write,
                gate_read,
            ]
            if factory.formal_resources:
                inherited.extend((launcher_fd, launch_read))
            self.process = subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=self._stderr,
                pass_fds=tuple(inherited),
                env=environment,
                start_new_session=not factory.outer_resource_managed,
            )
            os.close(input_fd)
            os.close(executable_fd)
            os.close(command_read)
            os.close(matrix_read)
            os.close(rhs_read)
            os.close(event_write)
            os.close(gate_read)
            if factory.formal_resources:
                os.close(launcher_fd)
                os.close(launch_read)
            self._command_fd = command_write
            self._matrix_fd = matrix_write
            self._rhs_fd = rhs_write
            self._event_fd = event_read
            if self.guard is not None:
                self.guard.attach(self.process)
                baseline = self.guard.sample()
                baseline_violation = self.guard.violation(baseline)
                if baseline_violation is not None:
                    self.guard.terminate(self.process)
                    raise HypreNativeSessionError(
                        f"native resource limit exceeded before target exec: {baseline_violation.kind}",
                        stage="session_prelaunch",
                        failure_type=baseline_violation.kind,
                        infrastructure_failure=False,
                    )
                self.watchdog = NativeResourceWatchdog(self.guard, self.process)
                self.watchdog.start()
            if factory.formal_resources:
                _write_exact(launch_write, b"L")
                os.close(launch_write)
            _write_exact(gate_write, b"G")
            os.close(gate_write)
            event_type, sequence, payload = self._read_event(
                maximum_payload=MAX_JSON_BYTES,
                stage="session_prelaunch",
            )
            if event_type != _EVENT_HELLO or sequence != 0:
                raise self._protocol_error("native session did not begin with hello")
            self.hello = self._validate_hello(_strict_json(payload, label="session hello"))
            for binding in factory.bound_inputs:
                binding.verify(stage="session_postlaunch")
        except Exception as exc:
            for descriptor in (
                input_fd,
                executable_fd,
                launcher_fd,
                command_read,
                command_write,
                matrix_read,
                matrix_write,
                rhs_read,
                rhs_write,
                event_read,
                event_write,
                gate_read,
                gate_write,
                launch_read,
                launch_write,
            ):
                try:
                    os.close(descriptor)
                except OSError:
                    pass
            self._abort()
            if isinstance(exc, NativeSessionError):
                raise
            if isinstance(exc, NativeResourceGuardError):
                raise HypreNativeSessionError(
                    f"native resource guard could not start: {exc}",
                    stage="session_prelaunch",
                    failure_type="resource_monitor_failure",
                    infrastructure_failure=True,
                ) from exc
            if isinstance(exc, OSError):
                raise HypreNativeSessionError(
                    f"native process could not start: {exc}",
                    stage="session_prelaunch",
                    failure_type="native_process_failure",
                    infrastructure_failure=True,
                ) from exc
            raise

    @property
    def pid(self) -> int:
        return self.process.pid

    @property
    def current_phase(self) -> Mapping[str, Any] | None:
        try:
            value = _strict_json(
                self._phase_path.read_bytes(), label="native phase sidecar"
            )
            if set(value) != {"phase", "pid", "rhs_index", "setup_generation"}:
                return None
            if (
                type(value["phase"]) is not str
                or not value["phase"]
                or type(value["pid"]) is not int
                or value["pid"] != self.process.pid
                or (
                    value["rhs_index"] is not None
                    and (
                        type(value["rhs_index"]) is not int
                        or not 0 <= value["rhs_index"] < self.factory.rhs.shape[0]
                    )
                )
                or (
                    value["setup_generation"] is not None
                    and (
                        type(value["setup_generation"]) is not int
                        or value["setup_generation"] < 0
                    )
                )
            ):
                return None
            return value
        except (OSError, NativeSessionError):
            return None

    @property
    def wall_time_sec(self) -> float:
        snapshot = None if self.guard is None else self.guard.last_snapshot
        return (
            max(0.0, time.monotonic() - self._started_monotonic)
            if snapshot is None
            else float(snapshot.elapsed_wall_sec)
        )

    def _stderr_tail(self) -> str:
        try:
            self._stderr.flush()
            self._stderr.seek(0, os.SEEK_END)
            length = self._stderr.tell()
            self._stderr.seek(max(0, length - 4096), os.SEEK_SET)
            return self._stderr.read(4096).decode("utf-8", errors="replace")
        except (OSError, ValueError):
            return ""

    def _protocol_error(self, message: str) -> HypreNativeSessionError:
        return HypreNativeSessionError(
            message,
            stage="protocol",
            failure_type="native_protocol_mismatch",
            infrastructure_failure=True,
        )

    def _resource_or_process_error(self, *, stage: str, cause: BaseException) -> NativeSessionError:
        violation = None if self.watchdog is None else self.watchdog.violation
        if violation is not None:
            return HypreNativeSessionError(
                f"native resource limit exceeded: {violation.kind}",
                stage=stage,
                failure_type=violation.kind,
                infrastructure_failure=False,
            )
        if self.watchdog is not None and self.watchdog.monitor_error is not None:
            return HypreNativeSessionError(
                f"native resource monitor failed: {self.watchdog.monitor_error}",
                stage=stage,
                failure_type="resource_monitor_failure",
                infrastructure_failure=True,
            )
        returncode = self.process.poll()
        if self._action_open and returncode is not None:
            return HypreNativeSessionError(
                f"native action process exited at {stage} "
                f"(returncode={returncode}): {self._stderr_tail()}",
                stage=stage,
                failure_type="native_action_crash",
                infrastructure_failure=False,
                process_exitcode=returncode,
            )
        return HypreNativeSessionError(
            f"native process/protocol failure at {stage}: {cause}; {self._stderr_tail()}",
            stage=stage,
            failure_type="native_process_failure",
            infrastructure_failure=True,
            process_exitcode=returncode,
        )

    def _read_event(
        self, *, maximum_payload: int, stage: str
    ) -> tuple[int, int, bytes]:
        try:
            header = _read_exact(self._event_fd, _FRAME.size)
            magic, version, event_type, sequence, size, expected_sha256 = (
                _FRAME.unpack(header)
            )
            if (
                magic != _FRAME_MAGIC
                or version != SESSION_PROTOCOL_VERSION
                or size > maximum_payload
            ):
                raise ValueError("invalid event frame header")
            payload = _read_exact(self._event_fd, size)
            if hashlib.sha256(payload).digest() != expected_sha256:
                raise ValueError("event frame payload SHA-256 mismatch")
            return event_type, sequence, payload
        except (OSError, EOFError, ValueError) as exc:
            raise self._resource_or_process_error(stage=stage, cause=exc) from exc

    def _request(
        self,
        command_type: int,
        payload: bytes,
        *,
        expected_event: int,
        maximum_payload: int,
        stage: str,
        rhs_frame: bytes | None = None,
        matrix_frame_path: Path | None = None,
    ) -> bytes:
        if self._closed:
            raise HypreNativeSessionError(
                "native session is closed",
                stage=stage,
                failure_type="session_state_error",
                infrastructure_failure=True,
            )
        try:
            for binding in self.factory.bound_inputs:
                binding.verify(stage=f"{stage}_request_precheck")
        except NativeSessionError:
            self._abort()
            raise
        sequence = self._sequence
        self._sequence += 1
        if (command_type == _COMMAND_SOLVE) != (rhs_frame is not None):
            raise self._protocol_error(
                "exactly one RHS transfer frame is required for solve only"
            )
        if (command_type == _COMMAND_ADVANCE_MATRIX) != (
            matrix_frame_path is not None
        ):
            raise self._protocol_error(
                "exactly one matrix transfer frame is required for matrix advance only"
            )
        try:
            _write_exact(
                self._command_fd,
                _encode_frame(command_type, sequence, payload),
            )
            if rhs_frame is not None:
                _write_exact(self._rhs_fd, rhs_frame)
            if matrix_frame_path is not None:
                _write_file_exact(self._matrix_fd, matrix_frame_path)
            event_type, returned_sequence, response = self._read_event(
                maximum_payload=maximum_payload,
                stage=stage,
            )
        except (OSError, NativeSessionError) as exc:
            if isinstance(exc, NativeSessionError):
                raise
            raise self._resource_or_process_error(stage=stage, cause=exc) from exc
        if returned_sequence != sequence:
            raise self._protocol_error("native event sequence is inconsistent")
        try:
            for binding in self.factory.bound_inputs:
                binding.verify(stage=f"{stage}_response_preinterpretation")
        except NativeSessionError:
            self._abort()
            raise
        if event_type == _EVENT_ERROR:
            detail = _strict_json(response, label="native error")
            if set(detail) != {
                "command_type",
                "failure_class",
                "message",
                "schema_version",
                "sequence",
            } or (
                detail["schema_version"] != SESSION_ERROR_SCHEMA
                or type(detail["message"]) is not str
                or not detail["message"]
                or detail["failure_class"] != "session_integrity_failure"
                or type(detail["failure_class"]) is not str
                or type(detail["command_type"]) is not int
                or detail["command_type"] not in {
                    _COMMAND_BUILD,
                    _COMMAND_SOLVE,
                    _COMMAND_ACKNOWLEDGE,
                    _COMMAND_DROP,
                    _COMMAND_CLOSE,
                    _COMMAND_ADVANCE_MATRIX,
                }
                or type(detail["sequence"]) is not int
                or detail["sequence"] != sequence
            ):
                raise self._protocol_error("native error receipt schema drifted")
            self._abort()
            raise HypreNativeSessionError(
                f"native session integrity failure: {detail['message']}",
                stage=stage,
                failure_type="native_session_integrity_failure",
                infrastructure_failure=True,
            )
        if event_type != expected_event:
            raise self._protocol_error("native returned an unexpected event type")
        return response

    def _validate_hello(self, value: Mapping[str, Any]) -> dict[str, Any]:
        keys = {
            "assembly_time_sec",
            "backend_version",
            "hypre_commit",
            "hypre_version",
            "matrix_input_schema",
            "matrix_sha256",
            "mpi_ranks",
            "n",
            "nnz",
            "omp_threads",
            "peak_rss_bytes",
            "pid",
            "protocol_version",
            "rhs_resident_capacity",
            "rhs_transport_schema",
            "rhs_values_received",
            "schema_version",
        }
        if set(value) != keys:
            raise self._protocol_error("native hello schema drifted")
        if (
            value["schema_version"] != SESSION_HELLO_SCHEMA
            or type(value["schema_version"]) is not str
            or value["backend_version"] != HYPRE_NATIVE_BACKEND_VERSION
            or type(value["backend_version"]) is not str
            or value["hypre_commit"] != HYPRE_COMMIT
            or type(value["hypre_commit"]) is not str
            or value["hypre_version"] != HYPRE_VERSION
            or type(value["hypre_version"]) is not list
            or any(type(item) is not int for item in value["hypre_version"])
            or value["protocol_version"] != SESSION_PROTOCOL_VERSION
            or type(value["protocol_version"]) is not int
            or value["mpi_ranks"] != 1
            or type(value["mpi_ranks"]) is not int
            or value["omp_threads"] != 1
            or type(value["omp_threads"]) is not int
            or value["pid"] != self.process.pid
            or type(value["pid"]) is not int
            or value["n"] != self.factory.matrix.shape[0]
            or type(value["n"]) is not int
            or value["nnz"] != self.factory.matrix.nnz
            or type(value["nnz"]) is not int
            or value["matrix_input_schema"] != SESSION_MATRIX_SCHEMA
            or type(value["matrix_input_schema"]) is not str
            or value["matrix_sha256"] != self.workload.operator_sha256
            or type(value["matrix_sha256"]) is not str
            or value["rhs_transport_schema"] != SESSION_RHS_TRANSPORT_SCHEMA
            or type(value["rhs_transport_schema"]) is not str
            or value["rhs_resident_capacity"] != 1
            or type(value["rhs_resident_capacity"]) is not int
            or value["rhs_values_received"] != 0
            or type(value["rhs_values_received"]) is not int
            or type(value["peak_rss_bytes"]) is not int
            or value["peak_rss_bytes"] < 1
        ):
            raise self._protocol_error("native hello identity or dimensions drifted")
        try:
            _finite_nonnegative(value["assembly_time_sec"], label="assembly time")
        except ValueError as exc:
            raise self._protocol_error(str(exc)) from exc
        return dict(value)

    def _resource_provenance(self) -> dict[str, Any]:
        snapshot = None if self.guard is None else self.guard.last_snapshot
        provenance: dict[str, Any] = {
            "resource_enforcement_owner": (
                "outer_trusted_workload_worker"
                if self.factory.outer_resource_managed
                else "hypre_native_backend"
            ),
            "rss_excludes_controller_matrix_rhs_and_verification": True,
            "outer_resource_managed": self.factory.outer_resource_managed,
            "native_pid": self.process.pid,
            "phase": self.current_phase,
        }
        # An outer-managed backend has no authority to publish the worker's
        # resource-contract evidence.  The outer trusted worker records that
        # evidence through its controller-only RPC.  Here it receives only the
        # native getrusage diagnostic carried by the typed result field.
        if self.factory.outer_resource_managed:
            return provenance
        if self.resource_limits is None:
            raise HypreNativeSessionError(
                "inner-managed session has no resource-limit state",
                stage="protocol",
                failure_type="native_protocol_mismatch",
                infrastructure_failure=True,
            )
        provenance["declared_resource_limits"] = {
            "rss_limit_bytes": self.workload.budget.rss_limit_bytes,
            "rss_scope": self.workload.budget.rss_scope,
            "action_timeout_sec": self.workload.budget.action_timeout_sec,
            "workload_timeout_sec": self.workload.budget.workload_timeout_sec,
            "deadline_scope": self.workload.budget.deadline_scope,
        }
        provenance["enforced_native_resource_limits"] = {
            "memory_limit_bytes": self.resource_limits.memory_limit_bytes,
            "wall_time_limit_sec": self.resource_limits.wall_time_limit_sec,
            "action_time_limit_sec": self.resource_limits.action_time_limit_sec,
            "workload_time_scope": self.resource_limits.workload_time_scope,
        }
        if snapshot is not None:
            provenance["resource_evidence"] = {
                "current_bytes": snapshot.current_memory_bytes,
                "peak_bytes": snapshot.peak_memory_bytes,
                "task_count": snapshot.process_count,
                "elapsed_wall_sec": snapshot.elapsed_wall_sec,
                "workload_accounted_sec": snapshot.workload_accounted_sec,
                "scope": "native_process_tree",
                "formal": snapshot.formal,
                "method": snapshot.measurement_source,
                "metric_kind": (
                    "cgroup_v2_memory_peak_charge"
                    if snapshot.formal
                    else DEVELOPMENT_RSS_POLLING_METRIC
                ),
            }
        return provenance

    def begin_action(
        self,
        *,
        action_timeout_sec: float | None,
        workload_deadline_remaining_sec: float | None,
    ) -> None:
        if self._closed or self._action_open:
            raise HypreNativeSessionError(
                "native action boundary state is invalid",
                stage="action_boundary",
                failure_type="session_state_error",
                infrastructure_failure=True,
            )
        limits = [
            float(value)
            for value in (action_timeout_sec, workload_deadline_remaining_sec)
            if value is not None
        ]
        timeout = min(limits) if limits else None
        if self.watchdog is not None:
            try:
                self.watchdog.begin_action(timeout_sec=timeout)
            except NativeResourceGuardError as exc:
                raise HypreNativeSessionError(
                    f"cannot begin native action deadline: {exc}",
                    stage="action_boundary",
                    failure_type="resource_monitor_failure",
                    infrastructure_failure=True,
                ) from exc
        self._action_open = True

    def end_action(self) -> None:
        if not self._action_open:
            raise HypreNativeSessionError(
                "there is no open native action boundary",
                stage="action_boundary",
                failure_type="session_state_error",
                infrastructure_failure=True,
            )
        try:
            if self.watchdog is not None:
                self.watchdog.end_action()
        except NativeResourceGuardError as exc:
            raise HypreNativeSessionError(
                f"cannot end native action deadline: {exc}",
                stage="action_boundary",
                failure_type="resource_monitor_failure",
                infrastructure_failure=True,
            ) from exc
        finally:
            self._action_open = False

    def build_setup(
        self,
        configuration: Mapping[str, Any],
        *,
        setup_fingerprint_sha256: str,
    ) -> SetupBuildResult:
        if self._setup_active:
            raise HypreNativeSessionError(
                "build_setup requires no active setup",
                stage="setup",
                failure_type="session_state_error",
                infrastructure_failure=True,
            )
        normalized = self.factory.validate_configuration(configuration)
        expected_native_configuration_sha256 = (
            _effective_native_configuration_sha256(normalized)
        )
        dummy = Path(self._temporary.name)
        arguments = _command(
            executable=self.factory.executable.resolved_path,
            native_input=dummy / "unused-input",
            native_result=dummy / "unused-result",
            native_solution=dummy / "unused-solution",
            native_phase=self._phase_path,
            configuration=normalized,
            rhs_per_setup=1,
            initial_guess_policy="zero",
            trusted_spd=self.factory.trusted_spd,
            rtol=self.workload.target_rtol,
            atol=self.workload.target_atol,
            rhs_norm_floor=self.workload.rhs_near_zero_threshold,
        )
        response = self._request(
            _COMMAND_BUILD,
            _encode_build_arguments(arguments),
            expected_event=_EVENT_BUILD_RESULT,
            maximum_payload=MAX_JSON_BYTES,
            stage="setup",
        )
        value = _strict_json(response, label="native setup result")
        keys = {
            "effective_native_configuration_sha256",
            "failure_message",
            "generation",
            "peak_rss_bytes",
            "preconditioner",
            "receipts",
            "schema_version",
            "setup_rhs_state",
            "setup_time_sec",
            "solver",
            "status",
            "trusted_spd",
        }
        try:
            if set(value) != keys or value["schema_version"] != SESSION_BUILD_SCHEMA:
                raise ValueError("native setup schema drifted")
            expected_generation = self._generation + 1
            if (
                type(value["generation"]) is not int
                or value["generation"] != expected_generation
                or value["effective_native_configuration_sha256"]
                != expected_native_configuration_sha256
                or type(value["effective_native_configuration_sha256"]) is not str
                or value["status"]
                not in {"success", "numerical_setup_failure"}
                or type(value["status"]) is not str
                or value["solver"] != normalized["solver"]["method"]
                or type(value["solver"]) is not str
                or value["preconditioner"]
                != normalized["preconditioner"]["family"]
                or type(value["preconditioner"]) is not str
                or value["trusted_spd"] is not self.factory.trusted_spd
                or value["setup_rhs_state"] != "zero"
                or type(value["setup_rhs_state"]) is not str
                or type(value["peak_rss_bytes"]) is not int
                or value["peak_rss_bytes"] < 1
            ):
                raise ValueError("native setup identity or state drifted")
            setup_time = _finite_nonnegative(
                value["setup_time_sec"], label="setup_time_sec"
            )
            if value["status"] == "success":
                if value["failure_message"] is not None:
                    raise ValueError("successful native setup has a failure message")
                receipts = _validate_setter_receipts(
                    value["receipts"], generation=expected_generation
                )
            else:
                if (
                    type(value["failure_message"]) is not str
                    or not value["failure_message"]
                    or value["receipts"] != []
                ):
                    raise ValueError("failed native setup receipt is invalid")
                receipts = []
        except ValueError as exc:
            raise self._protocol_error(str(exc)) from exc
        self._generation = expected_generation
        if value["status"] == "numerical_setup_failure":
            self._setup_active = False
            raise HypreNativeSessionError(
                f"HYPRE numerical setup failed: {value['failure_message']}",
                stage="setup",
                failure_type="numerical_setup_failure",
                infrastructure_failure=False,
            )
        self._setup_active = True
        self._active_configuration = dict(configuration)
        self._setup_source_operator_sha256 = self.workload.operator_sha256
        return SetupBuildResult(
            setup_id=f"hypre-{self.process.pid}-{self._generation}-{setup_fingerprint_sha256[:16]}",
            setup_time_sec=setup_time,
            peak_rss_bytes=value["peak_rss_bytes"],
            effective_configuration=dict(configuration),
            provenance={
                "setup_generation": self._generation,
                "setter_receipts": receipts,
                "build_assurance": self.factory.build_assurance,
                "executable_sha256": self.factory.executable.sha256,
                "effective_native_configuration_sha256": value[
                    "effective_native_configuration_sha256"
                ],
                "matrix_assembly_time_sec": self.hello["assembly_time_sec"],
                "session_matrix_input_schema": self.hello["matrix_input_schema"],
                "session_matrix_sha256": self.hello["matrix_sha256"],
                "native_rhs_resident_capacity": self.hello[
                    "rhs_resident_capacity"
                ],
                "native_rhs_values_received_before_setup": self.hello[
                    "rhs_values_received"
                ],
                "rhs_transport_schema": self.hello["rhs_transport_schema"],
                "setup_rhs_state": value["setup_rhs_state"],
                **self._resource_provenance(),
            },
        )

    def advance_matrix(
        self,
        *,
        factory: "HypreNativeBackendFactory",
        workload: WorkloadDescriptor,
        target_sequence_position: int,
        recycle_dimension: int = 0,
    ) -> dict[str, Any]:
        """Advance one Q position while retaining the verified native setup.

        This is intentionally narrower than same-matrix ``reuse``.  The exact
        HYPRE process, Krylov object, and preconditioner object stay alive; the
        changed matrix is assembled in the same process and the old setup
        matrix remains resident for as long as the retained preconditioner may
        reference it.  Optional recycling uses the last acknowledged Arnoldi
        basis and is never inferred from a solution vector alone.
        """

        if not self._setup_active or self._action_open:
            raise HypreNativeSessionError(
                "matrix advance requires an idle session with an active setup",
                stage="matrix_advance",
                failure_type="session_state_error",
                infrastructure_failure=True,
            )
        if (
            isinstance(target_sequence_position, bool)
            or not isinstance(target_sequence_position, int)
            or target_sequence_position != self._matrix_sequence_position + 1
        ):
            raise HypreNativeSessionError(
                "matrix sequence position is not the immediate successor",
                stage="matrix_advance",
                failure_type="invalid_lifecycle_transition",
                infrastructure_failure=True,
            )
        if (
            isinstance(recycle_dimension, bool)
            or not isinstance(recycle_dimension, int)
            or recycle_dimension < 0
            or recycle_dimension > np.iinfo(np.int32).max
        ):
            raise HypreNativeSessionError(
                "Krylov recycle dimension is outside HYPRE_Int",
                stage="matrix_advance",
                failure_type="invalid_lifecycle_transition",
                infrastructure_failure=True,
            )
        active_configuration = self._active_configuration
        if active_configuration is None:
            raise HypreNativeSessionError(
                "matrix advance lost the active native configuration",
                stage="matrix_advance",
                failure_type="session_state_error",
                infrastructure_failure=True,
            )
        method = str(dict(active_configuration.get("solver") or {}).get("method"))
        preconditioner = str(
            dict(active_configuration.get("preconditioner") or {}).get("family")
        )
        krylov_dim = int(
            dict(active_configuration.get("solver") or {}).get("krylov_dim") or 0
        )
        if preconditioner == "none":
            raise HypreNativeSessionError(
                "cross-matrix setup reuse requires a material preconditioner",
                stage="matrix_advance",
                failure_type="unsupported_lifecycle_transition",
            )
        if recycle_dimension and (
            method not in {"gmres", "fgmres"}
            or recycle_dimension > krylov_dim
        ):
            raise HypreNativeSessionError(
                "Krylov recycling requires GMRES/FGMRES and dimension <= krylov_dim",
                stage="matrix_advance",
                failure_type="unsupported_lifecycle_transition",
            )
        live_handles = tuple(self._latest_handle_for_rhs.values())
        if not live_handles or any(
            handle_id not in self._verified_solution_values
            for handle_id in live_handles
        ):
            raise HypreNativeSessionError(
                "matrix advance requires a verifier-accepted prior solution",
                stage="matrix_advance",
                failure_type="invalid_lifecycle_transition",
                infrastructure_failure=True,
            )
        for binding in factory.bound_inputs:
            binding.verify(stage="matrix_advance_precheck")
        same_native_build = (
            factory.executable.sha256 == self.factory.executable.sha256
            and (
                None
                if factory.receipt_binding is None
                else factory.receipt_binding.sha256
            )
            == (
                None
                if self.factory.receipt_binding is None
                else self.factory.receipt_binding.sha256
            )
            and factory.capabilities.build_identity_sha256
            == self.factory.capabilities.build_identity_sha256
        )
        same_contract = (
            factory.matrix.shape == self.factory.matrix.shape
            and factory.rhs.shape == self.factory.rhs.shape
            and factory.trusted_spd is self.factory.trusted_spd
            and factory.formal_resources is self.factory.formal_resources
            and factory.outer_resource_managed is self.factory.outer_resource_managed
            and workload.coordinate_system_sha256
            == self.workload.coordinate_system_sha256
            and workload.target_rtol == self.workload.target_rtol
            and workload.target_atol == self.workload.target_atol
            and workload.rhs_near_zero_threshold
            == self.workload.rhs_near_zero_threshold
            and workload.budget.rss_limit_bytes
            == self.workload.budget.rss_limit_bytes
            and workload.budget.rss_scope == self.workload.budget.rss_scope
            and workload.budget.deadline_scope
            == self.workload.budget.deadline_scope
        )
        if not same_native_build or not same_contract:
            raise HypreNativeSessionError(
                "cross-matrix native build, coordinates, shape, or resource contract drifted",
                stage="matrix_advance",
                failure_type="workload_binding_mismatch",
                infrastructure_failure=True,
            )
        if workload.operator_sha256 == self.workload.operator_sha256:
            raise HypreNativeSessionError(
                "cross-matrix advance requires a changed operator",
                stage="matrix_advance",
                failure_type="invalid_lifecycle_transition",
                infrastructure_failure=True,
            )
        _write_session_matrix_input(
            self._matrix_update_path,
            factory.matrix,
            operator_sha256=workload.operator_sha256,
        )
        command = _ADVANCE_MATRIX_COMMAND.pack(
            target_sequence_position,
            factory.matrix.shape[0],
            factory.matrix.nnz,
            1,
            recycle_dimension,
            _digest_bytes(workload.operator_sha256, label="operator_sha256"),
        )
        response = self._request(
            _COMMAND_ADVANCE_MATRIX,
            command,
            expected_event=_EVENT_MATRIX_ADVANCED,
            maximum_payload=MAX_JSON_BYTES,
            stage="matrix_advance",
            matrix_frame_path=self._matrix_update_path,
        )
        value = _strict_json(response, label="native matrix-advance result")
        keys = {
            "assembly_time_sec",
            "krylov_recycle_dimension_available",
            "krylov_recycle_dimension_requested",
            "matrix_sha256",
            "n",
            "nnz",
            "prior_matrix_sha256",
            "schema_version",
            "sequence_position",
            "setup_reused",
            "setup_source_matrix_sha256",
        }
        try:
            if (
                set(value) != keys
                or value["schema_version"] != SESSION_MATRIX_ADVANCE_SCHEMA
                or value["sequence_position"] != target_sequence_position
                or value["matrix_sha256"] != workload.operator_sha256
                or value["prior_matrix_sha256"] != self.workload.operator_sha256
                or value["n"] != factory.matrix.shape[0]
                or value["nnz"] != factory.matrix.nnz
                or value["setup_reused"] is not True
                or value["setup_source_matrix_sha256"]
                != self._setup_source_operator_sha256
                or value["krylov_recycle_dimension_requested"]
                != recycle_dimension
                or type(value["krylov_recycle_dimension_available"]) is not int
                or value["krylov_recycle_dimension_available"] < 0
                or (
                    recycle_dimension > 0
                    and value["krylov_recycle_dimension_available"] < 1
                )
            ):
                raise ValueError("native matrix-advance identity or lifecycle drifted")
            assembly_time = _finite_nonnegative(
                value["assembly_time_sec"], label="assembly_time_sec"
            )
        except ValueError as exc:
            raise self._protocol_error(str(exc)) from exc
        for handle_id in live_handles:
            self._external_handle_values[handle_id] = self._verified_solution_values[
                handle_id
            ]
        prior_operator = self.workload.operator_sha256
        self._prior_operator_sha256 = prior_operator
        self.factory = factory
        self.workload = workload
        self.capabilities = factory.capabilities
        self._bound_factories.append(factory)
        self._matrix_sequence_position = target_sequence_position
        self._active_recycle_dimension = recycle_dimension
        return {
            **value,
            "assembly_time_sec": assembly_time,
            "lifecycle_assurance": "same_process_retained_setup",
        }

    def drop_setup(self) -> None:
        if not self._setup_active:
            raise HypreNativeSessionError(
                "drop_setup requires an active setup",
                stage="drop_setup",
                failure_type="session_state_error",
                infrastructure_failure=True,
            )
        response = self._request(
            _COMMAND_DROP,
            b"",
            expected_event=_EVENT_DROPPED,
            maximum_payload=1024,
            stage="drop_setup",
        )
        if _strict_json(response, label="native drop result") != {"status": "dropped"}:
            raise self._protocol_error("native drop receipt is invalid")
        self._setup_active = False
        self._active_configuration = None
        self._active_recycle_dimension = 0
        self._setup_source_operator_sha256 = None

    def solve_block(
        self,
        rhs_ordinals: Sequence[int],
        *,
        initial_guess_handles: Sequence[VerifiedSolutionHandle | None],
    ) -> BlockSolveResult:
        ordinals = tuple(rhs_ordinals)
        handles = tuple(initial_guess_handles)
        if not self._setup_active or len(ordinals) != 1 or len(handles) != 1:
            raise HypreNativeSessionError(
                "HYPRE session accepts exactly one RHS with an active setup",
                stage="solve",
                failure_type="session_state_error",
                infrastructure_failure=True,
            )
        ordinal = ordinals[0]
        if type(ordinal) is not int or not 0 <= ordinal < self.factory.rhs.shape[0]:
            raise HypreNativeSessionError(
                "RHS ordinal is outside the bound workload",
                stage="solve",
                failure_type="invalid_rhs_request",
            )
        source = -1
        requested_recycle_dimension = self._active_recycle_dimension
        external_initial_guess: np.ndarray | None = None
        handle = handles[0]
        if handle is not None:
            operator_is_current = (
                handle.operator_sha256 == self.workload.operator_sha256
            )
            operator_is_immediate_prior = (
                self._matrix_sequence_position > 0
                and handle.operator_sha256 == self._prior_operator_sha256
                and handle.handle_id in self._external_handle_values
            )
            if (
                not (operator_is_current or operator_is_immediate_prior)
                or handle.coordinate_system_sha256
                != self.workload.coordinate_system_sha256
                or self._handle_sources.get(handle.handle_id) != handle.rhs_ordinal
                or self._latest_handle_for_rhs.get(handle.rhs_ordinal)
                != handle.handle_id
            ):
                raise HypreNativeSessionError(
                    "initial-guess handle is not a live verified native solution",
                    stage="solve",
                    failure_type="invalid_solution_handle",
                    infrastructure_failure=True,
                )
            external_initial_guess = self._external_handle_values.get(
                handle.handle_id
            )
            source = -2 if external_initial_guess is not None else handle.rhs_ordinal
        rhs = self.factory.rhs[ordinal]
        solve_command, rhs_frame = _encode_rhs_transfer(
            ordinal=ordinal,
            source_ordinal=source,
            rhs=rhs,
            expected_sha256=self.workload.rhs_sha256[ordinal],
            external_initial_guess=external_initial_guess,
        )
        response = self._request(
            _COMMAND_SOLVE,
            solve_command,
            expected_event=_EVENT_SOLVE_RESULT,
            maximum_payload=MAX_JSON_BYTES + 8 * self.factory.matrix.shape[0] + 8,
            stage="solve",
            rhs_frame=rhs_frame,
        )
        if len(response) < _U64.size:
            raise self._protocol_error("native solve response is truncated")
        json_size = _U64.unpack_from(response)[0]
        expected_size = _U64.size + json_size + 8 * self.factory.matrix.shape[0]
        if json_size > MAX_JSON_BYTES or len(response) != expected_size:
            raise self._protocol_error("native solve response length is inconsistent")
        metadata = _strict_json(
            response[_U64.size : _U64.size + json_size],
            label="native solve metadata",
        )
        solution = np.frombuffer(
            response,
            dtype="<f8",
            count=self.factory.matrix.shape[0],
            offset=_U64.size + json_size,
        ).copy()
        keys = {
            "cross_matrix_setup_reused",
            "generation",
            "hypre_return_code",
            "initial_guess_effective",
            "initial_guess_source_kind",
            "initial_guess_source_rhs",
            "iterations",
            "krylov_recycle_dimension_requested",
            "krylov_recycle_dimension_used",
            "krylov_recycle_residual_after",
            "krylov_recycle_residual_before",
            "library_relative_residual",
            "matrix_sequence_position",
            "native_residual_norm",
            "native_rhs_norm",
            "native_true_relative_residual",
            "native_verified",
            "peak_rss_bytes",
            "rhs_element_count",
            "rhs_index",
            "rhs_sha256",
            "rhs_transport_schema",
            "schema_version",
            "setup_source_matrix_sha256",
            "solve_time_sec",
            "status",
        }
        try:
            if set(metadata) != keys or metadata["schema_version"] != SESSION_SOLVE_SCHEMA:
                raise ValueError("native solve metadata schema drifted")
            if (
                type(metadata["generation"]) is not int
                or metadata["generation"] != self._generation
                or type(metadata["rhs_index"]) is not int
                or metadata["rhs_index"] != ordinal
                or metadata["rhs_element_count"] != self.factory.matrix.shape[0]
                or type(metadata["rhs_element_count"]) is not int
                or metadata["rhs_sha256"] != self.workload.rhs_sha256[ordinal]
                or type(metadata["rhs_sha256"]) is not str
                or metadata["rhs_transport_schema"]
                != SESSION_RHS_TRANSPORT_SCHEMA
                or type(metadata["rhs_transport_schema"]) is not str
                or metadata["initial_guess_source_rhs"]
                != (None if source < 0 else source)
                or metadata["initial_guess_effective"]
                != ("zero" if source == -1 else "previous_verified")
                or metadata["initial_guess_source_kind"] != (
                    "none"
                    if source == -1
                    else "external_verified_q_plus_recycled_krylov"
                    if source == -2 and requested_recycle_dimension > 0
                    else "external_verified_q"
                    if source == -2
                    else "same_session_rhs"
                )
                or metadata["status"]
                not in {
                    "success",
                    "nonconvergence",
                    "diverged",
                    "native_solver_failure",
                }
                or type(metadata["status"]) is not str
                or type(metadata["initial_guess_effective"]) is not str
                or type(metadata["native_verified"]) is not bool
                or type(metadata["iterations"]) is not int
                or metadata["iterations"] < 0
                or type(metadata["hypre_return_code"]) is not int
                or type(metadata["peak_rss_bytes"]) is not int
                or metadata["peak_rss_bytes"] < 1
                or metadata["cross_matrix_setup_reused"]
                is not (self._matrix_sequence_position > 0)
                or metadata["matrix_sequence_position"]
                != self._matrix_sequence_position
                or metadata["setup_source_matrix_sha256"]
                != self._setup_source_operator_sha256
                or metadata["krylov_recycle_dimension_requested"]
                != requested_recycle_dimension
                or type(metadata["krylov_recycle_dimension_used"]) is not int
                or not 0
                <= metadata["krylov_recycle_dimension_used"]
                <= requested_recycle_dimension
                or (
                    requested_recycle_dimension > 0
                    and metadata["krylov_recycle_dimension_used"] < 1
                )
            ):
                raise ValueError("native solve metadata identity or types drifted")
            solve_time = _finite_nonnegative(
                metadata["solve_time_sec"], label="solve_time_sec"
            )
            library_residual = _optional_finite_nonnegative(
                metadata["library_relative_residual"],
                label="library_relative_residual",
            )
            native_residual = _optional_finite_nonnegative(
                metadata["native_residual_norm"], label="native_residual_norm"
            )
            native_rhs_norm = _optional_finite_nonnegative(
                metadata["native_rhs_norm"], label="native_rhs_norm"
            )
            native_relative = _optional_finite_nonnegative(
                metadata["native_true_relative_residual"],
                label="native_true_relative_residual",
            )
            recycle_before = _optional_finite_nonnegative(
                metadata["krylov_recycle_residual_before"],
                label="krylov_recycle_residual_before",
            )
            recycle_after = _optional_finite_nonnegative(
                metadata["krylov_recycle_residual_after"],
                label="krylov_recycle_residual_after",
            )
            if (
                (metadata["initial_guess_effective"] == "zero")
                != (metadata["initial_guess_source_kind"] == "none")
                or metadata["initial_guess_effective"]
                not in {"zero", "previous_verified"}
                or (
                    metadata["initial_guess_source_kind"] == "same_session_rhs"
                    and (
                        type(metadata["initial_guess_source_rhs"]) is not int
                        or not 0
                        <= metadata["initial_guess_source_rhs"]
                        < self.factory.rhs.shape[0]
                    )
                )
                or (
                    metadata["initial_guess_source_kind"]
                    in {
                        "none",
                        "external_verified_q",
                        "external_verified_q_plus_recycled_krylov",
                    }
                    and metadata["initial_guess_source_rhs"] is not None
                )
                or ((native_residual is None) != (native_rhs_norm is None))
                or ((native_residual is None) != (native_relative is None))
                or ((recycle_before is None) != (requested_recycle_dimension == 0))
                or ((recycle_after is None) != (requested_recycle_dimension == 0))
                or (
                    recycle_before is not None
                    and recycle_after is not None
                    and recycle_after > recycle_before * (1.0 + 1.0e-10) + 1.0e-14
                )
            ):
                raise ValueError("native solve metadata diagnostics drifted")
        except ValueError as exc:
            self._acknowledge(ordinal, accepted=False)
            raise self._protocol_error(str(exc)) from exc
        verify_started = time.monotonic()
        rhs_norm = stable_l2_norm(rhs)
        denominator = max(rhs_norm, self.workload.rhs_near_zero_threshold)
        finite = bool(np.all(np.isfinite(solution)))
        if finite:
            residual_norm = stable_l2_norm(self.factory.matrix @ solution - rhs)
            relative = residual_norm / denominator
            finite = math.isfinite(residual_norm) and math.isfinite(relative)
        else:
            residual_norm = math.inf
            relative = math.inf
        threshold = max(
            self.workload.target_atol,
            self.workload.target_rtol * denominator,
        )
        residual_quality = residual_norm / threshold if finite else math.inf
        residual_verified = bool(
            finite and math.isfinite(residual_quality) and residual_quality <= 1.0
        )
        accepted = _solve_acceptance(
            status=metadata["status"],
            native_verified=metadata["native_verified"],
            residual_verified=residual_verified,
        )
        verify_time = time.monotonic() - verify_started
        if finite and (
            native_residual is None
            or native_rhs_norm is None
            or native_relative is None
        ):
            self._acknowledge(ordinal, accepted=False)
            raise HypreNativeSessionError(
                "native residual evidence is incomplete",
                stage="verify",
                failure_type="native_protocol_mismatch",
                infrastructure_failure=True,
            )
        residual_metrics_agree = bool(
            finite
            and _residual_metrics_agree(
                operator_frobenius_norm=float(
                    self.workload.public_problem["operator_norms"][
                        "frobenius_norm"
                    ]
                ),
                max_row_nnz=int(self.workload.public_problem["row_nnz"]["max"]),
                dimension=int(self.factory.matrix.shape[0]),
                solution_norm=stable_l2_norm(solution),
                rhs_floor=self.workload.rhs_near_zero_threshold,
                python_residual_norm=residual_norm,
                python_rhs_norm=rhs_norm,
                python_relative_residual=relative,
                native_residual_norm=native_residual,
                native_rhs_norm=native_rhs_norm,
                native_relative_residual=native_relative,
            )
        )
        if finite and not residual_metrics_agree:
            self._acknowledge(ordinal, accepted=False)
            raise HypreNativeSessionError(
                "native/Python residual values disagree",
                stage="verify",
                failure_type="verification_mismatch",
                infrastructure_failure=True,
            )
        if (
            metadata["status"] != "native_solver_failure"
            and (metadata["status"] == "success") is not metadata["native_verified"]
        ):
            self._acknowledge(ordinal, accepted=False)
            raise HypreNativeSessionError(
                "native status disagrees with native true-residual verification",
                stage="verify",
                failure_type="verification_mismatch",
                infrastructure_failure=True,
            )
        if metadata["status"] == "native_solver_failure":
            self._acknowledge(ordinal, accepted=False)
            raise HypreNativeSessionError(
                "HYPRE reported a fatal non-convergence-independent error",
                stage="solve",
                failure_type="native_solver_failure",
                infrastructure_failure=False,
            )
        if not finite:
            self._acknowledge(ordinal, accepted=False)
            raise HypreNativeSessionError(
                "HYPRE returned a non-finite solution or true residual",
                stage="verify",
                failure_type="nonfinite_solution",
                infrastructure_failure=False,
            )
        self._acknowledge(ordinal, accepted=accepted)

        status = "success" if accepted else "nonconvergence"
        diagnostics = {
            "cross_matrix_setup_reused": metadata["cross_matrix_setup_reused"],
            "setup_generation": self._generation,
            "setup_source_matrix_sha256": metadata[
                "setup_source_matrix_sha256"
            ],
            "matrix_sequence_position": metadata["matrix_sequence_position"],
            "krylov_recycle_dimension_requested": metadata[
                "krylov_recycle_dimension_requested"
            ],
            "krylov_recycle_dimension_used": metadata[
                "krylov_recycle_dimension_used"
            ],
            "krylov_recycle_residual_before": recycle_before,
            "krylov_recycle_residual_after": recycle_after,
            "initial_guess_effective": metadata["initial_guess_effective"],
            "initial_guess_source_kind": metadata["initial_guess_source_kind"],
            "initial_guess_source_rhs": metadata["initial_guess_source_rhs"],
            "hypre_return_code": metadata["hypre_return_code"],
            "library_relative_residual": library_residual,
            "native_residual_norm": native_residual,
            "native_rhs_norm": native_rhs_norm,
            "native_true_relative_residual": native_relative,
            "native_verified": metadata["native_verified"],
            "native_status": metadata["status"],
            "rhs_element_count": metadata["rhs_element_count"],
            "rhs_sha256": metadata["rhs_sha256"],
            "rhs_transport_schema": metadata["rhs_transport_schema"],
            "solution_sha256": canonical_array_sha256(solution),
        }
        receipt_sha = rhs_typed_evidence_sha256(
            rhs_ordinal=ordinal,
            status=status,
            verified_converged=accepted,
            true_residual_norm=residual_norm,
            rhs_scale_norm=denominator,
            true_relative_residual=relative,
            target_residual_norm=threshold,
            quality_ratio=residual_quality,
            iterations=metadata["iterations"],
            diagnostics=diagnostics,
        )
        solution_handle: VerifiedSolutionHandle | None = None
        if accepted:
            handle_id = f"hypre-{self.process.pid}-{ordinal}-{receipt_sha[:20]}"
            solution_handle = VerifiedSolutionHandle(
                handle_id=handle_id,
                rhs_ordinal=ordinal,
                operator_sha256=self.workload.operator_sha256,
                coordinate_system_sha256=str(
                    self.workload.coordinate_system_sha256
                ),
                source_receipt_sha256=receipt_sha,
            )
            prior = self._latest_handle_for_rhs.get(ordinal)
            if prior is not None:
                self._handle_sources.pop(prior, None)
                self._external_handle_values.pop(prior, None)
                self._verified_solution_values.pop(prior, None)
            self._handle_sources[handle_id] = ordinal
            self._latest_handle_for_rhs[ordinal] = handle_id
            retained_solution = np.ascontiguousarray(solution, dtype=np.float64)
            retained_solution.setflags(write=False)
            self._verified_solution_values[handle_id] = retained_solution
        rhs_result = RHSResult(
            rhs_ordinal=ordinal,
            status=status,
            verified_converged=accepted,
            true_residual_norm=residual_norm,
            rhs_scale_norm=denominator,
            true_relative_residual=relative,
            target_residual_norm=threshold,
            quality_ratio=residual_quality,
            iterations=metadata["iterations"],
            solution_handle=solution_handle,
            diagnostics=diagnostics,
            private_solution_values=(solution if accepted else None),
        )
        return BlockSolveResult(
            rhs_results=(rhs_result,),
            solve_time_sec=solve_time,
            verify_time_sec=verify_time,
            peak_rss_bytes=metadata["peak_rss_bytes"],
            native_call_count=1,
            provenance={
                "setup_generation": self._generation,
                "build_assurance": self.factory.build_assurance,
                "rhs_transport_schema": metadata["rhs_transport_schema"],
                **self._resource_provenance(),
            },
        )

    def _acknowledge(self, ordinal: int, *, accepted: bool) -> None:
        response = self._request(
            _COMMAND_ACKNOWLEDGE,
            _I64_PAIR.pack(ordinal, int(accepted)),
            expected_event=_EVENT_ACKNOWLEDGED,
            maximum_payload=1024,
            stage="verify_acknowledgement",
        )
        value = _strict_json(response, label="native acknowledgement")
        if value != {"accepted": accepted, "rhs_index": ordinal}:
            raise self._protocol_error("native acknowledgement receipt drifted")

    def close(self) -> None:
        if self._closed:
            return
        if self._action_open:
            try:
                self.end_action()
            except NativeSessionError:
                pass
        try:
            response = self._request(
                _COMMAND_CLOSE,
                b"",
                expected_event=_EVENT_CLOSED,
                maximum_payload=1024,
                stage="close",
            )
            if _strict_json(response, label="native close result") != {"status": "closed"}:
                raise self._protocol_error("native close receipt is invalid")
            self.process.wait(timeout=30.0)
            if self.process.returncode != 0:
                raise self._resource_or_process_error(
                    stage="close", cause=RuntimeError("nonzero process exit")
                )
            if self.watchdog is not None:
                self.watchdog.stop()
                self.watchdog.raise_if_failed()
            if self.guard is not None and self.guard.formal:
                final_snapshot = self.guard.sample(
                    after_attached_process_exit=True
                )
                final_violation = self.guard.violation(final_snapshot)
                if final_violation is not None:
                    raise HypreNativeSessionError(
                        f"native resource limit exceeded at close: {final_violation.kind}",
                        stage="close",
                        failure_type=final_violation.kind,
                        infrastructure_failure=False,
                    )
            for binding in self.factory.bound_inputs:
                binding.verify(stage="session_close")
            for prior_factory in self._bound_factories[:-1]:
                for binding in prior_factory.bound_inputs:
                    binding.verify(stage="session_close_prior_q_binding")
        except (subprocess.TimeoutExpired, NativeResourceGuardError) as exc:
            self._abort()
            if isinstance(exc, NativeResourceGuardError):
                raise self._resource_or_process_error(stage="close", cause=exc) from exc
            raise HypreNativeSessionError(
                "native session did not close in time",
                stage="close",
                failure_type="native_process_failure",
                infrastructure_failure=True,
            ) from exc
        finally:
            self._closed = True
            for descriptor in (
                self._command_fd,
                self._matrix_fd,
                self._rhs_fd,
                self._event_fd,
            ):
                try:
                    os.close(descriptor)
                except OSError:
                    pass
            if self.watchdog is not None:
                try:
                    self.watchdog.close()
                except NativeResourceGuardError:
                    pass
            self._stderr.close()
            self._temporary.cleanup()

    def _abort(self) -> None:
        process = getattr(self, "process", None)
        guard = getattr(self, "guard", None)
        if process is not None and process.poll() is None:
            try:
                if guard is not None:
                    guard.terminate(process)
                else:
                    process.kill()
                    process.wait(timeout=5.0)
            except (NativeResourceGuardError, subprocess.TimeoutExpired):
                pass
        watchdog = getattr(self, "watchdog", None)
        if watchdog is not None:
            try:
                watchdog.close()
            except NativeResourceGuardError:
                pass
        elif guard is not None:
            try:
                guard.close()
            except NativeResourceGuardError:
                pass
        for name in ("_command_fd", "_matrix_fd", "_rhs_fd", "_event_fd"):
            descriptor = getattr(self, name, None)
            if descriptor is not None:
                try:
                    os.close(descriptor)
                except OSError:
                    pass
        stderr = getattr(self, "_stderr", None)
        if stderr is not None:
            try:
                stderr.close()
            except OSError:
                pass
        temporary = getattr(self, "_temporary", None)
        if temporary is not None:
            temporary.cleanup()
        self._closed = True


class HypreNativeBackendFactory:
    """Bind exact matrix/RHS/build bytes and open persistent guarded sessions."""

    @classmethod
    def _from_prevalidated_shared_inputs(
        cls,
        shared_inputs: _PrevalidatedSharedWorkloadInputs,
        **kwargs: Any,
    ) -> "HypreNativeBackendFactory":
        """Construct the worker-owned factory without decoding A/B again."""

        if type(shared_inputs) is not _PrevalidatedSharedWorkloadInputs:
            raise HypreNativeSessionError(
                "shared inputs must come from the trusted workload loader",
                stage="bind",
                failure_type="invalid_shared_input",
                infrastructure_failure=True,
            )
        return cls(
            matrix_path=shared_inputs.matrix_binding.requested_path,
            rhs_path=shared_inputs.rhs_binding.requested_path,
            _prevalidated_shared_inputs=shared_inputs,
            **kwargs,
        )

    def __init__(
        self,
        *,
        matrix_path: Path,
        rhs_path: Path,
        executable: Path,
        trusted_spd: bool,
        receipt_path: Path | None = None,
        formal_resources: bool = False,
        cgroup_parent: Path | None = None,
        resource_launcher_path: Path | None = None,
        outer_resource_managed: bool = False,
        imported_verified_solutions: Mapping[
            int, tuple[VerifiedSolutionHandle, np.ndarray]
        ] | None = None,
        initial_sequence_position: int = 0,
        _prevalidated_shared_inputs: (
            _PrevalidatedSharedWorkloadInputs | None
        ) = None,
    ) -> None:
        if type(trusted_spd) is not bool:
            raise HypreNativeSessionError(
                "trusted_spd must be boolean",
                stage="bind",
                failure_type="invalid_trust_metadata",
            )
        if type(formal_resources) is not bool or type(outer_resource_managed) is not bool:
            raise HypreNativeSessionError(
                "resource-management mode flags must be boolean",
                stage="bind",
                failure_type="invalid_resource_mode",
            )
        if formal_resources and outer_resource_managed:
            raise HypreNativeSessionError(
                "inner formal resources and outer-managed resources are mutually exclusive",
                stage="bind",
                failure_type="invalid_resource_mode",
            )
        self.matrix_binding = _BoundFile.bind(matrix_path, label="matrix input")
        self.rhs_binding = _BoundFile.bind(rhs_path, label="RHS input")
        self.executable = _BoundFile.bind(
            executable, label="native executable", executable=True
        )
        self.receipt_binding = (
            None
            if receipt_path is None
            else _BoundFile.bind(receipt_path, label="native build receipt")
        )
        self.resource_launcher = (
            None
            if resource_launcher_path is None
            else _BoundFile.bind(
                resource_launcher_path,
                label="native pre-exec resource launcher",
                executable=True,
            )
        )
        self.bound_inputs = tuple(
            item
            for item in (
                self.matrix_binding,
                self.rhs_binding,
                self.executable,
                self.receipt_binding,
                self.resource_launcher,
            )
            if item is not None
        )
        _assert_distinct_bindings(self.bound_inputs)
        self.identity = _identity_probe(self.executable)
        for binding in self.bound_inputs:
            binding.verify(stage="decode_precheck")
        if _prevalidated_shared_inputs is None:
            self.matrix = load_matrix(matrix_path)
            self.rhs = load_rhs_matrix(rhs_path, n=self.matrix.shape[0])
            self._prevalidated_shared_inputs = None
        else:
            shared = _prevalidated_shared_inputs
            try:
                shared.revalidate()
            except WorkloadInputError as exc:
                raise HypreNativeSessionError(
                    "prevalidated shared matrix/RHS failed revalidation",
                    stage="bind",
                    failure_type="invalid_shared_input",
                    infrastructure_failure=True,
                ) from exc
            expected_matrix_binding = (
                shared.matrix_binding.requested_path,
                shared.matrix_binding.resolved_path,
                shared.matrix_binding.device,
                shared.matrix_binding.inode,
                shared.matrix_binding.size,
                shared.matrix_binding.sha256,
            )
            observed_matrix_binding = (
                self.matrix_binding.requested_path,
                self.matrix_binding.resolved_path,
                self.matrix_binding.device,
                self.matrix_binding.inode,
                self.matrix_binding.size,
                self.matrix_binding.sha256,
            )
            expected_rhs_binding = (
                shared.rhs_binding.requested_path,
                shared.rhs_binding.resolved_path,
                shared.rhs_binding.device,
                shared.rhs_binding.inode,
                shared.rhs_binding.size,
                shared.rhs_binding.sha256,
            )
            observed_rhs_binding = (
                self.rhs_binding.requested_path,
                self.rhs_binding.resolved_path,
                self.rhs_binding.device,
                self.rhs_binding.inode,
                self.rhs_binding.size,
                self.rhs_binding.sha256,
            )
            if (
                observed_matrix_binding != expected_matrix_binding
                or observed_rhs_binding != expected_rhs_binding
            ):
                raise HypreNativeSessionError(
                    "shared matrix/RHS file binding does not match factory paths",
                    stage="bind",
                    failure_type="input_binding_mismatch",
                    infrastructure_failure=True,
                )
            int_max = int(np.iinfo(np.int32).max)
            if (
                shared.matrix.shape[0] > int_max
                or shared.matrix.nnz > int_max
                or shared.rhs_values.shape[1] > int_max
                or np.any(np.diff(shared.matrix.indptr) > int_max)
            ):
                raise HypreNativeSessionError(
                    "shared inputs exceed the pinned 32-bit HYPRE build",
                    stage="bind",
                    failure_type="invalid_shared_input",
                    infrastructure_failure=True,
                )
            self.matrix = shared.matrix
            self.rhs = shared.rhs_values.T
            if (
                not np.shares_memory(self.rhs, shared.rhs_values)
                or not self.rhs.flags.c_contiguous
                or self.rhs.flags.writeable
            ):
                raise HypreNativeSessionError(
                    "shared RHS transpose must be a read-only contiguous view",
                    stage="bind",
                    failure_type="invalid_shared_input",
                    infrastructure_failure=True,
                )
            self._prevalidated_shared_inputs = shared
        for binding in self.bound_inputs:
            binding.verify(stage="decode_postcheck")
        imported: dict[int, tuple[VerifiedSolutionHandle, np.ndarray]] = {}
        for ordinal, item in dict(imported_verified_solutions or {}).items():
            if (
                isinstance(ordinal, bool)
                or not isinstance(ordinal, int)
                or not 0 <= ordinal < self.rhs.shape[0]
                or not isinstance(item, tuple)
                or len(item) != 2
                or not isinstance(item[0], VerifiedSolutionHandle)
            ):
                raise HypreNativeSessionError(
                    "imported verified solution metadata is invalid",
                    stage="bind",
                    failure_type="invalid_solution_handle",
                    infrastructure_failure=True,
                )
            handle, raw_values = item
            values = np.asarray(raw_values)
            if (
                handle.rhs_ordinal != ordinal
                or handle.operator_sha256
                != (
                    _prevalidated_shared_inputs.descriptor.operator_sha256
                    if _prevalidated_shared_inputs is not None
                    else canonical_csr_sha256(self.matrix.copy())
                )
                or values.dtype != np.dtype(np.float64)
                or values.shape != (self.matrix.shape[0],)
                or not np.all(np.isfinite(values))
            ):
                raise HypreNativeSessionError(
                    "imported verified solution is incompatible",
                    stage="bind",
                    failure_type="invalid_solution_handle",
                    infrastructure_failure=True,
                )
            retained = np.ascontiguousarray(values, dtype=np.float64)
            retained.setflags(write=False)
            imported[ordinal] = (handle, retained)
        self.imported_verified_solutions = imported
        self.trusted_spd = trusted_spd
        self.formal_resources = formal_resources
        self.outer_resource_managed = outer_resource_managed
        self.cgroup_parent = cgroup_parent
        self.preexec_launcher_verified = bool(
            self.resource_launcher is not None
            and self.resource_launcher.sha256 == RESOURCE_LAUNCHER_SHA256
        )
        if formal_resources and self.receipt_binding is None:
            raise HypreNativeSessionError(
                "formal native execution requires an external build receipt",
                stage="bind",
                failure_type="build_receipt_missing",
                infrastructure_failure=True,
            )
        if (
            isinstance(initial_sequence_position, bool)
            or not isinstance(initial_sequence_position, int)
            or initial_sequence_position < 0
        ):
            raise HypreNativeSessionError(
                "initial_sequence_position must be a nonnegative integer",
                stage="bind",
                failure_type="invalid_sequence_position",
            )
        self.initial_sequence_position = initial_sequence_position
        if formal_resources and not self.preexec_launcher_verified:
            raise HypreNativeSessionError(
                "formal native execution requires the pinned pre-exec resource launcher",
                stage="bind",
                failure_type="resource_launcher_missing_or_invalid",
                infrastructure_failure=True,
            )
        self.build_receipt = (
            None
            if self.receipt_binding is None
            else _verify_build_receipt(self.receipt_binding, self.executable)
        )
        # Development builds without a verified external closure remain
        # explicitly unverified; a self-reported native commit is insufficient.
        self.build_assurance = (
            "external_build_receipt_verified"
            if self.build_receipt is not None
            else "development_unverified_build"
        )
        build_identity = canonical_sha256(
            {
                "backend": SESSION_BACKEND_ID,
                "executable_sha256": self.executable.sha256,
                "receipt_sha256": (
                    None
                    if self.receipt_binding is None
                    else self.receipt_binding.sha256
                ),
                "hypre_commit": HYPRE_COMMIT,
                "assurance": self.build_assurance,
                "recipe_sha256": (
                    None
                    if self.build_receipt is None
                    else self.build_receipt["recipe_sha256"]
                ),
                "resource_launcher_sha256": (
                    None
                    if self.resource_launcher is None
                    else self.resource_launcher.sha256
                ),
            }
        )
        self.capabilities = BackendCapabilities(
            backend_id=SESSION_BACKEND_ID,
            build_identity_sha256=build_identity,
            max_native_rhs_block_size=1,
            supported_initial_guesses=(
                "zero",
                "previous_verified",
                "previous_verified_else_zero",
            ),
            configuration_contract=_configuration_contract(
                trusted_spd=self.trusted_spd
            ),
            execution_profile={
                "schema_version": EXECUTION_PROFILE_SCHEMA,
                "method_class": "iterative",
                "library": "HYPRE",
                "library_version": "3.1.0",
                "process_model": "single_process",
                "mpi_ranks": 0,
                "omp_threads": 1,
                "device": "cpu",
                "scalar_type": "real_float64",
                "index_width_bits": 32,
                "memory_location": "host",
                "setup_artifact": "solver_preconditioner_state",
                "tolerance_role": "native_stopping_and_verification",
                "iteration_reporting": "krylov_iterations",
                "native_iteration_limit": int(np.iinfo(np.int32).max),
                "thread_parallel_phases": [],
                "rhs_apply_mode": "repeated_scalar_apply",
                "setup_cost_semantics": "iterative_hierarchy_or_preconditioner",
                "supported_problem_classes": [
                    "assembled_spd",
                    "assembled_symmetric_indefinite",
                    "assembled_nonsymmetric",
                    "assembled_unknown",
                ],
            },
            supports_setup_reuse=True,
            supports_native_multi_rhs=False,
            legacy_single_rhs_only=False,
        )

    def validate_configuration(
        self, configuration: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        try:
            normalized = normalize_configuration(
                configuration, trusted_spd=self.trusted_spd
            )
        except ValueError as exc:
            raise HypreNativeSessionError(
                str(exc),
                stage="configuration",
                failure_type="invalid_configuration",
            ) from exc
        if canonical_sha256(normalized) != canonical_sha256(dict(configuration)):
            raise HypreNativeSessionError(
                "persistent HYPRE actions must include the complete canonical configuration",
                stage="configuration",
                failure_type="noncanonical_configuration",
            )
        return dict(configuration)

    def open(self, workload: WorkloadDescriptor) -> HypreNativeBackendSession:
        if self._prevalidated_shared_inputs is not None:
            try:
                self._prevalidated_shared_inputs.revalidate()
            except WorkloadInputError as exc:
                raise HypreNativeSessionError(
                    "shared matrix/RHS changed before HYPRE session open",
                    stage="bind",
                    failure_type="input_race",
                    infrastructure_failure=True,
                ) from exc
        budget = workload.budget
        expected_scope = (
            "trusted_workload_tree"
            if self.outer_resource_managed
            else "native_process_tree"
        )
        if budget.rss_scope != expected_scope:
            raise HypreNativeSessionError(
                f"resource mode requires rss_scope={expected_scope}",
                stage="resource_contract",
                failure_type="resource_contract_mismatch",
                infrastructure_failure=True,
            )
        if budget.rss_limit_bytes is None:
            raise HypreNativeSessionError(
                "persistent HYPRE execution requires an explicit RSS limit",
                stage="resource_contract",
                failure_type="resource_contract_mismatch",
                infrastructure_failure=True,
            )
        if budget.deadline_scope == "no_time_budget":
            invalid_time_contract = (
                budget.action_timeout_sec is not None
                or budget.workload_timeout_sec is not None
            )
        else:
            invalid_time_contract = budget.workload_timeout_sec is None
        if invalid_time_contract:
            raise HypreNativeSessionError(
                "persistent HYPRE execution requires either an explicit workload "
                "timeout or the exact no_time_budget contract",
                stage="resource_contract",
                failure_type="resource_contract_mismatch",
                infrastructure_failure=True,
            )
        observed_operator_sha256 = (
            canonical_csr_sha256(self.matrix)
            if self._prevalidated_shared_inputs is None
            else self._prevalidated_shared_inputs.descriptor.operator_sha256
        )
        if workload.operator_sha256 != observed_operator_sha256:
            raise HypreNativeSessionError(
                "workload operator digest does not match the bound matrix",
                stage="bind",
                failure_type="workload_binding_mismatch",
                infrastructure_failure=True,
            )
        rhs_hashes = (
            tuple(canonical_array_sha256(row) for row in self.rhs)
            if self._prevalidated_shared_inputs is None
            else self._prevalidated_shared_inputs.descriptor.rhs_sha256
        )
        if workload.rhs_sha256 != rhs_hashes:
            raise HypreNativeSessionError(
                "workload RHS digests do not match the bound RHS matrix",
                stage="bind",
                failure_type="workload_binding_mismatch",
                infrastructure_failure=True,
            )
        for binding in self.bound_inputs:
            binding.verify(stage="factory_open")
        return HypreNativeBackendSession(factory=self, workload=workload)

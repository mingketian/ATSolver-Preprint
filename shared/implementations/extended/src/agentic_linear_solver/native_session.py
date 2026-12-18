"""Backend-neutral lifecycle interface for persistent numerical sessions.

The common workload controller depends only on the protocols in this module.
The HYPRE and direct-SuperLU session implementations can therefore retain
native setup objects without importing campaign or prompting code.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Protocol, Sequence, runtime_checkable

import numpy as np

from .workload_contract import (
    WorkloadContractError,
    WorkloadDescriptor,
    canonical_json,
    canonical_sha256,
)

CONFIGURATION_CONTRACT_SCHEMA = "autopcg-backend-configuration-contract-v1"
EXECUTION_PROFILE_SCHEMA = "autopcg-backend-execution-profile-v2"
_CONFIGURATION_CONTRACT_KEYS = frozenset(
    {
        "schema_version",
        "parameters",
        "conditional_constraints",
        "additional_parameters",
    }
)
_PARAMETER_KEYS = frozenset(
    {"type", "required", "choices", "minimum", "maximum", "description"}
)
_PARAMETER_TYPES = frozenset(
    {"boolean", "integer", "number", "string", "object", "array"}
)
_CONSTRAINT_KEYS = frozenset({"when", "require", "forbid", "description"})
_EXECUTION_PROFILE_KEYS = frozenset(
    {
        "schema_version",
        "method_class",
        "library",
        "library_version",
        "process_model",
        "mpi_ranks",
        "omp_threads",
        "device",
        "scalar_type",
        "index_width_bits",
        "memory_location",
        "setup_artifact",
        "tolerance_role",
        "iteration_reporting",
        "native_iteration_limit",
        "thread_parallel_phases",
        "rhs_apply_mode",
        "setup_cost_semantics",
        "supported_problem_classes",
    }
)
_METHOD_CLASSES = frozenset({"direct", "iterative", "legacy", "test"})
_PROCESS_MODELS = frozenset(
    {"single_process", "openmp", "mpi_rank1_openmp"}
)
_THREAD_PARALLEL_PHASES = ("setup", "apply")


class NativeSessionError(RuntimeError):
    """Typed native/session failure surfaced to the common state machine."""

    def __init__(
        self,
        message: str,
        *,
        stage: str,
        failure_type: str,
        infrastructure_failure: bool = False,
        process_exitcode: int | None = None,
    ) -> None:
        if isinstance(process_exitcode, bool) or (
            process_exitcode is not None and not isinstance(process_exitcode, int)
        ):
            raise TypeError("process_exitcode must be an integer or None")
        super().__init__(message)
        self.stage = stage
        self.failure_type = failure_type
        self.infrastructure_failure = bool(infrastructure_failure)
        self.process_exitcode = process_exitcode


def _positive_int(value: Any, *, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise WorkloadContractError(f"{label} must be a positive integer")
    return int(value)


def _nonnegative_float(value: Any, *, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise WorkloadContractError(f"{label} must be a nonnegative number")
    result = float(value)
    if not math.isfinite(result) or result < 0.0:
        raise WorkloadContractError(f"{label} must be finite and nonnegative")
    return result


def _optional_peak(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise WorkloadContractError("peak_rss_bytes must be null or nonnegative")
    return int(value)


def _json_mapping(value: Mapping[str, Any], *, label: str) -> dict[str, Any]:
    output = dict(value)
    try:
        canonical_json(output)
    except WorkloadContractError as exc:
        raise WorkloadContractError(f"{label} is not finite JSON") from exc
    return output


def _exact_string_mapping(
    value: Any, *, keys: frozenset[str] | None, label: str
) -> dict[str, Any]:
    if not isinstance(value, Mapping) or any(type(key) is not str for key in value):
        raise WorkloadContractError(f"{label} must be a string-keyed object")
    output = dict(value)
    if keys is not None and set(output) != keys:
        raise WorkloadContractError(f"{label} has an unexpected schema")
    return output


def validate_configuration_contract(value: Any) -> dict[str, Any]:
    """Validate the finite public description of one backend input surface."""

    raw = _exact_string_mapping(
        value,
        keys=_CONFIGURATION_CONTRACT_KEYS,
        label="configuration_contract",
    )
    if raw["schema_version"] != CONFIGURATION_CONTRACT_SCHEMA:
        raise WorkloadContractError("configuration_contract schema is unsupported")
    if raw["additional_parameters"] is not False:
        raise WorkloadContractError(
            "configuration_contract must reject additional parameters"
        )
    parameters = _exact_string_mapping(
        raw["parameters"], keys=None, label="configuration_contract.parameters"
    )
    if not parameters:
        raise WorkloadContractError(
            "configuration_contract.parameters must be nonempty"
        )
    normalized_parameters: dict[str, Any] = {}

    def matches_type(item: Any, declared: str) -> bool:
        if declared == "boolean":
            return type(item) is bool
        if declared == "integer":
            return type(item) is int
        if declared == "number":
            return type(item) in {int, float} and math.isfinite(float(item))
        if declared == "string":
            return type(item) is str
        if declared == "object":
            return isinstance(item, Mapping)
        return type(item) is list

    for name, specification in parameters.items():
        if not name or len(name) > 128:
            raise WorkloadContractError("configuration parameter name is invalid")
        spec = _exact_string_mapping(
            specification,
            keys=None,
            label=f"configuration parameter {name!r}",
        )
        if not set(spec).issubset(_PARAMETER_KEYS) or not {"type", "required"}.issubset(
            spec
        ):
            raise WorkloadContractError(
                f"configuration parameter {name!r} has an unexpected schema"
            )
        if spec["type"] not in _PARAMETER_TYPES:
            raise WorkloadContractError(
                f"configuration parameter {name!r} has an unsupported type"
            )
        if type(spec["required"]) is not bool:
            raise WorkloadContractError(
                f"configuration parameter {name!r}.required must be boolean"
            )
        if "description" in spec and (
            type(spec["description"]) is not str or not spec["description"]
        ):
            raise WorkloadContractError(
                f"configuration parameter {name!r}.description is invalid"
            )
        if "choices" in spec:
            choices = spec["choices"]
            if type(choices) is not list or not choices:
                raise WorkloadContractError(
                    f"configuration parameter {name!r}.choices must be a nonempty array"
                )
            canonical_json(choices)
            if any(not matches_type(choice, str(spec["type"])) for choice in choices):
                raise WorkloadContractError(
                    f"configuration parameter {name!r}.choices has a type mismatch"
                )
            if len({canonical_json(choice) for choice in choices}) != len(choices):
                raise WorkloadContractError(
                    f"configuration parameter {name!r}.choices contains duplicates"
                )
        minimum = spec.get("minimum")
        maximum = spec.get("maximum")
        for bound_name, bound in (("minimum", minimum), ("maximum", maximum)):
            if bound is not None and (
                type(bound) not in {int, float} or not math.isfinite(float(bound))
            ):
                raise WorkloadContractError(
                    f"configuration parameter {name!r}.{bound_name} is invalid"
                )
        if minimum is not None and maximum is not None and float(minimum) > float(maximum):
            raise WorkloadContractError(
                f"configuration parameter {name!r} has reversed bounds"
            )
        if (minimum is not None or maximum is not None) and spec["type"] not in {
            "integer",
            "number",
        }:
            raise WorkloadContractError(
                f"configuration parameter {name!r} has bounds on a nonnumeric type"
            )
        normalized_parameters[name] = spec

    constraints = raw["conditional_constraints"]
    if type(constraints) is not list:
        raise WorkloadContractError(
            "configuration_contract.conditional_constraints must be an array"
        )
    normalized_constraints: list[dict[str, Any]] = []
    for index, constraint in enumerate(constraints):
        row = _exact_string_mapping(
            constraint,
            keys=_CONSTRAINT_KEYS,
            label=f"configuration constraint {index}",
        )
        when = _exact_string_mapping(
            row["when"], keys=None, label=f"configuration constraint {index}.when"
        )
        if not when or any(name not in parameters for name in when):
            raise WorkloadContractError(
                f"configuration constraint {index}.when is invalid"
            )
        canonical_json(when)
        for parameter_name, expected in when.items():
            parameter = normalized_parameters[parameter_name]
            if not matches_type(expected, str(parameter["type"])):
                raise WorkloadContractError(
                    f"configuration constraint {index}.when has a type mismatch"
                )
            if "choices" in parameter and canonical_json(expected) not in {
                canonical_json(choice) for choice in parameter["choices"]
            }:
                raise WorkloadContractError(
                    f"configuration constraint {index}.when is outside declared choices"
                )
        for list_name in ("require", "forbid"):
            names = row[list_name]
            if (
                type(names) is not list
                or any(type(name) is not str or name not in parameters for name in names)
                or len(set(names)) != len(names)
            ):
                raise WorkloadContractError(
                    f"configuration constraint {index}.{list_name} is invalid"
                )
        if set(row["require"]) & set(row["forbid"]):
            raise WorkloadContractError(
                f"configuration constraint {index} both requires and forbids a parameter"
            )
        if type(row["description"]) is not str or not row["description"]:
            raise WorkloadContractError(
                f"configuration constraint {index}.description is invalid"
            )
        normalized_constraints.append(row)
    normalized = {
        "schema_version": CONFIGURATION_CONTRACT_SCHEMA,
        "parameters": normalized_parameters,
        "conditional_constraints": normalized_constraints,
        "additional_parameters": False,
    }
    return json.loads(canonical_json(normalized))


def validate_execution_profile(value: Any) -> dict[str, Any]:
    """Validate the public, hardware-relevant identity of a backend lane."""

    raw = _exact_string_mapping(
        value,
        keys=_EXECUTION_PROFILE_KEYS,
        label="execution_profile",
    )
    if raw["schema_version"] != EXECUTION_PROFILE_SCHEMA:
        raise WorkloadContractError("execution_profile schema is unsupported")
    if raw["method_class"] not in _METHOD_CLASSES:
        raise WorkloadContractError("execution_profile method_class is unsupported")
    for name in ("library", "library_version"):
        if type(raw[name]) is not str or not raw[name] or len(raw[name]) > 128:
            raise WorkloadContractError(f"execution_profile {name} is invalid")
    if raw["process_model"] not in _PROCESS_MODELS:
        raise WorkloadContractError("execution_profile process_model is unsupported")
    mpi_ranks = raw["mpi_ranks"]
    if type(mpi_ranks) is not int or mpi_ranks not in {0, 1}:
        raise WorkloadContractError("execution_profile mpi_ranks must be 0 or 1")
    if (raw["process_model"] == "mpi_rank1_openmp") != (mpi_ranks == 1):
        raise WorkloadContractError(
            "execution_profile MPI process model and rank count disagree"
        )
    if type(raw["omp_threads"]) is not int or raw["omp_threads"] < 1:
        raise WorkloadContractError(
            "execution_profile omp_threads must be a positive integer"
        )
    if raw["device"] != "cpu" or raw["memory_location"] != "host":
        raise WorkloadContractError(
            "execution_profile v1 supports only CPU host execution"
        )
    if raw["scalar_type"] != "real_float64":
        raise WorkloadContractError(
            "execution_profile v1 supports only real_float64"
        )
    if type(raw["index_width_bits"]) is not int or raw["index_width_bits"] not in {
        32,
        64,
    }:
        raise WorkloadContractError(
            "execution_profile index_width_bits must be 32 or 64"
        )
    enumerations = {
        "setup_artifact": {
            "sparse_lu_factors",
            "solver_preconditioner_state",
            "none",
        },
        "tolerance_role": {
            "verification_only",
            "native_stopping_and_verification",
        },
        "iteration_reporting": {"not_applicable", "krylov_iterations"},
        "rhs_apply_mode": {"native_dense_block", "repeated_scalar_apply"},
        "setup_cost_semantics": {
            "factorization",
            "iterative_hierarchy_or_preconditioner",
            "none",
        },
    }
    for name, choices in enumerations.items():
        if raw[name] not in choices:
            raise WorkloadContractError(
                f"execution_profile {name} is unsupported"
            )
    native_iteration_limit = raw["native_iteration_limit"]
    if raw["iteration_reporting"] == "krylov_iterations":
        if (
            type(native_iteration_limit) is not int
            or native_iteration_limit <= 0
        ):
            raise WorkloadContractError(
                "execution_profile native_iteration_limit must be a positive "
                "integer when Krylov iterations are reported"
            )
    elif native_iteration_limit is not None:
        raise WorkloadContractError(
            "execution_profile native_iteration_limit must be null when "
            "iterations are not applicable"
        )
    phases = raw["thread_parallel_phases"]
    allowed_phases = frozenset(_THREAD_PARALLEL_PHASES)
    if (
        type(phases) is not list
        or any(
            type(item) is not str or item not in allowed_phases
            for item in phases
        )
        or len(set(phases)) != len(phases)
    ):
        raise WorkloadContractError(
            "execution_profile thread_parallel_phases is invalid"
        )
    if (raw["omp_threads"] > 1) != bool(phases):
        raise WorkloadContractError(
            "execution_profile thread_parallel_phases and omp_threads disagree"
        )
    raw["thread_parallel_phases"] = [
        phase for phase in _THREAD_PARALLEL_PHASES if phase in phases
    ]
    problem_classes = raw["supported_problem_classes"]
    allowed_classes = {
        "assembled_spd",
        "assembled_symmetric_indefinite",
        "assembled_nonsymmetric",
        "assembled_unknown",
    }
    if (
        type(problem_classes) is not list
        or not problem_classes
        or any(type(item) is not str or item not in allowed_classes for item in problem_classes)
        or len(set(problem_classes)) != len(problem_classes)
    ):
        raise WorkloadContractError(
            "execution_profile supported_problem_classes is invalid"
        )
    raw["supported_problem_classes"] = sorted(problem_classes)
    return json.loads(canonical_json(raw))


def validate_configuration_against_contract(
    configuration: Mapping[str, Any], contract: Mapping[str, Any]
) -> dict[str, Any]:
    """Apply the advertised finite leaf-parameter contract before a factory."""

    normalized_contract = validate_configuration_contract(contract)
    normalized_configuration = _json_mapping(
        configuration, label="backend configuration"
    )
    leaves: dict[str, Any] = {}

    def visit(value: Any, path: str) -> None:
        if isinstance(value, Mapping):
            if not value:
                leaves[path] = {}
                return
            for key, child in value.items():
                if type(key) is not str or not key:
                    raise WorkloadContractError(
                        "backend configuration keys must be nonempty strings"
                    )
                visit(child, f"{path}.{key}" if path else key)
            return
        leaves[path] = value

    visit(normalized_configuration, "")
    leaves.pop("", None)
    parameters = normalized_contract["parameters"]
    unknown = sorted(set(leaves) - set(parameters))
    missing = sorted(
        name
        for name, specification in parameters.items()
        if specification["required"] and name not in leaves
    )
    if unknown or missing:
        raise WorkloadContractError(
            f"backend configuration has unknown leaves {unknown!r} and missing leaves {missing!r}"
        )

    def matches(value: Any, declared: str) -> bool:
        if declared == "boolean":
            return type(value) is bool
        if declared == "integer":
            return type(value) is int
        if declared == "number":
            return type(value) in {int, float} and math.isfinite(float(value))
        if declared == "string":
            return type(value) is str
        if declared == "object":
            return isinstance(value, Mapping)
        return type(value) is list

    for name, value in leaves.items():
        specification = parameters[name]
        if not matches(value, str(specification["type"])):
            raise WorkloadContractError(
                f"backend configuration parameter {name!r} has the wrong type"
            )
        if "choices" in specification and canonical_json(value) not in {
            canonical_json(choice) for choice in specification["choices"]
        }:
            raise WorkloadContractError(
                f"backend configuration parameter {name!r} is outside its choices"
            )
        if "minimum" in specification and float(value) < float(
            specification["minimum"]
        ):
            raise WorkloadContractError(
                f"backend configuration parameter {name!r} is below its minimum"
            )
        if "maximum" in specification and float(value) > float(
            specification["maximum"]
        ):
            raise WorkloadContractError(
                f"backend configuration parameter {name!r} is above its maximum"
            )
    for index, constraint in enumerate(
        normalized_contract["conditional_constraints"]
    ):
        if all(
            name in leaves and canonical_json(leaves[name]) == canonical_json(expected)
            for name, expected in constraint["when"].items()
        ):
            absent = sorted(set(constraint["require"]) - set(leaves))
            forbidden = sorted(set(constraint["forbid"]) & set(leaves))
            if absent or forbidden:
                raise WorkloadContractError(
                    f"backend configuration violates conditional constraint {index}"
                )
    return json.loads(canonical_json(normalized_configuration))


@dataclass(frozen=True)
class BackendCapabilities:
    backend_id: str
    build_identity_sha256: str
    max_native_rhs_block_size: int
    supported_initial_guesses: tuple[str, ...]
    configuration_contract: Mapping[str, Any]
    execution_profile: Mapping[str, Any]
    supports_setup_reuse: bool = True
    supports_native_multi_rhs: bool = False
    legacy_single_rhs_only: bool = False
    _configuration_contract_json: str = field(init=False, repr=False)
    _execution_profile_json: str = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if not self.backend_id or not isinstance(self.backend_id, str):
            raise WorkloadContractError("backend_id must be a nonempty string")
        if (
            not isinstance(self.build_identity_sha256, str)
            or len(self.build_identity_sha256) != 64
            or any(ch not in "0123456789abcdef" for ch in self.build_identity_sha256)
        ):
            raise WorkloadContractError(
                "build_identity_sha256 must be a lowercase SHA-256 digest"
            )
        object.__setattr__(
            self,
            "max_native_rhs_block_size",
            _positive_int(
                self.max_native_rhs_block_size,
                label="max_native_rhs_block_size",
            ),
        )
        guesses = tuple(self.supported_initial_guesses)
        if not guesses or any(not isinstance(item, str) or not item for item in guesses):
            raise WorkloadContractError(
                "supported_initial_guesses must contain nonempty strings"
            )
        if len(set(guesses)) != len(guesses):
            raise WorkloadContractError("supported_initial_guesses contains duplicates")
        object.__setattr__(self, "supported_initial_guesses", guesses)
        configuration_contract = validate_configuration_contract(
            self.configuration_contract
        )
        object.__setattr__(self, "configuration_contract", configuration_contract)
        object.__setattr__(
            self,
            "_configuration_contract_json",
            canonical_json(configuration_contract),
        )
        execution_profile = validate_execution_profile(self.execution_profile)
        object.__setattr__(self, "execution_profile", execution_profile)
        object.__setattr__(
            self,
            "_execution_profile_json",
            canonical_json(execution_profile),
        )
        for name in (
            "supports_setup_reuse",
            "supports_native_multi_rhs",
            "legacy_single_rhs_only",
        ):
            if type(getattr(self, name)) is not bool:
                raise WorkloadContractError(f"{name} must be boolean")
        if not self.supports_native_multi_rhs and self.max_native_rhs_block_size != 1:
            raise WorkloadContractError(
                "a scalar-only backend must have max_native_rhs_block_size=1"
            )

    def public_metadata(self) -> dict[str, Any]:
        """Capability projection: build identities remain private."""

        return {
            "backend": self.backend_id,
            "max_native_rhs_block_size": self.max_native_rhs_block_size,
            "supported_initial_guesses": list(self.supported_initial_guesses),
            "supports_setup_reuse": self.supports_setup_reuse,
            "supports_native_multi_rhs": self.supports_native_multi_rhs,
            "legacy_single_rhs_only": self.legacy_single_rhs_only,
            "execution_profile": json.loads(self._execution_profile_json),
            "configuration_contract": json.loads(self._configuration_contract_json),
        }

    @property
    def configuration_contract_sha256(self) -> str:
        return canonical_sha256(json.loads(self._configuration_contract_json))


@dataclass(frozen=True)
class VerifiedSolutionHandle:
    """Opaque reference to a verifier-accepted solution retained in the worker."""

    handle_id: str
    rhs_ordinal: int
    operator_sha256: str
    coordinate_system_sha256: str
    source_receipt_sha256: str
    source_operator_sha256: str | None = None
    source_sequence_position: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.handle_id, str) or not self.handle_id:
            raise WorkloadContractError("solution handle_id must be nonempty")
        if isinstance(self.rhs_ordinal, bool) or not isinstance(self.rhs_ordinal, int):
            raise WorkloadContractError("solution rhs_ordinal must be an integer")
        for name in (
            "operator_sha256",
            "coordinate_system_sha256",
            "source_receipt_sha256",
        ):
            value = getattr(self, name)
            if (
                not isinstance(value, str)
                or len(value) != 64
                or any(ch not in "0123456789abcdef" for ch in value)
            ):
                raise WorkloadContractError(f"solution {name} is invalid")
        source_operator = self.source_operator_sha256 or self.operator_sha256
        if (
            not isinstance(source_operator, str)
            or len(source_operator) != 64
            or any(character not in "0123456789abcdef" for character in source_operator)
        ):
            raise WorkloadContractError("solution source_operator_sha256 is invalid")
        object.__setattr__(self, "source_operator_sha256", source_operator)
        if self.source_sequence_position is not None and (
            isinstance(self.source_sequence_position, bool)
            or not isinstance(self.source_sequence_position, int)
            or self.source_sequence_position < 0
        ):
            raise WorkloadContractError(
                "solution source_sequence_position must be null or nonnegative"
            )

    def private_metadata(self) -> dict[str, Any]:
        return {
            "handle_id": self.handle_id,
            "rhs_ordinal": self.rhs_ordinal,
            "operator_sha256": self.operator_sha256,
            "coordinate_system_sha256": self.coordinate_system_sha256,
            "source_receipt_sha256": self.source_receipt_sha256,
            "source_operator_sha256": self.source_operator_sha256,
            "source_sequence_position": self.source_sequence_position,
        }


@dataclass(frozen=True)
class SetupBuildResult:
    setup_id: str
    setup_time_sec: float
    peak_rss_bytes: int | None
    effective_configuration: Mapping[str, Any]
    provenance: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.setup_id, str) or not self.setup_id:
            raise WorkloadContractError("setup_id must be nonempty")
        object.__setattr__(
            self,
            "setup_time_sec",
            _nonnegative_float(self.setup_time_sec, label="setup_time_sec"),
        )
        object.__setattr__(self, "peak_rss_bytes", _optional_peak(self.peak_rss_bytes))
        object.__setattr__(
            self,
            "effective_configuration",
            _json_mapping(
                self.effective_configuration, label="effective_configuration"
            ),
        )
        object.__setattr__(
            self, "provenance", _json_mapping(self.provenance, label="provenance")
        )


def rhs_typed_evidence_sha256(
    *,
    rhs_ordinal: int,
    status: str,
    verified_converged: bool,
    true_residual_norm: float | None,
    rhs_scale_norm: float | None,
    true_relative_residual: float | None,
    target_residual_norm: float | None,
    quality_ratio: float | None,
    iterations: int | None,
    diagnostics: Mapping[str, Any],
) -> str:
    """Canonical binding placed in a verified solution handle."""

    return canonical_sha256(
        {
            "rhs_ordinal": rhs_ordinal,
            "status": status,
            "verified_converged": verified_converged,
            "true_residual_norm": true_residual_norm,
            "rhs_scale_norm": rhs_scale_norm,
            "true_relative_residual": true_relative_residual,
            "target_residual_norm": target_residual_norm,
            "quality_ratio": quality_ratio,
            "iterations": iterations,
            "diagnostics": dict(diagnostics),
        }
    )


@dataclass(frozen=True)
class RHSResult:
    rhs_ordinal: int
    status: str
    verified_converged: bool
    true_residual_norm: float | None
    rhs_scale_norm: float | None
    true_relative_residual: float | None
    target_residual_norm: float | None
    quality_ratio: float | None
    iterations: int | None
    solution_handle: VerifiedSolutionHandle | None = None
    diagnostics: Mapping[str, Any] = field(default_factory=dict)
    private_solution_values: np.ndarray | None = field(
        default=None, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        if isinstance(self.rhs_ordinal, bool) or not isinstance(self.rhs_ordinal, int):
            raise WorkloadContractError("rhs_ordinal must be an integer")
        if not isinstance(self.status, str) or not self.status:
            raise WorkloadContractError("RHS status must be nonempty")
        if type(self.verified_converged) is not bool:
            raise WorkloadContractError("verified_converged must be boolean")
        if "native_verified" in self.diagnostics and type(
            self.diagnostics["native_verified"]
        ) is not bool:
            raise WorkloadContractError("native_verified diagnostic must be boolean")
        evidence_names = (
            "true_residual_norm",
            "rhs_scale_norm",
            "true_relative_residual",
            "target_residual_norm",
            "quality_ratio",
        )
        missing_evidence = [
            getattr(self, name) is None for name in evidence_names
        ]
        if any(missing_evidence) and not all(missing_evidence):
            raise WorkloadContractError(
                "RHS numerical acceptance evidence must be complete or wholly unavailable"
            )
        if all(missing_evidence):
            if self.verified_converged or self.status == "success":
                raise WorkloadContractError(
                    "a successful RHS result must carry numerical acceptance evidence"
                )
            if self.solution_handle is not None:
                raise WorkloadContractError(
                    "an unverified RHS result cannot publish a solution handle"
                )
            if self.private_solution_values is not None:
                raise WorkloadContractError(
                    "an unverified RHS result cannot retain private solution values"
                )
            if self.iterations is not None and (
                isinstance(self.iterations, bool)
                or not isinstance(self.iterations, int)
                or self.iterations < 0
            ):
                raise WorkloadContractError("iterations must be null or nonnegative")
            object.__setattr__(
                self,
                "diagnostics",
                _json_mapping(self.diagnostics, label="RHS diagnostics"),
            )
            return
        evidence = {
            name: _nonnegative_float(getattr(self, name), label=name)
            for name in evidence_names
        }
        if evidence["rhs_scale_norm"] <= 0.0:
            raise WorkloadContractError("rhs_scale_norm must be positive")
        if evidence["target_residual_norm"] <= 0.0:
            raise WorkloadContractError("target_residual_norm must be positive")
        if not math.isclose(
            evidence["true_relative_residual"],
            evidence["true_residual_norm"] / evidence["rhs_scale_norm"],
            rel_tol=1e-12,
            abs_tol=1e-15,
        ):
            raise WorkloadContractError(
                "true_relative_residual disagrees with residual and RHS scale"
            )
        if not math.isclose(
            evidence["quality_ratio"],
            evidence["true_residual_norm"] / evidence["target_residual_norm"],
            rel_tol=1e-12,
            abs_tol=1e-15,
        ):
            raise WorkloadContractError(
                "quality_ratio disagrees with residual and target"
            )
        # Verifiers may straddle the tolerance within permitted roundoff.
        # Preserve a native rejection and the measured Python residual.
        evidence_converged = (
            evidence["quality_ratio"] <= 1.0
            and self.diagnostics.get("native_verified") is not False
        )
        if self.verified_converged != evidence_converged:
            raise WorkloadContractError(
                "verified_converged disagrees with typed residual evidence"
            )
        if (self.status == "success") != self.verified_converged:
            raise WorkloadContractError(
                "RHS status and verified_converged are inconsistent"
            )
        for name, normalized in evidence.items():
            object.__setattr__(self, name, normalized)
        if self.iterations is not None and (
            isinstance(self.iterations, bool)
            or not isinstance(self.iterations, int)
            or self.iterations < 0
        ):
            raise WorkloadContractError("iterations must be null or nonnegative")
        if self.verified_converged and self.solution_handle is None:
            raise WorkloadContractError(
                "a verified RHS result must retain an opaque solution handle"
            )
        if not self.verified_converged and self.solution_handle is not None:
            raise WorkloadContractError(
                "an unverified RHS result cannot publish a solution handle"
            )
        if self.verified_converged and self.private_solution_values is not None:
            values = np.asarray(self.private_solution_values)
            if (
                values.dtype != np.dtype(np.float64)
                or values.ndim != 1
                or values.size < 1
                or not np.all(np.isfinite(values))
            ):
                raise WorkloadContractError(
                    "private solution values must be one finite float64 vector"
                )
            retained = np.ascontiguousarray(values, dtype=np.float64)
            retained.setflags(write=False)
            object.__setattr__(self, "private_solution_values", retained)
        elif self.private_solution_values is not None:
            raise WorkloadContractError(
                "an unverified RHS result cannot retain private solution values"
            )
        object.__setattr__(
            self,
            "diagnostics",
            _json_mapping(self.diagnostics, label="RHS diagnostics"),
        )
        if (
            self.solution_handle is not None
            and self.solution_handle.source_receipt_sha256
            != self.typed_evidence_sha256
        ):
            raise WorkloadContractError(
                "verified solution handle does not bind the typed RHS evidence"
            )

    @property
    def typed_evidence_sha256(self) -> str:
        return rhs_typed_evidence_sha256(
            rhs_ordinal=self.rhs_ordinal,
            status=self.status,
            verified_converged=self.verified_converged,
            true_residual_norm=float(self.true_residual_norm),
            rhs_scale_norm=float(self.rhs_scale_norm),
            true_relative_residual=float(self.true_relative_residual),
            target_residual_norm=float(self.target_residual_norm),
            quality_ratio=float(self.quality_ratio),
            iterations=self.iterations,
            diagnostics=self.diagnostics,
        )

    def receipt_metadata(self) -> dict[str, Any]:
        return {
            "rhs_ordinal": self.rhs_ordinal,
            "status": self.status,
            "verified_converged": self.verified_converged,
            "true_residual_norm": self.true_residual_norm,
            "rhs_scale_norm": self.rhs_scale_norm,
            "true_relative_residual": self.true_relative_residual,
            "target_residual_norm": self.target_residual_norm,
            "quality_ratio": self.quality_ratio,
            "iterations": self.iterations,
            "solution_handle": (
                None
                if self.solution_handle is None
                else self.solution_handle.private_metadata()
            ),
            "diagnostics": dict(self.diagnostics),
        }


@dataclass(frozen=True)
class BlockSolveResult:
    rhs_results: tuple[RHSResult, ...]
    solve_time_sec: float
    verify_time_sec: float
    transfer_time_sec: float = 0.0
    preprocess_time_sec: float = 0.0
    embedded_setup_time_sec: float = 0.0
    peak_rss_bytes: int | None = None
    native_call_count: int = 1
    provenance: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        results = tuple(self.rhs_results)
        if not results:
            raise WorkloadContractError("a native block result must contain RHS results")
        if len({item.rhs_ordinal for item in results}) != len(results):
            raise WorkloadContractError("a native block result contains duplicate RHSs")
        object.__setattr__(self, "rhs_results", results)
        for name in (
            "solve_time_sec",
            "verify_time_sec",
            "transfer_time_sec",
            "preprocess_time_sec",
            "embedded_setup_time_sec",
        ):
            object.__setattr__(
                self, name, _nonnegative_float(getattr(self, name), label=name)
            )
        object.__setattr__(self, "peak_rss_bytes", _optional_peak(self.peak_rss_bytes))
        object.__setattr__(
            self,
            "native_call_count",
            _positive_int(self.native_call_count, label="native_call_count"),
        )
        object.__setattr__(
            self, "provenance", _json_mapping(self.provenance, label="provenance")
        )

    def receipt_metadata(self) -> dict[str, Any]:
        return {
            "rhs_results": [item.receipt_metadata() for item in self.rhs_results],
            "solve_time_sec": self.solve_time_sec,
            "verify_time_sec": self.verify_time_sec,
            "transfer_time_sec": self.transfer_time_sec,
            "preprocess_time_sec": self.preprocess_time_sec,
            "embedded_setup_time_sec": self.embedded_setup_time_sec,
            "peak_rss_bytes": self.peak_rss_bytes,
            "native_call_count": self.native_call_count,
            "provenance": dict(self.provenance),
        }


@runtime_checkable
class BackendSession(Protocol):
    capabilities: BackendCapabilities

    def begin_action(
        self,
        *,
        action_timeout_sec: float | None,
        workload_deadline_remaining_sec: float | None,
    ) -> None: ...

    def end_action(self) -> None: ...

    def build_setup(
        self,
        configuration: Mapping[str, Any],
        *,
        setup_fingerprint_sha256: str,
    ) -> SetupBuildResult: ...

    def drop_setup(self) -> None: ...

    def solve_block(
        self,
        rhs_ordinals: Sequence[int],
        *,
        initial_guess_handles: Sequence[VerifiedSolutionHandle | None],
    ) -> BlockSolveResult: ...

    def close(self) -> None: ...


@runtime_checkable
class BackendFactory(Protocol):
    capabilities: BackendCapabilities

    def validate_configuration(
        self, configuration: Mapping[str, Any]
    ) -> Mapping[str, Any]: ...

    def open(self, workload: WorkloadDescriptor) -> BackendSession: ...


LegacySolve = Callable[
    [int, Mapping[str, Any], WorkloadDescriptor], Mapping[str, Any]
]


class _LegacySingleSession:
    def __init__(
        self,
        workload: WorkloadDescriptor,
        capabilities: BackendCapabilities,
        solve_once: LegacySolve,
    ) -> None:
        if workload.rhs_count != 1:
            raise NativeSessionError(
                "legacy single-call backend requires K=1",
                stage="bind",
                failure_type="unsupported_workload",
            )
        self.workload = workload
        self.capabilities = capabilities
        self._solve_once = solve_once
        self._configuration: dict[str, Any] | None = None
        self._closed = False

    def begin_action(
        self,
        *,
        action_timeout_sec: float | None,
        workload_deadline_remaining_sec: float | None,
    ) -> None:
        if self._closed:
            raise NativeSessionError(
                "legacy backend session is closed",
                stage="action_boundary",
                failure_type="session_state_error",
                infrastructure_failure=True,
            )

    def end_action(self) -> None:
        return None

    def build_setup(
        self,
        configuration: Mapping[str, Any],
        *,
        setup_fingerprint_sha256: str,
    ) -> SetupBuildResult:
        if self._closed or self._configuration is not None:
            raise NativeSessionError(
                "legacy backend setup state is invalid",
                stage="setup",
                failure_type="session_state_error",
                infrastructure_failure=True,
            )
        self._configuration = dict(configuration)
        return SetupBuildResult(
            setup_id=f"legacy-{setup_fingerprint_sha256[:16]}",
            setup_time_sec=0.0,
            peak_rss_bytes=None,
            effective_configuration=self._configuration,
            provenance={"legacy_fused_setup_solve": True},
        )

    def drop_setup(self) -> None:
        self._configuration = None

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
            or self._configuration is None
            or ordinals != (0,)
            or guesses != (None,)
        ):
            raise NativeSessionError(
                "legacy backend accepts exactly RHS 0 with no initial guess",
                stage="solve",
                failure_type="session_state_error",
                infrastructure_failure=True,
            )
        raw = dict(self._solve_once(0, self._configuration, self.workload))
        if type(raw.get("verified_converged")) is not bool:
            raise NativeSessionError(
                "legacy backend omitted a strict verified_converged boolean",
                stage="protocol",
                failure_type="native_protocol_mismatch",
                infrastructure_failure=True,
            )
        verified = bool(raw["verified_converged"])
        result_sha = canonical_sha256(raw)
        rhs_scale = max(
            self.workload.rhs_l2_norms[0],
            self.workload.rhs_near_zero_threshold,
        )
        target_residual = max(
            self.workload.target_atol,
            self.workload.target_rtol * rhs_scale,
        )
        relative = raw.get("true_relative_residual")
        if relative is None:
            raise NativeSessionError(
                "legacy backend omitted true_relative_residual",
                stage="protocol",
                failure_type="native_protocol_mismatch",
                infrastructure_failure=True,
            )
        true_residual = raw.get("true_residual_norm", float(relative) * rhs_scale)
        status = str(raw.get("status") or "backend_failure")
        iterations = raw.get("iterations")
        diagnostics = {"legacy_result_sha256": result_sha}
        try:
            quality = float(true_residual) / target_residual
            evidence_sha = rhs_typed_evidence_sha256(
                rhs_ordinal=0,
                status=status,
                verified_converged=verified,
                true_residual_norm=float(true_residual),
                rhs_scale_norm=rhs_scale,
                true_relative_residual=float(relative),
                target_residual_norm=target_residual,
                quality_ratio=quality,
                iterations=iterations,
                diagnostics=diagnostics,
            )
        except (TypeError, ValueError, WorkloadContractError) as exc:
            raise NativeSessionError(
                "legacy backend returned malformed residual evidence",
                stage="protocol",
                failure_type="native_protocol_mismatch",
                infrastructure_failure=True,
            ) from exc
        handle = (
            VerifiedSolutionHandle(
                handle_id=f"legacy-solution-{result_sha[:16]}",
                rhs_ordinal=0,
                operator_sha256=self.workload.operator_sha256,
                coordinate_system_sha256=str(
                    self.workload.coordinate_system_sha256
                ),
                source_receipt_sha256=evidence_sha,
            )
            if verified
            else None
        )
        try:
            rhs_result = RHSResult(
                rhs_ordinal=0,
                status=status,
                verified_converged=verified,
                true_residual_norm=true_residual,
                rhs_scale_norm=rhs_scale,
                true_relative_residual=relative,
                target_residual_norm=target_residual,
                quality_ratio=quality,
                iterations=iterations,
                solution_handle=handle,
                diagnostics=diagnostics,
            )
        except (TypeError, ValueError, WorkloadContractError) as exc:
            raise NativeSessionError(
                "legacy backend returned inconsistent residual evidence",
                stage="protocol",
                failure_type="native_protocol_mismatch",
                infrastructure_failure=True,
            ) from exc
        return BlockSolveResult(
            rhs_results=(rhs_result,),
            solve_time_sec=float(raw.get("solve_time_sec") or 0.0),
            verify_time_sec=float(raw.get("verify_time_sec") or 0.0),
            embedded_setup_time_sec=float(raw.get("setup_time_sec") or 0.0),
            peak_rss_bytes=raw.get("peak_rss_bytes"),
            provenance={"legacy_result_sha256": result_sha},
        )

    def close(self) -> None:
        self._configuration = None
        self._closed = True


class LegacySingleRHSAdapter:
    """Temporary K=1 adapter around an existing single-call backend function."""

    def __init__(
        self,
        *,
        backend_id: str,
        build_identity_sha256: str,
        initial_guess: str,
        configuration_contract: Mapping[str, Any],
        execution_profile: Mapping[str, Any],
        solve_once: LegacySolve,
    ) -> None:
        self.capabilities = BackendCapabilities(
            backend_id=backend_id,
            build_identity_sha256=build_identity_sha256,
            max_native_rhs_block_size=1,
            supported_initial_guesses=(initial_guess,),
            configuration_contract=configuration_contract,
            execution_profile=execution_profile,
            supports_setup_reuse=False,
            supports_native_multi_rhs=False,
            legacy_single_rhs_only=True,
        )
        self._solve_once = solve_once

    def validate_configuration(
        self, configuration: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        return _json_mapping(configuration, label="legacy configuration")

    def open(self, workload: WorkloadDescriptor) -> BackendSession:
        return _LegacySingleSession(
            workload, self.capabilities, self._solve_once
        )


def legacy_hypredrive_adapter(
    solve_once: LegacySolve,
    *,
    build_identity_sha256: str,
    configuration_contract: Mapping[str, Any],
    native_iteration_limit: int,
) -> LegacySingleRHSAdapter:
    return LegacySingleRHSAdapter(
        backend_id="hypredrive_legacy_single",
        build_identity_sha256=build_identity_sha256,
        initial_guess="zero",
        configuration_contract=configuration_contract,
        execution_profile={
            "schema_version": EXECUTION_PROFILE_SCHEMA,
            "method_class": "iterative",
            "library": "HypreDrive",
            "library_version": "0.2.0",
            "process_model": "mpi_rank1_openmp",
            "mpi_ranks": 1,
            "omp_threads": 1,
            "device": "cpu",
            "scalar_type": "real_float64",
            "index_width_bits": 32,
            "memory_location": "host",
            "setup_artifact": "solver_preconditioner_state",
            "tolerance_role": "native_stopping_and_verification",
            "iteration_reporting": "krylov_iterations",
            "native_iteration_limit": native_iteration_limit,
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
        solve_once=solve_once,
    )


def legacy_superlu_mt_adapter(
    solve_once: LegacySolve,
    *,
    build_identity_sha256: str,
    configuration_contract: Mapping[str, Any],
) -> LegacySingleRHSAdapter:
    return LegacySingleRHSAdapter(
        backend_id="superlu_mt_legacy_single",
        build_identity_sha256=build_identity_sha256,
        initial_guess="not_applicable",
        configuration_contract=configuration_contract,
        execution_profile={
            "schema_version": EXECUTION_PROFILE_SCHEMA,
            "method_class": "direct",
            "library": "SuperLU_MT",
            "library_version": "4.0.0",
            "process_model": "openmp",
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
        solve_once=solve_once,
    )

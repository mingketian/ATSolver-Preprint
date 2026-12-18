"""Strict single-action proposer interface for formal experiments."""

from __future__ import annotations

import hashlib
import json
import math
import re
import socket
import time
from dataclasses import dataclass
from typing import Any, Callable, Protocol

from agentic_linear_solver.hypre_native_session_backend import (
    _configuration_contract as _hypre_configuration_contract,
)
from agentic_linear_solver.superlu_serial_session_backend import (
    _session_configuration_contract as _superlu_configuration_contract,
)
from agentic_solver.formal_protocol.action_identity import public_action_prompt_projection
from agentic_solver.formal_protocol.cost_model import public_feedback_deployment_cost
from agentic_solver.formal_protocol.expert_prior import compile_expert_prior
from agentic_solver.formal_protocol.memory_state import summarize_branch_frontier
from agentic_solver.formal_protocol.projector import assert_identity_free
from agentic_solver.formal_protocol.schemas import FormalActionProposal, FormalProposalResult, PublicWorkloadCard
from agentic_solver.formal_protocol.native_actions import NATIVE_EXECUTION_PLATFORM
from agentic_solver.providers.schemas import ChatMessage, ProviderCallTrace
from agentic_solver.workflows.grammar import ALLOWED_COMBINATIONS


class FormalProposer(Protocol):
    def propose(self, card: PublicWorkloadCard) -> FormalProposalResult: ...


class FormalChatClient(Protocol):
    def create_chat_completion(self, messages: list[ChatMessage]): ...


class ProviderInfrastructureError(RuntimeError):
    """Abort a campaign when provider access or local transport is unusable."""

    def __init__(self, trace: ProviderCallTrace) -> None:
        super().__init__(trace.error_message or trace.status)
        self.trace = trace


class RequestAuditError(RuntimeError):
    """Fatal failure of an opt-in experiment's mandatory provider audit."""

    def __init__(
        self, provider_call_started: bool, request_body_sha256: str | None = None,
        trace: ProviderCallTrace | None = None,
    ) -> None:
        detail = (
            "provider invocation already occurred; request audit may be partial and "
            "the response/paid usage could not be fully archived; do not retry automatically"
            if provider_call_started
            else "request audit failed before provider invocation; no API call was made"
        )
        super().__init__(detail)
        self.provider_call_started = provider_call_started
        self.request_body_sha256 = request_body_sha256
        self.trace = trace

    def __reduce__(self):
        return (type(self), (self.provider_call_started, self.request_body_sha256, self.trace))


def _is_provider_infrastructure_failure(
    exc: Exception,
    trace: ProviderCallTrace,
) -> bool:
    """Separate campaign-level infrastructure loss from charged provider outcomes."""

    if trace.http_status in {401, 403}:
        return True
    pending: list[BaseException | object] = [exc]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        if isinstance(current, socket.gaierror):
            return True
        for candidate in (
            getattr(current, "__cause__", None),
            getattr(current, "__context__", None),
            getattr(current, "reason", None),
        ):
            if candidate is not None:
                pending.append(candidate)
    return False


def formal_action_tool(action_capabilities: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return the exact typed tool exposed to the live policy model.

    The provider boundary mirrors the same solver/preconditioner grammar and
    parameter bounds enforced by trusted code.  Workload-conditioned public
    capabilities may narrow the global grammar, but can never widen it.
    """
    if (
        action_capabilities is not None
        and action_capabilities.get("execution_platform") == NATIVE_EXECUTION_PLATFORM
    ):
        raise ValueError(
            "native provider decisions use request-scoped branch tools; "
            "call formal_action_tools"
        )
    action_branches = _formal_action_tool_branches(action_capabilities)
    stop_branch = {
        "type": "object",
        "properties": {
            "kind": {"type": "string", "enum": ["stop"]},
        },
        "required": ["kind"],
        "additionalProperties": False,
    }
    return {
        "name": "submit_solver_decision",
        "description": (
            "Submit exactly one typed sparse-solver action or STOP. Trusted code independently "
            "validates legality, executes the action, and verifies the true residual."
        ),
        "input_schema": {"oneOf": [*action_branches, stop_branch]},
    }


def formal_action_tools(action_capabilities: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Return the request-scoped tools for one charged policy decision."""
    if (
        action_capabilities is not None
        and action_capabilities.get("execution_platform") == NATIVE_EXECUTION_PLATFORM
    ):
        return _native_branch_action_tools(action_capabilities)
    return [formal_action_tool(action_capabilities)]


def project_formal_tool_call(tool_name: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Project one declared provider tool call into the canonical proposal."""
    if tool_name == "submit_native_stop":
        if payload:
            raise ValueError("native STOP tool input must be empty")
        return project_formal_tool_input({"kind": "stop"})
    branch_id = _native_branch_id_from_tool_name(tool_name)
    if branch_id is not None:
        forbidden = {"kind", "action_branch"}.intersection(payload)
        if forbidden:
            raise ValueError(
                "native branch tool input cannot override bound fields: "
                + ", ".join(sorted(forbidden))
            )
        return project_formal_tool_call(
            "submit_solver_decision",
            {"kind": "action", "action_branch": branch_id, **payload},
        )
    if tool_name != "submit_solver_decision":
        raise ValueError(f"unknown formal provider tool {tool_name!r}")
    if payload.get("kind") != "action" or "action_branch" not in payload:
        return project_formal_tool_input(payload)
    expanded = dict(payload)
    forbidden = {
        "execution_platform",
        "backend",
        "solver",
        "preconditioner",
    }.intersection(expanded)
    if forbidden:
        raise ValueError(
            "native action payload cannot override action_branch fields: "
            + ", ".join(sorted(forbidden))
        )
    expanded.pop("kind")
    branch = _native_action_branch_binding(expanded.pop("action_branch"))
    return project_formal_tool_input({
        "kind": "action",
        "execution_platform": NATIVE_EXECUTION_PLATFORM,
        **branch,
        **expanded,
    })


def _native_action_branch_binding(branch_id: Any) -> dict[str, str]:
    if not isinstance(branch_id, str):
        raise ValueError("native action_branch must be a string")
    match = re.fullmatch(
        r"(hypre_native_session|superlu_serial_session)\|(pcg|gmres|fgmres|bicgstab|direct)\|(none|amg|ilu|fsai)",
        branch_id,
    )
    if match is None:
        raise ValueError(f"unknown native action_branch {branch_id!r}")
    backend, solver, preconditioner = match.groups()
    if backend == "superlu_serial_session" and (solver, preconditioner) != (
        "direct",
        "none",
    ):
        raise ValueError("SuperLU native tool must bind direct|none")
    if backend == "hypre_native_session" and solver == "direct":
        raise ValueError("HYPRE native tool cannot bind direct")
    return {
        "backend": backend,
        "solver": solver,
        "preconditioner": preconditioner,
    }


def _native_branch_action_tools(action_capabilities: dict[str, Any]) -> list[dict[str, Any]]:
    """Expose one small typed tool per currently legal native action branch."""
    branches = _native_action_tool_branches(action_capabilities)
    fixed = {"kind", "execution_platform", "backend", "solver", "preconditioner"}
    tools: list[dict[str, Any]] = []
    for branch in branches:
        properties = {
            name: schema
            for name, schema in dict(branch["properties"]).items()
            if name not in fixed
        }
        branch_id = _native_branch_id(branch)
        tools.append(
            {
                "name": _native_branch_tool_name(branch_id),
                "description": (
                    f"Submit exactly one {branch_id} native ATSolver action. "
                    "Provide every declared input field exactly once."
                ),
                "input_schema": {
                    "type": "object",
                    "properties": properties,
                    "required": sorted(properties),
                    "additionalProperties": False,
                },
            }
        )
    tools.append(
        {
            "name": "submit_native_stop",
            "description": "Stop only when the trusted public stop policy admits STOP.",
            "input_schema": {
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": False,
            },
        }
    )
    return tools


_NATIVE_TOOL_BACKEND_TOKENS = {
    "hypre_native_session": "hypre",
    "superlu_serial_session": "superlu",
}


def _native_branch_tool_name(branch_id: str) -> str:
    backend, solver, preconditioner = branch_id.split("|")
    return "submit_native_{}_{}_{}".format(
        _NATIVE_TOOL_BACKEND_TOKENS[backend], solver, preconditioner
    )


def _native_branch_id_from_tool_name(tool_name: str) -> str | None:
    reverse_backends = {
        token: backend for backend, token in _NATIVE_TOOL_BACKEND_TOKENS.items()
    }
    match = re.fullmatch(
        r"submit_native_(hypre|superlu)_(pcg|gmres|fgmres|bicgstab|direct)_(none|amg|ilu|fsai)",
        tool_name,
    )
    if match is None:
        return None
    backend_token, solver, preconditioner = match.groups()
    branch_id = f"{reverse_backends[backend_token]}|{solver}|{preconditioner}"
    _native_action_branch_binding(branch_id)
    return branch_id


_NATIVE_SCHEMA_COMBINATIONS = {
    (solver, preconditioner)
    for solver in ("pcg", "gmres", "fgmres", "bicgstab")
    for preconditioner in ("none", "amg", "ilu", "fsai")
    if not (solver == "pcg" and preconditioner == "ilu")
} | {("direct", "none")}


def native_schema_error_field_names(error_message: str) -> list[str]:
    """Extract only declared native field names from an untrusted parse error."""
    known = {
        "initial_guess",
        "setup_operation",
        "rhs_per_setup",
        "native_rhs_block_size",
        "krylov_recycle_dimension",
    }
    for solver, preconditioner in _NATIVE_SCHEMA_COMBINATIONS:
        backend = (
            "superlu_serial_session" if solver == "direct" else "hypre_native_session"
        )
        known.update(
            _native_transport_parameter_fields(
                contract=_native_projection_contract(backend),
                backend=backend,
                solver=solver,
                preconditioner=preconditioner,
            ).values()
        )
    observed = set(re.findall(r"[A-Za-z][A-Za-z0-9_]*", error_message))
    return sorted(known.intersection(observed))


def _native_branch_id(branch: dict[str, Any]) -> str:
    properties = dict(branch["properties"])
    return "|".join(
        (
            str(properties["backend"]["enum"][0]),
            str(properties["solver"]["enum"][0]),
            str(properties["preconditioner"]["enum"][0]),
        )
    )


_TOOL_BASE_ACTION_FIELDS = {
    "solver",
    "preconditioner",
    "backend",
    "scaling",
    "restart",
    "maxiter",
    "tolerance_hint",
}
_TOOL_LIFECYCLE_FIELDS = {"initial_guess", "setup_operation"}
_TOOL_OPTION_FIELDS = {
    "drop_tol",
    "fill_factor",
    "drop_rule",
    "permc_spec",
    "diag_pivot_thresh",
    "relax",
    "panel_size",
    "level_of_fill",
    "amg_cycle",
    "amg_max_levels",
    "amg_max_coarse",
    "amg_strength",
    "amg_aggregate",
    "amg_smooth",
    "amg_smoother",
}
_TOOL_INTEGER_FIELDS = {
    "restart",
    "maxiter",
    "relax",
    "panel_size",
    "level_of_fill",
    "amg_max_levels",
    "amg_max_coarse",
    "rhs_per_setup",
    "native_rhs_block_size",
    "krylov_recycle_dimension",
}
_TOOL_FLOAT_FIELDS = {
    "tolerance_hint",
    "drop_tol",
    "fill_factor",
    "diag_pivot_thresh",
}
_CANONICAL_INTEGER = re.compile(r"[+-]?(?:0|[1-9][0-9]*)\Z")
_CANONICAL_FLOAT = re.compile(
    r"[+-]?(?:(?:0|[1-9][0-9]*)(?:\.[0-9]+)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?\Z"
)

_PRECONDITIONER_ORDER = ("none", "jacobi", "ilu", "ilu_k", "pyamg_sa")
_COMMON_TOOL_REQUIRED_FIELDS = [
    "kind",
    "solver",
    "preconditioner",
    "backend",
    "scaling",
    "restart",
    "maxiter",
    "tolerance_hint",
    "initial_guess",
    "setup_operation",
]


def _formal_action_tool_branches(
    action_capabilities: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    pairs = _tool_legal_pairs(action_capabilities)
    if action_capabilities is None:
        initial_guesses = ["zero", "previous_verified_solution"]
        setup_operations = ["build", "reuse_same_matrix", "rebuild"]
    else:
        lifecycle = action_capabilities.get("lifecycle")
        if not isinstance(lifecycle, dict):
            return []
        initial_guesses = list(lifecycle.get("initial_guess") or [])
        setup_operations = list(lifecycle.get("setup_operation") or [])
        if not initial_guesses or not setup_operations:
            return []
    branches: list[dict[str, Any]] = []
    for preconditioner in _PRECONDITIONER_ORDER:
        solvers = sorted(solver for solver, item in pairs if item == preconditioner)
        if not solvers:
            continue
        properties = {
            "kind": {"type": "string", "enum": ["action"]},
            "solver": {"type": "string", "enum": solvers},
            "preconditioner": {"type": "string", "enum": [preconditioner]},
            "backend": {
                "type": "string",
                "enum": ["scipy_pyamg" if preconditioner == "pyamg_sa" else "scipy"],
            },
            "scaling": {
                "type": "string",
                "enum": ["none", "row", "column", "row_column"],
            },
            "restart": {
                "type": ["integer", "null"],
                "minimum": 1,
                "maximum": 200,
                "description": "Required for every action; use JSON null when unused by the solver.",
            },
            "maxiter": {"type": "integer", "minimum": 1, "maximum": 10000},
            "tolerance_hint": {"type": "number", "exclusiveMinimum": 0.0},
            "initial_guess": {"type": "string", "enum": initial_guesses},
            "setup_operation": {"type": "string", "enum": setup_operations},
            **_tool_option_properties(preconditioner),
        }
        branches.append(
            {
                "type": "object",
                "properties": properties,
                "required": list(_COMMON_TOOL_REQUIRED_FIELDS),
                "additionalProperties": False,
            }
        )
    return branches


def _tool_legal_pairs(
    action_capabilities: dict[str, Any] | None,
) -> set[tuple[str, str]]:
    if action_capabilities is None:
        return set(ALLOWED_COMBINATIONS)
    return _declared_tool_pairs(action_capabilities) & set(ALLOWED_COMBINATIONS)


def _declared_tool_pairs(
    action_capabilities: dict[str, Any],
) -> set[tuple[str, str]]:
    """Return the trusted public pair declaration without backend remapping.

    The legacy SciPy and native AutoPCG grammars use different solver and
    preconditioner vocabularies (for example ``cg``/``pyamg_sa`` versus
    ``pcg``/``amg``).  Backend-specific tool builders must validate their own
    vocabulary rather than intersecting native declarations with the legacy
    grammar.
    """
    raw_pairs = action_capabilities.get("solver_preconditioner_pairs") or []
    return {
        (str(item[0]), str(item[1]))
        for item in raw_pairs
        if isinstance(item, (list, tuple)) and len(item) == 2
    }


def _tool_option_properties(preconditioner: str) -> dict[str, Any]:
    if preconditioner == "ilu":
        return {
            "drop_tol": {"type": "number", "minimum": 1e-12, "maximum": 1.0},
            "fill_factor": {"type": "number", "minimum": 1.0, "maximum": 50.0},
            "drop_rule": {
                "type": "string",
                "pattern": "^(basic|prows|column|area|secondary|dynamic|interp)(,(basic|prows|column|area|secondary|dynamic|interp))*$",
            },
            "permc_spec": {
                "type": "string",
                "enum": ["NATURAL", "MMD_ATA", "MMD_AT_PLUS_A", "COLAMD"],
            },
            "diag_pivot_thresh": {"type": "number", "minimum": 0.0, "maximum": 1.0},
            "relax": {"type": "integer", "minimum": 1, "maximum": 100},
            "panel_size": {"type": "integer", "minimum": 1, "maximum": 1000},
        }
    if preconditioner == "ilu_k":
        return {
            "level_of_fill": {"type": "integer", "minimum": 0, "maximum": 8},
            "permc_spec": {"type": "string", "enum": ["NATURAL"]},
        }
    if preconditioner == "pyamg_sa":
        return {
            "amg_cycle": {"type": "string", "enum": ["V", "W", "F", "AMLI"]},
            "amg_max_levels": {"type": "integer", "minimum": 1, "maximum": 100},
            "amg_max_coarse": {"type": "integer", "minimum": 1, "maximum": 10000},
            "amg_strength": {
                "type": "string",
                "enum": ["symmetric", "classical", "evolution"],
            },
            "amg_aggregate": {"type": "string", "enum": ["standard", "naive"]},
            "amg_smooth": {"type": "string", "enum": ["jacobi", "energy"]},
            "amg_smoother": {
                "type": "string",
                "enum": ["jacobi", "gauss_seidel", "block_gauss_seidel"],
            },
        }
    return {}


def project_formal_tool_input(payload: dict[str, Any]) -> dict[str, Any]:
    """Map the flat provider tool contract to the nested internal policy schema.

    The native mapping is a declared field-for-field projection into the
    backend-owned canonical configuration. It performs no JSON repair, key
    inference, default insertion, or semantic fallback. Unknown, missing,
    mistyped, and cross-branch fields remain fail-closed.
    """
    if payload.get("kind") == "stop":
        if set(payload) != {"kind"}:
            raise ValueError("STOP tool input must contain only kind")
        return {"kind": "stop", "action": None, "lifecycle": None}
    if payload.get("kind") != "action":
        raise ValueError("tool input kind must be action or stop")
    if payload.get("execution_platform") == NATIVE_EXECUTION_PLATFORM:
        backend = payload.get("backend")
        solver = payload.get("solver")
        preconditioner = payload.get("preconditioner")
        projection_contract = _native_projection_contract(backend)
        parameter_fields = _native_transport_parameter_fields(
            contract=projection_contract,
            backend=backend,
            solver=solver,
            preconditioner=preconditioner,
        )
        required = {
            "kind",
            "execution_platform",
            "backend",
            "solver",
            "preconditioner",
            "initial_guess",
            "setup_operation",
            "rhs_per_setup",
            "native_rhs_block_size",
        } | set(parameter_fields.values())
        if set(payload) != required:
            raise ValueError(
                "native action tool input has missing="
                f"{sorted(required - set(payload))} unknown={sorted(set(payload) - required)}"
            )
        return {
            "kind": "action",
            "action": {
                "execution_platform": NATIVE_EXECUTION_PLATFORM,
                "backend": backend,
                "configuration": _native_configuration_from_transport(
                    payload=payload,
                    backend=backend,
                    parameter_fields=parameter_fields,
                    contract=projection_contract,
                ),
            },
            "lifecycle": {
                "initial_guess": payload["initial_guess"],
                "setup_operation": payload["setup_operation"],
                "rhs_per_setup": _canonical_native_integer_transport(
                    field="rhs_per_setup", value=payload["rhs_per_setup"]
                ),
                "native_rhs_block_size": _canonical_native_integer_transport(
                    field="native_rhs_block_size",
                    value=payload["native_rhs_block_size"],
                ),
            },
        }
    required = _TOOL_BASE_ACTION_FIELDS | _TOOL_LIFECYCLE_FIELDS | {"kind"}
    missing = required - set(payload)
    unknown = set(payload) - required - _TOOL_OPTION_FIELDS
    if missing or unknown:
        raise ValueError(
            f"flat action tool input has missing={sorted(missing)} unknown={sorted(unknown)}"
        )
    normalized = {
        key: _canonicalize_tool_scalar(key, value)
        for key, value in payload.items()
        if key != "kind"
    }
    return {
        "kind": "action",
        "action": {
            **{key: normalized[key] for key in sorted(_TOOL_BASE_ACTION_FIELDS)},
            "preconditioner_options": {
                key: normalized[key]
                for key in sorted(_TOOL_OPTION_FIELDS)
                if key in normalized and normalized[key] is not None
            },
        },
        "lifecycle": {
            key: normalized[key]
            for key in sorted(_TOOL_LIFECYCLE_FIELDS)
        },
    }


def _canonicalize_tool_scalar(field: str, value: Any) -> Any:
    """Normalize only MiniMax's documented tool scalar representation quirk."""
    if field in _TOOL_INTEGER_FIELDS:
        if field == "restart" and value is None:
            return None
        if isinstance(value, bool):
            raise ValueError(f"{field} must be an integer, not boolean")
        if isinstance(value, int):
            return value
        if isinstance(value, str) and _CANONICAL_INTEGER.fullmatch(value):
            return int(value)
        raise ValueError(f"{field} must be an integer or canonical integer string")
    if field in _TOOL_FLOAT_FIELDS:
        if isinstance(value, bool):
            raise ValueError(f"{field} must be numeric, not boolean")
        if isinstance(value, (int, float)):
            normalized = float(value)
        elif isinstance(value, str) and _CANONICAL_FLOAT.fullmatch(value):
            normalized = float(value)
        else:
            raise ValueError(f"{field} must be numeric or a canonical numeric string")
        if not math.isfinite(normalized):
            raise ValueError(f"{field} must be finite")
        return normalized
    return value


def _native_action_tool_branches(
    action_capabilities: dict[str, Any],
) -> list[dict[str, Any]]:
    pairs = _declared_tool_pairs(action_capabilities)
    lifecycle = dict(action_capabilities.get("lifecycle") or {})
    setup_operations = list(lifecycle.get("setup_operation") or [])
    initial_guesses = list(lifecycle.get("initial_guess") or [])
    direct_initial_guesses = list(lifecycle.get("direct_initial_guess") or [])
    rhs_per_setup = dict(lifecycle.get("rhs_per_setup") or {})
    backends = dict(action_capabilities.get("native_backends") or {})
    branches: list[dict[str, Any]] = []
    for solver, preconditioner in sorted(pairs):
        backend = (
            "superlu_serial_session" if solver == "direct" else "hypre_native_session"
        )
        backend_record = dict(backends.get(backend) or {})
        contract = dict(backend_record.get("configuration_contract") or {})
        backend_lifecycle = dict(backend_record.get("lifecycle_contract") or {})
        branch_setup_operations = list(setup_operations)
        if not (
            backend == "hypre_native_session"
            and solver in {"gmres", "fgmres"}
            and preconditioner != "none"
        ):
            branch_setup_operations = [
                value
                for value in branch_setup_operations
                if value != "reuse_previous_matrix"
            ]
        native_block = dict(
            backend_lifecycle.get("native_rhs_block_size")
            or lifecycle.get("native_rhs_block_size")
            or {}
        )
        parameter_properties = _native_transport_parameter_properties(
            contract=contract,
            backend=backend,
            solver=solver,
            preconditioner=preconditioner,
        )
        guesses = direct_initial_guesses if solver == "direct" else initial_guesses
        if not parameter_properties or not branch_setup_operations or not guesses:
            continue
        properties = {
            "kind": {"type": "string", "enum": ["action"]},
            "execution_platform": {
                "type": "string",
                "enum": [NATIVE_EXECUTION_PLATFORM],
            },
            "backend": {"type": "string", "enum": [backend]},
            "solver": {"type": "string", "enum": [solver]},
            "preconditioner": {"type": "string", "enum": [preconditioner]},
            **parameter_properties,
            "initial_guess": {"type": "string", "enum": guesses},
            "setup_operation": {
                "type": "string",
                "enum": branch_setup_operations,
            },
            "rhs_per_setup": _native_numeric_transport_schema(
                kind="integer", specification=rhs_per_setup
            ),
            "native_rhs_block_size": _native_numeric_transport_schema(
                kind="integer", specification=native_block
            ),
        }
        branches.append(
            {
                "type": "object",
                "properties": properties,
                "required": sorted(properties),
                "additionalProperties": False,
            }
        )
    return branches


def _native_transport_parameter_properties(
    *, contract: dict[str, Any], backend: str, solver: str, preconditioner: str
) -> dict[str, Any]:
    fields = _native_transport_parameter_fields(
        contract=contract,
        backend=backend,
        solver=solver,
        preconditioner=preconditioner,
    )
    parameters = dict(contract.get("parameters") or {})
    return {
        transport_name: _native_leaf_schema(dict(parameters[path]))
        for path, transport_name in fields.items()
    }


def _native_transport_parameter_fields(
    *, contract: dict[str, Any], backend: Any, solver: Any, preconditioner: Any
) -> dict[str, str]:
    if backend == "superlu_serial_session":
        if solver != "direct" or preconditioner != "none":
            raise ValueError("SuperLU native actions require direct|none")
        paths = sorted(dict(contract.get("parameters") or {}))
        if not paths:
            raise ValueError("SuperLU native configuration contract is unavailable")
        return {path: f"superlu_{path}" for path in paths}
    if backend != "hypre_native_session":
        raise ValueError(f"unsupported native backend {backend!r}")
    if solver not in {"pcg", "gmres", "fgmres", "bicgstab"}:
        raise ValueError(f"unsupported native HYPRE solver {solver!r}")
    if preconditioner not in {"none", "amg", "ilu", "fsai"}:
        raise ValueError(f"unsupported native HYPRE preconditioner {preconditioner!r}")
    parameters = dict(contract.get("parameters") or {})
    paths = ["solver.max_iter"]
    if solver in {"gmres", "fgmres"}:
        paths.append("solver.krylov_dim")
    if preconditioner != "none":
        prefix = f"preconditioner.{preconditioner}."
        paths.extend(sorted(path for path in parameters if path.startswith(prefix)))
    missing = [path for path in paths if path not in parameters]
    if missing:
        raise ValueError(f"native configuration contract is missing {missing}")
    fields = {
        path: _native_transport_field_name(path, preconditioner=preconditioner)
        for path in paths
    }
    if len(set(fields.values())) != len(fields):
        raise ValueError("native transport field mapping is not one-to-one")
    return fields


def _native_transport_field_name(path: str, *, preconditioner: str) -> str:
    if path.startswith("solver."):
        return f"solver_{path.removeprefix('solver.')}"
    prefix = f"preconditioner.{preconditioner}."
    if path.startswith(prefix):
        return f"{preconditioner}_{path.removeprefix(prefix)}"
    raise ValueError(f"native parameter path {path!r} has no transport mapping")


def _native_projection_contract(backend: Any) -> dict[str, Any]:
    if backend == "hypre_native_session":
        # The transport mapping needs the complete public field vocabulary;
        # workload-specific SPD legality remains owned by the public gate.
        return _hypre_configuration_contract(trusted_spd=True)
    if backend == "superlu_serial_session":
        return _superlu_configuration_contract()
    raise ValueError(f"unsupported native backend {backend!r}")


def _native_configuration_from_transport(
    *,
    payload: dict[str, Any],
    backend: str,
    parameter_fields: dict[str, str],
    contract: dict[str, Any],
) -> dict[str, Any]:
    if backend == "superlu_serial_session":
        return {
            path: _canonical_native_transport_scalar(
                path=path,
                value=payload[transport_name],
                contract=contract,
            )
            for path, transport_name in parameter_fields.items()
        }
    solver = {"method": payload["solver"]}
    preconditioner = {"family": payload["preconditioner"]}
    for path, transport_name in parameter_fields.items():
        value = _canonical_native_transport_scalar(
            path=path,
            value=payload[transport_name],
            contract=contract,
        )
        if path.startswith("solver."):
            solver[path.removeprefix("solver.")] = value
            continue
        prefix = f"preconditioner.{payload['preconditioner']}."
        if not path.startswith(prefix):
            raise ValueError(f"native parameter path {path!r} crosses the selected branch")
        family = preconditioner.setdefault(payload["preconditioner"], {})
        family[path.removeprefix(prefix)] = value
    return {"solver": solver, "preconditioner": preconditioner}


def _canonical_native_transport_scalar(
    *, path: str, value: Any, contract: dict[str, Any]
) -> Any:
    """Match JSON-Schema number semantics to the driver's canonical JSON.

    JSON Schema intentionally accepts an integer token for a ``number`` field.
    The native drivers canonicalize those fields to JSON floating-point values
    before hashing. This projection performs only that representation-level
    normalization; it never inserts a field, repairs a string, or changes a
    solver parameter's meaning.
    """
    specification = dict(dict(contract.get("parameters") or {}).get(path) or {})
    declared = specification.get("type")
    if declared == "number":
        if isinstance(value, bool):
            raise ValueError(f"native transport field {path!r} must be numeric")
        if isinstance(value, (int, float)):
            result = float(value)
        elif isinstance(value, str) and _CANONICAL_FLOAT.fullmatch(value):
            result = float(value)
        else:
            raise ValueError(f"native transport field {path!r} must be numeric")
        if not math.isfinite(result):
            raise ValueError(f"native transport field {path!r} must be finite")
        return result
    if declared == "integer":
        return _canonical_native_integer_transport(field=path, value=value)
    if declared == "boolean":
        if not isinstance(value, bool):
            raise ValueError(f"native transport field {path!r} must be boolean")
        return value
    if declared == "string":
        if not isinstance(value, str):
            raise ValueError(f"native transport field {path!r} must be a string")
        return value
    raise ValueError(f"native transport field {path!r} has no scalar contract")


def _native_leaf_schema(spec: dict[str, Any]) -> dict[str, Any]:
    kind = spec.get("type")
    if kind in {"integer", "number"}:
        return _native_numeric_transport_schema(kind=kind, specification=spec)
    output: dict[str, Any] = {}
    if kind in {"boolean", "string"}:
        output["type"] = kind
    if "choices" in spec:
        output["enum"] = list(spec["choices"])
        output.setdefault("type", "string")
    for key in ("minimum", "maximum", "description"):
        if key in spec:
            output[key] = spec[key]
    return output or {"type": "string"}


def _canonical_native_integer_transport(*, field: str, value: Any) -> int:
    """Canonicalize MiniMax's numeric scalar representation without repair."""
    if isinstance(value, bool):
        raise ValueError(f"native transport field {field!r} must be an integer")
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if math.isfinite(value) and value.is_integer():
            return int(value)
        raise ValueError(f"native transport field {field!r} must be an integer")
    if isinstance(value, str) and _CANONICAL_INTEGER.fullmatch(value):
        return int(value)
    raise ValueError(f"native transport field {field!r} must be an integer")


def _native_numeric_transport_schema(
    *, kind: str, specification: dict[str, Any]
) -> dict[str, Any]:
    """Declare both JSON numeric tokens and MiniMax's canonical string form."""
    if kind not in {"integer", "number"}:
        raise ValueError(f"unsupported native numeric schema type {kind!r}")
    numeric = {"type": kind}
    for key in ("minimum", "maximum"):
        if key in specification:
            numeric[key] = specification[key]
    pattern = (
        r"^[+-]?(?:0|[1-9][0-9]*)$"
        if kind == "integer"
        else r"^[+-]?(?:(?:0|[1-9][0-9]*)(?:\.[0-9]+)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?$"
    )
    output: dict[str, Any] = {
        "anyOf": [numeric, {"type": "string", "pattern": pattern}]
    }
    if "description" in specification:
        output["description"] = specification["description"]
    return output
def formal_messages(
    card: PublicWorkloadCard,
    *,
    arm_instruction: str | None = None,
    expert_prior_enabled: bool = False,
) -> list[ChatMessage]:
    payload = compact_prompt_payload(card)
    assert_identity_free(payload)
    native_platform = (
        card.action_capabilities.get("execution_platform") == NATIVE_EXECUTION_PLATFORM
    )
    system = (
        "You configure a sparse numerical workload. Call submit_solver_decision exactly once. Its input must "
        "be exactly one compact plain JSON object with no markdown fence, prose, rationale, or keys outside "
        "the declared shape. Do not answer with free text. "
        "Use kind=stop as the only field for STOP. For an action, provide the flat typed tool fields solver, "
        "preconditioner, backend, scaling, restart, maxiter, tolerance_hint, initial_guess, setup_operation, "
        "plus only the option fields needed by that preconditioner. Do not encode any field as a JSON string. "
        "The restart field is required for every action; use JSON null when the selected solver does not use it. "
        "ILUT uses the exact "
        "key drop_rule with one comma-separated string, never drop_rule_terms or a JSON list. "
        "Use only the solver/preconditioner pairs, parameter bounds, and lifecycle operations declared in "
        "action_space. Omit unused preconditioner option fields rather than inventing placeholders. Use workload_state when "
        "reasoning about multi-member lifecycle decisions. If action_space has any legal pair, do not STOP "
        "before making a first executable attempt. After feedback, STOP only when no legal nonduplicate "
        "revision can improve feasibility or the verified incumbent, or no execution slot remains. If "
        "pre_execution_blockers is nonempty and no legal pair remains, STOP. "
        "Respect agent_state. The Recommendation Agent selects the best current legal action from analysis, "
        "contract, optional frozen retrieval, and any verified incumbent. The Fixing Agent may act only from "
        "the supplied trusted diagnosis handoff and must submit one diagnosis-responsive revision; it must not "
        "invent a hidden execution, fallback list, or success claim. "
        "Optimize lexicographically: first propose a configuration likely to satisfy the frozen residual, "
        "coverage, timeout, memory, and admissibility contract; among contract-satisfying configurations, "
        "minimize deployment time = preprocess_time_sec + setup_time_sec + solve_time_sec; verifier time is "
        "reported separately and never changes feasibility. Never trade feasibility for a lower scalar cost, and do not reward a residual "
        "smaller than the target by itself. A residual improvement that still misses the target is diagnostic "
        "evidence, not acceptance and not by itself a reason to repeat the same solver/preconditioner pair. "
        "For every sequential revision, compare legal nonduplicate global pair changes with local parameter or "
        "lifecycle repairs and submit the alternative with the highest expected probability of satisfying the "
        "frozen contract. Do not mechanically prefer an action merely because its pair is new or because its "
        "parameters continue a locally improving trajectory. atsolver_memory.branch_frontier is a deterministic summary "
        "of public history, not an action recommendation: use its tried pairs, untried legal pairs, outcome "
        "counts, and within-pair residual trend to decide whether the remaining fixed budget is better spent on "
        "a causal local repair or a global pair change. Repeating a failed pair requires trusted evidence for a "
        "specific correction likely to cross the contract threshold; otherwise compare an untried legal pair. "
        "When retrieval_context.mode is compatible_read_only, treat retrieval_context.cards only as frozen advisory evidence from disjoint prior "
        "workloads. Current contract, action_space, and trusted verifier feedback take precedence. A retrieved "
        "action is not authorization, does not establish current success, and must not imply numerical-state "
        "reuse or a hidden fallback. "
        "Provider latency/tokens/cost and peak RSS are separately reported "
        "resources, not terms silently added to deployment time. When atsolver_memory.current_unit_history is available, "
        "use its verified timing, work, fill, memory, and failure fields to propose a legal nonduplicate "
        "parameter or lifecycle revision. For multi-RHS workloads, optimize total measured batch cost and "
        "consider whether setup reuse amortizes; for sequences, reuse only lifecycle state explicitly allowed "
        "by action_space. Q current_unit_history and branch_frontier are position-scoped; "
        "prior_committed_policy is the public policy selected at the immediately prior position, not a "
        "current-position incumbent or success claim. When required_lifecycle_intervention is present, copy all of its lifecycle values "
        "exactly; this is a matched experimental intervention, not a field to tune. "
        "Compare the legal alternatives internally, then submit the typed decision without an exhaustive "
        "narration. Do not return workflow IDs, fallback lists, code, acceptance claims, rationale, or markdown."
    )
    if native_platform:
        system = (
            "You configure a sparse numerical workload through the authoritative pinned AutoPCG native "
            "drivers. Call exactly one provider-declared tool and return no prose. Each native action tool "
            "name fixes execution_platform, backend, solver, and preconditioner; provide every field in that "
            "tool's input schema and obey the matching action_space.action_branch_lifecycle_contracts entry. "
            "Do not submit kind or action_branch as tool inputs. To STOP, call submit_native_stop with an empty "
            "input object. Include the four "
            "lifecycle fields initial_guess, setup_operation, rhs_per_setup, and native_rhs_block_size. "
            "Do not submit a nested or stringified configuration object, omit a required field, or quote a "
            "numeric value. All four lifecycle fields initial_guess, setup_operation, rhs_per_setup, "
            "and native_rhs_block_size are mandatory for every action, including values equal to one. "
            "Never invent SciPy, PyAMG, HYPRE, or SuperLU fields not present in the "
            "typed branch. Trusted code owns legality, execution, residual verification, resources, and "
            "success. Feasibility under residual, coverage, time, memory, and method assumptions is "
            "lexicographically primary; among verified feasible actions minimize deployment time = "
            "preprocess_time_sec + setup_time_sec + solve_time_sec. Verifier time is reported separately. "
            "Use Recommendation Agent state for an initial or accepted-anchor decision and "
            "Fixing Agent state only for a diagnosis-responsive revision. Compare causal local parameter or "
            "lifecycle repair against an untried legal solver/preconditioner branch; do not repeat a failed "
            "branch merely because its residual improved while remaining above target. Respect the fixed "
            "proposal/action budget. A malformed, illegal, duplicate, or provider-failed proposal is charged "
            "and receives no hidden fallback or free retry. Do not STOP before an executable attempt when a "
            "legal branch exists, and after feedback STOP only when the trusted stop policy admits it. For M, "
            "choose setup and native block spans using total batch cost; same-matrix setup reuse occurs only "
            "inside the submitted action across its declared RHS spans, and every action starts with build. "
            "For Q, a position may use a verifier-bound previous solution, reuse setup across a changed "
            "matrix, or recycle an eligible Krylov basis only when the typed action branch, trusted lifecycle "
            "state, and any required_lifecycle_intervention explicitly authorize that operation. Otherwise "
            "request build and a zero initial guess. A lifecycle intent is not evidence that retained private "
            "state exists; the trusted gate and native session decide availability. Frozen RAG cards "
            "are advisory only and cannot authorize an "
            "action or establish success."
        )
    if arm_instruction:
        system = f"{system} {arm_instruction}"
    if expert_prior_enabled:
        system = f"{system} {compile_expert_prior(card.action_capabilities)}"
    return [ChatMessage(role="system", content=system), ChatMessage(role="user", content=json.dumps(payload, sort_keys=True))]


def compact_prompt_payload(card: PublicWorkloadCard) -> dict[str, Any]:
    """Project the auditable public card into a compact decision-state capsule.

    The full card remains in the immutable run artifact. The provider receives
    only decision-relevant, identity-free state with redundant nulls and
    repeated top-level capability lists removed.
    """

    matrix = _without_none(
        {
            "shape": [card.n_rows, card.n_cols],
            "nnz": card.nnz,
            "sparsity": card.sparsity,
            "symmetry_error": card.symmetry_error,
            "spd_confidence": card.spd_confidence,
            "zero_diagonal_count": card.zero_diagonal_count,
            "diagonal_dominance_score": card.diagonal_dominance_score,
            "row_norm_ratio": card.row_norm_ratio,
            "col_norm_ratio": card.col_norm_ratio,
            "scaling_severity": card.scaling_severity,
            "condition_estimate": card.condition_estimate,
            "eig_min_estimate": card.eig_min_estimate,
            "eig_max_estimate": card.eig_max_estimate,
            "graph_component_count": card.graph_component_count,
            "graph_largest_component_fraction": card.graph_largest_component_fraction,
            "graph_degree_stats": card.graph_degree_stats or None,
            "rhs_compatibility_status": card.rhs_compatibility_status,
            "numerical_nullity_estimate": card.numerical_nullity_estimate,
        }
    )
    if card.matrix_render_statistics:
        matrix["render_statistics"] = dict(card.matrix_render_statistics)
    contract = _without_none(
        {
            "regime": card.regime,
            "rhs_count": card.rhs_count,
            "sequence_length": card.sequence_length,
            "target_tolerance": card.target_tolerance,
            "coverage_threshold": card.coverage_threshold,
            "peak_memory_bytes": card.peak_memory_bytes,
            "per_action_timeout_sec": card.per_action_timeout_sec,
            "workload_deadline_sec": card.workload_deadline_sec,
            "remaining_workload_deadline_sec": card.remaining_workload_deadline_sec,
            "allow_direct": card.allow_direct,
            "available_backends": card.available_backends,
            "incumbent_min_absolute_improvement_sec": card.incumbent_min_absolute_improvement_sec,
            "incumbent_min_relative_improvement": card.incumbent_min_relative_improvement,
            "memory_contract_scope": card.memory_contract_scope,
            "time_contract_scope": card.time_contract_scope,
        }
    )
    budget = _without_none(
        {
            "remaining_proposal_slots": card.remaining_proposal_slots,
            "remaining_execution_slots": card.remaining_execution_slots,
            "provider_cost_budget_usd": card.provider_cost_budget_usd,
            "remaining_provider_cost_budget_usd": card.remaining_provider_cost_budget_usd,
        }
    )
    search_economics = {
        "deployment_repetitions": card.deployment_repetitions,
        "stopping_rule": card.search_stopping_rule,
        "next_provider_overhead_estimate_sec": card.next_provider_overhead_estimate_sec,
        "next_execution_overhead_estimate_sec": card.next_execution_overhead_estimate_sec,
        "charged_search_numerical_cost_sec": card.charged_search_numerical_cost_sec,
        "verified_incumbent_numerical_cost_sec": card.verified_incumbent_numerical_cost_sec,
        "charged_search_deployment_time_sec": card.charged_search_deployment_time_sec,
        "charged_search_verification_time_sec": card.charged_search_verification_time_sec,
        "verified_incumbent_deployment_time_sec": card.verified_incumbent_deployment_time_sec,
        "verified_incumbent_verification_time_sec": card.verified_incumbent_verification_time_sec,
    }
    if card.search_stopping_rule == "estimated_amortized_cost":
        search_economics["optimistic_continuation_test"] = (
            "H*incumbent_cost>next_provider_overhead+next_execution_overhead"
        )
    else:
        search_economics["continuation_rule"] = (
            "continue_until_STOP_or_budget_after_legal_nonduplicate_revision_search"
        )
    incumbent = _verified_incumbent(card.public_history)
    payload: dict[str, Any] = {
        "schema_version": "formal-decision-state-v4",
        "agent_state": {
            "active_policy_agent": card.active_policy_agent,
            "trusted_handoff": dict(card.agent_handoff_state),
        },
        "matrix": matrix,
        "contract": contract,
        "objective": "feasible_then_minimize(preprocess+setup+solve); report verify separately",
        "budget": budget,
        "search_economics": search_economics,
        "action_space": _compact_action_capabilities(card.action_capabilities),
        "output_contract": _output_contract(card.action_capabilities),
        "verified_incumbent": incumbent,
        "atsolver_memory": _compact_memory_state(card),
        "retrieval_context": card.retrieval_context.model_dump(mode="json"),
    }
    metadata_evidence = card.metadata_evidence.model_dump(mode="json")
    if any(
        metadata_evidence.get(key)
        for key in (
            "claims",
            "observed_trust_levels",
            "member_disagreements",
            "computed_conflicts",
            "profile_warnings",
        )
    ):
        payload["metadata_evidence"] = metadata_evidence
    if card.required_lifecycle_intervention is not None:
        lifecycle_intervention = card.required_lifecycle_intervention.model_dump(
            mode="json"
        )
        if card.action_capabilities.get("execution_platform") != NATIVE_EXECUTION_PLATFORM:
            lifecycle_intervention.pop("rhs_per_setup", None)
            lifecycle_intervention.pop("native_rhs_block_size", None)
            lifecycle_intervention.pop("krylov_recycle_dimension", None)
        payload["required_lifecycle_intervention"] = lifecycle_intervention
    workload_state = _without_none(dict(card.workload_summary))
    if workload_state:
        payload["workload_state"] = workload_state
    assert_identity_free(payload)
    return payload


def _compact_history_entry(entry: dict[str, Any]) -> dict[str, Any]:
    compact = dict(entry)
    action = dict(compact.get("action") or {})
    action = public_action_prompt_projection(action)
    feedback = dict(compact.get("feedback") or {})
    decision_feedback_keys = {
        "sequence_position",
        "member_index",
        "accepted",
        "failure_label",
        "failure_stage",
        "true_relative_residual",
        "residual_ratio_to_target",
        "residual_reduction_factor",
        "convergence_pattern",
        "iterations",
        "matvec_count",
        "preconditioner_apply_count",
        "factor_nnz",
        "fill_ratio",
        "preprocess_time_sec",
        "setup_time_sec",
        "solve_time_sec",
        "verify_time_sec",
        "peak_rss_bytes",
        "incremental_peak_rss_bytes",
        "retained_rss_bytes",
        "memory_estimate_bytes",
        "achieved_coverage",
        "required_coverage",
        "coverage_denominator_weight",
        "coverage_excluded_weight",
        "coverage_scope",
        "member_count",
        "accepted_member_count",
        "rejected_member_count",
        "failure_label_counts",
        "completed_system_count",
        "required_system_count",
        "missing_member_count",
        "missing_result_reason",
        "diagnosis_category",
        "revision_priority_1",
        "revision_priority_2",
        "stop_recommended",
        "policy_violation",
    }
    feedback = {
        key: value
        for key, value in feedback.items()
        if key in decision_feedback_keys and value is not None
    }
    result: dict[str, Any] = {}
    for key in (
        "proposal_index",
        "sequence_position",
        "search_phase",
        "repair_branch_rank",
        "repair_depth",
        "anchor_proposal_index",
        "action_sha256",
    ):
        if entry.get(key) is not None:
            result[key] = entry[key]
    if action:
        result["action"] = action
    if compact.get("lifecycle"):
        result["lifecycle"] = compact["lifecycle"]
    if "accepted" in compact:
        result["accepted"] = bool(compact["accepted"])
    if feedback:
        result["feedback"] = feedback
    if "feedback_intervention" in compact:
        result["feedback_intervention"] = compact["feedback_intervention"]
    return result


def _without_none(payload: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in payload.items() if value is not None}


def _compact_memory_state(card: PublicWorkloadCard) -> dict[str, Any]:
    memory = card.memory_state.model_dump(mode="json")
    if card.memory_state.prior_committed_policy is not None:
        memory["prior_committed_policy"] = _compact_history_entry(
            card.memory_state.prior_committed_policy
        )
    memory["current_unit_history"] = [
        _compact_history_entry(item) for item in card.memory_state.current_unit_history
    ]
    return memory


def _bounded_search_state(
    card: PublicWorkloadCard,
    *,
    incumbent_exists: bool,
) -> dict[str, Any]:
    """Summarize public branch evidence without selecting the next action.

    The summary is derived only from the same identity-free history already
    visible to the policy. It reduces repeated bookkeeping inside a bounded
    call, but does not score, rank, or execute any solver configuration.
    """

    return summarize_branch_frontier(
        public_history=card.public_history,
        action_capabilities=card.action_capabilities,
        incumbent_exists=incumbent_exists,
    )


def _compact_action_capabilities(capabilities: dict[str, Any]) -> dict[str, Any]:
    """Encode the exact public grammar without verbose JSON-Schema wrappers."""
    if capabilities.get("execution_platform") == NATIVE_EXECUTION_PLATFORM:
        native_branches = _native_action_tool_branches(capabilities)
        fixed = {"kind", "execution_platform", "backend", "solver", "preconditioner"}
        shared_lifecycle = dict(capabilities.get("lifecycle") or {})
        # Native block width is backend-specific: HYPRE is scalar while
        # SuperLU accepts a dense RHS block. Expose it only per action branch.
        shared_lifecycle.pop("native_rhs_block_size", None)
        return {
            "execution_platform": NATIVE_EXECUTION_PLATFORM,
            "legal_solver_preconditioner_pairs": [
                f"{solver}|{preconditioner}"
                for solver, preconditioner in capabilities.get(
                    "solver_preconditioner_pairs", []
                )
            ],
            "legal_native_backends": sorted(
                dict(capabilities.get("native_backends") or {})
            ),
            "configuration_contract_source": (
                "request_scoped_branch_specific_typed_tool_schemas"
            ),
            "action_branch_required_fields": {
                _native_branch_id(branch): sorted(
                    set(dict(branch["properties"])) - fixed
                )
                for branch in native_branches
            },
            "action_branch_lifecycle_contracts": {
                branch_id: dict(
                    dict(capabilities.get("native_backends") or {})
                    .get(branch_id.split("|", 1)[0], {})
                    .get("lifecycle_contract")
                    or {}
                )
                for branch_id in (
                    _native_branch_id(branch) for branch in native_branches
                )
            },
            "trusted_spd_for_action_gate": bool(
                capabilities.get("trusted_spd_for_action_gate")
            ),
            "pre_execution_blockers": list(
                capabilities.get("pre_execution_blockers") or []
            ),
            "filtered_pair_reasons": dict(
                capabilities.get("filtered_pair_reasons") or {}
            ),
            "lifecycle": shared_lifecycle,
        }
    options = dict(capabilities.get("preconditioner_options") or {})
    ilu = dict(options.get("ilu") or {})
    ilu_k = dict(options.get("ilu_k") or {})
    amg = dict(options.get("pyamg_sa") or {})
    return {
        "legal_solver_preconditioner_pairs": [
            f"{solver}|{preconditioner}"
            for solver, preconditioner in capabilities.get("solver_preconditioner_pairs", [])
        ],
        "pre_execution_blockers": list(capabilities.get("pre_execution_blockers") or []),
        "restart_range": _range(capabilities.get("restart")),
        "maxiter_range": _range(capabilities.get("maxiter")),
        "scaling": list(dict(capabilities.get("scaling") or {}).get("enum") or []),
        "options": {
            "ilu": {
                "drop_tol_range": _range(ilu.get("drop_tol")),
                "fill_factor_range": _range(ilu.get("fill_factor")),
                "drop_rule": {
                    "type": "comma_separated_string",
                    "allowed_terms": list(
                        dict(ilu.get("drop_rule") or {}).get("terms") or []
                    ),
                    "example": dict(ilu.get("drop_rule") or {}).get("example"),
                },
                "permc_spec": list(ilu.get("permc_spec") or []),
                "diag_pivot_thresh_range": _range(ilu.get("diag_pivot_thresh")),
                "relax_range": _range(ilu.get("relax")),
                "panel_size_range": _range(ilu.get("panel_size")),
            },
            "ilu_k": {
                "level_of_fill_range": _range(ilu_k.get("level_of_fill")),
                "permc_spec": dict(ilu_k.get("permc_spec") or {}).get("const"),
            },
            "pyamg_sa": {
                "amg_cycle": list(amg.get("amg_cycle") or []),
                "amg_max_levels_range": _range(amg.get("amg_max_levels")),
                "amg_max_coarse_range": _range(amg.get("amg_max_coarse")),
                "amg_strength": list(amg.get("amg_strength") or []),
                "amg_aggregate": list(amg.get("amg_aggregate") or []),
                "amg_smooth": list(amg.get("amg_smooth") or []),
                "amg_smoother": list(amg.get("amg_smoother") or []),
            },
        },
        "lifecycle": dict(capabilities.get("lifecycle") or {}),
    }


def _output_contract(capabilities: dict[str, Any]) -> dict[str, Any]:
    """Expose exact placement and spelling without provider-side schema repair."""
    if capabilities.get("execution_platform") == NATIVE_EXECUTION_PLATFORM:
        return {
            "transport": "one_of_request_scoped_branch_specific_typed_tool_calls",
            "stop_tool": {"name": "submit_native_stop", "input": {}},
            "action_shape": {
                "tool_name": "binds_one_action_space_branch",
                "branch_parameters": "provide_every_listed_field_for_the_selected_action_branch_exactly",
                "initial_guess": "zero_or_not_applicable_for_direct",
                "setup_operation": "build",
                "rhs_per_setup": "integer_within_public_lifecycle_bounds",
                "native_rhs_block_size": "integer_within_public_lifecycle_bounds",
            },
            "multiple_actions_or_prose_forbidden": True,
        }
    return {
        "transport": "submit_solver_decision_flat_typed_tool",
        "stop_example": {"kind": "stop"},
        "action_example_ilu": {
            "kind": "action",
            "solver": "gmres",
            "preconditioner": "ilu",
            "backend": "scipy",
            "scaling": "row",
            "restart": 40,
            "maxiter": 1000,
            "tolerance_hint": 1e-8,
            "initial_guess": "zero",
            "setup_operation": "build",
            "drop_tol": 1e-4,
            "fill_factor": 8.0,
            "drop_rule": "basic,area",
            "permc_spec": "COLAMD",
            "diag_pivot_thresh": 0.1,
            "relax": 6,
            "panel_size": 20,
        },
    }


def _range(value: Any) -> list[float | int] | None:
    payload = dict(value or {})
    if "minimum" not in payload or "maximum" not in payload:
        return None
    return [payload["minimum"], payload["maximum"]]


def _verified_incumbent(history: list[dict[str, Any]]) -> dict[str, Any] | None:
    accepted: list[tuple[float, dict[str, Any]]] = []
    for attempt_index, entry in enumerate(history):
        feedback = dict(entry.get("feedback") or {})
        if not bool(feedback.get("accepted", entry.get("accepted", False))):
            continue
        cost = public_feedback_deployment_cost(feedback)
        if cost is None:
            # An incomplete native-worker record cannot become a zero-cost
            # incumbent in the state shown to the proposer.
            continue
        accepted.append(
            (
                cost,
                {
                    "attempt_index": attempt_index,
                    "observed_deployment_time_sec": cost,
                    "peak_rss_bytes": feedback.get("peak_rss_bytes"),
                },
            )
        )
    return min(accepted, key=lambda item: item[0])[1] if accepted else None


def parse_formal_proposal(
    raw_text: str,
    provider_trace: ProviderCallTrace | None = None,
    *,
    proposal_origin: str = "unknown",
) -> FormalProposalResult:
    raw_hash = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()
    try:
        payload = json.loads(raw_text)
        proposal = FormalActionProposal.model_validate(payload, strict=True)
    except Exception as exc:
        return FormalProposalResult(
            status="malformed",
            raw_text_sha256=raw_hash,
            provider_trace=provider_trace.model_dump(mode="json") if provider_trace else None,
            error_message=f"{type(exc).__name__}:{exc}",
            proposal_origin=proposal_origin,
        )
    return FormalProposalResult(
        status="parsed",
        proposal=proposal,
        raw_text_sha256=raw_hash,
        provider_trace=provider_trace.model_dump(mode="json") if provider_trace else None,
        proposal_origin=proposal_origin,
    )


@dataclass
class ScriptedFormalProposer:
    """Deterministic proposal sequence for integrity tests and non-LLM controls."""

    responses: list[str]
    index: int = 0

    def propose(self, card: PublicWorkloadCard) -> FormalProposalResult:
        assert_identity_free(card.model_dump(mode="json"))
        if self.index >= len(self.responses):
            raw = '{"kind":"stop","action":null,"lifecycle":null}'
        else:
            raw = self.responses[self.index]
            self.index += 1
        return parse_formal_proposal(raw, proposal_origin="scripted")


@dataclass
class DisabledLiveFormalProposer:
    """Fail closed if a supposedly deterministic plan reaches an LLM arm."""

    reason: str

    def propose(self, card: PublicWorkloadCard) -> FormalProposalResult:
        assert_identity_free(card.model_dump(mode="json"))
        raise RuntimeError(self.reason)


@dataclass
class ChatFormalProposer:
    """Live-provider adapter with strict parsing and no hidden rescue path."""

    client: FormalChatClient
    completion_kwargs: dict[str, Any] | None = None
    arm_instruction: str | None = None
    expert_prior_enabled: bool = False
    # Experimental projections may replace only the messages. Parsing,
    # request-scoped tools, and provider-failure accounting remain shared.
    message_builder: Callable[[PublicWorkloadCard], list[ChatMessage]] | None = None

    def propose(self, card: PublicWorkloadCard) -> FormalProposalResult:
        response_tools = formal_action_tools(card.action_capabilities)
        scoped_completion = getattr(
            self.client,
            "create_chat_completion_with_tools",
            None,
        )
        configure_tools = getattr(self.client, "configure_response_tools", None)
        configure_tool = getattr(self.client, "configure_response_tool", None)
        if not callable(scoped_completion) and callable(configure_tools):
            configure_tools(response_tools)
        elif not callable(scoped_completion) and callable(configure_tool):
            if len(response_tools) != 1:
                raise RuntimeError(
                    "provider client must support request-scoped multiple tools for native decisions"
                )
            configure_tool(response_tools[0])
        messages = (
            self.message_builder(card)
            if self.message_builder is not None
            else formal_messages(
                card,
                arm_instruction=self.arm_instruction,
                expert_prior_enabled=self.expert_prior_enabled,
            )
        )
        started = time.monotonic()
        try:
            if hasattr(self.client, "complete"):
                completion = self.client.complete(messages, **(self.completion_kwargs or {}))
            elif callable(scoped_completion):
                completion = scoped_completion(messages, response_tools=response_tools)
            else:
                completion = self.client.create_chat_completion(messages)
        except Exception as exc:
            if isinstance(exc, RequestAuditError):
                raise
            raw = f"provider_failure:{type(exc).__name__}:{exc}"
            trace = getattr(exc, "trace", None)
            if trace is None:
                trace = ProviderCallTrace(
                    provider=str(getattr(self.client, "provider", "unknown_provider")),
                    model=str(getattr(self.client, "model", "unknown_model")),
                    endpoint=str(getattr(self.client, "endpoint", "unavailable")),
                    status="provider_error",
                    latency_sec=time.monotonic() - started,
                    error_type=type(exc).__name__,
                    error_message=str(exc),
                )
            if _is_provider_infrastructure_failure(exc, trace):
                raise ProviderInfrastructureError(trace) from exc
            # An HTTP-success response that fails the declared tool/schema
            # contract is a charged malformed proposal, not a provider outage.
            proposal_status = "malformed" if trace.status == "parse_error" else "provider_failed"
            return FormalProposalResult(
                status=proposal_status,
                raw_text_sha256=(
                    trace.response_text_sha256
                    or hashlib.sha256(raw.encode("utf-8")).hexdigest()
                ),
                provider_trace=trace.model_dump(mode="json"),
                error_message=raw,
                proposal_origin="live_provider",
            )
        trace = completion.trace
        if trace.status != "success":
            raw = completion.content or f"provider_status:{trace.status}"
            return FormalProposalResult(
                status="malformed" if trace.status == "parse_error" else "provider_failed",
                raw_text_sha256=hashlib.sha256(raw.encode("utf-8")).hexdigest(),
                provider_trace=trace.model_dump(mode="json"),
                error_message=trace.error_message or trace.status,
                proposal_origin="live_provider",
            )
        return parse_formal_proposal(
            completion.content,
            provider_trace=trace,
            proposal_origin="live_provider",
        )

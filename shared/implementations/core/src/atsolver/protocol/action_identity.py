from __future__ import annotations

from copy import deepcopy
from typing import Any, Mapping

from atsolver.protocol.native_actions import (
    NativeSolverConfigurationAction,
    native_preconditioner_name,
    native_solver_name,
)


def action_solver_name(action: Any) -> str:
    if isinstance(action, NativeSolverConfigurationAction):
        return native_solver_name(action)
    return str(action.solver)


def action_preconditioner_name(action: Any) -> str:
    if isinstance(action, NativeSolverConfigurationAction):
        return native_preconditioner_name(action)
    return str(action.preconditioner)


def public_action_branch_key(action: Mapping[str, Any] | None) -> tuple[str, str] | None:

    if not isinstance(action, Mapping):
        return None
    solver = action.get("solver")
    preconditioner = action.get("preconditioner")
    if isinstance(solver, str) and solver and isinstance(preconditioner, str) and preconditioner:
        return solver, preconditioner
    backend = action.get("backend")
    if backend == "superlu_serial_session":
        return "direct", "none"
    if backend != "hypre_native_session":
        return None
    configuration = action.get("configuration")
    if not isinstance(configuration, Mapping):
        return None
    solver_config = configuration.get("solver")
    preconditioner_config = configuration.get("preconditioner")
    if not isinstance(solver_config, Mapping) or not isinstance(preconditioner_config, Mapping):
        return None
    method = solver_config.get("method")
    family = preconditioner_config.get("family")
    if not isinstance(method, str) or not method or not isinstance(family, str) or not family:
        return None
    return method, family


def public_action_local_parameters(action: Mapping[str, Any]) -> dict[str, Any]:

    payload = deepcopy(dict(action))
    if (
        payload.get("execution_platform") == "autopcg_native_v1"
        and isinstance(payload.get("solver"), str)
        and isinstance(payload.get("preconditioner"), str)
    ):
        local = payload.get("local_parameters")
        return deepcopy(dict(local)) if isinstance(local, Mapping) else {}
    if isinstance(payload.get("solver"), str) and isinstance(payload.get("preconditioner"), str):
        payload.pop("solver", None)
        payload.pop("preconditioner", None)
        return payload
    payload.pop("execution_platform", None)
    payload.pop("backend", None)
    configuration = payload.get("configuration")
    if not isinstance(configuration, dict):
        return payload
    solver_config = configuration.get("solver")
    if isinstance(solver_config, dict):
        solver_config.pop("method", None)
    preconditioner_config = configuration.get("preconditioner")
    if isinstance(preconditioner_config, dict):
        preconditioner_config.pop("family", None)
    return payload


def public_action_prompt_projection(action: Mapping[str, Any]) -> dict[str, Any]:

    pair = public_action_branch_key(action)
    if action.get("execution_platform") != "autopcg_native_v1" or pair is None:
        return {key: value for key, value in action.items() if value not in (None, {}, [])}
    if isinstance(action.get("solver"), str) and isinstance(action.get("preconditioner"), str):
        local = public_action_local_parameters(action)
    else:
        local = public_action_local_parameters(action)
    projected = {
        "execution_platform": "autopcg_native_v1",
        "backend": action.get("backend"),
        "solver": pair[0],
        "preconditioner": pair[1],
    }
    if local:
        projected["local_parameters"] = local
    return projected

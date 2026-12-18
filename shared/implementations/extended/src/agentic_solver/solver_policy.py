"""Typed PLAN policy helpers for verifier-grounded solver orchestration."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from pydantic import BaseModel

from agentic_solver.schemas import (
    SolverActionSpec,
    SolverPolicy,
    WorkflowSpec,
)
from agentic_solver.workflows.grammar import InvalidWorkflowError


def canonical_solver_policy(policy: SolverPolicy | dict[str, Any]) -> dict[str, Any]:
    """Return a behavior-level canonical policy dict for hashing and deduplication."""
    parsed = SolverPolicy.model_validate(policy)
    payload = parsed.model_dump(mode="json")
    payload.pop("rationale", None)
    payload["primary"] = _canonical_action(parsed.primary)
    payload["fallbacks"] = [_canonical_action(action) for action in parsed.fallbacks]
    return payload


def solver_policy_hash(policy: SolverPolicy | dict[str, Any]) -> str:
    """Hash the behavior-defining parts of a typed solver policy."""
    encoded = json.dumps(canonical_solver_policy(policy), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:24]


def policy_actions(policy: SolverPolicy | dict[str, Any]) -> list[SolverActionSpec]:
    """Return primary then fallback actions from a typed solver policy."""
    parsed = SolverPolicy.model_validate(policy)
    return [parsed.primary, *parsed.fallbacks]


def normalize_solver_action(action: SolverActionSpec) -> SolverActionSpec:
    """Normalize provider aliases without changing verifier-owned semantics."""
    return _normalize_dynamic_action(action)


def action_to_workflow_spec(
    action: Any,
    *,
    workflow_id: str,
    target_tolerance: float = 1e-8,
    policy_scaling: str = "none",
) -> WorkflowSpec:
    """Convert one typed action into the existing WorkflowSpec execution shape."""
    options = _options_dict(action.preconditioner_options)
    if action.restart is not None:
        options["restart"] = int(action.restart)
    scaling = action.scaling if action.scaling != "none" else ("none" if action.solver == "direct" else policy_scaling)
    if scaling != "none":
        options["scaling"] = scaling
    assumptions: list[str] = []
    if action.solver == "cg":
        assumptions = ["requires_spd", "requires_symmetric"]
    elif action.solver == "minres":
        assumptions = ["requires_symmetric"]
    return WorkflowSpec(
        workflow_id=workflow_id,
        backend=action.backend,
        solver=action.solver,
        preconditioner=action.preconditioner,
        tolerance=float(target_tolerance),
        max_iterations=0 if action.solver == "direct" else int(action.maxiter or 1000),
        options=options,
        assumptions=assumptions,
        workflow_family=f"{action.solver}_family",
        preconditioner_family=f"{action.preconditioner}_family",
        cost_tags=_cost_tags(action),
    )


def _canonical_action(action: Any) -> dict[str, Any]:
    """Canonicalize an action while ignoring non-authoritative tolerance hints."""
    payload = action.model_dump(mode="json")
    payload.pop("tolerance_hint", None)
    if payload.get("maxiter") is None:
        payload.pop("maxiter", None)
    if payload.get("restart") is None:
        payload.pop("restart", None)
    payload["preconditioner_options"] = {
        key: payload["preconditioner_options"][key]
        for key in sorted(payload.get("preconditioner_options", {}))
    }
    return payload


def _normalize_dynamic_action(action: SolverActionSpec) -> SolverActionSpec:
    """Normalize common provider aliases before workflow grammar validation."""
    solver = action.solver.lower().strip()
    preconditioner = action.preconditioner.lower().strip()
    backend = action.backend.lower().strip()
    if backend == "scipy":
        backend = "scipy_pyamg"
    if preconditioner in {"amg", "pyamg", "smoothed_aggregation"}:
        preconditioner = "pyamg_sa"
    if preconditioner in {"iluk", "ilu(k)", "ilu-k", "level_ilu", "level-of-fill"}:
        preconditioner = "ilu_k"
    if preconditioner in {"identity", "none"}:
        preconditioner = "none"
    if solver in {"flexible_gmres", "flexible-gmres", "f-gmres"}:
        solver = "fgmres"
    if solver == "spsolve":
        solver = "direct"
    if solver == "direct":
        preconditioner = "none"

    options = dict(action.preconditioner_options)
    alias_map = {
        "ilu_drop_tol": "drop_tol",
        "ilu_fill_factor": "fill_factor",
        "ilu_drop_rule": "drop_rule",
        "ilu_diag_pivot_thresh": "diag_pivot_thresh",
        "ilu_relax": "relax",
        "ilu_panel_size": "panel_size",
        "ilu_level": "level_of_fill",
        "ilu_k": "level_of_fill",
        "fill_level": "level_of_fill",
        "level": "level_of_fill",
        "k": "level_of_fill",
    }
    normalized_options: dict[str, Any] = {}
    for key, value in options.items():
        normalized_options[alias_map.get(str(key), str(key))] = value
    if preconditioner == "ilu" and "level_of_fill" in normalized_options:
        preconditioner = "ilu_k"
    return action.model_copy(
        update={
            "solver": solver,
            "preconditioner": preconditioner,
            "backend": backend,
            "preconditioner_options": normalized_options,
        }
    )


def validate_dynamic_action_bounds(action: Any, workflow: WorkflowSpec) -> None:
    """Reject provider-proposed numeric parameters outside conservative SciPy/PyAMG bounds."""
    if action.restart is not None and not 1 <= int(action.restart) <= 200:
        raise InvalidWorkflowError("restart must be in [1, 200]")
    if action.maxiter is not None and not 1 <= int(action.maxiter) <= 10000:
        raise InvalidWorkflowError("maxiter must be in [1, 10000]")
    options = workflow.options
    if "drop_tol" in options and not 1e-12 <= float(options["drop_tol"]) <= 1.0:
        raise InvalidWorkflowError("drop_tol must be in [1e-12, 1.0]")
    if "fill_factor" in options and not 1.0 <= float(options["fill_factor"]) <= 50.0:
        raise InvalidWorkflowError("fill_factor must be in [1.0, 50.0]")
    if "drop_rule" in options:
        _validate_drop_rule(str(options["drop_rule"]))
    if "permc_spec" in options and options["permc_spec"] not in {"NATURAL", "MMD_ATA", "MMD_AT_PLUS_A", "COLAMD"}:
        raise InvalidWorkflowError("permc_spec must be one of NATURAL, MMD_ATA, MMD_AT_PLUS_A, COLAMD")
    if "diag_pivot_thresh" in options and not 0.0 <= float(options["diag_pivot_thresh"]) <= 1.0:
        raise InvalidWorkflowError("diag_pivot_thresh must be in [0, 1]")
    if "relax" in options and not 1 <= int(options["relax"]) <= 100:
        raise InvalidWorkflowError("relax must be in [1, 100]")
    if "panel_size" in options and not 1 <= int(options["panel_size"]) <= 1000:
        raise InvalidWorkflowError("panel_size must be in [1, 1000]")
    if "level_of_fill" in options and not 0 <= int(options["level_of_fill"]) <= 8:
        raise InvalidWorkflowError("level_of_fill must be in [0, 8]")
    if "amg_max_levels" in options and not 1 <= int(options["amg_max_levels"]) <= 100:
        raise InvalidWorkflowError("amg_max_levels must be in [1, 100]")
    if "amg_max_coarse" in options and not 1 <= int(options["amg_max_coarse"]) <= 10000:
        raise InvalidWorkflowError("amg_max_coarse must be in [1, 10000]")


def _validate_drop_rule(raw: str) -> None:
    """Validate SuperLU ILUT drop-rule strings without interpreting them as ILU(k)."""
    allowed = {"basic", "prows", "column", "area", "secondary", "dynamic", "interp"}
    rules = {item.strip() for item in raw.split(",") if item.strip()}
    if not rules:
        raise InvalidWorkflowError("drop_rule must contain at least one SuperLU drop rule")
    unknown = rules - allowed
    if unknown:
        raise InvalidWorkflowError(f"drop_rule contains unsupported SuperLU rules: {sorted(unknown)}")


def _options_dict(options: Any) -> dict[str, Any]:
    if isinstance(options, BaseModel):
        return options.model_dump(mode="python", exclude_none=True)
    return dict(options)


def _cost_tags(action: SolverActionSpec) -> list[str]:
    """Attach coarse cost tags to generated workflow specs."""
    tags = ["direct"] if action.solver == "direct" else ["iterative"]
    if action.preconditioner in {"none", "jacobi"}:
        tags.append("cheap_setup")
    if action.preconditioner == "ilu":
        tags.append("ilu_setup")
    if action.preconditioner == "ilu_k":
        tags.append("ilu_k_setup")
    if action.preconditioner.startswith("pyamg") or action.preconditioner == "amg":
        tags.append("amg_setup")
    return tags

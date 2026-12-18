from __future__ import annotations

from typing import Any

from pydantic import BaseModel

from atsolver.schemas import (
    SolverActionSpec,
    WorkflowSpec,
)
from atsolver.workflows.grammar import InvalidWorkflowError


def action_to_workflow_spec(
    action: Any,
    *,
    workflow_id: str,
    target_tolerance: float = 1e-8,
    policy_scaling: str = "none",
) -> WorkflowSpec:
    options = _options_dict(action.preconditioner_options)
    if action.restart is not None:
        options["restart"] = int(action.restart)
    scaling = (
        action.scaling
        if action.scaling != "none"
        else ("none" if action.solver == "direct" else policy_scaling)
    )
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


def validate_dynamic_action_bounds(action: Any, workflow: WorkflowSpec) -> None:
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
    if "permc_spec" in options and options["permc_spec"] not in {
        "NATURAL",
        "MMD_ATA",
        "MMD_AT_PLUS_A",
        "COLAMD",
    }:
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

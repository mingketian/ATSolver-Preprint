"""User metadata constraints for safe workflow filtering and validation."""

from __future__ import annotations

from agentic_solver.schemas import ProblemMetadata, WorkflowSpec


def workflow_hard_constraint_violations(metadata: ProblemMetadata, workflow: WorkflowSpec) -> list[str]:
    """Return metadata constraints that make a workflow illegal to execute."""
    violations: list[str] = []
    if metadata.allow_direct is False and workflow.solver == "direct":
        violations.append("metadata_disallows_direct_solver")
    if metadata.available_backends and not _backend_allowed(workflow.backend, metadata.available_backends):
        violations.append(f"backend_not_in_user_available_backends:{workflow.backend}")
    return violations


def workflow_soft_constraint_warnings(metadata: ProblemMetadata, workflow: WorkflowSpec) -> list[str]:
    """Return metadata-driven warnings that should affect ranking but not legality."""
    warnings: list[str] = []
    if metadata.prefer_iterative is True and workflow.solver == "direct":
        warnings.append("user_prefers_iterative_but_workflow_is_direct")
    if metadata.risk_tolerance == "conservative" and any(tag.startswith("expensive") for tag in workflow.cost_tags):
        warnings.append("conservative_risk_tolerance_with_expensive_workflow")
    if metadata.max_solver_time_sec is not None and "expensive_ilu" in workflow.cost_tags:
        warnings.append("solver_time_budget_may_conflict_with_expensive_ilu")
    if metadata.memory_limit_bytes is not None and workflow.solver == "direct":
        warnings.append("memory_budget_may_conflict_with_direct_factorization")
    return warnings


def filter_workflows_for_metadata_constraints(
    workflows: list[WorkflowSpec],
    metadata: ProblemMetadata,
) -> tuple[list[WorkflowSpec], list[dict[str, object]]]:
    """Filter workflows by hard user constraints and return public exclusion rows."""
    kept: list[WorkflowSpec] = []
    exclusions: list[dict[str, object]] = []
    for workflow in workflows:
        violations = workflow_hard_constraint_violations(metadata, workflow)
        if violations:
            exclusions.append(
                {
                    "workflow_id": workflow.workflow_id,
                    "violations": violations,
                    "solver": workflow.solver,
                    "preconditioner": workflow.preconditioner,
                }
            )
        else:
            kept.append(workflow)
    return kept, exclusions


def effective_target_tolerance(metadata: ProblemMetadata, workflow: WorkflowSpec) -> float:
    """Apply stricter user target accuracy without relaxing the workflow tolerance."""
    if metadata.target_accuracy is None:
        return float(workflow.tolerance)
    return min(float(workflow.tolerance), float(metadata.target_accuracy))


def _backend_allowed(workflow_backend: str, available_backends: list[str]) -> bool:
    """Treat scipy and scipy_pyamg as aliases for the current concrete backend."""
    available = set(available_backends)
    workflow_aliases = {workflow_backend}
    if workflow_backend == "scipy":
        workflow_aliases.add("scipy_pyamg")
    if workflow_backend == "scipy_pyamg":
        workflow_aliases.add("scipy")
    return bool(workflow_aliases & available)

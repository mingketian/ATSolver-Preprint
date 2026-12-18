from __future__ import annotations

from atsolver.schemas import ProblemMetadata, WorkflowSpec


def workflow_hard_constraint_violations(metadata: ProblemMetadata, workflow: WorkflowSpec) -> list[str]:
    violations: list[str] = []
    if metadata.allow_direct is False and workflow.solver == "direct":
        violations.append("metadata_disallows_direct_solver")
    if metadata.available_backends and not _backend_allowed(workflow.backend, metadata.available_backends):
        violations.append(f"backend_not_in_user_available_backends:{workflow.backend}")
    return violations


def workflow_soft_constraint_warnings(metadata: ProblemMetadata, workflow: WorkflowSpec) -> list[str]:
    warnings: list[str] = []
    if metadata.prefer_iterative is True and workflow.solver == "direct":
        warnings.append("user_prefers_iterative_but_workflow_is_direct")
    if metadata.risk_tolerance == "conservative" and any(
        tag.startswith("expensive") for tag in workflow.cost_tags
    ):
        warnings.append("conservative_risk_tolerance_with_expensive_workflow")
    if metadata.max_solver_time_sec is not None and "expensive_ilu" in workflow.cost_tags:
        warnings.append("solver_time_budget_may_conflict_with_expensive_ilu")
    if metadata.memory_limit_bytes is not None and workflow.solver == "direct":
        warnings.append("memory_budget_may_conflict_with_direct_factorization")
    return warnings


def _backend_allowed(workflow_backend: str, available_backends: list[str]) -> bool:
    available = set(available_backends)
    workflow_aliases = {workflow_backend}
    if workflow_backend == "scipy":
        workflow_aliases.add("scipy_pyamg")
    if workflow_backend == "scipy_pyamg":
        workflow_aliases.add("scipy")
    return bool(workflow_aliases & available)

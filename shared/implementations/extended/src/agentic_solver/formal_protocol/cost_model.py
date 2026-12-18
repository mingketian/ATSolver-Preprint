"""Explicit cost semantics for online search and selected-policy deployment."""

from __future__ import annotations

from typing import Any

from agentic_solver.formal_protocol.schemas import (
    ExecutionCharge,
    FormalCostSummary,
    FormalRunRecord,
)


DEPLOYMENT_COST_FIELDS = (
    "preprocess_time_sec",
    "setup_time_sec",
    "solve_time_sec",
)
VERIFICATION_COST_FIELDS = ("verify_time_sec",)
TRIAL_LIFECYCLE_COST_FIELDS = (
    *DEPLOYMENT_COST_FIELDS,
    "verify_time_sec",
)
# Historical name retained for compatibility with downstream readers.
NUMERICAL_COST_FIELDS = TRIAL_LIFECYCLE_COST_FIELDS


def _execution_component_cost(
    execution: ExecutionCharge, fields: tuple[str, ...]
) -> float | None:
    values = [getattr(execution, field) for field in fields]
    if any(value is None for value in values):
        return None
    return sum(float(value) for value in values if value is not None)


def _public_component_cost(
    feedback: dict[str, Any], fields: tuple[str, ...]
) -> float | None:
    values = [feedback.get(field) for field in fields]
    if any(value is None for value in values):
        return None
    try:
        return sum(float(value) for value in values)
    except (TypeError, ValueError):
        return None


def execution_deployment_cost(execution: ExecutionCharge) -> float | None:
    """Return preprocess+setup+solve time for one deployable action."""
    return _execution_component_cost(execution, DEPLOYMENT_COST_FIELDS)


def execution_verification_cost(execution: ExecutionCharge) -> float | None:
    """Return verifier time, which is not part of policy deployment ranking."""
    return _execution_component_cost(execution, VERIFICATION_COST_FIELDS)


def execution_numerical_cost(execution: ExecutionCharge) -> float | None:
    """Return one action's measured lifecycle cost, or ``None`` if incomplete."""
    return _execution_component_cost(execution, TRIAL_LIFECYCLE_COST_FIELDS)


def public_feedback_deployment_cost(feedback: dict[str, Any]) -> float | None:
    """Return allowlisted preprocess+setup+solve time from public feedback."""
    return _public_component_cost(feedback, DEPLOYMENT_COST_FIELDS)


def public_feedback_verification_cost(feedback: dict[str, Any]) -> float | None:
    """Return separately reported verifier time from public feedback."""
    return _public_component_cost(feedback, VERIFICATION_COST_FIELDS)


def public_feedback_numerical_cost(feedback: dict[str, Any]) -> float | None:
    """Apply the same cost definition to an allowlisted public feedback record."""
    return _public_component_cost(feedback, TRIAL_LIFECYCLE_COST_FIELDS)


def summarize_formal_costs(
    *,
    run: FormalRunRecord,
    accepted_action_sha256: str | None,
    accepted_action_sha256s: list[str] | None = None,
    deployment_repetitions: int,
) -> FormalCostSummary:
    """Separate search, selected deployment, and provider/resource accounting.

    Deployment ranking uses preprocess+setup+solve. Verification, provider,
    controller, token, dollar, and wall-time views remain separate. Historical
    lifecycle projection fields are retained only for artifact compatibility.
    """
    deployment_costs = [execution_deployment_cost(item) for item in run.executions]
    verification_costs = [execution_verification_cost(item) for item in run.executions]
    lifecycle_costs = [execution_numerical_cost(item) for item in run.executions]
    breakdown_complete = all(value is not None for value in lifecycle_costs)
    search_deployment = (
        sum(float(value) for value in deployment_costs if value is not None)
        if all(value is not None for value in deployment_costs)
        else None
    )
    search_verification = (
        sum(float(value) for value in verification_costs if value is not None)
        if all(value is not None for value in verification_costs)
        else None
    )
    search_cost = (
        sum(float(value) for value in lifecycle_costs if value is not None)
        if breakdown_complete
        else None
    )
    selected_hashes = list(accepted_action_sha256s or [])
    if selected_hashes:
        selected_lifecycle_costs: list[float] = []
        selected_deployment_costs: list[float] = []
        selected_verification_costs: list[float] = []
        cursor = 0
        for action_hash in selected_hashes:
            selected = next(
                (
                    item
                    for item in run.executions[cursor:]
                    if item.action_sha256 == action_hash and item.accepted
                ),
                None,
            )
            if selected is None:
                selected_lifecycle_costs = []
                selected_deployment_costs = []
                selected_verification_costs = []
                break
            cursor = run.executions.index(selected, cursor) + 1
            lifecycle_cost = execution_numerical_cost(selected)
            selected_deployment = execution_deployment_cost(selected)
            selected_verification = execution_verification_cost(selected)
            if (
                lifecycle_cost is None
                or selected_deployment is None
                or selected_verification is None
            ):
                selected_lifecycle_costs = []
                selected_deployment_costs = []
                selected_verification_costs = []
                break
            selected_lifecycle_costs.append(lifecycle_cost)
            selected_deployment_costs.append(selected_deployment)
            selected_verification_costs.append(selected_verification)
        selected_lifecycle = (
            sum(selected_lifecycle_costs)
            if len(selected_lifecycle_costs) == len(selected_hashes)
            else None
        )
        selected_deployment = (
            sum(selected_deployment_costs)
            if len(selected_deployment_costs) == len(selected_hashes)
            else None
        )
        selected_verification = (
            sum(selected_verification_costs)
            if len(selected_verification_costs) == len(selected_hashes)
            else None
        )
    else:
        selected = next(
            (
                item
                for item in run.executions
                if accepted_action_sha256 is not None
                and item.action_sha256 == accepted_action_sha256
                and item.accepted
            ),
            None,
        )
        selected_lifecycle = execution_numerical_cost(selected) if selected is not None else None
        selected_deployment = execution_deployment_cost(selected) if selected is not None else None
        selected_verification = (
            execution_verification_cost(selected) if selected is not None else None
        )
    diagnostic_projected_total = (
        run.physical_cost.workload_wall_time_sec
        + deployment_repetitions * selected_deployment
        if selected_deployment is not None
        else None
    )
    diagnostic_amortized = (
        diagnostic_projected_total / deployment_repetitions
        if diagnostic_projected_total is not None and deployment_repetitions > 0
        else None
    )
    compatibility_projected_total = (
        search_cost + deployment_repetitions * selected_lifecycle
        if search_cost is not None and selected_lifecycle is not None
        else None
    )
    compatibility_amortized = (
        compatibility_projected_total / deployment_repetitions
        if compatibility_projected_total is not None and deployment_repetitions > 0
        else None
    )
    return FormalCostSummary(
        online_selected_deployment_time_sec=selected_deployment,
        online_selected_verification_time_sec=selected_verification,
        charged_search_deployment_time_sec=search_deployment,
        charged_search_verification_time_sec=search_verification,
        charged_search_trial_lifecycle_time_sec=search_cost,
        search_end_to_end_wall_time_sec=run.physical_cost.workload_wall_time_sec,
        provider_latency_sec=run.physical_cost.proposal_wall_time_sec,
        controller_overhead_sec=run.physical_cost.controller_overhead_sec,
        provider_cost_usd=run.physical_cost.provider_cost_usd,
        input_tokens=run.physical_cost.input_tokens,
        output_tokens=run.physical_cost.output_tokens,
        diagnostic_projected_search_plus_future_deployment_time_sec=diagnostic_projected_total,
        diagnostic_amortized_time_per_future_deployment_sec=diagnostic_amortized,
        selected_incumbent_numerical_cost_sec=selected_lifecycle,
        charged_search_numerical_cost_sec=search_cost,
        charged_search_execution_wall_sec=run.physical_cost.trusted_execution_wall_time_sec,
        numerical_breakdown_complete=breakdown_complete,
        future_deployment_repetitions=deployment_repetitions,
        projected_adaptation_plus_future_deployment_cost_sec=compatibility_projected_total,
        projected_amortized_cost_per_future_deployment_sec=compatibility_amortized,
    )

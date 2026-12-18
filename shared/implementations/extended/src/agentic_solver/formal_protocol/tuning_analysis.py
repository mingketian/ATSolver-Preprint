"""Execution-grounded summaries of parameter and lifecycle revisions."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from pydantic import Field

from agentic_solver.formal_protocol.schemas import (
    FormalCampaignResult,
    FormalWorkloadRunResult,
)
from agentic_solver.formal_protocol.action_identity import (
    action_parameter_state,
    action_preconditioner_name,
    action_scaling_name,
    action_solver_name,
)
from agentic_solver.schemas import StrictModel


class FormalTuningTransition(StrictModel):
    """One transition between consecutive trusted executions in a run."""

    arm_id: str
    run_id: str
    previous_proposal_index: int = Field(ge=0)
    current_proposal_index: int = Field(ge=0)
    solver_changed: bool
    preconditioner_changed: bool
    scaling_changed: bool
    iteration_parameters_changed: bool
    preconditioner_parameters_changed: bool
    lifecycle_changed: bool
    parameter_only_revision: bool
    previous_accepted: bool
    current_accepted: bool
    repair_recovery: bool
    accepted_cost_refinement: bool
    previous_numerical_lifecycle_cost_sec: float = Field(ge=0.0)
    current_numerical_lifecycle_cost_sec: float = Field(ge=0.0)
    numerical_lifecycle_cost_delta_sec: float


class FormalTuningArmSummary(StrictModel):
    arm_id: str
    run_count: int = Field(ge=0)
    executed_action_count: int = Field(ge=0)
    revision_count: int = Field(ge=0)
    solver_change_count: int = Field(ge=0)
    preconditioner_change_count: int = Field(ge=0)
    parameter_only_revision_count: int = Field(ge=0)
    lifecycle_revision_count: int = Field(ge=0)
    repair_recovery_count: int = Field(ge=0)
    accepted_cost_refinement_count: int = Field(ge=0)
    accepted_cost_worsening_count: int = Field(ge=0)
    total_accepted_cost_savings_sec: float = Field(ge=0.0)


class FormalTuningAnalysis(StrictModel):
    campaign_id: str
    protocol_sha256: str
    arm_summaries: list[FormalTuningArmSummary]
    transitions: list[FormalTuningTransition]


def analyze_formal_tuning(campaign: FormalCampaignResult) -> FormalTuningAnalysis:
    """Describe only revisions backed by two charged trusted executions."""
    transitions: list[FormalTuningTransition] = []
    run_counts: dict[str, int] = defaultdict(int)
    action_counts: dict[str, int] = defaultdict(int)
    for arm_id, isolated_runs in campaign.arm_results.items():
        for isolated in isolated_runs:
            run_counts[arm_id] += 1
            if isolated.result is None:
                continue
            action_counts[arm_id] += len(isolated.result.run.executions)
            transitions.extend(_run_transitions(arm_id, isolated.result))

    summaries = []
    for arm_id in sorted(campaign.arm_results):
        rows = [row for row in transitions if row.arm_id == arm_id]
        savings = sum(
            max(0.0, -row.numerical_lifecycle_cost_delta_sec)
            for row in rows
            if row.accepted_cost_refinement
        )
        summaries.append(
            FormalTuningArmSummary(
                arm_id=arm_id,
                run_count=run_counts[arm_id],
                executed_action_count=action_counts[arm_id],
                revision_count=len(rows),
                solver_change_count=sum(row.solver_changed for row in rows),
                preconditioner_change_count=sum(row.preconditioner_changed for row in rows),
                parameter_only_revision_count=sum(row.parameter_only_revision for row in rows),
                lifecycle_revision_count=sum(row.lifecycle_changed for row in rows),
                repair_recovery_count=sum(row.repair_recovery for row in rows),
                accepted_cost_refinement_count=sum(row.accepted_cost_refinement for row in rows),
                accepted_cost_worsening_count=sum(
                    row.previous_accepted
                    and row.current_accepted
                    and row.numerical_lifecycle_cost_delta_sec > 0.0
                    for row in rows
                ),
                total_accepted_cost_savings_sec=savings,
            )
        )
    return FormalTuningAnalysis(
        campaign_id=campaign.campaign_id,
        protocol_sha256=campaign.protocol_sha256,
        arm_summaries=summaries,
        transitions=transitions,
    )


def _run_transitions(arm_id: str, result: FormalWorkloadRunResult) -> list[FormalTuningTransition]:
    proposals = {row.proposal_index: row.proposal for row in result.private_proposals}
    executed = []
    for charge in result.run.executions:
        proposal = proposals.get(charge.source_proposal_index)
        if proposal is None or proposal.action is None or proposal.lifecycle is None:
            continue
        executed.append((charge, proposal))
    rows = []
    for (previous_charge, previous), (current_charge, current) in zip(
        executed, executed[1:], strict=False
    ):
        if previous.action is None or previous.lifecycle is None:
            raise ValueError("executed previous proposal is missing action state")
        if current.action is None or current.lifecycle is None:
            raise ValueError("executed current proposal is missing action state")
        previous_cost = _execution_cost(previous_charge)
        current_cost = _execution_cost(current_charge)
        previous_state = action_parameter_state(previous.action)
        current_state = action_parameter_state(current.action)
        solver_changed = action_solver_name(previous.action) != action_solver_name(current.action)
        preconditioner_changed = action_preconditioner_name(
            previous.action
        ) != action_preconditioner_name(current.action)
        scaling_changed = action_scaling_name(previous.action) != action_scaling_name(current.action)
        iteration_changed = any(
            previous_state.get(key) != current_state.get(key)
            for key in ("restart", "maxiter", "krylov_dim", "relative_tolerance")
        )
        preconditioner_parameters_changed = previous_state != current_state and not any(
            (solver_changed, preconditioner_changed, scaling_changed, iteration_changed)
        )
        lifecycle_changed = previous.lifecycle != current.lifecycle
        behavior_changed = any(
            (
                solver_changed,
                preconditioner_changed,
                scaling_changed,
                iteration_changed,
                preconditioner_parameters_changed,
                lifecycle_changed,
            )
        )
        rows.append(
            FormalTuningTransition(
                arm_id=arm_id,
                run_id=result.run.run_id,
                previous_proposal_index=previous_charge.source_proposal_index,
                current_proposal_index=current_charge.source_proposal_index,
                solver_changed=solver_changed,
                preconditioner_changed=preconditioner_changed,
                scaling_changed=scaling_changed,
                iteration_parameters_changed=iteration_changed,
                preconditioner_parameters_changed=preconditioner_parameters_changed,
                lifecycle_changed=lifecycle_changed,
                parameter_only_revision=(
                    behavior_changed
                    and not solver_changed
                    and not preconditioner_changed
                    and (scaling_changed or iteration_changed or preconditioner_parameters_changed)
                ),
                previous_accepted=previous_charge.accepted,
                current_accepted=current_charge.accepted,
                repair_recovery=not previous_charge.accepted and current_charge.accepted,
                accepted_cost_refinement=(
                    previous_charge.accepted
                    and current_charge.accepted
                    and current_cost < previous_cost
                ),
                previous_numerical_lifecycle_cost_sec=previous_cost,
                current_numerical_lifecycle_cost_sec=current_cost,
                numerical_lifecycle_cost_delta_sec=current_cost - previous_cost,
            )
        )
    return rows


def _execution_cost(charge: Any) -> float:
    return sum(
        float(getattr(charge, field) or 0.0)
        for field in (
            "preprocess_time_sec",
            "setup_time_sec",
            "solve_time_sec",
            "verify_time_sec",
        )
    )

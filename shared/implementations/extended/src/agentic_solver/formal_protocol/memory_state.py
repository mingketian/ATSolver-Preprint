"""Typed, identity-free ATSolver working-memory construction."""

from __future__ import annotations

import json
import math
from typing import Any

from agentic_solver.formal_protocol.action_identity import (
    public_action_branch_key,
    public_action_local_parameters,
)
from agentic_solver.formal_protocol.cost_model import public_feedback_deployment_cost
from agentic_solver.formal_protocol.schemas import (
    PublicATSolverMemoryState,
    PublicMemoryBudgetState,
    PublicMemoryIncumbentState,
    PublicMemoryProgressState,
    Regime,
)


_NONEXECUTION_STAGES = {
    "policy_validation",
    "proposal_validation",
    "proposal_parsing",
    "provider_call",
}


def summarize_branch_frontier(
    *,
    public_history: list[dict[str, Any]],
    action_capabilities: dict[str, Any],
    incumbent_exists: bool,
) -> dict[str, Any]:
    """Summarize public branch evidence without selecting or ranking an action."""

    legal_pairs = [
        f"{solver}|{preconditioner}"
        for solver, preconditioner in action_capabilities.get(
            "solver_preconditioner_pairs", []
        )
    ]
    pair_rows: dict[str, dict[str, Any]] = {}
    local_signatures: dict[str, set[str]] = {}
    residual_traces: dict[str, list[float]] = {}
    nonexecution_failures: dict[str, int] = {}
    tried_pairs: list[str] = []
    attempted_action_count = 0

    for entry in public_history:
        action = dict(entry.get("action") or {})
        feedback = dict(entry.get("feedback") or {})
        if not action:
            label = str(feedback.get("failure_label") or "")
            if label and label not in {"none", "accepted"}:
                nonexecution_failures[label] = nonexecution_failures.get(label, 0) + 1
            continue
        branch = public_action_branch_key(action)
        if branch is None:
            continue
        pair = f"{branch[0]}|{branch[1]}"
        attempted_action_count += 1
        if pair not in tried_pairs:
            tried_pairs.append(pair)
        row = pair_rows.setdefault(
            pair,
            {
                "proposal_attempts": 0,
                "observed_feedback_events": 0,
                "trusted_execution_outcomes": 0,
                "accepted_executions": 0,
                "failure_label_counts": {},
            },
        )
        row["proposal_attempts"] += 1
        local_payload = {
            "action": public_action_local_parameters(action),
            "lifecycle": dict(entry.get("lifecycle") or {}),
        }
        local_signatures.setdefault(pair, set()).add(
            json.dumps(local_payload, sort_keys=True, separators=(",", ":"))
        )
        accepted_observed = "accepted" in feedback or "accepted" in entry
        accepted = bool(feedback.get("accepted", entry.get("accepted", False)))
        if accepted_observed:
            row["observed_feedback_events"] += 1
            if accepted or str(feedback.get("failure_stage") or "") not in _NONEXECUTION_STAGES:
                row["trusted_execution_outcomes"] += 1
            row["accepted_executions"] += int(accepted)
        label = str(feedback.get("failure_label") or "")
        if label and label not in {"none", "accepted"}:
            counts = row["failure_label_counts"]
            counts[label] = counts.get(label, 0) + 1
        residual_ratio = feedback.get("residual_ratio_to_target")
        if isinstance(residual_ratio, (int, float)) and math.isfinite(float(residual_ratio)):
            residual_traces.setdefault(pair, []).append(float(residual_ratio))
        coverage = feedback.get("achieved_coverage")
        if isinstance(coverage, (int, float)) and math.isfinite(float(coverage)):
            row["best_achieved_coverage"] = max(
                float(coverage), float(row.get("best_achieved_coverage", 0.0))
            )
        if accepted:
            cost = public_feedback_deployment_cost(feedback)
            if cost is not None:
                row["best_accepted_deployment_time_sec"] = min(
                    cost,
                    float(row.get("best_accepted_deployment_time_sec", math.inf)),
                )
        for key in ("diagnosis_category", "convergence_pattern"):
            if feedback.get(key) is not None:
                row[f"latest_{key}"] = feedback[key]

    for pair, row in pair_rows.items():
        row["distinct_local_configurations"] = len(local_signatures.get(pair, set()))
        counts = dict(row.get("failure_label_counts") or {})
        if counts:
            row["failure_label_counts"] = dict(sorted(counts.items()))
        else:
            row.pop("failure_label_counts", None)
        ratios = residual_traces.get(pair, [])
        if ratios:
            row["first_residual_ratio_to_target"] = ratios[0]
            row["latest_residual_ratio_to_target"] = ratios[-1]
            row["best_residual_ratio_to_target"] = min(ratios)
            if ratios[-1] > 0.0:
                row["within_pair_residual_improvement_factor"] = ratios[0] / ratios[-1]

    tried_legal_pairs = [pair for pair in tried_pairs if pair in legal_pairs]
    return {
        "mode": "feasible_cost_search" if incumbent_exists else "feasibility_search",
        "proposal_history_entries": len(public_history),
        "attempted_action_count": attempted_action_count,
        "tried_legal_pairs": tried_legal_pairs,
        "untried_legal_pairs": [pair for pair in legal_pairs if pair not in tried_legal_pairs],
        "nonexecution_failure_counts": dict(sorted(nonexecution_failures.items())),
        "pair_evidence": pair_rows,
    }


def build_public_memory_state(
    *,
    regime: Regime,
    rhs_count: int,
    sequence_length: int,
    sequence_position: int | None,
    coverage_threshold: float,
    remaining_proposals: int,
    remaining_executions: int,
    remaining_workload_deadline_sec: float | None,
    remaining_provider_cost_budget_usd: float | None,
    active_policy_agent: str,
    agent_handoff_state: dict[str, Any],
    public_history: list[dict[str, Any]],
    prior_committed_policy: dict[str, Any] | None,
    action_capabilities: dict[str, Any],
    lifecycle_state: dict[str, Any],
    search_protocol_state: dict[str, Any],
    incumbent_deployment_time_sec: float | None,
    incumbent_verification_time_sec: float | None,
) -> PublicATSolverMemoryState:
    latest_feedback = dict(public_history[-1].get("feedback") or {}) if public_history else {}
    latest_coverage = latest_feedback.get("achieved_coverage")
    if not isinstance(latest_coverage, (int, float)) or not math.isfinite(
        float(latest_coverage)
    ):
        latest_coverage = None
    completed = int(sequence_position or 0) if regime == "Q" else 0
    incumbent_exists = incumbent_deployment_time_sec is not None
    return PublicATSolverMemoryState(
        regime=regime,
        budget=PublicMemoryBudgetState(
            remaining_proposal_slots=remaining_proposals,
            remaining_execution_slots=remaining_executions,
            remaining_workload_deadline_sec=remaining_workload_deadline_sec,
            remaining_provider_cost_budget_usd=remaining_provider_cost_budget_usd,
        ),
        progress=PublicMemoryProgressState(
            sequence_position=sequence_position,
            completed_sequence_positions=completed,
            required_sequence_positions=sequence_length,
            rhs_count=rhs_count,
            latest_achieved_coverage=(
                None if latest_coverage is None else float(latest_coverage)
            ),
            required_coverage=coverage_threshold,
        ),
        incumbent=PublicMemoryIncumbentState(
            verified=incumbent_exists,
            deployment_time_sec=incumbent_deployment_time_sec,
            verification_time_sec=incumbent_verification_time_sec,
        ),
        active_policy_agent=active_policy_agent,  # type: ignore[arg-type]
        trusted_handoff=dict(agent_handoff_state),
        prior_committed_policy=(
            None if prior_committed_policy is None else dict(prior_committed_policy)
        ),
        current_unit_history=list(public_history),
        latest_feedback=latest_feedback,
        branch_frontier=summarize_branch_frontier(
            public_history=public_history,
            action_capabilities=action_capabilities,
            incumbent_exists=incumbent_exists,
        ),
        lifecycle_state=dict(lifecycle_state),
        search_protocol_state=dict(search_protocol_state),
    )


__all__ = ["build_public_memory_state", "summarize_branch_frontier"]

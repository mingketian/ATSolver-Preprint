"""Identity-free public card and bounded verifier-feedback projection."""

from __future__ import annotations

import math
from typing import Any

from agentic_solver.formal_protocol.schemas import (
    FormalLifecycleIntent,
    PublicMetadataEvidence,
    PublicRetrievalContext,
    PublicWorkloadCard,
    WorkloadContract,
)
from agentic_solver.formal_protocol.capabilities import public_action_capabilities
from agentic_solver.formal_protocol.cost_model import (
    public_feedback_deployment_cost,
    public_feedback_numerical_cost,
    public_feedback_verification_cost,
)
from agentic_solver.formal_protocol.memory_state import build_public_memory_state
from agentic_solver.formal_protocol.projection_contract import (
    PUBLIC_CARD_PROJECTION_ALLOWLIST,
    PUBLIC_CARD_PROJECTION_SCHEMA_SHA256,
)
from agentic_solver.schemas import MatrixProfile, ProblemMetadata

FORBIDDEN_PUBLIC_KEYS = {
    "case_id",
    "workload_id",
    "family",
    "family_id",
    "source",
    "source_uri",
    "matrix_uri",
    "rhs_uri",
    "matrix_sha256",
    "fingerprint",
    "path",
    "x_true",
    "oracle",
    "traceback",
}

PUBLIC_FEEDBACK_KEYS = (
    "sequence_position",
    "member_index",
    "accepted",
    "failure_label",
    "true_relative_residual",
    "residual_ratio_to_target",
    "iterations",
    "residual_history_length",
    "initial_true_residual",
    "best_true_residual",
    "residual_reduction_factor",
    "tail_log10_residual_slope",
    "convergence_pattern",
    "matvec_count",
    "preconditioner_apply_count",
    "factor_nnz",
    "fill_ratio",
    "preprocess_time_sec",
    "setup_time_sec",
    "solve_time_sec",
    "verify_time_sec",
    "peak_rss_bytes",
    "baseline_rss_bytes",
    "incremental_peak_rss_bytes",
    "retained_rss_bytes",
    "memory_estimate_bytes",
    "action_worker_startup_time_sec",
    "action_worker_numerical_time_sec",
    "failure_stage",
    "achieved_coverage",
    "required_coverage",
    "coverage_weight",
    "coverage_numerator_contribution",
    "excluded_from_coverage",
    "missing_result_reason",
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
    "diagnosis_category",
    "revision_priority_1",
    "revision_priority_2",
    "stop_recommended",
    "policy_violation",
)


def project_workload_card(
    *,
    profile: MatrixProfile,
    constraint_profiles: list[MatrixProfile] | None = None,
    constraint_metadata: list[ProblemMetadata] | None = None,
    contract: WorkloadContract,
    remaining_proposals: int,
    remaining_executions: int,
    remaining_provider_cost_budget_usd: float | None = None,
    remaining_workload_deadline_sec: float | None = None,
    public_history: list[dict[str, Any]] | None = None,
    retrieved_experience: list[dict[str, Any]] | None = None,
    workload_summary: dict[str, Any] | None = None,
    matrix_render_statistics: dict[str, Any] | None = None,
    sequence_position: int | None = None,
    lifecycle_state: dict[str, Any] | None = None,
    search_protocol_state: dict[str, Any] | None = None,
    active_policy_agent: str = "recommendation",
    agent_handoff_state: dict[str, Any] | None = None,
    prior_committed_policy: dict[str, Any] | None = None,
    required_lifecycle_intervention: FormalLifecycleIntent | None = None,
) -> PublicWorkloadCard:
    if contract.regime == "Q" and sequence_position is None:
        sequence_position = 0
    history = list(public_history or [])
    unit_history = _position_scoped_history(
        history,
        regime=contract.regime,
        sequence_position=sequence_position,
    )
    experiences = list(retrieved_experience or [])
    lifecycle = dict(lifecycle_state or {})
    search_protocol = dict(search_protocol_state or {})
    handoff = dict(agent_handoff_state or {})
    (
        search_cost,
        search_deployment,
        search_verification,
        incumbent_cost,
        incumbent_deployment,
        incumbent_verification,
    ) = _public_search_costs(unit_history)
    action_capabilities = public_action_capabilities(
        contract,
        constraint_profiles if constraint_profiles is not None else profile,
        constraint_metadata,
    )
    memory_state = build_public_memory_state(
        regime=contract.regime,
        rhs_count=contract.rhs_count,
        sequence_length=contract.system_count,
        sequence_position=sequence_position,
        coverage_threshold=contract.coverage_threshold,
        remaining_proposals=remaining_proposals,
        remaining_executions=remaining_executions,
        remaining_workload_deadline_sec=remaining_workload_deadline_sec,
        remaining_provider_cost_budget_usd=remaining_provider_cost_budget_usd,
        active_policy_agent=active_policy_agent,
        agent_handoff_state=handoff,
        public_history=unit_history,
        prior_committed_policy=prior_committed_policy,
        action_capabilities=action_capabilities,
        lifecycle_state=lifecycle,
        search_protocol_state=search_protocol,
        incumbent_deployment_time_sec=incumbent_deployment,
        incumbent_verification_time_sec=incumbent_verification,
    )
    card = PublicWorkloadCard(
        projection_schema_sha256=PUBLIC_CARD_PROJECTION_SCHEMA_SHA256,
        regime=contract.regime,
        n_rows=int(profile.n_rows or 0),
        n_cols=int(profile.n_cols or 0),
        nnz=int(profile.nnz or 0),
        sparsity=profile.sparsity,
        symmetry_error=profile.symmetry_error,
        spd_confidence=profile.spd_confidence,
        zero_diagonal_count=int(profile.zero_diagonal_count or 0),
        diagonal_dominance_score=profile.diagonal_dominance_score,
        row_norm_ratio=profile.row_norm_ratio,
        col_norm_ratio=profile.col_norm_ratio,
        scaling_severity=profile.scaling_severity,
        condition_estimate=profile.condition_estimate,
        eig_min_estimate=profile.eig_min_estimate,
        eig_max_estimate=profile.eig_max_estimate,
        graph_component_count=profile.graph_component_count,
        graph_largest_component_fraction=profile.graph_largest_component_fraction,
        graph_degree_stats=dict(profile.graph_degree_stats),
        rhs_compatibility_status=profile.rhs_compatibility_status,
        numerical_nullity_estimate=profile.numerical_nullity_estimate,
        metadata_evidence=_public_metadata_evidence(
            profiles=constraint_profiles or [profile],
            metadata=constraint_metadata or [],
        ),
        rhs_count=contract.rhs_count,
        sequence_length=contract.system_count,
        sequence_position=sequence_position,
        target_tolerance=contract.target_tolerance,
        coverage_threshold=contract.coverage_threshold,
        coverage_weights=list(
            contract.coverage_weights
            or [1.0] * (contract.system_count * contract.rhs_count)
        ),
        missing_result_rule=contract.missing_result_rule,
        peak_memory_bytes=contract.peak_memory_bytes,
        per_action_timeout_sec=contract.per_action_timeout_sec,
        workload_deadline_sec=contract.workload_deadline_sec,
        remaining_workload_deadline_sec=remaining_workload_deadline_sec,
        workload_deadline_scope=contract.workload_deadline_scope,
        provider_cost_budget_usd=contract.provider_cost_budget_usd,
        remaining_provider_cost_budget_usd=remaining_provider_cost_budget_usd,
        remaining_proposal_slots=remaining_proposals,
        remaining_execution_slots=remaining_executions,
        available_solvers=list(action_capabilities["effective_available_solvers"]),
        available_preconditioners=list(
            action_capabilities["effective_available_preconditioners"]
        ),
        available_backends=list(action_capabilities["effective_available_backends"]),
        allow_direct=bool(action_capabilities["effective_allow_direct"]),
        capability_record=contract.capability_record,
        incumbent_min_absolute_improvement_sec=contract.incumbent_min_absolute_improvement_sec,
        incumbent_min_relative_improvement=contract.incumbent_min_relative_improvement,
        memory_contract_scope=contract.memory_contract_scope,
        time_contract_scope=contract.time_contract_scope,
        deployment_repetitions=contract.deployment_repetitions,
        search_stopping_rule=contract.search_stopping_rule,
        next_provider_overhead_estimate_sec=contract.next_provider_overhead_estimate_sec,
        next_execution_overhead_estimate_sec=contract.next_execution_overhead_estimate_sec,
        charged_search_numerical_cost_sec=search_cost,
        verified_incumbent_numerical_cost_sec=incumbent_cost,
        charged_search_deployment_time_sec=search_deployment,
        charged_search_verification_time_sec=search_verification,
        verified_incumbent_deployment_time_sec=incumbent_deployment,
        verified_incumbent_verification_time_sec=incumbent_verification,
        active_policy_agent=active_policy_agent,
        agent_handoff_state=handoff,
        required_lifecycle_intervention=required_lifecycle_intervention,
        action_capabilities=action_capabilities,
        workload_summary=dict(workload_summary or {}),
        matrix_render_statistics=dict(matrix_render_statistics or {}),
        lifecycle_state=lifecycle,
        search_protocol_state=search_protocol,
        public_history=unit_history,
        retrieval_context=PublicRetrievalContext(
            mode=(
                "compatible_read_only"
                if retrieved_experience is not None
                else "disabled"
            ),
            cards=experiences,
        ),
        memory_state=memory_state,
    )
    public_fields = set(type(card).model_fields)
    allowlisted_fields = set(PUBLIC_CARD_PROJECTION_ALLOWLIST)
    if public_fields != allowlisted_fields:
        raise RuntimeError(
            "public projection schema drift: "
            f"unlisted={sorted(public_fields - allowlisted_fields)}, "
            f"stale_allowlist={sorted(allowlisted_fields - public_fields)}"
        )
    assert_identity_free(card.model_dump(mode="json"))
    return card


def _position_scoped_history(
    history: list[dict[str, Any]],
    *,
    regime: str,
    sequence_position: int | None,
) -> list[dict[str, Any]]:
    """Keep branch, feedback, and incumbent evidence local to one Q position."""

    if regime != "Q":
        return history
    if sequence_position is None:
        raise ValueError("Regime Q public projection requires a sequence position")
    return [
        entry
        for entry in history
        if entry.get("sequence_position") == sequence_position
    ]


_PUBLIC_METADATA_CLAIMS = (
    "is_spd",
    "is_symmetric",
    "is_indefinite",
    "is_graph_laplacian",
    "expected_ill_conditioned",
    "multiple_rhs",
    "has_block_structure",
    "has_nullspace",
    "prefer_iterative",
    "risk_tolerance",
)


def _public_metadata_evidence(
    *,
    profiles: list[MatrixProfile],
    metadata: list[ProblemMetadata],
) -> PublicMetadataEvidence:
    claims: dict[str, bool | str] = {}
    disagreements: list[str] = []
    for field_name in _PUBLIC_METADATA_CLAIMS:
        values = [
            getattr(item, field_name)
            for item in metadata
            if getattr(item, field_name) not in (None, "unknown")
        ]
        unique = list(dict.fromkeys(values))
        if len(unique) == 1:
            claims[field_name] = unique[0]
        elif len(unique) > 1:
            disagreements.append(f"member_metadata_disagreement:{field_name}")
    trust_levels = sorted(
        {
            item.trust_level
            for item in metadata
            if item.trust_level in {"high", "medium", "low", "unknown"}
        }
    )
    return PublicMetadataEvidence(
        claims=claims,
        observed_trust_levels=trust_levels,
        member_disagreements=disagreements,
        computed_conflicts=sorted(
            {conflict for item in profiles for conflict in item.metadata_conflicts}
        ),
        profile_warnings=sorted(
            {warning for item in profiles for warning in item.profile_warnings}
        ),
    )


def project_public_feedback(payload: dict[str, Any]) -> dict[str, Any]:
    return {key: _json_finite(payload.get(key)) for key in PUBLIC_FEEDBACK_KEYS}


def _json_finite(value: Any) -> Any:
    """Remove non-finite numerics before feedback reaches a provider or artifact."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: _json_finite(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_finite(item) for item in value]
    return value


def assert_identity_free(payload: Any) -> None:
    """Recursively reject forbidden field names from a public projection."""
    if isinstance(payload, dict):
        overlap = FORBIDDEN_PUBLIC_KEYS & set(payload)
        if overlap:
            raise ValueError(f"public projection leaks forbidden keys: {sorted(overlap)}")
        for value in payload.values():
            assert_identity_free(value)
    elif isinstance(payload, list):
        for value in payload:
            assert_identity_free(value)


def _public_search_costs(
    history: list[dict[str, Any]],
) -> tuple[
    float | None,
    float | None,
    float | None,
    float | None,
    float | None,
    float | None,
]:
    lifecycle_costs: list[float] = []
    deployment_costs: list[float] = []
    verification_costs: list[float] = []
    accepted_lifecycle: list[float] = []
    accepted_deployment: list[float] = []
    accepted_verification: list[float] = []
    saw_execution_cost = False
    for entry in history:
        feedback = dict(entry.get("feedback") or {})
        if not feedback:
            continue
        lifecycle_cost = public_feedback_numerical_cost(feedback)
        deployment_cost = public_feedback_deployment_cost(feedback)
        verification_cost = public_feedback_verification_cost(feedback)
        if lifecycle_cost is None or deployment_cost is None or verification_cost is None:
            continue
        saw_execution_cost = True
        lifecycle_costs.append(lifecycle_cost)
        deployment_costs.append(deployment_cost)
        verification_costs.append(verification_cost)
        if bool(feedback.get("accepted", False)):
            accepted_lifecycle.append(lifecycle_cost)
            accepted_deployment.append(deployment_cost)
            accepted_verification.append(verification_cost)
    if not saw_execution_cost:
        return None, None, None, None, None, None
    incumbent_index = (
        min(range(len(accepted_deployment)), key=accepted_deployment.__getitem__)
        if accepted_deployment
        else None
    )
    return (
        sum(lifecycle_costs),
        sum(deployment_costs),
        sum(verification_costs),
        accepted_lifecycle[incumbent_index] if incumbent_index is not None else None,
        accepted_deployment[incumbent_index] if incumbent_index is not None else None,
        accepted_verification[incumbent_index] if incumbent_index is not None else None,
    )

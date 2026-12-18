"""Machine-readable disclosure policy for every PublicWorkloadCard field."""

from __future__ import annotations

from typing import Any

from agentic_solver.formal_protocol.manifest import canonical_sha256
from agentic_solver.formal_protocol.schemas import PublicWorkloadCard


_GROUPS = {
    "schema": ["schema_version", "projection_schema_sha256"],
    "deterministic_matrix_analysis": [
        "n_rows",
        "n_cols",
        "nnz",
        "sparsity",
        "symmetry_error",
        "spd_confidence",
        "zero_diagonal_count",
        "diagonal_dominance_score",
        "row_norm_ratio",
        "col_norm_ratio",
        "scaling_severity",
        "condition_estimate",
        "eig_min_estimate",
        "eig_max_estimate",
        "graph_component_count",
        "graph_largest_component_fraction",
        "graph_degree_stats",
        "rhs_compatibility_status",
        "numerical_nullity_estimate",
    ],
    "typed_advisory_metadata": ["metadata_evidence"],
    "deterministic_matrix_rendering": ["matrix_render_statistics"],
    "workload_shape": [
        "regime",
        "rhs_count",
        "sequence_length",
        "sequence_position",
        "workload_summary",
        "lifecycle_state",
    ],
    "frozen_acceptance_contract": [
        "target_tolerance",
        "coverage_threshold",
        "coverage_weights",
        "missing_result_rule",
        "peak_memory_bytes",
        "per_action_timeout_sec",
        "workload_deadline_sec",
        "workload_deadline_scope",
        "allow_direct",
        "memory_contract_scope",
        "time_contract_scope",
        "capability_record",
    ],
    "remaining_budget": [
        "provider_cost_budget_usd",
        "remaining_provider_cost_budget_usd",
        "remaining_workload_deadline_sec",
        "remaining_proposal_slots",
        "remaining_execution_slots",
    ],
    "action_grammar": [
        "available_solvers",
        "available_preconditioners",
        "available_backends",
        "action_capabilities",
    ],
    "prespecified_experimental_intervention": ["required_lifecycle_intervention"],
    "multi_agent_handoff": ["active_policy_agent", "agent_handoff_state"],
    "search_and_cost_state": [
        "incumbent_min_absolute_improvement_sec",
        "incumbent_min_relative_improvement",
        "deployment_repetitions",
        "search_stopping_rule",
        "next_provider_overhead_estimate_sec",
        "next_execution_overhead_estimate_sec",
        "charged_search_numerical_cost_sec",
        "verified_incumbent_numerical_cost_sec",
        "charged_search_deployment_time_sec",
        "charged_search_verification_time_sec",
        "verified_incumbent_deployment_time_sec",
        "verified_incumbent_verification_time_sec",
        "optimization_objective",
        "deployment_cost_terms",
        "verification_cost_terms",
        "numerical_lifecycle_cost_terms",
        "separately_reported_costs",
        "search_protocol_state",
    ],
    "bounded_information_channels": [
        "public_history",
        "memory_state",
    ],
    "cross_workload_retrieval_channel": ["retrieval_context"],
}


def build_public_card_disclosure_manifest() -> dict[str, Any]:
    classified = {field for fields in _GROUPS.values() for field in fields}
    schema_fields = set(PublicWorkloadCard.model_fields)
    missing = sorted(schema_fields - classified)
    extra = sorted(classified - schema_fields)
    rows = []
    for group, fields in _GROUPS.items():
        for field in fields:
            rows.append(
                {
                    "field": field,
                    "source_group": group,
                    "provider_visibility": "decision_relevant_compact_projection",
                    "private_identity_or_oracle": False,
                }
            )
    payload: dict[str, Any] = {
        "schema_version": "public-workload-card-disclosure-v1",
        "status": "pass" if not missing and not extra else "fail",
        "public_card_field_count": len(schema_fields),
        "classified_field_count": len(classified),
        "unclassified_fields": missing,
        "unknown_classified_fields": extra,
        "transport_semantics": (
            "The immutable card contains every allowlisted field. The provider payload groups and "
            "deduplicates those same decision facts; it never receives case IDs, paths, fingerprints, "
            "held-out outcomes, verifier internals, or arbitrary user data."
        ),
        "fields": sorted(rows, key=lambda row: row["field"]),
    }
    payload["artifact_sha256"] = canonical_sha256(payload)
    return payload

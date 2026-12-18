"""Versioned public-card projection contract shared by schemas and evidence records."""

from __future__ import annotations

import hashlib
import json


PUBLIC_CARD_SCHEMA_VERSION = "formal-card-v12"

# This is an explicit fail-closed allowlist, not a list inferred from a model
# dump. Any new public field must therefore update this contract deliberately.
PUBLIC_CARD_PROJECTION_ALLOWLIST = (
    "schema_version",
    "projection_schema_sha256",
    "regime",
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
    "metadata_evidence",
    "rhs_count",
    "sequence_length",
    "sequence_position",
    "target_tolerance",
    "coverage_threshold",
    "coverage_weights",
    "missing_result_rule",
    "peak_memory_bytes",
    "per_action_timeout_sec",
    "workload_deadline_sec",
    "remaining_workload_deadline_sec",
    "workload_deadline_scope",
    "provider_cost_budget_usd",
    "remaining_provider_cost_budget_usd",
    "remaining_proposal_slots",
    "remaining_execution_slots",
    "available_solvers",
    "available_preconditioners",
    "available_backends",
    "allow_direct",
    "capability_record",
    "incumbent_min_absolute_improvement_sec",
    "incumbent_min_relative_improvement",
    "memory_contract_scope",
    "time_contract_scope",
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
    "active_policy_agent",
    "agent_handoff_state",
    "required_lifecycle_intervention",
    "action_capabilities",
    "workload_summary",
    "matrix_render_statistics",
    "lifecycle_state",
    "search_protocol_state",
    "public_history",
    "retrieval_context",
    "memory_state",
)


def _projection_schema_sha256() -> str:
    payload = {
        "schema_version": PUBLIC_CARD_SCHEMA_VERSION,
        "allowlist": list(PUBLIC_CARD_PROJECTION_ALLOWLIST),
        "forbidden_classes": [
            "source_identity",
            "private_path",
            "private_fingerprint",
            "held_out_outcome",
            "verifier_only_state",
        ],
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


PUBLIC_CARD_PROJECTION_SCHEMA_SHA256 = _projection_schema_sha256()

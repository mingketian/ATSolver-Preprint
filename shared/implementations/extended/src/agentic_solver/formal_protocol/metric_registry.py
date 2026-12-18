"""Frozen metric semantics for formal, compatibility, and diagnostic evidence."""

from __future__ import annotations

from typing import Any


def formal_metric_registry() -> dict[str, Any]:
    """Return the machine-readable estimand registry emitted with every aggregate."""

    metrics = [
        _metric(
            "task_correct",
            "correctness",
            ["applicable", "task_correct", "not_applicable_reason"],
            "rate_among_applicable_plus_not_applicable_count",
            "primary",
            "applicable_runs_only",
        ),
        _metric(
            "contract_satisfied",
            "correctness",
            ["applicable", "satisfied", "not_applicable_reason"],
            "rate_among_applicable_plus_not_applicable_count",
            "primary",
            "applicable_runs_only",
        ),
        _metric("weighted_coverage", "correctness", "best_achieved_coverage", "distribution", "primary", "ITT"),
        _metric("correct_fail_closed", "correctness", "correct_fail_closed", "rate", "primary", "ITT"),
        _metric("true_relative_residual", "correctness", "worst_true_relative_residual", "distribution", "primary", "null_on_native_failure"),
        _metric("proposal_count", "agent_behavior", "proposal_count", "distribution", "primary", "ITT"),
        _metric("trusted_execution_count", "agent_behavior", "trusted_execution_count", "distribution", "primary", "ITT"),
        _metric("rejected_execution_count", "agent_behavior", "rejected_execution_count", "distribution", "primary", "ITT"),
        _metric("selected_action_distribution", "agent_behavior", "selected_action_label", "counts", "secondary", "ITT"),
        _metric("first_action_success", "agent_behavior", "top1_success", "rate", "primary", "ITT"),
        _metric("top3_success", "agent_behavior", "top3_success", "rate", "historical_compatibility", "ITT"),
        _metric(
            "success_at_budget",
            "agent_behavior",
            ["success_at_k.csv:k", "success_at_k.csv:success_rate"],
            "full_prefix_curve_with_success_at_declared_proposal_budget_endpoint",
            "primary_for_RQ1",
            "all_charged_proposal_slots_including_invalid_rejected_duplicate_and_unaffordable",
        ),
        _metric("repair_triggered", "agent_behavior", "execution_recovery_triggered", "rate", "primary", "ITT"),
        _metric("repair_succeeded", "agent_behavior", "execution_recovery_success", "rate_given_trigger", "primary", "ITT"),
        _metric("selected_after_first_accept", "agent_behavior", "selected_after_first_accept", "rate", "historical_compatibility", "ITT"),
        _metric("invalid_proposal_rate", "agent_behavior", "invalid_proposal_rate", "distribution", "historical_compatibility", "ITT"),
        _metric("malformed_proposals", "agent_behavior", "malformed_proposal_count", "count", "primary", "ITT"),
        _metric("illegal_proposals", "agent_behavior", "illegal_proposal_count", "count", "primary", "ITT"),
        _metric("duplicate_proposals", "agent_behavior", "duplicate_proposal_count", "count", "primary", "ITT"),
        _metric(
            "rq2_child_trusted_acceptance",
            "causal_feedback",
            "f2_parent_child_ledger.csv:child_accepted",
            "paired_risk_difference",
            "primary_for_RQ2",
            "eligible_prespecified_parent_failures_only",
        ),
        _metric(
            "rq2_child_mechanism_diagnostics",
            "causal_feedback",
            [
                "secondary_proposal_valid",
                "secondary_proposal_legal",
                "secondary_proposal_affordable",
                "secondary_proposal_nonduplicate",
                "secondary_branch_changed",
                "secondary_diagnosis_relevant_change",
                "secondary_residual_reduction",
                "secondary_child_numerical_cost_sec",
            ],
            "paired_secondary_distributions",
            "secondary_for_RQ2",
            "eligible_prespecified_parent_failures_only",
        ),
        _metric("provider_failures", "provider", "provider_failure_count", "count", "primary", "ITT"),
        _metric("provider_calls", "provider", "provider_call_count", "count", "primary", "ITT"),
        _metric("provider_tokens", "provider", ["input_tokens", "output_tokens"], "sum", "primary", "ITT"),
        _metric("provider_latency", "provider", "provider_latency_sec", "sum", "primary", "ITT"),
        _metric("provider_cost", "provider", ["provider_cost_usd", "provider_pricing_complete"], "sum_known_plus_missingness", "primary", "ITT"),
        _metric(
            "multimodal_input_accounting",
            "provider",
            [
                "image_input_tokens",
                "image_token_accounting_complete",
                "image_panel_count",
                "image_panel_ids",
                "render_time_sec",
            ],
            "sum_tokens_plus_panel_and_shared_render_ledger",
            "primary_for_C2",
            "all_provider_attempts_including_failures",
        ),
        _metric("clean_provider_success", "provider", "clean_provider_success", "rate_among_live_provider_runs", "secondary", "non_provider_runs_excluded"),
        _metric("preprocess_time", "numerical_cost", "preprocess_time_sec", "sum", "primary", "null_on_native_failure"),
        _metric("setup_time", "numerical_cost", "setup_time_sec", "sum", "primary", "null_on_native_failure"),
        _metric("solve_time", "numerical_cost", "solve_time_sec", "sum", "primary", "null_on_native_failure"),
        _metric("verify_time", "numerical_cost", "verify_time_sec", "sum", "primary", "null_on_native_failure"),
        _metric("charged_search_numerical_lifecycle", "numerical_cost", "charged_search_numerical_cost_sec", "distribution", "primary", "all_trusted_executions_including_failures"),
        _metric("matvec_count", "computation", "matvec_count", "sum", "primary", "ITT"),
        _metric("preconditioner_apply_count", "computation", "preconditioner_apply_count", "sum", "primary", "ITT"),
        _metric("iteration_count", "convergence", "iteration_count", "sum", "secondary", "ITT"),
        _metric("selected_incumbent_iteration_count", "convergence", "selected_incumbent_iteration_count", "distribution", "secondary", "null_on_failure"),
        _metric("residual_history_points", "convergence", "residual_history_point_count", "sum", "secondary_diagnostic", "null_on_native_failure"),
        _metric("residual_reduction", "convergence", ["initial_true_residual_max", "residual_history_final_max", "residual_reduction_factor_min"], "distribution", "secondary_diagnostic", "null_on_native_failure"),
        _metric("convergence_pattern", "convergence", "convergence_pattern_counts", "counts", "secondary_diagnostic", "null_on_native_failure"),
        _metric(
            "typed_failure_composition",
            "reliability",
            [
                "terminal_outcome_counts",
                "failure_category_counts",
                "failure_stage_counts",
                "failure_label_counts",
            ],
            "counts",
            "primary",
            "ITT",
        ),
        _metric(
            "workload_failure_class",
            "reliability",
            [
                "workload_failure_class",
                "matched_verifier_accepted_witness",
            ],
            "counts",
            "primary",
            "applicable_workloads_partitioned_by_evidence_class",
        ),
        _metric("time_to_first_verified", "online_cost", "time_to_first_verified_solution_sec", "observed_distribution", "secondary", "accepted_runs_only"),
        _metric(
            "restricted_trusted_work_to_first_acceptance",
            "online_cost",
            [
                "restricted_trusted_work_to_first_acceptance_sec",
                "restricted_trusted_work_horizon_sec",
                "first_acceptance_observed",
            ],
            "restricted_mean_with_common_horizon_right_censoring",
            "primary_for_RQ1",
            "all_applicable_workloads",
        ),
        _metric("full_online_search_wall", "online_cost", "workload_wall_time_sec", "distribution", "primary", "ITT"),
        _metric("selected_policy_deployment", "deployment", "best_verified_execution_time_sec", "distribution_plus_paired_log_ratio", "primary", "jointly_satisfying_workloads_with_unconditional_satisfaction_reported_separately"),
        _metric("candidate_set_oracle_deployment", "deployment", "oracle_best_verified_execution_time_sec", "distribution", "diagnostic_oracle", "null_on_failure"),
        _metric("amortized_adaptation_plus_deployment", "deployment", "amortized_total_time_per_deployment_sec", "distribution_plus_paired_log_ratio", "primary", "jointly_satisfying_workloads_with_unconditional_satisfaction_reported_separately"),
        _metric("process_peak_rss", "resource", "peak_rss_bytes", "distribution", "primary", "ITT"),
        _metric("contract_memory", "resource", ["contract_memory_observed_bytes", "memory_contract_scope"], "distribution_by_scope", "primary", "null_if_unavailable"),
        _metric("retained_rss", "resource", "retained_rss_bytes", "distribution", "primary_for_M", "null_if_unavailable"),
        _metric("factor_nnz", "resource", "factor_nnz_max", "distribution", "secondary", "ITT"),
        _metric("fill_ratio", "resource", "fill_ratio_max", "distribution", "secondary", "ITT"),
        _metric("setup_lifecycle", "lifecycle", ["setup_build_event_count", "setup_reuse_event_count", "setup_rebuild_event_count"], "counts", "primary_for_M_Q", "ITT"),
        _metric(
            "rq3_m_setup_amortization",
            "lifecycle",
            [
                "complete_batch_satisfied",
                "selected_setup_class",
                "selected_setup_time_sec",
                "selected_marginal_solve_time_sec_per_rhs",
                "selected_deployment_time_sec",
                "controller_overhead_sec",
            ],
            "paired_distributions_by_rhs_count_and_setup_class",
            "primary_for_RQ3_M",
            "complete_batch_feasibility_then_accepted_deployment_cost",
        ),
        _metric("warm_start_lifecycle", "lifecycle", ["warm_start_event_count", "verified_warm_start_source_count"], "counts", "primary_for_Q", "ITT"),
        _metric("selected_action_sequence", "lifecycle", "selected_action_sequence_length", "distribution", "primary_for_Q", "ITT"),
        _metric("time_indexed_acceptance", "lifecycle", "time_indexed_acceptance", "sequence", "primary_for_Q", "ITT"),
        _metric("state_invalidation", "lifecycle", "state_invalidation_count", "sum", "primary_for_Q", "ITT"),
        _metric("context_length_cost", "provider", ["input_tokens", "provider_latency_sec", "provider_cost_usd"], "distribution", "secondary_for_RQ4", "ITT"),
        _metric(
            "wasted_proposal_slots_before_first_acceptance",
            "agent_behavior",
            [
                "unsuccessful_proposal_slots_before_first_acceptance",
                "first_acceptance_censored_at_proposal_budget",
                "declared_proposal_budget",
            ],
            "paired_restricted_mean_difference_with_budget_censoring",
            "primary_for_C4",
            "all_applicable_workloads",
        ),
        _metric(
            "resource_conditioned_selected_configuration",
            "resource",
            [
                "selected_backend",
                "selected_solver",
                "selected_preconditioner",
                "selected_setup_class",
                "selected_ilu_fill_level",
                "target_tolerance",
                "peak_rss_budget_bytes",
            ],
            "paired_distribution_and_within_workload_transition_ledger",
            "primary_for_C3",
            "accepted_online_selected_incumbent_only_with_failures_retained_separately",
        ),
        _metric(
            "native_runtime_failures",
            "reliability",
            [
                "native_action_crash_count",
                "action_worker_abnormal_exit_count",
                "action_worker_timeout_count",
                "action_worker_failure_details",
                "infrastructure_failure",
            ],
            "counts_plus_action_bound_ledger",
            "primary",
            "ITT",
        ),
    ]
    return {
        "schema_version": "atsolver-formal-metric-registry-v5",
        "evidence_layers": {
            "claim_bearing_formal": "frozen disjoint workloads, matched arms, immutable ledgers",
            "historical_compatibility": "legacy 167 live coverage, reported separately and never pooled",
            "diagnostic_oracle": "retrospective candidate/frontier upper bounds and mechanism diagnostics",
        },
        "cost_identity": {
            "deployment_time_sec": "preprocess_time_sec + setup_time_sec + solve_time_sec",
            "verification_time_sec": "verify_time_sec; reported separately from deployment ranking",
            "numerical_lifecycle_sec": "preprocess_time_sec + setup_time_sec + solve_time_sec + verify_time_sec",
            "online_wall_sec": "analysis + provider + policy gate + worker startup/execution + controller overhead",
            "amortized_future_sec": "(online adaptation wall + D * online selected-incumbent deployment) / D, where D is the prespecified future deployment count",
        },
        "metric_count": len(metrics),
        "metrics": metrics,
    }


def unified_metric_registry() -> dict[str, Any]:
    """Return one canonical registry; old names are aliases, not extra metrics."""

    from agentic_solver.formal_protocol.legacy_compatibility import legacy_metric_crosswalk

    canonical = formal_metric_registry()
    canonical_ids = {row["metric_id"] for row in canonical["metrics"]}
    paper = paper320_metric_crosswalk()
    paper_aliases = [
        {
            "source_metric": source,
            "canonical_metric_ids": targets,
            "status": "alias",
        }
        for source, targets in sorted(paper["source_metric_mappings"].items())
    ]
    legacy = legacy_metric_crosswalk()
    legacy_targets = _legacy_alias_targets()
    legacy_aliases = []
    for entry in legacy["entries"]:
        source = str(entry["legacy_metric"])
        target = legacy_targets[source]
        legacy_aliases.append(
            {
                "source_metric": source,
                "canonical_metric_ids": target.get("canonical_metric_ids", []),
                "status": target["status"],
                "note": target.get("note"),
            }
        )
    unresolved = sorted(
        {
            metric
            for entry in [*paper_aliases, *legacy_aliases]
            for metric in entry["canonical_metric_ids"]
            if metric not in canonical_ids
        }
    )
    return {
        "schema_version": "atsolver-unified-metric-registry-v1",
        "canonical_metric_count": len(canonical["metrics"]),
        "canonical_metrics": canonical["metrics"],
        "evidence_layers": canonical["evidence_layers"],
        "cost_identity": canonical["cost_identity"],
        "source_aliases": {
            "paper320": paper_aliases,
            "legacy_v3": legacy_aliases,
        },
        "source_alias_count": len(paper_aliases) + len(legacy_aliases),
        "unresolved_canonical_metric_ids": unresolved,
        "all_source_names_accounted_for": not unresolved,
        "interpretation": (
            "Only canonical_metrics are estimands. Paper320 and legacy names are compatibility "
            "aliases or metadata/retired fields and never increase the reported metric count."
        ),
    }


def _legacy_alias_targets() -> dict[str, dict[str, Any]]:
    groups: list[tuple[set[str], list[str]]] = [
        ({"accepted_workflow_top10", "first_workflow_top10"}, ["selected_action_distribution"]),
        ({"correct_fail_closed_count", "correct_fail_closed_rate"}, ["correct_fail_closed"]),
        ({"failure_recovered_count", "failure_recovered_rate"}, ["repair_succeeded"]),
        ({"final_failure_taxonomy", "unexpected_failure_count", "unexpected_failure_rate"}, ["typed_failure_composition"]),
        ({"first_recommendation_success_count", "first_recommendation_success_rate", "top1_success_count", "top1_success_rate"}, ["first_action_success"]),
        ({"top3_success_count", "top3_success_rate"}, ["top3_success"]),
        ({"invalid_proposal_count"}, ["malformed_proposals", "illegal_proposals"]),
        ({"invalid_proposal_rate"}, ["invalid_proposal_rate"]),
        ({"llm_call_count", "llm_success_count"}, ["provider_calls", "provider_failures"]),
        ({"llm_completion_tokens", "llm_prompt_tokens", "llm_total_tokens"}, ["provider_tokens"]),
        ({"llm_failure_count", "provider_failure_case_count", "provider_failure_case_rate"}, ["provider_failures"]),
        ({"mean_attempt_count", "median_attempt_count"}, ["trusted_execution_count"]),
        ({"mean_failed_attempt_count"}, ["rejected_execution_count"]),
        ({"mean_llm_latency_sec_per_call", "mean_llm_latency_sec_per_case", "total_llm_latency_sec"}, ["provider_latency"]),
        ({"mean_time_to_success_sec"}, ["time_to_first_verified"]),
        ({"mean_total_time_sec", "median_total_time_sec"}, ["charged_search_numerical_lifecycle", "full_online_search_wall", "selected_policy_deployment"]),
        ({"no_success_count", "success_count", "success_rate"}, ["contract_satisfied"]),
        ({"proposal_decision_count"}, ["proposal_count"]),
        ({"provider_clean_case_count", "provider_clean_case_rate"}, ["clean_provider_success"]),
        ({"repair_success_count", "repair_success_rate_given_trigger"}, ["repair_succeeded"]),
        ({"repair_trigger_count", "repair_trigger_rate"}, ["repair_triggered"]),
        ({"task_correct_count", "task_correct_rate"}, ["task_correct"]),
    ]
    result: dict[str, dict[str, Any]] = {}
    for aliases, targets in groups:
        for alias in aliases:
            result[alias] = {"status": "alias", "canonical_metric_ids": targets}
    for alias in {"budget", "case_count", "evaluation_id", "provider", "runtime", "suite"}:
        result[alias] = {
            "status": "report_metadata",
            "canonical_metric_ids": [],
            "note": "Preserved as report metadata, not counted as an estimand.",
        }
    for alias in {
        "llm_fallback_count",
        "llm_fallback_rate",
        "recommendation_fallback_count",
        "recommendation_fallback_rate",
    }:
        result[alias] = {
            "status": "retired_zero_invariant",
            "canonical_metric_ids": [],
            "note": "Hidden fallback is prohibited; the formal invariant is zero.",
        }
    return result


def paper320_metric_crosswalk() -> dict[str, Any]:
    """Map every metric family in the imported Paper320 note to formal metrics."""

    mappings = {
        "correctness": [
            "task_correct",
            "contract_satisfied",
            "weighted_coverage",
            "true_relative_residual",
            "correct_fail_closed",
        ],
        "online_efficiency": [
            "time_to_first_verified",
            "full_online_search_wall",
            "proposal_count",
            "trusted_execution_count",
        ],
        "tuning_efficiency": [
            "selected_action_sequence",
            "success_at_budget",
            "repair_triggered",
            "repair_succeeded",
        ],
        "resource_use": [
            "process_peak_rss",
            "contract_memory",
            "retained_rss",
            "factor_nnz",
            "fill_ratio",
            "setup_lifecycle",
        ],
        "robustness": [
            "malformed_proposals",
            "illegal_proposals",
            "duplicate_proposals",
            "provider_failures",
            "native_runtime_failures",
        ],
        "oracle_gap": [
            "selected_policy_deployment",
            "candidate_set_oracle_deployment",
        ],
        "convergence_diagnosis_extension": [
            "iteration_count",
            "selected_incumbent_iteration_count",
            "residual_history_points",
            "residual_reduction",
            "convergence_pattern",
            "matvec_count",
            "preconditioner_apply_count",
        ],
        "provider_and_api_cost_extension": [
            "provider_tokens",
            "provider_latency",
            "provider_cost",
        ],
        "numerical_cost_breakdown_extension": [
            "preprocess_time",
            "setup_time",
            "solve_time",
            "verify_time",
            "amortized_adaptation_plus_deployment",
        ],
    }
    source_metric_mappings = {
        "contract_satisfaction_rate": ["contract_satisfied"],
        "success_at_1": ["first_action_success"],
        "success_at_3": ["top3_success"],
        "time_to_first_trusted_success": ["time_to_first_verified"],
        "total_lifecycle_time": ["charged_search_numerical_lifecycle"],
        "peak_memory": ["contract_memory", "process_peak_rss"],
        "typed_failure_composition": ["typed_failure_composition"],
        "repair_success_given_initial_failure": ["repair_triggered", "repair_succeeded"],
        "delta_lifecycle_time_vs_no_feedback": ["charged_search_numerical_lifecycle"],
        "invalid_proposal_rate": ["invalid_proposal_rate"],
        "clean_provider_success_rate": ["clean_provider_success"],
        "workload_coverage": ["weighted_coverage"],
        "total_batch_lifecycle_time": ["charged_search_numerical_lifecycle"],
        "setup_count": ["setup_lifecycle"],
        "setup_time": ["setup_time"],
        "solve_time_sum": ["solve_time"],
        "peak_worker_rss": ["process_peak_rss"],
        "cumulative_lifecycle_time": ["charged_search_numerical_lifecycle"],
        "time_indexed_acceptance": ["time_indexed_acceptance"],
        "rebuild_count": ["setup_lifecycle"],
        "warm_start_used_count": ["warm_start_lifecycle"],
        "state_invalidation_count": ["state_invalidation"],
        "off_on_operational_effect": ["contract_satisfied", "charged_search_numerical_lifecycle"],
        "compatible_vs_random_relevance_effect": ["contract_satisfied", "charged_search_numerical_lifecycle"],
        "context_length_cost": ["context_length_cost"],
    }
    registered = {row["metric_id"] for row in formal_metric_registry()["metrics"]}
    mapped = {
        metric
        for values in [*mappings.values(), *source_metric_mappings.values()]
        for metric in values
    }
    unknown = sorted(mapped - registered)
    return {
        "schema_version": "atsolver-paper320-metric-crosswalk-v1",
        "source_metric_families": [
            "correctness",
            "online_efficiency",
            "tuning_efficiency",
            "resource_use",
            "robustness",
            "oracle_gap",
        ],
        "current_extensions": [
            "convergence_diagnosis_extension",
            "provider_and_api_cost_extension",
            "numerical_cost_breakdown_extension",
        ],
        "mappings": mappings,
        "source_metric_mappings": source_metric_mappings,
        "unknown_metric_ids": unknown,
        "all_source_metric_families_accounted_for": not unknown,
        "interpretation": (
            "Paper320 metrics are preserved as a compatibility view. Current formal metrics "
            "remain authoritative, and oracle fields never become online-agent outcomes."
        ),
    }


def _metric(
    metric_id: str,
    category: str,
    fields: str | list[str],
    aggregation: str,
    evidence_role: str,
    missing_or_failure_rule: str,
) -> dict[str, Any]:
    return {
        "metric_id": metric_id,
        "category": category,
        "fields": [fields] if isinstance(fields, str) else fields,
        "aggregation": aggregation,
        "evidence_role": evidence_role,
        "missing_or_failure_rule": missing_or_failure_rule,
    }

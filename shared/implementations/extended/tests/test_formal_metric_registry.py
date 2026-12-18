from agentic_solver.formal_protocol.metric_registry import (
    formal_metric_registry,
    paper320_metric_crosswalk,
    unified_metric_registry,
)


def test_formal_metric_registry_separates_claim_compatibility_and_oracle_evidence() -> None:
    registry = formal_metric_registry()
    metrics = {item["metric_id"]: item for item in registry["metrics"]}

    assert set(registry["evidence_layers"]) == {
        "claim_bearing_formal",
        "historical_compatibility",
        "diagnostic_oracle",
    }
    assert registry["metric_count"] == len(registry["metrics"])
    assert metrics["weighted_coverage"]["evidence_role"] == "primary"
    assert metrics["setup_lifecycle"]["evidence_role"] == "primary_for_M_Q"
    assert metrics["provider_cost"]["missing_or_failure_rule"] == "ITT"
    assert metrics["convergence_pattern"]["evidence_role"] == "secondary_diagnostic"
    assert metrics["top3_success"]["evidence_role"] == "historical_compatibility"
    assert metrics["candidate_set_oracle_deployment"]["evidence_role"] == "diagnostic_oracle"
    assert "workload_wall_time_sec" not in registry["cost_identity"]["numerical_lifecycle_sec"]


def test_paper320_metric_crosswalk_accounts_for_source_and_new_diagnostics() -> None:
    crosswalk = paper320_metric_crosswalk()

    assert crosswalk["all_source_metric_families_accounted_for"] is True
    assert crosswalk["unknown_metric_ids"] == []
    assert set(crosswalk["source_metric_families"]) <= set(crosswalk["mappings"])
    assert "convergence_pattern" in crosswalk["mappings"]["convergence_diagnosis_extension"]
    assert "candidate_set_oracle_deployment" in crosswalk["mappings"]["oracle_gap"]
    assert set(crosswalk["source_metric_mappings"]) == {
        "contract_satisfaction_rate",
        "success_at_1",
        "success_at_3",
        "time_to_first_trusted_success",
        "total_lifecycle_time",
        "peak_memory",
        "typed_failure_composition",
        "repair_success_given_initial_failure",
        "delta_lifecycle_time_vs_no_feedback",
        "invalid_proposal_rate",
        "clean_provider_success_rate",
        "workload_coverage",
        "total_batch_lifecycle_time",
        "setup_count",
        "setup_time",
        "solve_time_sum",
        "peak_worker_rss",
        "cumulative_lifecycle_time",
        "time_indexed_acceptance",
        "rebuild_count",
        "warm_start_used_count",
        "state_invalidation_count",
        "off_on_operational_effect",
        "compatible_vs_random_relevance_effect",
        "context_length_cost",
    }
    assert crosswalk["source_metric_mappings"]["total_lifecycle_time"] == [
        "charged_search_numerical_lifecycle"
    ]


def test_unified_registry_counts_canonical_estimands_once() -> None:
    registry = unified_metric_registry()
    ids = [row["metric_id"] for row in registry["canonical_metrics"]]

    assert registry["canonical_metric_count"] == len(ids) == len(set(ids))
    assert registry["source_alias_count"] == 25 + 56
    assert registry["all_source_names_accounted_for"] is True
    assert registry["unresolved_canonical_metric_ids"] == []
    assert len(registry["source_aliases"]["paper320"]) == 25
    assert len(registry["source_aliases"]["legacy_v3"]) == 56
    assert {row["status"] for row in registry["source_aliases"]["legacy_v3"]} == {
        "alias",
        "report_metadata",
        "retired_zero_invariant",
    }


def test_formal_registry_declared_count_matches_unique_metric_ids() -> None:
    registry = formal_metric_registry()
    metric_ids = [row["metric_id"] for row in registry["metrics"]]

    assert registry["metric_count"] == len(metric_ids) == len(set(metric_ids))

from __future__ import annotations

import json
from pathlib import Path

from agentic_solver.cli.run_formal_protocol_smoke import main as run_smoke
from agentic_solver.formal_protocol.aggregate import (
    _analysis_stratum,
    _contrast_pairs,
    aggregate_campaign_tree,
)
from agentic_solver.formal_protocol.evidence_bundle import (
    _c2_channel_ledger,
    _c2_multimodal_figure,
    _c3_resource_ledgers,
    _c3_resource_adaptation_figure,
    _c4_retrieval_ledger,
    _c4_retrieval_figure,
    _claim_evidence_matrix,
    _cluster_log_ratio_ci,
    _extended_effects,
    _render_primary_c2_table,
    _render_primary_c3_table,
    _render_primary_c4_table,
    _render_primary_rq2_table,
    _render_primary_rq3m_table,
    _rq3m_break_even,
    _success_at_k,
    build_formal_evidence_bundle,
)
from agentic_solver.formal_protocol.population import build_population_candidate


def test_break_even_uses_first_prespecified_rhs_count_that_beats_rebuild() -> None:
    rows = []
    for rhs_count, rebuild, reuse in ((2, 2.0, 3.0), (4, 4.0, 3.5), (8, 8.0, 4.0)):
        for arm, cost in (("rebuild_every_rhs", rebuild), ("validated_setup_reuse", reuse)):
            rows.append(
                {
                    "anonymous_matrix_group": "matrix_group_0000",
                    "anonymous_workload": f"workload_{rhs_count}",
                    "arm_id": arm,
                    "rhs_count": rhs_count,
                    "repetition": 0,
                    "execution_index": 0,
                    "cumulative_deployment_cost_sec": cost,
                    # Deliberately reverse lifecycle ordering: verification is
                    # reported separately and must not drive deployment break-even.
                    "cumulative_lifecycle_cost_sec": 100.0 - cost,
                }
            )
    result = _rq3m_break_even(rows)
    assert {row["break_even_rhs_count"] for row in result} == {4}


def test_cluster_speedup_interval_is_defined_for_positive_ratios() -> None:
    estimate, low, high = _cluster_log_ratio_ci(
        [(2.0, "a"), (4.0, "b")], bootstrap_samples=100, seed=7
    )
    assert estimate is not None and estimate > 1.0
    assert low is not None and high is not None and low <= estimate <= high


def test_primary_rq2_table_keeps_acceptance_as_the_causal_endpoint() -> None:
    rows = [
        {
            "eligible": True,
            "arm_id": arm,
            "child_accepted": accepted,
            "secondary_proposal_valid": True,
            "secondary_proposal_legal": True,
            "secondary_proposal_affordable": True,
            "secondary_proposal_nonduplicate": True,
            "secondary_branch_changed": arm == "f2_structured",
            "secondary_diagnosis_relevant_change": arm == "f2_structured",
            "secondary_child_numerical_cost_sec": 1.0,
        }
        for arm, accepted in (
            ("f2_none", False),
            ("f2_scalar", False),
            ("f2_structured", True),
            ("f2_placebo_structured", False),
        )
    ]

    rendered = _render_primary_rq2_table(rows)

    assert "Child sat." in rendered
    assert "Structured feedback" in rendered
    assert "Child trusted acceptance is the causal endpoint" in rendered
    assert "residual diagnostics are secondary" in rendered


def test_success_at_k_uses_charged_prefix_slots_and_workload_inference() -> None:
    rows = [
        {
            "research_question": "RQ1",
            "arm_id": "structured_free_parent",
            "workload_id": "w1",
            "declared_proposal_budget": 4,
            "proposal_count": 4,
            "trusted_execution_count": 2,
            "first_accept_proposal_index": 2,
            "satisfied": True,
            "input_tokens": 10,
            "output_tokens": 2,
        },
        {
            "research_question": "RQ1",
            "arm_id": "structured_free_parent",
            "workload_id": "w1",
            "declared_proposal_budget": 4,
            "proposal_count": 4,
            "trusted_execution_count": 3,
            "first_accept_proposal_index": None,
            "satisfied": False,
            "input_tokens": 10,
            "output_tokens": 2,
        },
    ]
    curve = _success_at_k(rows)
    rates = {row["k"]: row["success_rate"] for row in curve}
    assert rates == {1: 0.0, 2: 0.0, 3: 0.5, 4: 0.5}
    assert all(row["assigned_workload_count"] == 1 for row in curve)
    assert all(row["assigned_repetition_count"] == 2 for row in curve)


def test_extended_effects_separate_censoring_from_joint_success_cost_ratios() -> None:
    metrics = []
    for workload, provenance, a_success, b_success, a_cost, b_cost in (
        ("w1", "p1", True, True, 2.0, 1.0),
        ("w2", "p2", False, True, None, 3.0),
    ):
        for arm, success, cost, restricted in (
            ("independent_best_of_n", a_success, a_cost, 10.0),
            ("structured_free_parent", b_success, b_cost, 4.0),
        ):
            metrics.append(
                {
                    "research_question": "RQ1",
                    "arm_id": arm,
                    "campaign_id": f"c-{workload}",
                    "workload_id": workload,
                    "repetition": 0,
                    "provenance_block_id": provenance,
                    "satisfied": success,
                    "best_verified_execution_time_sec": cost,
                    "restricted_trusted_work_to_first_acceptance_sec": restricted,
                }
            )
    common = {
        "research_question": "RQ1",
        "arm_a": "independent_best_of_n",
        "arm_b": "structured_free_parent",
        "contrast_role": "prespecified_primary",
        "missing_penalized": 0,
    }
    effects = _extended_effects(
        metrics,
        [
            {**common, "estimand": "restricted_mean_trusted_work_to_first_acceptance_sec"},
            {**common, "estimand": "selected_policy_deployment_time_sec"},
        ],
        bootstrap_samples=50,
        seed=1,
    )
    restricted, deployment = effects
    assert restricted["cost_conditioning"] == "not_a_positive_cost_ratio_estimand"
    assert restricted["mean_log_cost_ratio_b_over_a"] is None
    assert deployment["jointly_satisfying_workload_count"] == 1
    assert deployment["geometric_mean_cost_ratio_b_over_a"] == 0.5
    assert deployment["arm_a_unconditional_satisfaction_rate"] == 0.5
    assert deployment["arm_b_unconditional_satisfaction_rate"] == 1.0


def _effect(arm_a: str, arm_b: str, estimand: str, *, stratum: str = "") -> dict:
    return {
        "research_question": "RQ1",
        "arm_a": arm_a,
        "arm_b": arm_b,
        "estimand": estimand,
        "contrast_role": "prespecified_primary",
        "assigned_workload_count": 7,
        "assigned_repetition_count": 21,
        "mean_delta_b_minus_a": 0.2,
        "bootstrap_ci_low": 0.05,
        "bootstrap_ci_high": 0.35,
        "analysis_stratum": stratum,
    }


def test_c2_primary_ledger_and_table_include_pixels_cost_and_interval() -> None:
    aliases = {"w": "workload_00"}
    metrics = [
        {
            "workload_id": "w",
            "provenance_block_id": "p",
            "arm_id": arm,
            "repetition": 0,
            "provider_repetition_label": 0,
            "applicable": True,
            "satisfied": arm == "channel_G",
            "top1_success": arm == "channel_G",
            "invalid_proposal_rate": 0.0,
            "selected_action_label": "gmres+ilu",
            "selected_setup_class": "ilu",
            "best_verified_execution_time_sec": 1.0 if arm == "channel_G" else None,
            "input_tokens": 100,
            "output_tokens": 10,
            "image_input_tokens": 32 if arm != "channel_C" else None,
            "image_token_accounting_complete": True,
            "image_panel_count": 4 if arm == "channel_G" else 0,
            "image_panel_ids": "structure_natural",
            "render_time_sec": 0.2,
            "provider_latency_sec": 0.5,
            "provider_cost_usd": 0.01,
            "workload_failure_class": "SATISFIED",
            "terminal_failure_category": None,
        }
        for arm in ("channel_C", "channel_D", "channel_E", "channel_G")
    ]
    ledger = _c2_channel_ledger(metrics, aliases)
    rendered = _render_primary_c2_table(
        ledger,
        effect_rows=[_effect("channel_C", "channel_G", "coverage_at_budget")],
    )

    assert len(ledger) == 4
    assert "Image tok." in rendered
    assert "95\\% cluster bootstrap CI" in rendered
    assert "G $-$ C" in rendered


def test_c2_public_ledger_retains_provider_repetition_identity() -> None:
    aliases = {"w": "workload_00"}
    metrics = [
        {
            "workload_id": "w",
            "provenance_block_id": "p",
            "arm_id": "channel_C",
            "repetition": 0,
            "provider_repetition_label": seed,
            "applicable": True,
            "satisfied": True,
            "top1_success": True,
            "invalid_proposal_rate": 0.0,
        }
        for seed in (0, 1, 2)
    ]

    ledger = _c2_channel_ledger(metrics, aliases)

    assert [row["provider_repetition_label"] for row in ledger] == [0, 1, 2]
    assert len(
        {
            (
                row["anonymous_workload"],
                row["arm_id"],
                row["repetition"],
                row["provider_repetition_label"],
            )
            for row in ledger
        }
    ) == 3


def test_c3_primary_ledger_pairs_each_cap_with_high_cap_and_reports_joint_n() -> None:
    metrics = []
    for cap, setup_class in ((192, "ilu"), (4096, "direct")):
        for arm in ("fixed_expert", "single_call", "full"):
            metrics.append(
                {
                    "workload_id": f"ss-case::ram{cap}",
                    "provenance_block_id": "p",
                    "arm_id": arm,
                    "repetition": 0,
                    "target_tolerance": 1e-8,
                    "peak_rss_budget_bytes": cap * 1024**2,
                    "applicable": True,
                    "satisfied": True,
                    "selected_backend": "superlu_serial_session" if setup_class == "direct" else "hypre_native_session",
                    "selected_solver": "direct" if setup_class == "direct" else "gmres",
                    "selected_preconditioner": "none" if setup_class == "direct" else "ilu",
                    "selected_setup_class": setup_class,
                    "selected_ilu_fill_level": None,
                    "selected_action_label": setup_class,
                    "contract_memory_observed_bytes": 100,
                    "peak_rss_fraction_of_budget": 0.5,
                    "best_verified_execution_time_sec": 1.0,
                    "setup_time_sec": 0.2,
                    "solve_time_sec": 0.8,
                    "selected_incumbent_iteration_count": 12,
                    "factor_nnz_max": 100,
                    "fill_ratio_max": 2.0,
                    "worst_true_relative_residual": 1e-9,
                    "workload_failure_class": "SATISFIED",
                    "terminal_failure_category": None,
                }
            )
    rows, transitions = _c3_resource_ledgers(metrics)
    effect = _effect(
        "fixed_expert",
        "full",
        "coverage_at_budget",
        stratum=f"RQ1|regime=S|memory=process_peak_rss:{192 * 1024**2}",
    )
    rendered = _render_primary_c3_table(rows, transitions, effect_rows=[effect])

    assert len(rows) == 6
    assert any(row["setup_class_changed_vs_reference_cap"] for row in transitions)
    assert "Joint $n$" in rendered
    assert "192 MiB" in rendered


def test_c4_primary_ledger_keeps_censored_failures_and_length_control() -> None:
    aliases = {"w": "workload_00"}
    arms = (
        "no_rag",
        "knowledge",
        "knowledge_experience",
        "static_text",
        "knowledge_static_experience_control",
    )
    metrics = [
        {
            "workload_id": "w",
            "provenance_block_id": "p",
            "arm_id": arm,
            "repetition": 0,
            "applicable": True,
            "satisfied": arm != "no_rag",
            "unsuccessful_proposal_slots_before_first_acceptance": 3 if arm == "no_rag" else 1,
            "first_acceptance_censored_at_proposal_budget": arm == "no_rag",
            "declared_proposal_budget": 3,
            "proposal_count": 3,
            "trusted_execution_count": 2,
            "rejected_execution_count": 1,
            "invalid_proposal_rate": 0.0,
            "retrieved_experience_count": 5 if "experience" in arm else 3,
            "retrieval_context_declared_bytes": 4096,
            "retrieval_context_bytes": 4096,
            "retrieval_knowledge_mean_score": 3.0,
            "retrieval_experience_mean_score": 0.8,
            "retrieval_family_overlap_count": 0,
            "retrieval_knowledge_static_exact_byte_match": True,
            "input_tokens": 100,
            "output_tokens": 10,
            "provider_latency_sec": 1.0,
            "provider_cost_usd": 0.01,
            "selected_action_label": "gmres+ilu",
            "workload_failure_class": "SATISFIED" if arm != "no_rag" else "ACTION_SPACE_FEASIBILITY_UNPROVEN",
            "terminal_failure_category": None,
        }
        for arm in arms
    ]
    ledger = _c4_retrieval_ledger(metrics, aliases)
    effect = _effect(
        "knowledge_static_experience_control",
        "knowledge_experience",
        "unsuccessful_proposal_slots_before_first_acceptance",
    )
    rendered = _render_primary_c4_table(ledger, effect_rows=[effect])

    no_rag = next(row for row in ledger if row["arm_id"] == "no_rag")
    assert no_rag["first_acceptance_censored_at_proposal_budget"] is True
    assert no_rag["unsuccessful_proposal_slots_before_first_acceptance"] == 3
    assert "right-censored" in rendered
    assert "Knowledge + static increment" in rendered
    assert "95\\% cluster bootstrap CI" in rendered


def test_contribution_figures_write_all_release_formats(tmp_path) -> None:
    c2_rows = [
        {
            "arm_id": arm,
            "satisfied": arm == "channel_G",
            "selected_setup_class": "amg" if arm == "channel_G" else None,
        }
        for arm in ("channel_C", "channel_D", "channel_E", "channel_G")
    ]
    c3_rows = [
        {
            "sweep_axis": "memory",
            "arm_id": arm,
            "memory_cap_mib": cap,
            "satisfied": cap == 4096,
            "resource_decision_correct": True,
        }
        for arm in ("fixed_expert", "single_call", "full")
        for cap in (192, 512, 4096)
    ]
    c3_adaptation = [
        {
            "arm_id": arm,
            "memory_cap_mib": cap,
            "jointly_satisfying_with_reference_cap": cap == 4096,
            "setup_class_changed_vs_reference_cap": False,
        }
        for arm in ("fixed_expert", "single_call", "full")
        for cap in (192, 512, 4096)
    ]
    c4_rows = [
        {
            "arm_id": arm,
            "satisfied": arm != "no_rag",
            "unsuccessful_proposal_slots_before_first_acceptance": (
                3 if arm == "no_rag" else 1
            ),
        }
        for arm in (
            "no_rag",
            "static_text",
            "knowledge",
            "knowledge_static_experience_control",
            "knowledge_experience",
        )
    ]

    outputs = [
        *_c2_multimodal_figure(tmp_path, c2_rows),
        *_c3_resource_adaptation_figure(tmp_path, c3_rows, c3_adaptation),
        *_c4_retrieval_figure(tmp_path, c4_rows),
    ]

    assert len(outputs) == 9
    assert {Path(path).suffix for path in outputs} == {".pdf", ".svg", ".png"}
    assert all(Path(path).is_file() for path in outputs)


def test_rq3m_primary_table_never_pools_rhs_counts() -> None:
    rows = []
    for rhs_count in (2, 8, 32):
        rows.append(
            {
                "arm_id": "atsolver",
                "rhs_count": rhs_count,
                "complete_batch_satisfied": True,
                "selected_setup_time_sec": 1.0,
                "selected_marginal_solve_time_sec_per_rhs": 0.1,
                "selected_deployment_time_sec": 2.0,
                "search_numerical_time_sec": 3.0,
                "controller_overhead_sec": 0.2,
                "proposal_count": 3,
                "trusted_execution_count": 3,
            }
        )
    rendered = _render_primary_rq3m_table(rows)

    assert "Method & $K$" in rendered
    assert rendered.count(r"\textbf{ATSolver}") == 3


def test_contribution_contrasts_are_prespecified_not_generic_rq1_baselines() -> None:
    c2 = _contrast_pairs(
        "RQ1",
        {"channel_C", "channel_D", "channel_E", "channel_G"},
        "channel_C",
    )
    c4 = _contrast_pairs(
        "RQ1",
        {
            "no_rag",
            "knowledge",
            "knowledge_experience",
            "static_text",
            "knowledge_static_experience_control",
        },
        "no_rag",
    )

    assert ("channel_C", "channel_G", "prespecified_primary") in c2
    assert ("no_rag", "knowledge", "prespecified_primary") in c4
    assert (
        "knowledge_static_experience_control",
        "knowledge_experience",
        "prespecified_secondary",
    ) in c4


def test_claim_matrix_uses_current_four_contributions_and_exact_arm_pairs() -> None:
    effects = [
        {
            **_effect("channel_C", "channel_G", "coverage_at_budget"),
            "comparison_id": "c2-primary",
            "higher_is_better": True,
        },
        {
            **_effect(
                "no_rag",
                "knowledge",
                "unsuccessful_proposal_slots_before_first_acceptance",
            ),
            "comparison_id": "c4-no-rag",
            "mean_delta_b_minus_a": -0.5,
            "bootstrap_ci_low": -0.8,
            "bootstrap_ci_high": -0.1,
            "higher_is_better": False,
        },
        {
            **_effect(
                "static_text",
                "knowledge",
                "unsuccessful_proposal_slots_before_first_acceptance",
            ),
            "comparison_id": "c4-static",
            "mean_delta_b_minus_a": -0.4,
            "bootstrap_ci_low": -0.7,
            "bootstrap_ci_high": -0.05,
            "higher_is_better": False,
        },
    ]
    rows = _claim_evidence_matrix(
        effect_rows=effects,
        summary={"run_count": 21},
        evidence_tier="formal_evaluation",
    )
    by_id = {row["claim_id"]: row for row in rows}

    assert set(by_id) == {"C1-RQ1", "C1-RQ2", "C2", "C3", "C4", "C5-M", "C5-Q"}
    assert by_id["C2"]["primary_comparison_ids"] == ["c2-primary"]
    assert by_id["C4"]["status"] == "supported"
    assert by_id["C4"]["primary_estimand"] == (
        "unsuccessful_proposal_slots_before_first_acceptance"
    )
    assert all(row["claim_id"] != "C5" for row in rows)


def test_analysis_stratum_separates_multi_rhs_batch_sizes() -> None:
    common = {
        "research_question": "RQ3_M",
        "regime": "M",
        "system_count": 1,
        "target_tolerance": 1e-8,
        "peak_rss_budget_bytes": 1024,
        "memory_contract_scope": "process_peak_rss",
        "time_contract_scope": "trusted_numerical_worker",
        "per_action_timeout_sec": 30,
        "workload_deadline_sec": 90,
        "allow_direct": True,
        "deployment_repetitions": 1,
    }

    assert _analysis_stratum({**common, "rhs_count": 2}) != _analysis_stratum(
        {**common, "rhs_count": 32}
    )


def test_evidence_bundle_end_to_end_on_fresh_current_schema_smoke(tmp_path) -> None:
    campaign_root = tmp_path / "campaigns"
    assert run_smoke(["--output-dir", str(campaign_root)]) == 0
    population = tmp_path / "population.json"
    population.write_text(
        json.dumps(
            build_population_candidate(
                suite="smoke",
                repo_root=Path(__file__).resolve().parents[1],
            )
        ),
        encoding="utf-8",
    )
    aggregate_dir = tmp_path / "aggregate"
    aggregate_campaign_tree(
        input_dir=campaign_root,
        output_dir=aggregate_dir,
        population_manifest=population,
        allow_development_artifacts=True,
        failure_penalty_sec=10.0,
        bootstrap_samples=100,
        seed=7,
    )
    (aggregate_dir / "legacy_artifact_metric_catalog.json").write_text(
        json.dumps(
            {
                "legacy_unique_field_count": 197,
                "all_legacy_fields_accounted_for": True,
            }
        ),
        encoding="utf-8",
    )
    output_dir = tmp_path / "evidence"
    result = build_formal_evidence_bundle(
        campaign_root=campaign_root,
        aggregate_dir=aggregate_dir,
        output_dir=output_dir,
        allow_development_artifacts=True,
        bootstrap_samples=100,
        seed=7,
    )
    assert result["campaign_count"] == 5
    assert result["claim_status_counts"] == {"development_only": 7}
    assert (output_dir / "public" / "rq3m_break_even.csv").is_file()
    assert (
        output_dir / "public" / "primary_rq1_matched_feedback_table.tex"
    ).is_file()
    assert (
        output_dir / "public" / "primary_rq3m_setup_amortization_table.tex"
    ).is_file()
    assert (output_dir / "public" / "rq3m_primary_amortization.csv").is_file()
    assert (output_dir / "public" / "rq3m_setup_class_by_k.csv").is_file()
    rq3m_primary = (output_dir / "public" / "rq3m_primary_amortization.csv").read_text(
        encoding="utf-8"
    )
    assert "provider_repetition_label" in rq3m_primary
    assert (output_dir / "public" / "convergence_trace_ledger.csv").is_file()
    assert (output_dir / "figures" / "convergence_trajectory_by_arm.pdf").is_file()
    assert (output_dir / "figures" / "convergence_trajectory_by_arm.svg").is_file()
    assert (output_dir / "figures" / "convergence_trajectory_by_arm.png").is_file()
    assert (output_dir / "html" / "FORMAL_EVALUATION_REPORT_EN.html").is_file()
    assert (output_dir / "figures" / "rq1_success_at_k.pdf").is_file()
    assert (output_dir / "public" / "legacy_compatible_metrics.json").is_file()
    assert (output_dir / "public" / "legacy_metric_crosswalk.json").is_file()
    assert (output_dir / "public" / "paper320_metric_crosswalk.json").is_file()
    assert (output_dir / "public" / "unified_metric_registry.json").is_file()
    assert (output_dir / "public" / "legacy_artifact_metric_catalog.json").is_file()
    assert result["legacy_artifact_unique_field_count"] == 197
    assert result["legacy_artifact_fields_fully_accounted"] is True
    assert result["canonical_metric_count"] > 0
    assert result["source_metric_alias_count"] == 81
    assert result["all_source_metric_names_accounted_for"] is True
    rq4 = (output_dir / "public" / "rq4_retrieval_ledger.csv").read_text(encoding="utf-8")
    assert "mean_memory_match_score" in rq4
    convergence = (output_dir / "public" / "convergence_trace_ledger.csv").read_text(
        encoding="utf-8"
    )
    assert "residual_history_json" in convergence

#!/usr/bin/env python3
"""Build staged native plans for the paper's mechanism-specific RQs."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from agentic_solver.benchmark.cases import (
    BenchmarkCaseSpec,
    list_formal_calibration_suite,
    materialize_case,
)
from agentic_solver.formal_protocol.artifact_binding import seal_artifact
from agentic_solver.formal_protocol.campaign_plan import (
    bind_campaign_plan,
    load_campaign_plan,
)
from agentic_solver.formal_protocol.expert_prior import EXPERT_PRIOR_SOURCE_SHA256
from agentic_solver.formal_protocol.manifest import canonical_sha256
from agentic_solver.formal_protocol.native_protocol import (
    bind_contract_to_native_platform,
    bind_workload_plan_to_native_platform,
    native_fixed_default_action,
    native_rq2_fixed_parent_action,
)
from agentic_solver.formal_protocol.rq3_m_controls import (
    RQ3_M_PORTFOLIO_PROBE_PREFIX,
    native_rq3_m_portfolio,
)
from agentic_solver.formal_protocol.schemas import FormalWorkload, FormalWorkloadPlan
from agentic_solver.formal_protocol.sequential_policy import default_sequential_protocol
from agentic_solver.formal_protocol.study_constants import (
    PRIMARY_S198_WORKLOAD_IDS_SHA256,
)
from agentic_solver.formal_protocol.workload_summary import (
    build_operator_transition_summary,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template-plan", type=Path, required=True)
    parser.add_argument("--native-base-plan", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--implementation-sha256", required=True)
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[0-9a-f]{64}", args.implementation_sha256):
        raise ValueError("implementation SHA-256 must be canonical lowercase hex")

    # Parsed for its side effect: fail fast here if the template plan is
    # unreadable, rather than inside a subprocess several stages later.
    load_campaign_plan(args.template_plan, require_frozen=False)
    native_base = load_campaign_plan(args.native_base_plan, require_frozen=False)
    if native_base.protocol_sha256 != args.implementation_sha256:
        raise ValueError("native base plan is not bound to the requested implementation")
    binding = dict(native_base.evaluation_panel.get("native_driver_binding") or {})
    if binding.get("execution_platform") != "autopcg_native_v1":
        raise ValueError("native base plan lacks an autopcg_native_v1 driver binding")
    if not native_base.seeds:
        raise ValueError("native base plan must register at least one repetition label")
    benchmark_evidence_tier = native_base.evaluation_panel.get(
        "benchmark_evidence_tier"
    )
    if benchmark_evidence_tier not in {
        "confirmatory_outcome_blind",
        "secondary_posthoc_curated",
    }:
        raise ValueError("native base plan lacks an explicit benchmark evidence tier")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rq3_source = _rq3_m_development_source_plan(
        native_base, binding, args.implementation_sha256
    )
    plans = {
        "rq1_matched_feedback": _rq1_matched_feedback_plan(
            native_base, args.implementation_sha256
        ),
        "rq1_budget_sensitivity_b2": _rq1_budget_sensitivity_plan(
            native_base, args.implementation_sha256, budget=2
        ),
        "rq1_budget_sensitivity_b8": _rq1_budget_sensitivity_plan(
            native_base, args.implementation_sha256, budget=8
        ),
        "rq2_fixed_parent_template": _rq2_fixed_parent_template(
            native_base, binding, args.implementation_sha256
        ),
        "rq3_m_native_amortization": _rq3_m_native_amortization_plan(
            native_base, args.implementation_sha256
        ),
        "rq3_m_development_source": rq3_source,
        "rq3_q_native_lifecycle": _rq3_q_native_lifecycle_plan(
            native_base, args.implementation_sha256
        ),
        "rq3_q_policy_transition": _rq3_q_policy_transition_plan(
            native_base, args.implementation_sha256
        ),
    }
    generated: dict[str, dict[str, object]] = {}
    for plan_id, plan in plans.items():
        path = args.output_dir / f"{plan_id}.candidate.json"
        path.write_text(plan.model_dump_json(indent=2) + "\n", encoding="utf-8")
        generated[plan_id] = {
            "path": str(path),
            "plan_sha256": plan.plan_sha256,
            "workloads": len(plan.workloads),
            "execution_readiness": plan.evaluation_panel["execution_readiness"],
        }
    rq3_population = _rq3_m_development_population(rq3_source)
    rq3_population_path = args.output_dir / "rq3_m_development_population.json"
    rq3_population_path.write_text(
        json.dumps(rq3_population, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    index = {
        "schema_version": "atsolver-final-native-mechanism-index-v1",
        "status": "staged_candidates_require_review_and_sealing",
        "implementation_sha256": args.implementation_sha256,
        "template_plan": str(args.template_plan),
        "template_plan_sha256": _sha256_file(args.template_plan),
        "native_base_plan": str(args.native_base_plan),
        "native_base_plan_sha256": native_base.plan_sha256,
        "generated": generated,
        "evidence_separation": {
            "rq1_matched_feedback": "confirmatory_mechanism",
            "rq1_budget_sensitivity_b2": "prespecified_diagnostic_budget_sensitivity",
            "rq1_budget_sensitivity_b8": "prespecified_diagnostic_budget_sensitivity",
            "rq2_fixed_parent_template": (
                "confirmatory_mechanism_after_placebo_binding"
            ),
            "rq3_m_native_amortization": (
                "confirmatory_mechanism_after_control_binding"
            ),
            "rq3_m_development_source": "development_only_control_calibration",
            "rq3_q_native_lifecycle": "secondary_extension",
            "rq3_q_policy_transition": "secondary_extension",
        },
        "rq3_m_development_population": {
            "path": str(rq3_population_path),
            "artifact_sha256": rq3_population["artifact_sha256"],
            "workloads": len(rq3_source.workloads),
        },
    }
    index["index_sha256"] = canonical_sha256({**index, "index_sha256": None})
    index_path = args.output_dir / "PLAN_INDEX.json"
    index_path.write_text(json.dumps(index, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({**index, "index": str(index_path)}, sort_keys=True))
    return 0


def _rq1_matched_feedback_plan(base, implementation_sha256: str):
    workloads = []
    for item in base.workloads:
        contract = item.workload.contract
        if (
            contract.regime != "S"
            or contract.proposal_budget != 4
            or contract.trusted_execution_budget != 4
        ):
            continue
        workloads.append(
            item.model_copy(
                update={
                    "research_questions": ["RQ1"],
                    "fixed_action": None,
                    "placebo_public_result": None,
                    "placebo_source_provenance_sha256": None,
                }
            )
        )
    if len(workloads) != 198:
        raise ValueError(
            "RQ1 primary requires the 198 original S contracts with exact 4/4 budgets"
        )
    panel_identity = _assert_primary_s198_identity(workloads)
    tolerance_strata = sorted(
        {item.workload.contract.target_tolerance for item in workloads}
    )
    panel = {
        **dict(base.evaluation_panel),
        "comparison_protocol": "rq1_matched_feedback_v3",
        "comparison_system_id": "rq1_matched_feedback",
        "comparison_system_class": "primary_matched_feedback",
        "expert_prior_condition": "expert_guided",
        "expert_prior_enabled": True,
        "expert_prior_sha256": EXPERT_PRIOR_SOURCE_SHA256,
        "execution_readiness": "runnable_after_core_artifact_sealing",
        "evidence_tier": "confirmatory_mechanism",
        "prespecified_panel_identity_sha256": panel_identity,
        "candidate_budget_per_arm": 4,
        "selection_rule": "original_s_contract_budget_exactly_four_no_outcome_filter_v1",
        "primary_contrast": "structured_free_parent_vs_independent_best_of_n",
        "supporting_reference_arms": ["one_shot"],
        "supporting_feedback_arms": ["state_only_sequential", "scalar_sequential"],
        "matched_dimensions": [
            "workload_contract",
            "initial_public_workload_card",
            "frozen_provider_model",
            "system_authority",
            "typed_action_schema",
            "decoding_configuration",
            "proposal_budget",
            "trusted_execution_budget",
        ],
        "matched_prompt_protocol": "shared_matched_rq1_instruction_v1",
        "fixed_horizon_evaluation": True,
        "accepted_incumbent_retained": True,
        "deployment_early_stop_reported_separately": True,
        "target_tolerance_strata": tolerance_strata,
        "no_hidden_rescue": True,
        "result_pooling_rule": "paired_within_workload_only_nested_contracts_clustered_by_provenance",
        "active_agent_arms": {},
    }
    return bind_campaign_plan(
        base.model_copy(
            update={
                "plan_id": "final-native-rq1-matched-feedback",
                "status": "draft",
                "protocol_sha256": implementation_sha256,
                "workloads": workloads,
                "horizon": 4,
                "best_of_n_width": 4,
                "rq1_arms": [
                    "one_shot",
                    "independent_best_of_n",
                    "state_only_sequential",
                    "scalar_sequential",
                    "structured_free_parent",
                ],
                "sequential_atsolver_protocol": default_sequential_protocol(),
                "single_tune_funnel_protocol": None,
                "evaluation_panel": panel,
                "artifact_bindings": None,
                "plan_sha256": None,
                "analysis_revision": "rq1_matched_feedback_v3",
            }
        )
    )


def _rq1_budget_sensitivity_plan(base, implementation_sha256: str, *, budget: int):
    if budget not in {2, 8}:
        raise ValueError("RQ1 budget sensitivity is prespecified at B in {2,8}")
    primary = _rq1_matched_feedback_plan(base, implementation_sha256)
    workloads = []
    for item in primary.workloads:
        source = item.workload.contract
        contract = source.model_copy(
            update={
                "contract_id": f"{source.contract_id}::rq1-budget-sensitivity-b{budget}",
                "proposal_budget": budget,
                "trusted_execution_budget": budget,
                "search_stopping_rule": "fixed_horizon",
            }
        )
        workloads.append(
            item.model_copy(
                update={"workload": item.workload.model_copy(update={"contract": contract})}
            )
        )
    panel = {
        **dict(primary.evaluation_panel),
        "comparison_protocol": "rq1_budget_sensitivity_v1",
        "comparison_system_id": f"rq1_budget_sensitivity_b{budget}",
        "comparison_system_class": "prespecified_budget_sensitivity",
        "execution_readiness": "runnable_after_core_artifact_sealing",
        "evidence_tier": "prespecified_diagnostic_budget_sensitivity",
        "candidate_budget_per_arm": budget,
        "selection_rule": "same_primary_rq1_workloads_recontracted_by_budget_only_v1",
        "primary_claim_eligible": False,
        "sensitivity_axis": "matched_search_budget",
        "sensitivity_value": budget,
        "sensitivity_grid": [2, 4, 8],
        "confirmatory_default": 4,
        "supporting_reference_arms": [],
        "supporting_feedback_arms": [],
        "result_pooling_rule": "never_pool_budget_sensitivity_with_primary_rq1",
        "active_agent_arms": {},
    }
    return bind_campaign_plan(
        primary.model_copy(
            update={
                "plan_id": f"final-native-rq1-budget-sensitivity-b{budget}",
                "workloads": workloads,
                "horizon": budget,
                "best_of_n_width": budget,
                "rq1_arms": ["independent_best_of_n", "structured_free_parent"],
                "evaluation_panel": panel,
                "artifact_bindings": None,
                "plan_sha256": None,
                "analysis_revision": "rq1_budget_sensitivity_v1",
            }
        )
    )


def _rq2_fixed_parent_template(
    native_base, native_binding: dict, implementation_sha256: str
):
    workloads = []
    for item in native_base.workloads:
        contract = item.workload.contract
        if (
            contract.regime != "S"
            or contract.proposal_budget != 4
            or contract.trusted_execution_budget != 4
        ):
            continue
        native = bind_workload_plan_to_native_platform(
            item.model_copy(update={"research_questions": ["RQ2_F2"]}),
            environment_fingerprint_sha256=str(
                native_binding["environment_fingerprint_sha256"]
            ),
            backend_versions=dict(native_binding["backend_versions"]),
        )
        workloads.append(
            native.model_copy(
                update={
                    "fixed_action": native_rq2_fixed_parent_action(
                        native.workload.contract
                    ),
                    "placebo_public_result": None,
                    "placebo_source_provenance_sha256": None,
                }
            )
        )
    if len(workloads) != 198:
        raise ValueError(
            "RQ2 requires the complete 198-workload primary S panel with exact 4/4 budgets"
        )
    panel_identity = _assert_primary_s198_identity(workloads)
    provenance_groups = {
        value
        for item in workloads
        for value in item.workload.provenance_sha256s
    }
    if len(provenance_groups) != len(workloads):
        raise ValueError(
            "RQ2 primary candidate parents must be provenance-distinct"
        )
    panel = {
        **dict(native_base.evaluation_panel),
        "comparison_protocol": "rq2_fixed_parent_feedback_v1",
        "comparison_system_id": "rq2_fixed_parent_feedback",
        "comparison_system_class": "mechanism",
        "expert_prior_condition": "expert_guided",
        "expert_prior_enabled": True,
        "expert_prior_sha256": EXPERT_PRIOR_SOURCE_SHA256,
        "execution_readiness": "blocked_until_real_disjoint_placebo_bank_is_attached",
        "evidence_tier": "confirmatory_mechanism_after_placebo_binding",
        "prespecified_panel_identity_sha256": panel_identity,
        "intervention_arms": ["none", "scalar", "structured", "placebo_structured"],
        "eligibility_rule": "prespecified_parent_failure",
        "candidate_parent_count": 198,
        "candidate_parent_provenance_group_count": 198,
        "candidate_parent_population": (
            "complete_primary_rq1_s_b4_panel_before_parent_outcomes_v1"
        ),
        "fixed_parent_protocol": "native_gmres_none_max_iter_2_v1",
        "fixed_parent_selection": (
            "all_original_s_contracts_with_exact_4_4_budgets_before_parent_outcomes"
        ),
        "fixed_parent_artifact_protocol": (
            "execute_once_then_hash_bind_and_freeze_before_any_child_call_v1"
        ),
        "parent_terminal_exclusion_rule": "trusted_stop_recommended_true_v1",
        "shared_parent_dimensions": [
            "workload",
            "parent_action",
            "trusted_parent_outcome",
            "parent_action_sha256",
            "parent_outcome_sha256",
            "parent_run_record_sha256",
        ],
        "scalar_feedback_fields": [
            "accepted",
            "true_relative_residual",
            "achieved_coverage",
            "runtime_sec",
            "peak_rss_bytes",
        ],
        "primary_endpoint": "child_trusted_acceptance",
        "primary_effect_measure": "paired_risk_difference",
        "secondary_endpoints": [
            "proposal_validity",
            "proposal_legality",
            "proposal_affordability",
            "proposal_nonduplication",
            "branch_change",
            "diagnosis_relevant_change",
            "residual_reduction",
            "child_numerical_cost",
        ],
        "secondary_endpoints_are_not_primary_causal_claims": True,
        "feedback_bank_dependency": "standalone_rq2_feedback_bank_source",
        "rag_dependency": False,
        "placeholder_policy": "must_be_replaced_before_sealing_or_execution",
        "no_hidden_rescue": True,
        "result_pooling_rule": "eligible_fixed_parent_failures_only",
        "active_agent_arms": {},
    }
    return bind_campaign_plan(
        native_base.model_copy(
            update={
                "plan_id": "final-native-rq2-fixed-parent-template",
                "status": "draft",
                "protocol_sha256": implementation_sha256,
                "workloads": workloads,
                "rq1_arms": ["structured_free_parent"],
                "sequential_atsolver_protocol": None,
                "single_tune_funnel_protocol": None,
                "evaluation_panel": panel,
                "f2_placebo_bank_path": None,
                "f2_eligibility_rule": "prespecified_parent_failure",
                "artifact_bindings": None,
                "plan_sha256": None,
                "analysis_revision": "rq2_fixed_parent_feedback_v1",
            }
        )
    )


def _rq3_m_native_amortization_plan(base, implementation_sha256: str):
    workloads = []
    for item in base.workloads:
        if item.workload.contract.regime != "M":
            continue
        contract = item.workload.contract.model_copy(
            update={
                "contract_id": f"{item.workload.contract.contract_id}::rq3-m-fixed-b4",
                "proposal_budget": 4,
                "trusted_execution_budget": 4,
                "search_stopping_rule": "fixed_horizon",
            }
        )
        workloads.append(
            item.model_copy(
                update={
                    "workload": item.workload.model_copy(update={"contract": contract}),
                    "fixed_action": native_fixed_default_action(contract),
                }
            )
        )
    if not workloads:
        raise ValueError("native base plan contains no M workloads")
    panel = {
        **dict(base.evaluation_panel),
        "comparison_protocol": "rq3_m_native_amortization_v3",
        "comparison_system_id": "rq3_m_native_amortization",
        "comparison_system_class": "primary_multi_rhs_amortization",
        "expert_prior_condition": "expert_guided_for_provider_arms",
        "expert_prior_enabled": True,
        "expert_prior_sha256": EXPERT_PRIOR_SOURCE_SHA256,
        "execution_readiness": "blocked_until_frozen_development_control_bundle",
        "evidence_tier": _mechanism_evidence_tier(base),
        "active_agent_arms": {
            "RQ3_M": [
                "package_default",
                "frozen_expert_break_even",
                "supervised_ranker",
                "model_based_search",
                "one_shot_lifecycle_aware",
                "atsolver",
                "rebuild_every_rhs",
            ]
        },
        "candidate_budget_for_search_arms": 4,
        "matched_search_arms": [
            "frozen_expert_break_even",
            "supervised_ranker",
            "model_based_search",
            "atsolver",
        ],
        "one_step_reference_arms": [
            "package_default",
            "one_shot_lifecycle_aware",
        ],
        "accounting_only_arms": ["rebuild_every_rhs"],
        "primary_contrast": "atsolver_vs_frozen_expert_break_even",
        "complete_batch_feasibility_primary": True,
        "accepted_batch_deployment_cost_secondary": True,
        "setup_classes": ["none", "ilu", "fsai", "amg", "direct"],
        "rhs_count_grid": [2, 4, 8, 16, 32],
        "formal_outcome_updates_to_control_bundle_forbidden": True,
        "result_pooling_rule": "paired_by_matrix_contract_rhs_count_and_repetition",
    }
    return bind_campaign_plan(
        base.model_copy(
            update={
                "plan_id": "final-native-rq3-m-amortization",
                "status": "draft",
                "protocol_sha256": implementation_sha256,
                "workloads": workloads,
                "rq1_arms": ["package_default"],
                "horizon": 4,
                "best_of_n_width": 4,
                "sequential_atsolver_protocol": default_sequential_protocol(),
                "single_tune_funnel_protocol": None,
                "evaluation_panel": panel,
                "rq3_m_control_bundle_path": None,
                "artifact_bindings": None,
                "plan_sha256": None,
                "analysis_revision": "rq3_m_native_amortization_v3",
            }
        )
    )


def _rq3_m_development_source_plan(
    base, native_binding: dict, implementation_sha256: str
):
    templates = {
        item.workload.contract.rhs_count: item
        for item in base.workloads
        if item.workload.contract.regime == "M"
    }
    required_rhs_counts = (2, 4, 8, 16, 32)
    if any(rhs_count not in templates for rhs_count in required_rhs_counts):
        raise ValueError("native base plan does not cover the RQ3-M RHS-count grid")
    development_specs = list(list_formal_calibration_suite()) + [
        BenchmarkCaseSpec(
            case_id="formal_calibration__rq3m_direct_poisson_n64",
            generator="poisson_2d",
            params={
                "n": 64,
                "metadata": {
                    "source": "development_only_rq3_m_control",
                    "family": "formal_calibration_rq3m_direct_elliptic",
                    "domain": "scientific_computing",
                    "is_spd": True,
                    "is_symmetric": True,
                    "allow_direct": True,
                    "multiple_rhs": True,
                },
            },
        ),
        BenchmarkCaseSpec(
            case_id="formal_calibration__rq3m_direct_transport_n48",
            generator="convection_diffusion_2d",
            params={
                "n": 48,
                "convection_strength": 9.0,
                "metadata": {
                    "source": "development_only_rq3_m_control",
                    "family": "formal_calibration_rq3m_direct_transport",
                    "domain": "scientific_computing",
                    "is_spd": False,
                    "is_symmetric": False,
                    "allow_direct": True,
                    "multiple_rhs": True,
                },
            },
        ),
    ]
    workloads = []
    for spec in development_specs:
        spec_sha256 = canonical_sha256(spec)
        for rhs_count in required_rhs_counts:
            template = templates[rhs_count]
            contract = template.workload.contract.model_copy(
                update={
                    "contract_id": "pending-rq3-m-development-contract",
                    "proposal_budget": 1,
                    "trusted_execution_budget": 1,
                    "allow_direct": True,
                    "search_stopping_rule": "fixed_horizon",
                }
            )
            contract = bind_contract_to_native_platform(
                contract,
                environment_fingerprint_sha256=str(
                    native_binding["environment_fingerprint_sha256"]
                ),
                backend_versions=dict(native_binding["backend_versions"]),
            )
            workload = FormalWorkload(
                workload_id=(
                    f"rq3m-development-{spec_sha256[:16]}-k{rhs_count}"
                ),
                contract=contract,
                case_specs=[spec],
                rhs_seeds=list(range(rhs_count)),
                provenance_sha256s=[spec_sha256],
            )
            workloads.append(
                FormalWorkloadPlan(
                    workload=workload,
                    research_questions=["RQ3_M"],
                    fixed_action=native_fixed_default_action(contract),
                )
            )
    probe_arms = [
        f"{RQ3_M_PORTFOLIO_PROBE_PREFIX}{entry.action_id}"
        for entry in native_rq3_m_portfolio()
    ]
    panel = {
        **dict(base.evaluation_panel),
        "comparison_protocol": "rq3_m_development_portfolio_probe_v1",
        "comparison_system_id": "rq3_m_development_source",
        "comparison_system_class": "development_control_calibration",
        "execution_readiness": "development_only_never_efficacy",
        "evidence_tier": "development",
        "active_agent_arms": {"RQ3_M": probe_arms},
        "provider_calls_expected": 0,
        "rhs_count_grid": list(required_rhs_counts),
        "portfolio_action_ids": [
            entry.action_id for entry in native_rq3_m_portfolio()
        ],
        "formal_outcome_updates_forbidden": True,
        "result_pooling_rule": "development_only_by_provenance_action_and_rhs_count",
    }
    return bind_campaign_plan(
        base.model_copy(
            update={
                "plan_id": "final-native-rq3-m-development-source",
                "status": "draft",
                "purpose": "development_pilot",
                "protocol_sha256": implementation_sha256,
                "workloads": workloads,
                "horizon": 1,
                "best_of_n_width": 1,
                "seeds": list(base.seeds),
                "rq1_arms": ["package_default"],
                "sequential_atsolver_protocol": None,
                "single_tune_funnel_protocol": None,
                "evaluation_panel": panel,
                "artifact_bindings": None,
                "plan_sha256": None,
                "analysis_revision": "rq3_m_development_portfolio_probe_v1",
            }
        )
    )


def _rq3_m_development_population(plan) -> dict[str, object]:
    rows = []
    for item in plan.workloads:
        spec = item.workload.case_specs[0]
        provenance = item.workload.provenance_sha256s[0]
        metadata = dict(spec.params.get("metadata") or {})
        rows.append(
            {
                "workload_id": item.workload.workload_id,
                "benchmark_spec_sha256": provenance,
                "split": "development",
                "family_group": str(metadata.get("family") or spec.case_id),
                "rhs_count": item.workload.contract.rhs_count,
            }
        )
    return seal_artifact(
        {
            "schema_version": "atsolver.rq3-m-development-population.v1",
            "status": "frozen",
            "selection_rule": (
                "prespecified_formal_calibration_families_crossed_with_k_2_4_8_16_32"
            ),
            "formal_evaluation_overlap_allowed": False,
            "rows": rows,
        }
    )


def _rq3_q_native_lifecycle_plan(base, implementation_sha256: str):
    partition = _partition_q_workloads(base)
    source_workloads = partition["source"]
    workloads = partition["all_changed"]
    if not workloads:
        raise ValueError("native base plan contains no cross-matrix-eligible Q workloads")
    panel = {
        **dict(base.evaluation_panel),
        "comparison_protocol": "rq3_q_native_lifecycle_v2",
        "comparison_system_id": "rq3_q_native_lifecycle",
        "comparison_system_class": "mechanism_control",
        "expert_prior_condition": "expert_guided_for_provider_arms",
        "expert_prior_enabled": True,
        "expert_prior_sha256": EXPERT_PRIOR_SOURCE_SHA256,
        "execution_readiness": "runnable_after_core_artifact_sealing",
        "evidence_tier": "secondary_extension",
        "primary_claim_eligible": False,
        "secondary_extension_scope": [
            "sequence_control",
            "cross_matrix_setup_reuse",
            "krylov_recycling",
        ],
        "source_q_workload_count": len(source_workloads),
        "eligible_q_workload_count": len(workloads),
        "excluded_identical_operator_workload_count": len(partition["all_identical"]),
        "excluded_mixed_transition_workload_count": len(partition["mixed"]),
        "workload_eligibility_rule": (
            "outcome_blind_fixed_dimension_and_every_consecutive_operator_changed"
        ),
        "workload_eligibility_audit_sha256": partition["audit_sha256"],
        "excluded_probe_disposition": (
            "retained_in_source_benchmark_but_not_used_for_cross_matrix_lifecycle_claim"
        ),
        "active_agent_arms": {
            "RQ3_Q": [
                "cold_static",
                "warm_start",
                "policy_carryover",
                "carryover_prespecified_rebuild",
                "cross_matrix_setup_reuse",
                "setup_reuse_krylov_recycling",
                "joint_structured",
            ]
        },
        "q_position_transition": (
            "verifier_accepted_commit_then_explicit_fresh_build_or_"
            "same_session_cross_matrix_setup_reuse"
        ),
        "cross_matrix_setup_reuse": True,
        "cross_matrix_setup_reuse_semantics": (
            "retain_the_same_native_hypre_solver_and_material_preconditioner_"
            "objects_built_on_the_immediately_prior_verified_matrix"
        ),
        "krylov_recycling": True,
        "krylov_recycling_semantics": (
            "per_rhs_residual_minimizing_projection_in_the_immediately_prior_"
            "verifier_accepted_hypre_arnoldi_basis"
        ),
        "q_native_lifecycle_constraints": {
            "backend": "hypre",
            "solvers": ["gmres", "fgmres"],
            "material_preconditioner_required": True,
            "same_coordinate_system_and_dimension": True,
            "immediate_successor_only": True,
            "changed_operator_required": True,
            "hidden_fallback": False,
        },
        "result_pooling_rule": "paired_native_q_lifecycle_arms_only",
        "budget_comparison_boundary": (
            "fixed_lifecycle_controls_use_one_action_per_position;_joint_structured_"
            "uses_sequence_length_plus_prespecified_repair_slack_and_is_reported_"
            "as_secondary_not_as_a_matched_primary_effect"
        ),
    }
    return bind_campaign_plan(
        base.model_copy(
            update={
                "plan_id": "final-native-rq3-q-lifecycle",
                "status": "draft",
                "protocol_sha256": implementation_sha256,
                "workloads": workloads,
                "rq1_arms": ["package_default"],
                "sequential_atsolver_protocol": default_sequential_protocol(),
                "single_tune_funnel_protocol": None,
                "evaluation_panel": panel,
                "artifact_bindings": None,
                "plan_sha256": None,
                "analysis_revision": "rq3_q_native_lifecycle_v3",
            }
        )
    )


def _rq3_q_policy_transition_plan(base, implementation_sha256: str):
    partition = _partition_q_workloads(base)
    source_workloads = partition["source"]
    workloads = partition["mixed"]
    if not workloads:
        raise ValueError("native base plan contains no mixed-transition Q workloads")
    panel = {
        **dict(base.evaluation_panel),
        "comparison_protocol": "rq3_q_policy_transition_v1",
        "comparison_system_id": "rq3_q_policy_transition",
        "comparison_system_class": "mechanism_control",
        "expert_prior_condition": "expert_guided_for_provider_arms",
        "expert_prior_enabled": True,
        "expert_prior_sha256": EXPERT_PRIOR_SOURCE_SHA256,
        "execution_readiness": "runnable_after_core_artifact_sealing",
        "evidence_tier": "secondary_extension",
        "primary_claim_eligible": False,
        "secondary_extension_scope": [
            "sequence_control",
            "verified_warm_start",
            "policy_carryover",
            "prespecified_rebuild",
        ],
        "source_q_workload_count": len(source_workloads),
        "eligible_q_workload_count": len(workloads),
        "excluded_identical_operator_workload_count": len(partition["all_identical"]),
        "excluded_all_changed_workload_count": len(partition["all_changed"]),
        "workload_eligibility_rule": (
            "outcome_blind_fixed_dimension_with_both_identical_and_changed_transitions"
        ),
        "workload_eligibility_audit_sha256": partition["audit_sha256"],
        "excluded_probe_disposition": (
            "all_changed_sequences_have_a_separate_cross_matrix_lifecycle_estimand;_"
            "exact_repeats_remain_source_benchmark_accounting_probes"
        ),
        "active_agent_arms": {
            "RQ3_Q": [
                "cold_static",
                "warm_start",
                "policy_carryover",
                "carryover_prespecified_rebuild",
                "joint_structured",
            ]
        },
        "q_position_transition": (
            "selected_verifier_accepted_commit_then_fresh_build_with_optional_"
            "verified_warm_start_or_public_policy_carryover"
        ),
        "cross_matrix_setup_reuse": False,
        "krylov_recycling": False,
        "result_pooling_rule": "paired_native_q_policy_transition_arms_only",
        "budget_comparison_boundary": (
            "fixed_sequence_controls_use_one_action_per_position;_joint_structured_"
            "uses_sequence_length_plus_prespecified_repair_slack_and_is_reported_"
            "as_secondary_not_as_a_matched_primary_effect"
        ),
    }
    return bind_campaign_plan(
        base.model_copy(
            update={
                "plan_id": "final-native-rq3-q-policy-transition",
                "status": "draft",
                "protocol_sha256": implementation_sha256,
                "workloads": workloads,
                "rq1_arms": ["package_default"],
                "sequential_atsolver_protocol": default_sequential_protocol(),
                "single_tune_funnel_protocol": None,
                "evaluation_panel": panel,
                "artifact_bindings": None,
                "plan_sha256": None,
                "analysis_revision": "rq3_q_policy_transition_v1",
            }
        )
    )


def _partition_q_workloads(base) -> dict[str, object]:
    source = [item for item in base.workloads if item.workload.contract.regime == "Q"]
    if not source:
        raise ValueError("native base plan contains no Q workloads")
    groups = {"all_changed": [], "mixed": [], "all_identical": []}
    audit_rows = []
    for item in source:
        summary = build_operator_transition_summary(
            [materialize_case(spec) for spec in item.workload.case_specs]
        )
        transition_count = item.workload.contract.system_count - 1
        identical = int(summary["identical_operator_transition_count"])
        changed = int(summary["changed_operator_transition_count"])
        if not summary["dimension_consistent"]:
            stratum = "dimension_inconsistent"
        elif changed == transition_count and identical == 0:
            stratum = "all_changed"
        elif identical == transition_count and changed == 0:
            stratum = "all_identical"
        elif changed > 0 and identical > 0 and changed + identical == transition_count:
            stratum = "mixed"
        else:
            stratum = "unsupported_transition_pattern"
        audit_rows.append(
            {
                "workload_sha256": canonical_sha256(item.workload),
                "transition_summary": summary,
                "stratum": stratum,
            }
        )
        if stratum not in groups:
            raise ValueError(
                f"Q workload has unsupported transition structure: {item.workload.workload_id}"
            )
        groups[stratum].append(item)
    return {
        "source": source,
        **groups,
        "audit_sha256": canonical_sha256(audit_rows),
    }


def _mechanism_evidence_tier(base, *, after_placebo: bool = False) -> str:
    benchmark_tier = base.evaluation_panel.get("benchmark_evidence_tier")
    if benchmark_tier == "confirmatory_outcome_blind":
        suffix = "_after_placebo_binding" if after_placebo else ""
        return f"confirmatory_mechanism{suffix}"
    if benchmark_tier == "secondary_posthoc_curated":
        suffix = "_after_placebo_binding" if after_placebo else ""
        return f"secondary_posthoc_mechanism{suffix}"
    raise ValueError("base plan lacks an explicit benchmark evidence tier")


def _assert_primary_s198_identity(workloads) -> str:
    identity = canonical_sha256(
        sorted(item.workload.workload_id for item in workloads)
    )
    if identity != PRIMARY_S198_WORKLOAD_IDS_SHA256:
        raise ValueError(
            "prespecified primary S198 panel identity drift: "
            f"expected={PRIMARY_S198_WORKLOAD_IDS_SHA256} observed={identity}"
        )
    return identity


def _sha256_file(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())

"""Machine-readable audit of the frozen-candidate benchmark and RQ1 arm design."""

from __future__ import annotations

from collections import Counter
from typing import Any

from agentic_solver.formal_protocol.campaign_plan import verify_campaign_plan
from agentic_solver.formal_protocol.manifest import canonical_sha256
from agentic_solver.formal_protocol.schemas import DEFAULT_RQ1_ARMS, FormalCampaignPlan


MAIN_RQ1_ARMS = list(DEFAULT_RQ1_ARMS)
MAIN_BASELINES = [
    "package_default",
    "expert_rules",
    "random_legal_search",
    "one_shot",
    "fixed_gmres_no_pc",
]
MAIN_METHOD_ARMS = [
    "independent_best_of_n",
    "state_only_sequential",
    "scalar_sequential",
    "structured_free_parent",
]
FINAL_CORE_RQ1_ARMS = [
    "package_default",
    "one_shot",
    "independent_best_of_n",
    "structured_free_parent",
    "best_of_n_seeded_atsolver",
]
FINAL_CORE_BASELINES = ["package_default", "one_shot", "independent_best_of_n"]
FINAL_CORE_METHOD_ARMS = ["structured_free_parent", "best_of_n_seeded_atsolver"]


def audit_benchmark_design(
    *,
    population: dict[str, Any],
    plan: FormalCampaignPlan,
    suitesparse_selection: dict[str, Any],
) -> dict[str, Any]:
    rows = list(population.get("rows", []))
    formal_rows = [row for row in rows if row.get("split") == "formal_evaluation"]
    expected_external = {
        str(row["benchmark_spec_sha256"])
        for row in formal_rows
        if row.get("source_kind") in {"suite_sparse", "application"}
    }
    external_rows = [
        row
        for row in formal_rows
        if row.get("source_kind") in {"suite_sparse", "application"}
    ]
    external_collections = {
        str(row.get("external_collection"))
        for row in external_rows
        if row.get("external_collection")
    }
    s_workloads = [
        item for item in plan.workloads if item.workload.contract.regime == "S"
    ]
    m_workloads = [
        item for item in plan.workloads if item.workload.contract.regime == "M"
    ]
    q_workloads = [
        item for item in plan.workloads if item.workload.contract.regime == "Q"
    ]
    q_ids = [item.workload.workload_id for item in q_workloads]
    rq4_workloads = [item for item in s_workloads if "RQ4" in item.research_questions]
    m_rhs_counts = Counter(item.workload.contract.rhs_count for item in m_workloads)
    m_base_provenance = {
        provenance
        for item in m_workloads
        for provenance in item.workload.provenance_sha256s
    }
    selected_s_provenance = {
        provenance
        for item in s_workloads
        for provenance in item.workload.provenance_sha256s
    }
    sensitivity_ids = set(plan.evaluation_panel.get("contract_sensitivity_workload_ids", []))
    selected_s_ids = {item.workload.workload_id for item in s_workloads}
    row_by_provenance = {
        str(row["benchmark_spec_sha256"]): row for row in rows
    }
    selected_generated = [
        row_by_provenance[provenance]
        for provenance in sorted(selected_s_provenance)
        if row_by_provenance.get(provenance, {}).get("source_kind") == "generated"
    ]
    candidate_rows = list(suitesparse_selection.get("candidates", []))
    violations: list[str] = []
    if not verify_campaign_plan(plan):
        violations.append("campaign_plan_hash_invalid")
    if population.get("status") not in {"ready_for_review", "frozen"}:
        violations.append("population_not_reviewable")
    if population.get("split_leakage"):
        violations.append("population_split_leakage")
    requirements = population.get("external_validity_requirements") or {}
    minimum_matrices = requirements.get("minimum_formal_evaluation_matrices")
    minimum_families = requirements.get("minimum_formal_evaluation_families")
    if requirements.get("status") not in {"ready_for_review", "frozen"}:
        violations.append("external_validity_requirements_not_reviewable")
    if not isinstance(minimum_matrices, int) or len(expected_external) < minimum_matrices:
        violations.append("external_validity_matrix_threshold_not_met")
    if not isinstance(minimum_families, int) or len(external_collections) < minimum_families:
        violations.append("external_validity_collection_threshold_not_met")
    final_core_comparison = plan.evaluation_panel.get("comparison_protocol") in {
        "core_comparison_v1",
        "matched_call_ablation_v1",
        "teacher_core_three_baselines_two_methods_v1",
        "teacher_core_matched_total_calls_ablation_v1",
    }
    expected_rq1_arms = FINAL_CORE_RQ1_ARMS if final_core_comparison else MAIN_RQ1_ARMS
    rq1_design_valid = (
        bool(plan.rq1_arms)
        and list(plan.rq1_arms) == expected_rq1_arms
        if final_core_comparison
        and plan.evaluation_panel.get("comparison_system_id") == "all_seven_systems"
        else bool(plan.rq1_arms)
        and set(plan.rq1_arms) <= set(expected_rq1_arms)
        if final_core_comparison
        else list(plan.rq1_arms) == expected_rq1_arms
    )
    if not rq1_design_valid:
        violations.append("main_rq1_arm_set_or_order_mismatch")
    if expected_external - selected_s_provenance:
        violations.append(
            f"external_s_workloads_missing:{len(expected_external - selected_s_provenance)}"
        )
    if len(sensitivity_ids) != 12:
        violations.append(f"contract_sensitivity_panel_not_12:{len(sensitivity_ids)}")
    if not sensitivity_ids <= selected_s_ids:
        violations.append("contract_sensitivity_panel_outside_s_panel")
    declared_external = plan.evaluation_panel.get("external_s_workload_count")
    if declared_external is None or int(declared_external) != len(expected_external):
        violations.append("declared_external_count_mismatch")
    declared_generated = plan.evaluation_panel.get("generated_s_workload_count")
    if declared_generated is None or int(declared_generated) != len(selected_generated):
        violations.append("declared_generated_count_mismatch")
    declared_rq4 = plan.evaluation_panel.get("rq4_workload_count")
    if declared_rq4 is None or int(declared_rq4) != len(rq4_workloads):
        violations.append("declared_rq4_count_mismatch")
    if len(rq4_workloads) != 20:
        violations.append(f"rq4_subset_not_20:{len(rq4_workloads)}")
    declared_m_base = plan.evaluation_panel.get("m_base_matrix_count")
    if declared_m_base is None or int(declared_m_base) != len(m_base_provenance):
        violations.append("declared_m_base_count_mismatch")
    declared_m_rhs = [int(value) for value in plan.evaluation_panel.get("m_rhs_counts", [])]
    if declared_m_rhs != [2, 4, 8, 16, 32]:
        violations.append(f"m_rhs_curve_mismatch:{declared_m_rhs}")
    if any(m_rhs_counts[value] != len(m_base_provenance) for value in declared_m_rhs):
        violations.append("m_rhs_curve_is_not_complete_base_by_count_cross")
    declared_q = plan.evaluation_panel.get("q_sequence_family_count")
    if declared_q is None or int(declared_q) != len(q_workloads):
        violations.append("declared_q_sequence_family_count_mismatch")
    if len(q_workloads) < 6:
        violations.append(f"q_sequence_family_count_below_6:{len(q_workloads)}")
    if len(q_ids) != len(set(q_ids)):
        violations.append("q_sequence_workload_ids_not_unique")
    if suitesparse_selection.get("status") not in {
        "ready_for_review",
        "candidate_not_frozen",
        "frozen",
    }:
        violations.append("suitesparse_selection_not_reviewable")
    if len(candidate_rows) != 40:
        violations.append(f"suitesparse_candidate_count_not_40:{len(candidate_rows)}")

    payload: dict[str, Any] = {
        "status": "pass" if not violations else "fail",
        "violations": violations,
        "population": {
            "entry_count": len(rows),
            "unique_matrix_count": population.get("unique_matrix_count"),
            "split_counts": population.get("split_counts"),
            "formal_evaluation_entry_count": len(formal_rows),
            "split_leakage_count": len(population.get("split_leakage", [])),
        },
        "evaluation_plan": {
            "plan_id": plan.plan_id,
            "plan_sha256": plan.plan_sha256,
            "workload_descriptor_count": len(plan.workloads),
            "regime_counts": {"S": len(s_workloads), "M": len(m_workloads), "Q": len(q_workloads)},
            "external_s_count": len(expected_external),
            "external_collection_count": len(external_collections),
            "generated_s_count": len(selected_generated),
            "contract_sensitivity_count": len(sensitivity_ids),
            "rq4_workload_count": len(rq4_workloads),
            "m_base_matrix_count": len(m_base_provenance),
            "m_rhs_count_distribution": dict(sorted(m_rhs_counts.items())),
            "q_sequence_family_count": len(q_workloads),
            "generated_generator_counts": dict(
                sorted(Counter(row["benchmark_spec"]["generator"] for row in selected_generated).items())
            ),
        },
        "rq1_design": {
            "comparison_protocol": (
                str(plan.evaluation_panel.get("comparison_protocol"))
                if final_core_comparison
                else "historical_eight_arm_design"
            ),
            "baselines": FINAL_CORE_BASELINES if final_core_comparison else MAIN_BASELINES,
            "method_or_ablation_arms": (
                FINAL_CORE_METHOD_ARMS if final_core_comparison else MAIN_METHOD_ARMS
            ),
            "active_arms": list(plan.rq1_arms),
            "optional_appendix_controls": [],
        },
        "suitesparse_selection": {
            "manifest_id": suitesparse_selection.get("manifest_id"),
            "status": suitesparse_selection.get("status"),
            "candidate_count": len(candidate_rows),
            "domain_count": len({row.get("stratum") for row in candidate_rows}),
            "domain_counts": dict(sorted(Counter(str(row.get("stratum")) for row in candidate_rows).items())),
            "structure_counts": dict(
                sorted(Counter(str(row.get("structure_label")) for row in candidate_rows).items())
            ),
            "size_tier_counts": dict(
                sorted(Counter(str(row.get("size_tier")) for row in candidate_rows).items())
            ),
            "n_range": [
                min((int(row["n_rows"]) for row in candidate_rows), default=None),
                max((int(row["n_rows"]) for row in candidate_rows), default=None),
            ],
            "numerical_nnz_range": [
                min((int(row["numerical_nnz"]) for row in candidate_rows), default=None),
                max((int(row["numerical_nnz"]) for row in candidate_rows), default=None),
            ],
            "selection_stage": suitesparse_selection.get("selection_stage"),
            "selection_rule": suitesparse_selection.get("selection_rule"),
        },
        "interpretation": (
            "This audit establishes design integrity and benchmark coverage only. "
            "It is not solver-performance or LLM-efficacy evidence."
        ),
        "recommendations": [],
    }
    payload["audit_sha256"] = canonical_sha256(payload)
    return payload


def render_benchmark_audit_markdown(payload: dict[str, Any]) -> str:
    population = payload["population"]
    plan = payload["evaluation_plan"]
    rq1 = payload["rq1_design"]
    suitesparse = payload["suitesparse_selection"]
    violations = payload["violations"]
    return "\n".join(
        [
            "# Formal Benchmark and Baseline Design Audit",
            "",
            f"- Status: **{payload['status']}**",
            f"- Audit SHA-256: `{payload['audit_sha256']}`",
            f"- Population: {population['entry_count']} entries / {population['unique_matrix_count']} unique matrices",
            f"- Splits: `{population['split_counts']}`; leakage count: {population['split_leakage_count']}",
            f"- Evaluation descriptors: {plan['workload_descriptor_count']} (S={plan['regime_counts']['S']}, M={plan['regime_counts']['M']}, Q={plan['regime_counts']['Q']})",
            f"- S panel: {plan['external_s_count']} external + {plan['generated_s_count']} generated mechanism cases",
            f"- External breadth: {plan['external_collection_count']} SuiteSparse source collections",
            f"- Contract sensitivity panel: {plan['contract_sensitivity_count']} prespecified S workloads",
            f"- RQ4 subset: {plan['rq4_workload_count']} prespecified S workloads",
            f"- RQ3-M curve: {plan['m_base_matrix_count']} base matrices; RHS counts `{plan['m_rhs_count_distribution']}`",
            f"- RQ3-Q sequence families: {plan['q_sequence_family_count']}",
            f"- Main baselines: `{rq1['baselines']}`",
            f"- Method/ablation arms: `{rq1['method_or_ablation_arms']}`",
            f"- SuiteSparse selection: {suitesparse['candidate_count']} matrices, {suitesparse['domain_count']} domains, size tiers `{suitesparse['size_tier_counts']}`",
            f"- Structures: `{suitesparse['structure_counts']}`",
            f"- Matrix n range: `{suitesparse['n_range']}`; numerical nnz range: `{suitesparse['numerical_nnz_range']}`",
            "",
            "## Violations",
            "",
            *(f"- {item}" for item in violations),
            *( ["- None"] if not violations else [] ),
            "",
            "## Recommendations",
            "",
            *(f"- {item}" for item in payload.get("recommendations", [])),
            *( ["- None"] if not payload.get("recommendations") else [] ),
            "",
            "This is a design-integrity artifact, not a scientific result.",
            "",
        ]
    )

"""Build leakage-audited RAG corpus plans from the formal study population."""

from __future__ import annotations

from collections import Counter
from typing import Any

from agentic_solver.benchmark.cases import BenchmarkCaseSpec
from agentic_solver.formal_protocol.campaign_plan import bind_campaign_plan
from agentic_solver.formal_protocol.manifest import canonical_sha256
from agentic_solver.formal_protocol.population import (
    formal_population_identity_sha256,
    formal_population_violations,
)
from agentic_solver.formal_protocol.schemas import (
    FormalCampaignPlan,
    FormalWorkloadPlan,
)


def build_rag_corpus_template_plan(
    *,
    population: dict[str, Any],
    donor_plan: FormalCampaignPlan,
    protocol_sha256: str,
    provider_repetition_labels: list[int],
    native_driver_binding: dict[str, Any] | None = None,
) -> FormalCampaignPlan:
    """Replace a historical corpus workload list with the audited corpus split.

    The donor contributes only the reviewed S contract and execution settings.
    Workload identity and provenance are rebuilt exclusively from the supplied
    population's ``experience_corpus`` rows.
    """

    violations = formal_population_violations(
        population,
        allowed_statuses={"ready_for_review", "frozen"},
    )
    if violations:
        raise ValueError(f"RAG study population is invalid: {violations[:5]}")
    population_sha256 = formal_population_identity_sha256(population)
    rows = sorted(
        (
            row
            for row in population["rows"]
            if row["split"] == "experience_corpus"
        ),
        key=lambda row: str(row["workload_id"]),
    )
    if len(rows) != 51:
        raise ValueError("RAG corpus template requires exactly 51 experience rows")
    if donor_plan.purpose != "experience_corpus_build" or not donor_plan.workloads:
        raise ValueError("RAG corpus donor must be a nonempty corpus-build plan")
    donor_item = donor_plan.workloads[0]
    if donor_item.workload.contract.regime != "S":
        raise ValueError("RAG corpus donor contract must use regime S")

    workloads: list[FormalWorkloadPlan] = []
    for row in rows:
        spec = BenchmarkCaseSpec.model_validate(row["benchmark_spec"])
        workload = donor_item.workload.model_copy(
            update={
                "workload_id": str(row["workload_id"]),
                "case_specs": [spec],
                "rhs_seeds": [0],
                "rhs_paths": [],
                "provenance_sha256s": [str(row["benchmark_spec_sha256"])],
                "rhs_provenance_sha256s": [],
                "prespecified_missing_result_reasons": [],
                "natural_language_context": None,
            }
        )
        workloads.append(
            donor_item.model_copy(
                update={
                    "workload": workload,
                    "research_questions": ["RQ1"],
                    "fixed_action": None,
                    "placebo_public_result": None,
                    "placebo_source_provenance_sha256": None,
                    "q_rebuild_rule": None,
                }
            )
        )

    design = dict(population.get("rag_experience_corpus_design") or {})
    generator_counts = Counter(
        str(row["benchmark_spec"]["generator"]) for row in rows
    )
    evaluation_panel = {
        **dict(donor_plan.evaluation_panel),
        "implementation_sha256": protocol_sha256,
        "split": "experience_corpus",
        "rule": "all_prespecified_disjoint_experience_rows",
        "comparison_protocol": "rag_corpus_template_from_population_v2",
        "source_population_sha256": population_sha256,
        "corpus_grid_sha256": canonical_sha256(
            [row["benchmark_spec"] for row in rows]
        ),
        "corpus_workload_count": len(rows),
        "corpus_generator_counts": dict(sorted(generator_counts.items())),
        "corpus_selection_rule": design.get("selection_rule"),
        "evaluation_matrix_overlap_count": design.get(
            "evaluation_matrix_overlap_count"
        ),
        "evaluation_family_overlap_count": design.get(
            "evaluation_family_overlap_count"
        ),
        "rag_corpus_promotion_policy": (
            "selected-incumbent-positive-only-same-policy-v1"
        ),
        "rag_corpus_eligible_arm_ids": ["structured_free_parent"],
        "result_pooling_rule": (
            "retrieval_training_evidence_only_never_efficacy"
        ),
    }
    if native_driver_binding is not None:
        evaluation_panel["native_driver_binding"] = dict(native_driver_binding)
    return bind_campaign_plan(
        donor_plan.model_copy(
            update={
                "plan_id": "formal-rag-corpus-template-disjoint-v2",
                "status": "draft",
                "protocol_sha256": protocol_sha256,
                "workloads": workloads,
                "rq1_arms": ["structured_free_parent"],
                "seeds": list(provider_repetition_labels),
                "evaluation_panel": evaluation_panel,
                "retrieval_corpus_path": None,
                "f2_placebo_bank_path": None,
                "f2_eligibility_rule": None,
                "retiming_repeats": None,
                "artifact_bindings": None,
                "plan_sha256": None,
                "analysis_revision": "rag_corpus_disjoint_v2",
            }
        )
    )


__all__ = ["build_rag_corpus_template_plan"]

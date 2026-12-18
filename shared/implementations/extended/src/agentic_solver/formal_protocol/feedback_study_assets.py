"""Build the evaluation-disjoint development source plan for RQ2 feedback controls."""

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


def build_rq2_feedback_source_plan(
    *,
    population: dict[str, Any],
    donor_plan: FormalCampaignPlan,
    protocol_sha256: str,
    provider_repetition_labels: list[int],
) -> FormalCampaignPlan:
    """Create a standalone source run for real placebo feedback.

    The source panel is evaluation-disjoint and executed independently of the
    RAG corpus job. It produces only real trusted failures for the frozen RQ2
    feedback bank; it never promotes retrieval cards and is never efficacy
    evidence.
    """

    violations = formal_population_violations(
        population,
        allowed_statuses={"ready_for_review", "frozen"},
    )
    if violations:
        raise ValueError(f"RQ2 feedback source population is invalid: {violations[:5]}")
    rows = sorted(
        (
            row
            for row in population["rows"]
            if row["split"] == "development_feedback_source"
        ),
        key=lambda row: str(row["workload_id"]),
    )
    if not rows:
        raise ValueError("RQ2 feedback source requires prespecified non-evaluation rows")
    if not donor_plan.workloads:
        raise ValueError("RQ2 feedback source donor plan is empty")
    donor_item = donor_plan.workloads[0]
    if donor_item.workload.contract.regime != "S":
        raise ValueError("RQ2 feedback source requires a Regime S donor contract")

    workloads: list[FormalWorkloadPlan] = []
    for row in rows:
        workload = donor_item.workload.model_copy(
            update={
                "workload_id": str(row["workload_id"]),
                "case_specs": [BenchmarkCaseSpec.model_validate(row["benchmark_spec"])],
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

    panel = {
        **dict(donor_plan.evaluation_panel),
        "artifact_role": "rq2_development_feedback_source",
        "source_split": "development_feedback_source",
        "comparison_protocol": "rq2_feedback_source_v1",
        "source_population_sha256": formal_population_identity_sha256(population),
        "source_grid_sha256": canonical_sha256(
            [row["benchmark_spec"] for row in rows]
        ),
        "source_workload_count": len(rows),
        "source_generator_counts": dict(
            sorted(
                Counter(
                    str(row["benchmark_spec"]["generator"]) for row in rows
                ).items()
            )
        ),
        "retrieval_card_promotion_allowed": False,
        "efficacy_evidence_allowed": False,
        "evidence_tier": "development",
        "result_pooling_rule": "feedback_bank_source_only_never_efficacy",
    }
    return bind_campaign_plan(
        donor_plan.model_copy(
            update={
                "plan_id": "formal-rq2-development-feedback-source-v1",
                "status": "draft",
                "purpose": "development_pilot",
                "protocol_sha256": protocol_sha256,
                "workloads": workloads,
                "rq1_arms": ["structured_free_parent"],
                "seeds": list(provider_repetition_labels),
                "evaluation_panel": panel,
                "retrieval_corpus_path": None,
                "f2_placebo_bank_path": None,
                "f2_eligibility_rule": None,
                "artifact_bindings": None,
                "plan_sha256": None,
                "analysis_revision": "rq2_feedback_source_v1",
            }
        )
    )


__all__ = ["build_rq2_feedback_source_plan"]

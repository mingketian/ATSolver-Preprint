import json
from pathlib import Path

from agentic_solver.formal_protocol.schemas import FormalCampaignPlan
from agentic_solver.formal_protocol.population import (
    build_mathematical_screening_population_candidate,
)
from agentic_solver.cli.build_formal_screening_plan import build_screening_plan


def test_screening_plan_is_separate_and_contains_mandatory_case_classes() -> None:
    root = Path(__file__).resolve().parents[1]
    base = FormalCampaignPlan.model_validate(
        json.loads(
            (
                root
                / "configs/formal_protocol/final_native_study/"
                "unified_benchmark_450_140_30.template.candidate.json"
            ).read_text()
        )
    )
    plan = build_screening_plan(base)
    generators = [item.workload.case_specs[0].generator for item in plan.workloads]

    assert len(plan.workloads) == 12
    assert plan.evaluation_panel["panel_id"] == "mathematical_screening"
    assert generators.count("inconsistent_zero_row") == 4
    assert generators.count("compatible_singular_laplacian") == 3
    assert generators.count("compatible_singular_zero_rhs") == 2
    assert all(item.research_questions == ["RQ1"] for item in plan.workloads)


def test_screening_population_is_separate_hash_bound_and_complete() -> None:
    root = Path(__file__).resolve().parents[1]
    population = build_mathematical_screening_population_candidate(repo_root=root)

    assert population["status"] == "ready_for_review"
    assert population["case_count"] == 12
    assert population["split_counts"] == {"formal_evaluation": 12}
    assert population["split_leakage"] == []
    assert population["freeze_blockers"] == []
    assert population["candidate_sha256"]
    assert set(population["screening_design"]["generator_counts"]) >= {
        "inconsistent_zero_row",
        "compatible_singular_laplacian",
        "compatible_singular_zero_rhs",
        "shifted_graph_laplacian",
        "zero_diagonal_nonsingular",
    }

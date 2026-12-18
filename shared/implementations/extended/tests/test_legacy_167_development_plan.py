from pathlib import Path

from agentic_solver.cli.build_legacy_167_development_plan import build_plan
from agentic_solver.formal_protocol.campaign_plan import load_campaign_plan


ROOT = Path(__file__).resolve().parents[1]


def test_legacy_167_plan_contains_every_historical_case_and_preserved_agent_arms():
    plan = load_campaign_plan(
        ROOT
        / "configs/legacy_compatibility/"
        "v6_legacy_v2_unique_167_development_plan.candidate.json",
        require_frozen=False,
    )

    assert len(plan.workloads) == 167
    assert len({item.workload.workload_id for item in plan.workloads}) == 167
    assert plan.rq1_arms == [
        "one_shot",
        "fixed_gmres_no_pc",
        "independent_best_of_n",
        "state_only_sequential",
        "structured_free_parent",
    ]
    assert plan.evaluation_panel["historical_identity_match_verified"] is True
    assert plan.purpose == "development_pilot"
    assert "confirmatory" in plan.evaluation_panel["evidence_role"]


def test_legacy_167_plan_separates_proposal_and_execution_budgets():
    plan = build_plan(protocol_sha256="b" * 64, horizon=3)

    contracts = [item.workload.contract for item in plan.workloads]
    assert all(contract.proposal_budget == 3 for contract in contracts)
    assert all(contract.trusted_execution_budget == 3 for contract in contracts)
    assert all(contract.regime == "S" for contract in contracts)
    assert all(contract.rhs_count == 1 for contract in contracts)

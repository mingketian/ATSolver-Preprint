from __future__ import annotations

import copy
from pathlib import Path

import pytest

from agentic_solver.formal_protocol.campaign_plan import (
    bind_campaign_plan,
    load_campaign_plan,
)
from agentic_solver.formal_protocol.cost_estimator import estimate_campaign_cost
from agentic_solver.formal_protocol.plan_sealing import validate_plan_consistency
from agentic_solver.formal_protocol.protocol_artifacts import (
    build_plan_action_registry,
    build_plan_arm_assignments,
    build_provider_protocol,
    build_trusted_runtime_protocol,
)


ROOT = Path(__file__).resolve().parents[1]
RQ1_PLAN = ROOT / (
    "configs/formal_protocol/final_native_study/mechanisms/"
    "rq1_matched_feedback.candidate.json"
)
RQ2_PLAN = ROOT / (
    "configs/formal_protocol/final_native_study/mechanisms/"
    "rq2_fixed_parent_template.candidate.json"
)
RQ3_PLAN = ROOT / (
    "configs/formal_protocol/final_native_study/mechanisms/"
    "rq3_m_native_amortization.candidate.json"
)
RQ3_DEVELOPMENT_PLAN = ROOT / (
    "configs/formal_protocol/final_native_study/mechanisms/"
    "rq3_m_development_source.candidate.json"
)


def test_plan_bound_native_registry_uses_exact_teacher_driver_contracts() -> None:
    plan = load_campaign_plan(RQ3_PLAN, require_frozen=False)
    registry = build_plan_action_registry(plan)

    assert registry["execution_platform"] == "autopcg_native_v1"
    assert registry["backends"] == [
        "hypre_native_session",
        "superlu_serial_session",
    ]
    hypre = registry["backend_configuration_contracts"]["hypre_native_session"]
    superlu = registry["backend_configuration_contracts"]["superlu_serial_session"]
    assert hypre["non_spd_configuration"]["additional_parameters"] is False
    assert hypre["trusted_spd_configuration"]["additional_parameters"] is False
    assert hypre["native_rhs_block_size"] == {"minimum": 1, "maximum": 1}
    assert set(superlu["configuration"]["parameters"]) == {
        "column_ordering",
        "equilibration",
        "symmetric_mode",
        "diagonal_pivot_threshold",
    }
    lifecycle = registry["regime_lifecycle_contracts"]["M"]
    assert lifecycle["same_action_setup_reuse_only"] is True
    assert lifecycle["candidate_state_isolation"] is True
    assert lifecycle["verified_within_action_rhs_warm_start"] is True
    assert lifecycle["hypre_native_rhs_block_size"] == [1, 1]
    assert lifecycle["rhs_per_setup"] == [1, 32]
    assert registry["legacy_scipy_primary_assignment_forbidden"] is True


@pytest.mark.parametrize(
    ("path", "expected_groups"),
    [
        (
            RQ1_PLAN,
            {
                "rq1_horizon_matched": (4, 4, 4),
                "rq1_one_step_reference": (1, 1, 1),
            },
        ),
        (RQ2_PLAN, {"rq2_child_matched": (4, 1, 1), "rq2_shared_parent": (1, 1, 1)}),
        (
            RQ3_PLAN,
            {
                "rq3_m_horizon_matched": (4, 4, 4),
                "rq3_m_one_step_reference": (2, 1, 1),
                "rq3_m_accounting": (1, 1, 1),
            },
        ),
        (RQ3_DEVELOPMENT_PLAN, {"rq3_m_development_probe": (5, 1, 1)}),
    ],
)
def test_plan_bound_arm_assignments_have_exact_matched_budgets(
    path: Path,
    expected_groups: dict[str, tuple[int, int, int]],
) -> None:
    plan = load_campaign_plan(path, require_frozen=False)
    action = build_plan_action_registry(plan)
    runtime = build_trusted_runtime_protocol(plan)
    assignments = build_plan_arm_assignments(
        plan,
        action_authority_sha256=action["action_authority_sha256"],
        trusted_runtime_sha256=runtime["trusted_runtime_sha256"],
    )
    observed: dict[str, list[dict]] = {}
    for row in assignments["arms"]:
        observed.setdefault(row["matched_group"], []).append(row)
        assert row["action_authority_sha256"] == action["action_authority_sha256"]
        assert row["trusted_runtime_sha256"] == runtime["trusted_runtime_sha256"]
    assert set(observed) == set(expected_groups)
    for group, (count, proposal_budget, execution_budget) in expected_groups.items():
        rows = observed[group]
        assert len(rows) == count
        assert {row["proposal_budget"] for row in rows} == {proposal_budget}
        assert {row["trusted_execution_budget"] for row in rows} == {
            execution_budget
        }
    provider = build_provider_protocol(plan)
    for row in assignments["arms"]:
        if row["provider_backed"]:
            assert row["model_id"] == plan.provider.model_id
            assert row["provider_protocol_sha256"] == provider[
                "provider_protocol_sha256"
            ]
        else:
            assert row["model_id"] is None
            assert row["provider_protocol_sha256"] is None


def test_rq3_m_cost_bound_counts_all_matched_ordered_portfolio_slots() -> None:
    plan = load_campaign_plan(RQ3_PLAN, require_frozen=False)

    estimate = estimate_campaign_cost(plan)

    assert estimate["assigned_upper_bounds"]["logical_proposal_slots"] == 140 * 19
    assert estimate["assigned_upper_bounds"]["trusted_execution_opportunities"] == 140 * 19
    assert estimate["assigned_upper_bounds"]["provider_calls"] == 140 * 5


def test_primary_arm_definitions_are_nonoverlapping_and_exact() -> None:
    expected = {
        RQ1_PLAN: {
            "one_shot",
            "independent_best_of_n",
            "state_only_sequential",
            "scalar_feedback_sequential",
            "structured_free_parent_sequential",
        },
        RQ2_PLAN: {
            "fixed_parent_anchor",
            "fixed_parent_feedback_intervention",
        },
        RQ3_PLAN: {
            "package_default",
            "frozen_expert_break_even",
            "supervised_ranker",
            "model_based_search",
            "one_shot_lifecycle_aware",
            "atsolver",
            "rebuild_every_rhs",
        },
    }
    for path, controllers in expected.items():
        plan = load_campaign_plan(path, require_frozen=False)
        action = build_plan_action_registry(plan)
        runtime = build_trusted_runtime_protocol(plan)
        assignments = build_plan_arm_assignments(
            plan,
            action_authority_sha256=action["action_authority_sha256"],
            trusted_runtime_sha256=runtime["trusted_runtime_sha256"],
        )
        assert {row["controller"] for row in assignments["arms"]} == controllers
        assert not {
            "scipy_sparse_direct_default",
            "fixed_gmres_no_pc",
            "expert_rules",
        } & controllers


def test_native_plan_sealing_rejects_legacy_or_tampered_protocol_artifacts() -> None:
    plan = load_campaign_plan(RQ1_PLAN, require_frozen=False)
    artifacts = _consistency_artifacts(plan)
    assert validate_plan_consistency(plan=plan, artifacts=artifacts) == []

    legacy = copy.deepcopy(artifacts)
    legacy["action_registry"] = {
        "solvers": ["gmres"],
        "preconditioners": ["none"],
        "backends": ["scipy"],
    }
    assert "native_plan_requires_plan_bound_action_registry" in validate_plan_consistency(
        plan=plan, artifacts=legacy
    )

    extra = copy.deepcopy(artifacts)
    extra["arm_assignments"]["arms"].append(
        {**extra["arm_assignments"]["arms"][0], "arm_id": "unplanned_extra"}
    )
    assert "arm_assignments_not_exact_for_plan" in validate_plan_consistency(
        plan=plan, artifacts=extra
    )

    budget = copy.deepcopy(artifacts)
    budget["arm_assignments"]["arms"][0]["proposal_budget"] += 1
    assert "arm_assignment_semantics_mismatch" in validate_plan_consistency(
        plan=plan, artifacts=budget
    )

    provider = copy.deepcopy(artifacts)
    provider["arm_assignments"]["provider_protocol"]["provider"][
        "temperature"
    ] = 0.5
    assert "provider_protocol_mismatch" in validate_plan_consistency(
        plan=plan, artifacts=provider
    )

    runtime = copy.deepcopy(artifacts)
    runtime["lifecycle_protocol"]["trusted_runtime"]["stop_rule"] = "tampered"
    assert "trusted_runtime_protocol_mismatch" in validate_plan_consistency(
        plan=plan, artifacts=runtime
    )


def test_contract_grid_completeness_requires_explicit_expansion() -> None:
    source = load_campaign_plan(RQ1_PLAN, require_frozen=False)
    workload_id = source.workloads[0].workload.workload_id
    panel = {
        **source.evaluation_panel,
        "contract_sensitivity_workload_ids": [workload_id],
    }
    plan = bind_campaign_plan(
        source.model_copy(
            update={"evaluation_panel": panel, "plan_sha256": None}
        )
    )
    artifacts = _consistency_artifacts(plan)
    contract = plan.workloads[0].workload.contract
    artifacts["contract_grid"]["recommended_resource_conditions"] = [
        {
            "peak_memory_bytes": int(contract.peak_memory_bytes or 0),
            "per_action_timeout_sec": float(contract.per_action_timeout_sec or 0.0),
        },
        {
            "peak_memory_bytes": int(contract.peak_memory_bytes or 0),
            "per_action_timeout_sec": float(contract.per_action_timeout_sec or 0.0) + 1.0,
        },
    ]

    assert not any(
        item.startswith("contract_grid_incomplete:")
        for item in validate_plan_consistency(plan=plan, artifacts=artifacts)
    )

    expanded = bind_campaign_plan(
        plan.model_copy(
            update={
                "evaluation_panel": {
                    **plan.evaluation_panel,
                    "contract_grid_expanded": True,
                },
                "plan_sha256": None,
            }
        )
    )
    expanded_artifacts = _consistency_artifacts(expanded)
    expanded_artifacts["contract_grid"]["recommended_resource_conditions"] = list(
        artifacts["contract_grid"]["recommended_resource_conditions"]
    )
    assert f"contract_grid_incomplete:{workload_id}" in validate_plan_consistency(
        plan=expanded, artifacts=expanded_artifacts
    )


def _consistency_artifacts(plan) -> dict:
    action = build_plan_action_registry(plan)
    runtime = build_trusted_runtime_protocol(plan)
    assignments = build_plan_arm_assignments(
        plan,
        action_authority_sha256=action["action_authority_sha256"],
        trusted_runtime_sha256=runtime["trusted_runtime_sha256"],
    )
    provenances = {
        provenance
        for item in plan.workloads
        for provenance in item.workload.provenance_sha256s
    }
    contracts = [item.workload.contract for item in plan.workloads]
    artifacts = {
        "population_manifest": {
            "rows": [
                {
                    "benchmark_spec_sha256": provenance,
                    "split": "formal_evaluation",
                }
                for provenance in sorted(provenances)
            ]
        },
        "contract_grid": {
            "contracts": [
                {
                    "regime": regime,
                    "system_counts": sorted(
                        {c.system_count for c in contracts if c.regime == regime}
                    ),
                    "rhs_counts": sorted(
                        {c.rhs_count for c in contracts if c.regime == regime}
                    ),
                }
                for regime in sorted({c.regime for c in contracts})
            ],
            "target_tolerances": sorted({c.target_tolerance for c in contracts}),
            "coverage_thresholds": sorted({c.coverage_threshold for c in contracts}),
            "proposal_budgets": sorted({c.proposal_budget for c in contracts}),
            "trusted_execution_budgets": sorted(
                {c.trusted_execution_budget for c in contracts}
            ),
        },
        "action_registry": action,
        "arm_assignments": assignments,
        "lifecycle_protocol": {"trusted_runtime": runtime},
        "verifier_protocol": {
            "tolerance_multiplier": 1.0,
            "original_system_validation": True,
        },
    }
    approval_source = "d" * 64
    governance = {"approval_record_candidate_sha256": approval_source}
    for artifact in artifacts.values():
        artifact["governance"] = governance
    cost_source = "c" * 64
    artifacts["cost_upper_bound"] = {
        "plan_sha256": plan.plan_sha256,
        "protocol_sha256": plan.protocol_sha256,
        "assigned_upper_bounds": estimate_campaign_cost(plan)["assigned_upper_bounds"],
        "provider_cost_upper_bound_usd": 0.0,
        "source_candidate_sha256": cost_source,
        "governance": governance,
    }
    artifacts["approval_record"] = {
        "decision": "approved",
        "approved_plan_sha256": plan.plan_sha256,
        "approved_protocol_sha256": plan.protocol_sha256,
        "approved_cost_candidate_sha256": cost_source,
        "source_candidate_sha256": approval_source,
        "governance": governance,
    }
    return artifacts

from __future__ import annotations

from types import SimpleNamespace

import pytest

from agentic_solver.benchmark.cases import list_smoke_suite

from agentic_solver.formal_protocol.cost_model import summarize_formal_costs
from agentic_solver.formal_protocol.aggregate import (
    _selected_executions,
    _state_invalidation_count,
    _time_indexed_acceptance,
)
from agentic_solver.formal_protocol.diagnosis import diagnose_public_feedback
from agentic_solver.formal_protocol.proposer import ScriptedFormalProposer
from agentic_solver.formal_protocol.public_card_audit import (
    build_public_card_disclosure_manifest,
)
from agentic_solver.formal_protocol.schemas import (
    ExecutionCharge,
    FormalRunRecord,
    PhysicalCostLedger,
    WorkloadContract,
    FormalWorkload,
)
from agentic_solver.formal_protocol.unified_runtime import run_formal_workload


def _contract(**updates) -> WorkloadContract:
    payload = {
        "contract_id": "unit-s",
        "regime": "S",
        "system_count": 1,
        "rhs_count": 1,
        "target_tolerance": 1e-8,
        "coverage_threshold": 1.0,
        "admissible_solvers": ["cg", "gmres"],
        "admissible_preconditioners": ["none", "jacobi", "ilu"],
        "available_backends": ["scipy"],
        "proposal_budget": 4,
        "trusted_execution_budget": 4,
    }
    payload.update(updates)
    return WorkloadContract.model_validate(payload)


def test_diagnosis_exposes_revision_axes_without_prescribing_hidden_action() -> None:
    diagnosed = diagnose_public_feedback(
        {
            "accepted": False,
            "failure_label": "stagnation",
            "setup_time_sec": 0.01,
            "solve_time_sec": 0.5,
        },
        contract=_contract(),
    )
    assert diagnosed["diagnosis_category"] == "convergence_or_time_failure"
    assert (
        diagnosed["revision_priority_1"]
        == "compare_global_pair_change_with_restart_maxiter_or_scaling_repair"
    )
    assert "gmres" not in diagnosed["revision_priority_1"]
    assert diagnosed["stop_recommended"] is False


@pytest.mark.parametrize(
    ("failure_label", "category", "stop_recommended"),
    [
        ("action_worker_exception", "execution_runtime_failure", False),
        ("action_worker_exit_nonzero", "execution_runtime_failure", False),
        ("action_worker_startup_timeout", "worker_infrastructure_failure", True),
        (
            "incremental_numerical_rss_measurement_unavailable",
            "resource_observability_failure",
            True,
        ),
        ("workload_retained_rss_contract_exceeded", "memory_pressure", False),
    ],
)
def test_diagnosis_preserves_worker_and_resource_failure_semantics(
    failure_label: str,
    category: str,
    stop_recommended: bool,
) -> None:
    diagnosed = diagnose_public_feedback(
        {"accepted": False, "failure_label": failure_label},
        contract=_contract(),
    )

    assert diagnosed["diagnosis_category"] == category
    assert diagnosed["stop_recommended"] is stop_recommended


def test_coverage_diagnosis_keeps_partial_sequence_repairable() -> None:
    batch = diagnose_public_feedback(
        {
            "accepted": False,
            "failure_label": "coverage_shortfall",
            "coverage_scope": "current_action_members",
        },
        contract=_contract(),
    )
    sequence = diagnose_public_feedback(
        {
            "accepted": False,
            "failure_label": "coverage_shortfall",
            "coverage_scope": "complete_q_sequence",
        },
        contract=_contract(),
    )

    assert batch["diagnosis_category"] == "member_coverage_shortfall"
    assert batch["stop_recommended"] is False
    assert sequence["diagnosis_category"] == "sequence_coverage_shortfall"
    assert sequence["stop_recommended"] is False


def test_stagnating_residual_history_prioritizes_algorithmic_revision() -> None:
    diagnosed = diagnose_public_feedback(
        {
            "accepted": False,
            "failure_label": "stagnation",
            "convergence_pattern": "stagnating",
            "setup_time_sec": 0.01,
            "solve_time_sec": 0.5,
        },
        contract=_contract(),
    )
    assert diagnosed["diagnosis_category"] == "convergence_or_time_failure"
    assert (
        diagnosed["revision_priority_1"]
        == "compare_an_untried_pair_with_evidence_supported_scaling_or_parameter_repair"
    )


@pytest.mark.parametrize(
    ("failure_label", "expected_fragment"),
    [
        ("preconditioner_setup_failure", "untried_legal_pair"),
        ("true_residual_rejection", "untried_pair"),
        ("solver_exception", "untried_legal_solver_preconditioner_pair"),
    ],
)
def test_failed_actions_expose_global_pair_revision_without_prescribing_an_action(
    failure_label: str,
    expected_fragment: str,
) -> None:
    diagnosed = diagnose_public_feedback(
        {"accepted": False, "failure_label": failure_label},
        contract=_contract(),
    )

    assert expected_fragment in diagnosed["revision_priority_1"]
    assert "direct" not in diagnosed["revision_priority_1"]
    assert diagnosed["stop_recommended"] is False


def test_accepted_cost_diagnosis_identifies_setup_dominated_tuning() -> None:
    diagnosed = diagnose_public_feedback(
        {
            "accepted": True,
            "failure_label": "none",
            "preprocess_time_sec": 0.01,
            "setup_time_sec": 0.8,
            "solve_time_sec": 0.1,
            "verify_time_sec": 0.01,
        },
        contract=_contract(),
    )
    assert diagnosed["diagnosis_category"] == "contract_satisfied"
    assert diagnosed["revision_priority_1"] == "reduce_setup_cost_or_reuse_valid_setup"


def test_cost_summary_separates_search_from_selected_future_deployment() -> None:
    selected = "b" * 64
    run = FormalRunRecord(
        run_id="run",
        protocol_sha256="a" * 64,
        workload_id="private",
        contract_id="contract",
        arm_id="structured",
        executions=[
            ExecutionCharge(
                execution_index=0,
                action_sha256="a" * 64,
                source_proposal_index=0,
                preprocess_time_sec=0.1,
                setup_time_sec=0.2,
                solve_time_sec=0.3,
                verify_time_sec=0.4,
                accepted=False,
            ),
            ExecutionCharge(
                execution_index=1,
                action_sha256=selected,
                source_proposal_index=1,
                preprocess_time_sec=0.01,
                setup_time_sec=0.02,
                solve_time_sec=0.03,
                verify_time_sec=0.04,
                accepted=True,
            ),
        ],
        physical_cost=PhysicalCostLedger(trusted_execution_wall_time_sec=1.5),
        terminal_outcome="accepted",
    )
    summary = summarize_formal_costs(
        run=run,
        accepted_action_sha256=selected,
        deployment_repetitions=10,
    )
    assert summary.selected_incumbent_numerical_cost_sec == pytest.approx(0.1)
    assert summary.charged_search_numerical_cost_sec == pytest.approx(1.1)
    assert summary.charged_search_execution_wall_sec == pytest.approx(1.5)
    assert summary.projected_adaptation_plus_future_deployment_cost_sec == pytest.approx(2.1)
    assert summary.projected_amortized_cost_per_future_deployment_sec == pytest.approx(0.21)


def test_selected_execution_resolution_never_substitutes_candidate_set_oracle() -> None:
    executions = [
        ExecutionCharge(
            execution_index=index,
            action_sha256=action_hash,
            source_proposal_index=index,
            solve_time_sec=solve_time,
            accepted=True,
        )
        for index, (action_hash, solve_time) in enumerate(
            [("fast", 0.01), ("selected", 0.2), ("selected", 0.3)]
        )
    ]
    single = SimpleNamespace(
        accepted_action_sha256="selected", accepted_action_sha256s=[]
    )
    sequence = SimpleNamespace(
        accepted_action_sha256="selected",
        accepted_action_sha256s=["selected", "selected"],
    )
    assert [item.execution_index for item in _selected_executions(single, executions)] == [1]
    assert [item.execution_index for item in _selected_executions(sequence, executions)] == [1, 2]


def test_q_state_invalidation_counts_only_matrix_transitions_per_rhs() -> None:
    events = [
        SimpleNamespace(member_index=0, matrix_fingerprint_sha256="a", accepted=True, committed_to_sequence=True),
        SimpleNamespace(member_index=1, matrix_fingerprint_sha256="b", accepted=True, committed_to_sequence=True),
        SimpleNamespace(member_index=2, matrix_fingerprint_sha256="a", accepted=True, committed_to_sequence=True),
        SimpleNamespace(member_index=3, matrix_fingerprint_sha256="c", accepted=True, committed_to_sequence=True),
        SimpleNamespace(member_index=4, matrix_fingerprint_sha256="d", accepted=True, committed_to_sequence=True),
        SimpleNamespace(member_index=5, matrix_fingerprint_sha256="c", accepted=True, committed_to_sequence=True),
    ]
    assert _state_invalidation_count(events, rhs_count=2, regime="Q") == 2
    assert _state_invalidation_count(events, rhs_count=2, regime="M") == 0
    assert _time_indexed_acceptance(
        events, rhs_count=2, system_count=3, regime="Q"
    ) == [True, True, True]

    failed_trial = SimpleNamespace(
        member_index=4,
        matrix_fingerprint_sha256="z",
        accepted=True,
        committed_to_sequence=False,
    )
    assert _time_indexed_acceptance(
        [*events[:4], failed_trial], rhs_count=2, system_count=3, regime="Q"
    ) == [True, True, False]


def test_incomplete_native_breakdown_never_becomes_zero_cost() -> None:
    run = FormalRunRecord(
        run_id="run",
        protocol_sha256="a" * 64,
        workload_id="private",
        contract_id="contract",
        arm_id="structured",
        executions=[
            ExecutionCharge(
                execution_index=0,
                action_sha256="a" * 64,
                source_proposal_index=0,
                preprocess_time_sec=None,
                setup_time_sec=None,
                solve_time_sec=None,
                verify_time_sec=None,
                action_worker_wall_time_sec=0.5,
                accepted=False,
                failure_label="native_action_crash",
            )
        ],
        physical_cost=PhysicalCostLedger(trusted_execution_wall_time_sec=0.5),
        terminal_outcome="execution_failed",
    )
    summary = summarize_formal_costs(
        run=run,
        accepted_action_sha256=None,
        deployment_repetitions=1,
    )
    assert summary.charged_search_numerical_cost_sec is None
    assert summary.charged_search_execution_wall_sec == pytest.approx(0.5)
    assert summary.numerical_breakdown_complete is False


def test_policy_gate_reason_is_diagnosed_before_any_execution() -> None:
    proposal = (
        '{"kind":"action","action":{"solver":"direct","preconditioner":"none",'
        '"backend":"scipy","scaling":"none","restart":null,"maxiter":1000,'
        '"tolerance_hint":null,"preconditioner_options":{}},'
        '"lifecycle":{"initial_guess":"zero","setup_operation":"build"}}'
    )
    result = run_formal_workload(
        run_id="illegal-diagnosis",
        protocol_sha256="a" * 64,
        arm_id="structured",
        workload=FormalWorkload(
            workload_id="private-illegal",
            contract=_contract(
                allow_direct=False,
                admissible_solvers=["cg", "gmres", "direct"],
                proposal_budget=1,
                trusted_execution_budget=1,
            ),
            case_specs=[list_smoke_suite()[0]],
            rhs_seeds=[0],
        ),
        proposer=ScriptedFormalProposer(responses=[proposal]),
        epsilon_b=1e-15,
    )
    assert result.run.executions == []
    assert result.terminal_feedback["diagnosis_category"] == "policy_incompatibility"
    assert result.terminal_feedback["policy_violation"] == "direct_disallowed"


def test_trusted_execution_preserves_backend_true_residual_history() -> None:
    proposal = (
        '{"kind":"action","action":{"solver":"gmres","preconditioner":"none",'
        '"backend":"scipy","scaling":"none","restart":20,"maxiter":200,'
        '"tolerance_hint":null,"preconditioner_options":{}},'
        '"lifecycle":{"initial_guess":"zero","setup_operation":"build"}}'
    )
    result = run_formal_workload(
        run_id="residual-history",
        protocol_sha256="a" * 64,
        arm_id="structured",
        workload=FormalWorkload(
            workload_id="private-residual-history",
            contract=_contract(proposal_budget=1, trusted_execution_budget=1),
            case_specs=[list_smoke_suite()[0]],
            rhs_seeds=[0],
        ),
        proposer=ScriptedFormalProposer(responses=[proposal]),
        epsilon_b=1e-15,
    )
    assert len(result.run.executions) == 1
    execution = result.run.executions[0]
    assert execution.iteration_count is not None
    assert execution.member_residual_histories
    assert all(value >= 0.0 for value in execution.member_residual_histories[0])
    assert result.terminal_feedback["residual_history_length"] >= 1


def test_every_public_card_field_has_a_disclosure_classification() -> None:
    payload = build_public_card_disclosure_manifest()
    assert payload["status"] == "pass"
    assert payload["public_card_field_count"] == payload["classified_field_count"]

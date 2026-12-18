from __future__ import annotations

import json

import agentic_solver.formal_protocol.unified_runtime as unified_runtime
import pytest
from agentic_solver.benchmark.cases import BenchmarkCaseSpec
from agentic_solver.formal_protocol.aggregate import _seeded_search_run_metrics
from agentic_solver.formal_protocol.expert_prior import compile_expert_prior
from agentic_solver.formal_protocol.proposer import ScriptedFormalProposer
from agentic_solver.formal_protocol.postflight import _run_violations
from agentic_solver.formal_protocol.registry import joint_search_budget_class
from agentic_solver.formal_protocol.schemas import (
    FormalWorkload,
    SeededRepairProtocol,
    WorkloadContract,
)
from agentic_solver.formal_protocol.seeded_repair import select_seed_frontier
from agentic_solver.formal_protocol.sequential_policy import default_sequential_protocol
from agentic_solver.formal_protocol.unified_runtime import run_formal_workload


def _action(*, solver: str, maxiter: int = 500) -> str:
    return json.dumps(
        {
            "kind": "action",
            "action": {
                "solver": solver,
                "preconditioner": "none",
                "backend": "scipy",
                "scaling": "none",
                "restart": 20 if solver in {"gmres", "fgmres", "lgmres"} else None,
                "maxiter": maxiter,
                "tolerance_hint": 1e-8,
                "preconditioner_options": {},
            },
            "lifecycle": {"initial_guess": "zero", "setup_operation": "build"},
        },
        sort_keys=True,
    )


def _case(case_id: str) -> BenchmarkCaseSpec:
    return BenchmarkCaseSpec(case_id=case_id, generator="poisson_2d", params={"n": 4})


def _s_workload(*, proposal_budget: int) -> FormalWorkload:
    return FormalWorkload(
        workload_id="seeded-s",
        contract=WorkloadContract(
            contract_id="seeded-s-contract",
            regime="S",
            system_count=1,
            rhs_count=1,
            target_tolerance=1e-8,
            coverage_threshold=1.0,
            admissible_solvers=["cg", "gmres"],
            admissible_preconditioners=["none"],
            available_backends=["scipy"],
            proposal_budget=proposal_budget,
            trusted_execution_budget=proposal_budget,
        ),
        case_specs=[_case("seeded-s-case")],
        rhs_seeds=[0],
    )


def _q_workload(*, proposal_budget: int) -> FormalWorkload:
    return FormalWorkload(
        workload_id="seeded-q",
        contract=WorkloadContract(
            contract_id="seeded-q-contract",
            regime="Q",
            system_count=2,
            rhs_count=1,
            target_tolerance=1e-8,
            coverage_threshold=1.0,
            admissible_solvers=["cg", "gmres"],
            admissible_preconditioners=["none"],
            available_backends=["scipy"],
            proposal_budget=proposal_budget,
            trusted_execution_budget=proposal_budget,
        ),
        case_specs=[_case("seeded-q-case-0"), _case("seeded-q-case-1")],
        rhs_seeds=[0],
    )


def test_independent_stop_is_charged_abstention_not_global_termination() -> None:
    result = run_formal_workload(
        run_id="independent-stop",
        protocol_sha256="a" * 64,
        arm_id="independent_best_of_n",
        workload=_s_workload(proposal_budget=2),
        proposer=ScriptedFormalProposer(responses=['{"kind":"stop"}', _action(solver="cg")]),
        epsilon_b=1e-15,
        history_visibility="none",
        stop_on_first_accepted=False,
        freeze_public_budget_state=True,
        independent_candidate_width=2,
        stop_policy="independent_abstention",
    )

    assert result.satisfied
    assert len(result.run.proposals) == 2
    assert result.run.proposals[0].terminal_outcome == "stop"
    assert len(result.run.executions) == 1


def test_joint_search_budget_classes_distinguish_call_schedules() -> None:
    assert joint_search_budget_class("joint_one_shot") == (
        "joint_one_step_per_unit_reference"
    )
    assert joint_search_budget_class("joint_independent_best_of_n") == (
        "joint_independent_best_of_n_search"
    )
    assert joint_search_budget_class("joint_structured") == "joint_sequential_search"
    assert joint_search_budget_class("joint_seeded_atsolver") == (
        "joint_seeded_sequential_search"
    )


def test_original_atsolver_rejects_unsupported_stop_and_uses_next_slot() -> None:
    result = run_formal_workload(
        run_id="unsupported-stop",
        protocol_sha256="b" * 64,
        arm_id="structured_free_parent",
        workload=_s_workload(proposal_budget=2),
        proposer=ScriptedFormalProposer(responses=['{"kind":"stop"}', _action(solver="cg")]),
        epsilon_b=1e-15,
        history_visibility="structured",
        stop_on_first_accepted=False,
        stop_policy="trusted_admissibility",
    )

    assert result.satisfied
    assert len(result.run.proposals) == 2
    assert result.public_cards[1].public_history[0]["feedback"]["failure_label"] == (
        "unsupported_stop"
    )


def test_q_rejects_stop_after_partial_sequence_coverage_when_budget_remains() -> None:
    result = run_formal_workload(
        run_id="q-partial-coverage-stop",
        protocol_sha256="b" * 64,
        arm_id="joint_structured",
        workload=_q_workload(proposal_budget=3),
        proposer=ScriptedFormalProposer(
            responses=[
                _action(solver="cg"),
                '{"kind":"stop"}',
                _action(solver="gmres"),
            ]
        ),
        epsilon_b=1e-15,
        history_visibility="structured",
        stop_on_first_accepted=True,
        stop_policy="trusted_admissibility",
    )

    assert result.satisfied
    assert len(result.run.proposals) == 3
    assert len(result.run.executions) == 2
    assert result.public_cards[1].sequence_position == 1
    assert result.public_cards[2].public_history[-1]["feedback"]["failure_label"] == (
        "unsupported_stop"
    )


def test_seeded_atsolver_uses_independent_roots_then_shared_continuation() -> None:
    protocol = SeededRepairProtocol(
        initial_width=2,
        frontier_width=1,
        repairs_per_branch=1,
    )
    result = run_formal_workload(
        run_id="seeded-s-run",
        protocol_sha256="c" * 64,
        arm_id="best_of_n_seeded_atsolver",
        workload=_s_workload(proposal_budget=3),
        proposer=ScriptedFormalProposer(
            responses=[
                '{"kind":"stop"}',
                _action(solver="cg", maxiter=200),
                _action(solver="gmres", maxiter=300),
            ]
        ),
        epsilon_b=1e-15,
        history_visibility="structured",
        stop_on_first_accepted=False,
        seeded_repair_protocol=protocol,
        sequential_atsolver_protocol=default_sequential_protocol(),
        stop_policy="trusted_admissibility",
    )

    assert result.satisfied
    assert len(result.run.proposals) == 3
    assert [card.search_protocol_state["phase"] for card in result.public_cards] == [
        "independent_seed",
        "independent_seed",
        "seeded_continuation",
    ]
    assert result.public_cards[0].public_history == []
    assert result.public_cards[1].public_history == []
    assert len(result.public_cards[2].public_history) == 2
    assert result.public_cards[2].public_history[0]["search_phase"] == "independent_seed"
    assert result.public_cards[2].search_protocol_state[
        "sequential_controller_phase"
    ] == "sequential_cost_refinement"
    assert result.public_cards[2].search_protocol_state[
        "all_trusted_current_unit_history_visible"
    ]
    assert [item.search_phase for item in result.run.proposals] == [
        "independent_seed",
        "independent_seed",
        "seeded_continuation",
    ]
    assert result.run.proposals[2].search_branch_rank is None
    assert result.run.proposals[2].search_depth == 1
    metrics = _seeded_search_run_metrics(
        result=result,
        contract=_s_workload(proposal_budget=3).contract,
        proposals=result.run.proposals,
        executions=result.run.executions,
    )
    assert metrics["seed_proposal_count"] == 2
    assert metrics["repair_proposal_count"] == 1
    assert metrics["seeded_search_protocol_present"]


def test_q_independent_best_of_n_defers_commit_for_each_position() -> None:
    result = run_formal_workload(
        run_id="q-independent",
        protocol_sha256="d" * 64,
        arm_id="joint_independent_best_of_n",
        workload=_q_workload(proposal_budget=4),
        proposer=ScriptedFormalProposer(
            responses=[
                _action(solver="cg", maxiter=200),
                _action(solver="gmres", maxiter=300),
                _action(solver="cg", maxiter=400),
                _action(solver="gmres", maxiter=500),
            ]
        ),
        epsilon_b=1e-15,
        history_visibility="none",
        stop_on_first_accepted=False,
        freeze_public_budget_state=True,
        independent_candidate_width=2,
        stop_policy="independent_abstention",
    )

    assert result.satisfied
    assert len(result.run.proposals) == 4
    assert len(result.run.executions) == 4
    assert len(result.accepted_action_sha256s) == 2
    assert [card.sequence_position for card in result.public_cards] == [0, 0, 1, 1]
    assert all(card.public_history == [] for card in result.public_cards)


def test_q_seeded_repair_resets_current_unit_state_after_trusted_position_commit() -> None:
    protocol = SeededRepairProtocol(initial_width=2, frontier_width=1, repairs_per_branch=1)
    result = run_formal_workload(
        run_id="q-seeded",
        protocol_sha256="e" * 64,
        arm_id="joint_seeded_atsolver",
        workload=_q_workload(proposal_budget=6),
        proposer=ScriptedFormalProposer(
            responses=[
                _action(solver="cg", maxiter=200),
                _action(solver="gmres", maxiter=300),
                _action(solver="cg", maxiter=400),
                _action(solver="cg", maxiter=200),
                _action(solver="gmres", maxiter=300),
                _action(solver="cg", maxiter=400),
            ]
        ),
        epsilon_b=1e-15,
        history_visibility="structured",
        stop_on_first_accepted=False,
        seeded_repair_protocol=protocol,
        sequential_atsolver_protocol=default_sequential_protocol(),
        stop_policy="trusted_admissibility",
    )

    assert result.satisfied
    assert len(result.run.proposals) == 6
    assert len(result.run.executions) == 6
    assert len(result.accepted_action_sha256s) == 2
    assert [card.sequence_position for card in result.public_cards] == [0, 0, 0, 1, 1, 1]
    assert result.public_cards[3].public_history == []
    assert {
        row["sequence_position"] for row in result.public_cards[5].public_history
    } == {1}
    assert result.public_cards[2].search_protocol_state[
        "sequential_controller_phase"
    ] == "sequential_position_cost_refinement"
    assert [item.sequence_position for item in result.run.proposals] == [0, 0, 0, 1, 1, 1]
    metrics = _seeded_search_run_metrics(
        result=result,
        contract=_q_workload(proposal_budget=6).contract,
        proposals=result.run.proposals,
        executions=result.run.executions,
    )
    assert metrics["seed_contract_satisfied"]
    assert metrics["seed_unit_coverage_fraction"] == 1.0


def test_q_seeded_repair_commits_verified_seeds_at_terminal_boundary(monkeypatch) -> None:
    protocol = SeededRepairProtocol(initial_width=2, frontier_width=1, repairs_per_branch=1)

    def deadline_after_second_position_seeds(_started, _contract, ledger) -> bool:
        return len(ledger.proposals) >= 5

    monkeypatch.setattr(
        unified_runtime,
        "_workload_deadline_exceeded",
        deadline_after_second_position_seeds,
    )
    result = run_formal_workload(
        run_id="q-seeded-terminal-commit",
        protocol_sha256="f" * 64,
        arm_id="joint_seeded_atsolver",
        workload=_q_workload(proposal_budget=6),
        proposer=ScriptedFormalProposer(
            responses=[
                _action(solver="cg", maxiter=200),
                _action(solver="gmres", maxiter=300),
                _action(solver="cg", maxiter=400),
                _action(solver="cg", maxiter=200),
                _action(solver="gmres", maxiter=300),
                _action(solver="cg", maxiter=400),
            ]
        ),
        epsilon_b=1e-15,
        history_visibility="structured",
        stop_on_first_accepted=False,
        seeded_repair_protocol=protocol,
        sequential_atsolver_protocol=default_sequential_protocol(),
        stop_policy="trusted_admissibility",
    )

    assert result.satisfied
    assert result.run.terminal_outcome == "accepted"
    assert len(result.run.proposals) == 5
    assert len(result.run.executions) == 5
    assert len(result.accepted_action_sha256s) == 2
    assert [item.sequence_position for item in result.run.proposals] == [0, 0, 0, 1, 1]
    committed = [event for event in result.lifecycle_events if event.committed_to_sequence]
    assert len(committed) == 2
    assert _run_violations(
        result=result,
        contract=_q_workload(proposal_budget=6).contract,
        proposal_budget=6,
        execution_budget=6,
        prefix="q-seeded-terminal-commit",
    ) == []
    dangling = result.model_copy(update={"lifecycle_events": result.lifecycle_events[:-1]})
    assert "q-seeded-terminal-commit:dangling_member_lifecycle_events" in _run_violations(
        result=dangling,
        contract=_q_workload(proposal_budget=6).contract,
        proposal_budget=6,
        execution_budget=6,
        prefix="q-seeded-terminal-commit",
    )


def test_seeded_atsolver_requires_shared_sequential_controller() -> None:
    protocol = SeededRepairProtocol(initial_width=2, frontier_width=1, repairs_per_branch=1)
    with pytest.raises(ValueError, match="shared sequential controller"):
        run_formal_workload(
            run_id="seeded-without-controller",
            protocol_sha256="1" * 64,
            arm_id="best_of_n_seeded_atsolver",
            workload=_s_workload(proposal_budget=3),
            proposer=ScriptedFormalProposer(responses=[_action(solver="cg")] * 3),
            epsilon_b=1e-15,
            history_visibility="structured",
            stop_on_first_accepted=False,
            seeded_repair_protocol=protocol,
            stop_policy="trusted_admissibility",
        )


def test_first_continuation_uses_ranked_seed_evidence_not_last_seed_order() -> None:
    protocol = SeededRepairProtocol(initial_width=2, frontier_width=1, repairs_per_branch=1)
    result = run_formal_workload(
        run_id="seeded-ranked-handoff",
        protocol_sha256="3" * 64,
        arm_id="best_of_n_seeded_atsolver",
        workload=_s_workload(proposal_budget=3),
        proposer=ScriptedFormalProposer(
            responses=['{"kind":"stop"}', "not-json", _action(solver="cg")]
        ),
        epsilon_b=1e-15,
        history_visibility="structured",
        stop_on_first_accepted=False,
        seeded_repair_protocol=protocol,
        sequential_atsolver_protocol=default_sequential_protocol(),
        stop_policy="trusted_admissibility",
    )

    assert result.satisfied
    continuation = result.public_cards[2]
    assert len(continuation.public_history) == 2
    assert continuation.active_policy_agent == "fixing"
    assert continuation.agent_handoff_state["diagnosis_category"] == (
        "independent_candidate_abstention"
    )
    assert continuation.search_protocol_state["selected_frontier"][0][
        "anchor_proposal_index"
    ] == 0


def test_legacy_branch_local_seeded_schedule_is_audit_only() -> None:
    protocol = SeededRepairProtocol(
        initial_width=2,
        frontier_width=1,
        repairs_per_branch=1,
        scheduling_rule="depth_major_round_robin_v1",
    )
    with pytest.raises(ValueError, match="superseded and audit-only"):
        run_formal_workload(
            run_id="legacy-seeded-schedule",
            protocol_sha256="2" * 64,
            arm_id="best_of_n_seeded_atsolver",
            workload=_s_workload(proposal_budget=3),
            proposer=ScriptedFormalProposer(responses=[_action(solver="cg")] * 3),
            epsilon_b=1e-15,
            history_visibility="structured",
            stop_on_first_accepted=False,
            seeded_repair_protocol=protocol,
            sequential_atsolver_protocol=default_sequential_protocol(),
            stop_policy="trusted_admissibility",
        )


def test_seed_frontier_prefers_verified_feasibility_and_distinct_pairs() -> None:
    protocol = SeededRepairProtocol(initial_width=3, frontier_width=2, repairs_per_branch=1)
    rows = [
        {
            "proposal_index": 0,
            "action": {"solver": "gmres", "preconditioner": "none"},
            "feedback": {
                "accepted": True,
                "preprocess_time_sec": 0.0,
                "setup_time_sec": 0.0,
                "solve_time_sec": 2.0,
                "verify_time_sec": 0.0,
            },
        },
        {
            "proposal_index": 1,
            "action": {"solver": "gmres", "preconditioner": "none"},
            "feedback": {
                "accepted": True,
                "preprocess_time_sec": 0.0,
                "setup_time_sec": 0.0,
                "solve_time_sec": 1.0,
                "verify_time_sec": 0.0,
            },
        },
        {
            "proposal_index": 2,
            "action": {"solver": "cg", "preconditioner": "none"},
            "feedback": {"accepted": False, "residual_ratio_to_target": 1.1},
        },
    ]

    selected = select_seed_frontier(rows, protocol=protocol)

    assert [row["proposal_index"] for row in selected] == [1, 2]


def test_seed_frontier_uses_native_solver_preconditioner_diversity() -> None:
    protocol = SeededRepairProtocol(initial_width=3, frontier_width=2, repairs_per_branch=1)
    rows = [
        {
            "proposal_index": 0,
            "action": {
                "execution_platform": "autopcg_native_v1",
                "backend": "hypre_native_session",
                "configuration": {
                    "solver": {"method": "gmres", "max_iter": 100},
                    "preconditioner": {"family": "amg", "amg": {}},
                },
            },
            "feedback": {
                "accepted": True,
                "preprocess_time_sec": 0.0,
                "setup_time_sec": 0.0,
                "solve_time_sec": 2.0,
                "verify_time_sec": 0.0,
            },
        },
        {
            "proposal_index": 1,
            "action": {
                "execution_platform": "autopcg_native_v1",
                "backend": "hypre_native_session",
                "configuration": {
                    "solver": {"method": "gmres", "max_iter": 200},
                    "preconditioner": {"family": "amg", "amg": {}},
                },
            },
            "feedback": {
                "accepted": True,
                "preprocess_time_sec": 0.0,
                "setup_time_sec": 0.0,
                "solve_time_sec": 1.0,
                "verify_time_sec": 0.0,
            },
        },
        {
            "proposal_index": 2,
            "action": {
                "execution_platform": "autopcg_native_v1",
                "backend": "superlu_serial_session",
                "configuration": {},
            },
            "feedback": {"accepted": False, "residual_ratio_to_target": 1.1},
        },
    ]

    selected = select_seed_frontier(rows, protocol=protocol)

    assert [row["proposal_index"] for row in selected] == [1, 2]


def test_teacher_prior_filters_backend_controls_that_are_not_in_action_schema() -> None:
    prompt = compile_expert_prior(
        {
            "solver_preconditioner_pairs": [["cg", "none"], ["gmres", "ilu"]],
            "preconditioner_options": {"ilu": {"permc_spec": ["COLAMD"]}},
        }
    )

    assert "PCG requires" in prompt
    assert "COLAMD" in prompt
    assert "not legal action fields" in prompt
    assert "max_steps" not in prompt

from __future__ import annotations

import json

from agentic_solver.benchmark.cases import BenchmarkCaseSpec
from agentic_solver.formal_protocol.proposer import ScriptedFormalProposer
from agentic_solver.formal_protocol.schemas import (
    FormalCampaignPlan,
    FormalWorkload,
    SequentialATSolverProtocol,
    WorkloadContract,
)
from agentic_solver.formal_protocol.sequential_policy import (
    decision_state,
    default_sequential_protocol,
)
from agentic_solver.formal_protocol.unified_runtime import run_formal_workload


def _action(*, solver: str = "cg", maxiter: int = 500) -> str:
    return json.dumps(
        {
            "kind": "action",
            "action": {
                "solver": solver,
                "preconditioner": "none",
                "backend": "scipy",
                "scaling": "none",
                "restart": None,
                "maxiter": maxiter,
                "tolerance_hint": 1e-8,
                "preconditioner_options": {},
            },
            "lifecycle": {"initial_guess": "zero", "setup_operation": "build"},
        },
        sort_keys=True,
    )


def _workload(*, regime: str = "S", system_count: int = 1, budget: int = 4) -> FormalWorkload:
    return FormalWorkload(
        workload_id=f"sequential-{regime.lower()}",
        contract=WorkloadContract(
            contract_id=f"sequential-{regime.lower()}-contract",
            regime=regime,
            system_count=system_count,
            rhs_count=1,
            target_tolerance=1e-8,
            coverage_threshold=1.0,
            admissible_solvers=["cg", "gmres"],
            admissible_preconditioners=["none"],
            available_backends=["scipy"],
            proposal_budget=budget,
            trusted_execution_budget=budget,
        ),
        case_specs=[
            BenchmarkCaseSpec(
                case_id=f"sequential-poisson-{index}",
                generator="poisson_2d",
                params={"n": 4},
            )
            for index in range(system_count)
        ],
        rhs_seeds=[0],
    )


def test_protocol_is_not_derived_from_or_partitioned_by_horizon() -> None:
    protocol = default_sequential_protocol()
    assert protocol == SequentialATSolverProtocol()
    assert FormalCampaignPlan.model_fields["sequential_atsolver_protocol"].default is None
    assert not hasattr(protocol, "max_repeat_candidates")
    assert not hasattr(protocol, "max_repairs")
    assert not hasattr(protocol, "tune_calls")


def test_decision_state_uses_full_current_unit_and_no_parent_lock() -> None:
    history = [
        {
            "proposal_index": 0,
            "sequence_position": None,
            "action": {"solver": "cg", "preconditioner": "none"},
            "feedback": {
                "accepted": False,
                "failure_label": "true_residual_rejection",
            },
        }
    ]
    state = decision_state(
        protocol=default_sequential_protocol(),
        public_history=history,
        proposal_index=1,
        sequence_position=None,
        regime="S",
        fixing_handoff_available=True,
        incumbent_exists=False,
        remaining_proposals=3,
        remaining_executions=3,
        remaining_q_units=1,
    )
    assert state.phase == "sequential_revision"
    assert state.public_state["current_unit_history_entries"] == 1
    assert state.public_state["failure_transition_rule"] == (
        "diagnosis_grounded_local_or_global_revision_v1"
    )
    assert "parent" not in json.dumps(state.public_state, sort_keys=True).lower()


def test_q_decision_state_exposes_shared_revision_slack() -> None:
    state = decision_state(
        protocol=default_sequential_protocol(),
        public_history=[],
        proposal_index=0,
        sequence_position=0,
        regime="Q",
        fixing_handoff_available=False,
        incumbent_exists=False,
        remaining_proposals=6,
        remaining_executions=6,
        remaining_q_units=2,
    )
    assert state.phase == "sequential_position_initial"
    assert state.public_state["remaining_q_units_including_current"] == 2
    assert state.public_state["shared_revision_slack_remaining"] == 4


def test_malformed_feedback_then_acceptance_uses_sequential_roles() -> None:
    proposer = ScriptedFormalProposer(
        responses=["not-json", _action(), json.dumps({"kind": "stop"})]
    )
    result = run_formal_workload(
        run_id="sequential-revision-run",
        protocol_sha256="a" * 64,
        arm_id="structured_free_parent",
        workload=_workload(budget=3),
        proposer=proposer,
        epsilon_b=1e-15,
        history_visibility="structured",
        stop_on_first_accepted=False,
        sequential_atsolver_protocol=default_sequential_protocol(),
        stop_policy="trusted_admissibility",
    )

    assert result.satisfied
    assert [item.search_phase for item in result.run.proposals] == [
        "sequential_initial",
        "sequential_revision",
        "sequential_cost_refinement",
    ]
    assert [item.agent_role for item in result.policy_decisions] == [
        "recommendation",
        "fixing",
        "recommendation",
    ]
    assert result.public_cards[1].memory_state.current_unit_history[0]["feedback"][
        "failure_label"
    ] == "proposal_grammar_failure"


def test_failed_post_acceptance_refinement_cannot_erase_incumbent() -> None:
    result = run_formal_workload(
        run_id="sequential-incumbent-run",
        protocol_sha256="b" * 64,
        arm_id="structured_free_parent",
        workload=_workload(budget=2),
        proposer=ScriptedFormalProposer(responses=[_action(), "not-json"]),
        epsilon_b=1e-15,
        history_visibility="structured",
        stop_on_first_accepted=False,
        sequential_atsolver_protocol=default_sequential_protocol(),
        stop_policy="trusted_admissibility",
    )

    assert result.satisfied
    assert result.run.terminal_outcome == "accepted"
    assert result.terminal_feedback["accepted"] is True
    assert result.terminal_feedback["selected_incumbent_retained"] is True
    assert result.terminal_feedback["post_incumbent_proposal_count"] == 1


def test_fixed_horizon_rejects_post_acceptance_stop_and_retains_incumbent() -> None:
    result = run_formal_workload(
        run_id="fixed-horizon-stop-run",
        protocol_sha256="d" * 64,
        arm_id="scalar_sequential",
        workload=_workload(budget=3),
        proposer=ScriptedFormalProposer(
            responses=[_action(), json.dumps({"kind": "stop"}), "not-json"]
        ),
        epsilon_b=1e-15,
        history_visibility="scalar",
        stop_on_first_accepted=False,
        stop_policy="trusted_admissibility",
    )

    assert result.satisfied
    assert len(result.run.proposals) == 3
    assert result.run.proposals[1].terminal_outcome == "stop"
    scalar_feedback = result.public_cards[1].memory_state.current_unit_history[0][
        "scalar_feedback"
    ]
    assert tuple(scalar_feedback) == (
        "accepted",
        "true_relative_residual",
        "achieved_coverage",
        "runtime_sec",
        "peak_rss_bytes",
    )
    assert scalar_feedback["accepted"] is True
    assert "failure_label" not in scalar_feedback
    assert result.terminal_feedback["selected_incumbent_retained"] is True
    assert result.terminal_feedback["post_incumbent_proposal_count"] == 2


def test_deployment_mode_stops_immediately_after_acceptance() -> None:
    result = run_formal_workload(
        run_id="deployment-early-stop-run",
        protocol_sha256="e" * 64,
        arm_id="structured_free_parent",
        workload=_workload(budget=3),
        proposer=ScriptedFormalProposer(
            responses=[_action(), "not-json", "not-json"]
        ),
        epsilon_b=1e-15,
        history_visibility="structured",
        stop_on_first_accepted=True,
        stop_policy="trusted_admissibility",
    )

    assert result.satisfied
    assert len(result.run.proposals) == 1
    assert len(result.run.executions) == 1


def test_q_commits_then_resets_current_unit_history() -> None:
    result = run_formal_workload(
        run_id="sequential-q-run",
        protocol_sha256="c" * 64,
        arm_id="joint_structured",
        workload=_workload(regime="Q", system_count=2, budget=6),
        proposer=ScriptedFormalProposer(responses=[_action(), _action()]),
        epsilon_b=1e-15,
        history_visibility="structured",
        stop_on_first_accepted=False,
        sequential_atsolver_protocol=default_sequential_protocol(),
        stop_policy="trusted_admissibility",
    )

    assert result.satisfied
    assert [item.search_phase for item in result.run.proposals] == [
        "sequential_position_initial",
        "sequential_position_initial",
    ]
    assert [card.sequence_position for card in result.public_cards] == [0, 1]
    assert result.public_cards[0].memory_state.current_unit_history == []
    assert result.public_cards[1].memory_state.current_unit_history == []
    prior = result.public_cards[1].memory_state.prior_committed_policy
    assert prior is not None and prior["sequence_position"] == 0
    assert result.terminal_feedback["selection_semantics"] == (
        "shared_sequential_policy_with_verified_commit_per_q_position"
    )

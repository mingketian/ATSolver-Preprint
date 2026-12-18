from __future__ import annotations

import json

from agentic_solver.benchmark.cases import BenchmarkCaseSpec
from agentic_solver.formal_protocol.proposer import ScriptedFormalProposer, compact_prompt_payload
from agentic_solver.formal_protocol.schemas import FormalWorkload, WorkloadContract
from agentic_solver.formal_protocol.unified_runtime import run_formal_workload


def _contract() -> WorkloadContract:
    return WorkloadContract(
        contract_id="multi-agent-unit",
        regime="S",
        system_count=1,
        rhs_count=1,
        target_tolerance=1e-8,
        coverage_threshold=1.0,
        admissible_solvers=["gmres"],
        admissible_preconditioners=["none"],
        available_backends=["scipy"],
        proposal_budget=2,
        trusted_execution_budget=1,
    )


def _legal_action() -> str:
    return json.dumps(
        {
            "kind": "action",
            "action": {
                "solver": "gmres",
                "preconditioner": "none",
                "backend": "scipy",
                "scaling": "none",
                "restart": 20,
                "maxiter": 500,
                "tolerance_hint": 1e-8,
                "preconditioner_options": {},
            },
            "lifecycle": {
                "initial_guess": "zero",
                "setup_operation": "build",
            },
        },
        sort_keys=True,
    )


def test_six_agent_handoff_preserves_declared_proposal_budget() -> None:
    proposer = ScriptedFormalProposer(responses=["not-json", _legal_action()])
    result = run_formal_workload(
        run_id="six-agent-unit",
        protocol_sha256="a" * 64,
        arm_id="structured_free_parent",
        workload=FormalWorkload(
            workload_id="six-agent-workload",
            contract=_contract(),
            case_specs=[
                BenchmarkCaseSpec(
                    case_id="six-agent-poisson",
                    generator="poisson_2d",
                    params={"n": 4},
                )
            ],
            rhs_seeds=[0],
        ),
        proposer=proposer,
        epsilon_b=1e-15,
    )

    assert proposer.index == 2
    assert len(result.run.proposals) == 2
    assert len(result.run.executions) == 1
    assert result.satisfied is True
    assert [card.active_policy_agent for card in result.public_cards] == [
        "recommendation",
        "fixing",
    ]
    fixing_state = compact_prompt_payload(result.public_cards[1])["agent_state"]
    assert fixing_state["active_policy_agent"] == "fixing"
    assert fixing_state["trusted_handoff"]["diagnosis_category"] == (
        "proposal_grammar_failure"
    )

    completed_policy_roles = [
        event.agent_role
        for event in result.agent_events
        if event.event_type == "completed" and event.agent_role in {"recommendation", "fixing"}
    ]
    assert completed_policy_roles == ["recommendation", "fixing"]

    observed_roles = {event.agent_role for event in result.agent_events}
    assert observed_roles == {
        "matrix_analysis",
        "recommendation",
        "execution",
        "diagnosis",
        "fixing",
        "evaluation_reflection",
    }
    handoffs = {event.handoff_type for event in result.agent_events if event.event_type == "handoff"}
    assert "analysis_to_initial_recommendation" in handoffs
    assert "proposal_failure_to_fixing" in handoffs
    assert "authorized_action_to_execution" in handoffs
    assert "verified_execution_to_diagnosis" in handoffs
    assert all(len(event.evidence_sha256) == 64 for event in result.agent_events)
    assert [record.agent_role for record in result.policy_decisions] == [
        "recommendation",
        "fixing",
    ]
    assert result.policy_decisions[0].decision_kind == "unavailable"
    assert result.policy_decisions[1].decision_kind == "action"
    assert result.reflection_summary is not None
    assert result.reflection_summary.first_recommendation_success is False
    assert result.reflection_summary.repair_triggered is True
    assert result.reflection_summary.repair_succeeded is True
    assert result.reflection_summary.memory_update_policy == (
        "disabled_during_evaluation_offline_promotion_only"
    )


def test_agent_trace_contains_no_workload_identity_fields() -> None:
    proposer = ScriptedFormalProposer(responses=[_legal_action()])
    result = run_formal_workload(
        run_id="agent-trace-identity-unit",
        protocol_sha256="b" * 64,
        arm_id="structured_free_parent",
        workload=FormalWorkload(
            workload_id="private-workload-name",
            contract=_contract().model_copy(
                update={"proposal_budget": 1, "trusted_execution_budget": 1}
            ),
            case_specs=[
                BenchmarkCaseSpec(
                    case_id="private-case-name",
                    generator="poisson_2d",
                    params={"n": 4},
                )
            ],
            rhs_seeds=[0],
        ),
        proposer=proposer,
        epsilon_b=1e-15,
    )

    payload = json.dumps(
        [event.model_dump(mode="json") for event in result.agent_events],
        sort_keys=True,
    )
    assert "private-workload-name" not in payload
    assert "private-case-name" not in payload

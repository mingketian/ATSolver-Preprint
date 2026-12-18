"""Offline checks for the opt-in six-slot, single-RHS runtime intervention."""

from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

import agentic_solver.formal_protocol.unified_runtime as runtime
import agentic_solver.formal_protocol.worker as worker
from agentic_solver.benchmark.cases import list_smoke_suite
from agentic_solver.formal_protocol.proposer import ScriptedFormalProposer
from agentic_solver.formal_protocol.schemas import FormalWorkload, WorkloadContract
from agentic_solver.formal_protocol.sequential_policy import default_sequential_protocol


STOP = '{"kind":"stop","action":null,"lifecycle":null}'


def _action(index: int = 0) -> str:
    return json.dumps(
        {
            "kind": "action",
            "action": {
                "solver": "cg",
                "preconditioner": "none",
                "backend": "scipy",
                "scaling": "none",
                "restart": None,
                "maxiter": 100 + index,
                "tolerance_hint": 1e-8,
                "preconditioner_options": {},
            },
            "lifecycle": {"initial_guess": "zero", "setup_operation": "build"},
        }
    )


def _workload(proposals: int = 6, executions: int = 6, **updates) -> FormalWorkload:
    contract = WorkloadContract(
        contract_id="six-slot-offline-contract",
        regime="S",
        system_count=1,
        rhs_count=1,
        target_tolerance=1e-8,
        coverage_threshold=1.0,
        admissible_solvers=["cg"],
        admissible_preconditioners=["none"],
        available_backends=["scipy"],
        proposal_budget=proposals,
        trusted_execution_budget=executions,
        allow_direct=False,
        incumbent_min_relative_improvement=updates.pop("incumbent_min_relative_improvement", 0.05),
        workload_deadline_scope="trusted_numerical_worker",
        **updates,
    )
    return FormalWorkload(
        workload_id="six-slot-offline-workload",
        contract=contract,
        case_specs=[list_smoke_suite()[0]],
        rhs_seeds=[0],
    )


def _outcome(solve: float, *, setup: float = 0.0, verify: float = 0.0):
    feedback = {
        "accepted": True,
        "failure_label": "none",
        "true_relative_residual": 1e-10,
        "achieved_coverage": 1.0,
        "required_coverage": 1.0,
        "preprocess_time_sec": 0.0,
        "setup_time_sec": setup,
        "solve_time_sec": solve,
        "verify_time_sec": verify,
        "peak_rss_bytes": 1000,
    }
    return runtime._TrustedActionOutcome(
        accepted=True,
        preprocess_time_sec=0.0,
        setup_time_sec=setup,
        solve_time_sec=solve,
        verify_time_sec=verify,
        peak_rss_bytes=1000,
        memory_estimate_bytes=1000,
        matvec_count=3,
        preconditioner_apply_count=0,
        factor_nnz=None,
        fill_ratio=None,
        worst_true_relative_residual=1e-10,
        failure_label="none",
        feedback=feedback,
        member_feedback=[dict(feedback)],
        lifecycle_events=[],
        action_worker_wall_time_sec=setup + solve + verify,
        action_worker_numerical_time_sec=setup + solve + verify,
    )


def _run(monkeypatch, responses, outcomes, *, workload=None, **options):
    calls = []
    queued = iter(outcomes)
    clock = [1000.0]

    def monotonic():
        clock[0] += 0.001
        return clock[0]

    def fake_action_worker(**kwargs):
        calls.append(kwargs)
        outcome = next(queued)
        # Advance only the runtime's fake clock by the reported phases. This
        # preserves the real ledger invariant without sleeping in unit tests.
        clock[0] += sum(
            float(value or 0.0)
            for value in (
                outcome.preprocess_time_sec,
                outcome.setup_time_sec,
                outcome.solve_time_sec,
                outcome.verify_time_sec,
            )
        )
        return outcome

    monkeypatch.setattr(runtime, "_execute_trusted_action_isolated", fake_action_worker)
    monkeypatch.setattr(runtime, "time", SimpleNamespace(monotonic=monotonic))
    result = runtime.run_formal_workload(
        run_id="six-slot-offline-run",
        protocol_sha256="a" * 64,
        arm_id="six-slot-offline-arm",
        workload=workload or _workload(len(responses), len(responses)),
        proposer=ScriptedFormalProposer(responses=list(responses)),
        epsilon_b=1e-30,
        **options,
    )
    return result, calls


def test_solve_selection_differs_from_default_deployment_without_losing_costs(monkeypatch):
    responses = [_action(0), _action(1)]
    phases = [_outcome(1.0, setup=20.0, verify=4.0), _outcome(2.0, verify=5.0)]
    deployment, _ = _run(monkeypatch, responses, phases, stop_on_first_accepted=False)
    solve, _ = _run(
        monkeypatch,
        responses,
        phases,
        stop_on_first_accepted=False,
        selection_objective="solve_time",
    )
    assert deployment.accepted_action_sha256 == deployment.run.executions[1].action_sha256
    assert solve.accepted_action_sha256 == solve.run.executions[0].action_sha256
    assert solve.terminal_feedback["selected_incumbent_objective_time_sec"] == 1.0
    assert solve.cost_summary.online_selected_deployment_time_sec == 21.0
    assert solve.cost_summary.online_selected_verification_time_sec == 4.0
    assert solve.cost_summary.charged_search_deployment_time_sec == 23.0
    assert solve.cost_summary.charged_search_verification_time_sec == 9.0
    assert "selection_objective" not in deployment.terminal_feedback
    assert [e.model_dump() for e in solve.run.executions] == [
        e.model_dump() for e in deployment.run.executions
    ]


@pytest.mark.parametrize("candidate,replaced", [(9.6, False), (9.5, False), (9.49, True)])
def test_solve_selection_preserves_strict_five_percent_boundary(monkeypatch, candidate, replaced):
    result, _ = _run(
        monkeypatch,
        [_action(0), _action(1)],
        [_outcome(10.0), _outcome(candidate)],
        stop_on_first_accepted=False,
        selection_objective="solve_time",
    )
    assert result.accepted_action_sha256 == result.run.executions[int(replaced)].action_sha256


def test_zero_margin_selects_strict_measured_minimum(monkeypatch):
    result, _ = _run(
        monkeypatch,
        [_action(0), _action(1)],
        [_outcome(10.0), _outcome(9.999)],
        workload=_workload(2, 2, incumbent_min_relative_improvement=0.0),
        selection_objective="solve_time",
        fixed_proposal_horizon=True,
    )
    assert result.accepted_action_sha256 == result.run.executions[1].action_sha256


@pytest.mark.parametrize("mode", ["accepted", "rejected", "stop"])
def test_full_controller_uses_all_six_available_slots(monkeypatch, mode):
    outcomes = [_outcome(1.0 + index) for index in range(6)]
    if mode == "rejected":
        outcomes = [
            replace(
                outcome,
                accepted=False,
                failure_label="true_residual_rejection",
                feedback={
                    **outcome.feedback,
                    "accepted": False,
                    "failure_label": "true_residual_rejection",
                    "true_relative_residual": 1.0,
                },
            )
            for outcome in outcomes
        ]
    responses = [STOP] * 6 if mode == "stop" else [_action(i) for i in range(6)]
    result, calls = _run(
        monkeypatch,
        responses,
        outcomes,
        selection_objective="solve_time",
        fixed_proposal_horizon=True,
        sequential_atsolver_protocol=default_sequential_protocol(),
        stop_policy="trusted_admissibility",
    )
    assert len(result.run.proposals) == 6
    assert len(calls) == (0 if mode == "stop" else 6)
    assert result.satisfied is (mode == "accepted")
    assert all(card.search_protocol_state for card in result.public_cards)


def test_full_controller_kept_with_charged_stop_duplicate_and_malformed_slots(monkeypatch):
    result, calls = _run(
        monkeypatch,
        [STOP, _action(0), _action(0), "not json", _action(1), STOP],
        [_outcome(2.0), _outcome(1.0)],
        selection_objective="solve_time",
        fixed_proposal_horizon=True,
        sequential_atsolver_protocol=default_sequential_protocol(),
        stop_policy="trusted_admissibility",
    )
    assert result.satisfied
    assert len(result.run.proposals) == 6
    assert len(calls) == len(result.run.executions) == 2
    assert result.run.proposals[0].terminal_outcome == "stop"
    assert result.run.proposals[2].duplicate
    assert result.run.proposals[3].terminal_outcome == "malformed"
    assert result.run.proposals[5].terminal_outcome == "stop"
    assert result.public_cards[1].active_policy_agent == "fixing"
    assert result.public_cards[1].search_protocol_state["phase"] == "sequential_revision"
    assert result.public_cards[2].search_protocol_state["phase"] == "sequential_cost_refinement"
    assert result.accepted_action_sha256 == result.run.executions[1].action_sha256
    assert result.terminal_feedback["fixed_proposal_horizon"] is True


def test_default_stop_and_default_first_success_behavior_are_unchanged(monkeypatch):
    stopped, calls = _run(monkeypatch, [STOP, _action()], [_outcome(1.0)])
    assert len(stopped.run.proposals) == 1
    assert not calls
    accepted, calls = _run(
        monkeypatch, [_action(0), _action(1)], [_outcome(2.0), _outcome(1.0)]
    )
    assert len(accepted.run.proposals) == len(calls) == 1


def test_fixed_horizon_does_not_extend_execution_or_numerical_budget(monkeypatch):
    limited, calls = _run(
        monkeypatch,
        [_action(i) for i in range(6)],
        [_outcome(1.0)],
        workload=_workload(executions=1),
        fixed_proposal_horizon=True,
    )
    assert len(limited.run.proposals) == len(calls) == 1
    timed, calls = _run(
        monkeypatch,
        [_action(i) for i in range(6)],
        [_outcome(4.0)],
        workload=_workload(workload_deadline_sec=3.0),
        fixed_proposal_horizon=True,
    )
    assert len(timed.run.proposals) == len(calls) == 1
    assert not timed.satisfied


def test_new_runs_do_not_reuse_previous_actions_or_acceptance(monkeypatch):
    for _ in range(2):
        result, calls = _run(
            monkeypatch, [_action()], [_outcome(1.0)], fixed_proposal_horizon=True
        )
        assert len(calls) == 1
        assert not result.run.proposals[0].duplicate
        assert result.public_cards[0].public_history == []
        assert not result.public_cards[0].memory_state.incumbent.verified


def test_solve_objective_rejects_non_s_workloads(monkeypatch):
    workload = _workload()
    workload = workload.model_copy(
        update={"contract": workload.contract.model_copy(update={"regime": "M", "rhs_count": 2})}
    )
    with pytest.raises(ValueError, match="single-RHS Regime S"):
        _run(monkeypatch, [_action()], [], workload=workload, selection_objective="solve_time")


def test_fixed_horizon_rejects_q_workloads(monkeypatch):
    workload = _workload()
    workload = workload.model_copy(
        update={"contract": workload.contract.model_copy(update={"regime": "Q"})}
    )
    with pytest.raises(ValueError, match="Regime S or M"):
        _run(monkeypatch, [_action()], [], workload=workload, fixed_proposal_horizon=True)


def test_frozen_portfolio_rejection_is_charged_and_never_executed(monkeypatch):
    result, calls = _run(monkeypatch, [_action(0), _action(1)], [],
                         fixed_proposal_horizon=True, allowed_action_sha256s=("f" * 64,))
    assert len(result.run.proposals) == 2
    assert not calls and not result.run.executions
    assert all(p.legality_reason == "outside_frozen_action_portfolio" for p in result.run.proposals)


def test_unknown_objective_is_rejected_before_execution(monkeypatch):
    with pytest.raises(ValueError, match="selection objective"):
        _run(monkeypatch, [_action()], [], selection_objective="unregistered")


def test_isolated_worker_passes_new_options_through_spawn_boundary(monkeypatch):
    reference, _ = _run(monkeypatch, [_action()], [_outcome(1.0)])
    recorded = {}
    messages = []

    class Connection:
        def send(self, payload):
            messages.append(payload)

        def poll(self, _timeout):
            return bool(messages)

        def recv(self):
            return messages.pop(0)

        def close(self):
            pass

    class Process:
        exitcode = 0

        def __init__(self, *, target, kwargs):
            self.target = target
            self.kwargs = kwargs

        def start(self):
            self.target(**self.kwargs)

        def is_alive(self):
            return False

        def join(self, timeout):
            pass

    def fake_runtime(**kwargs):
        recorded.update(kwargs)
        return reference

    context = SimpleNamespace(Pipe=lambda duplex: (Connection(), Connection()), Process=Process)
    monkeypatch.setattr(worker.mp, "get_context", lambda method: context)
    monkeypatch.setattr(worker, "run_formal_workload", fake_runtime)
    isolated = worker.run_formal_workload_isolated(
        run_id="worker-forwarding",
        protocol_sha256="a" * 64,
        arm_id="six-slot-offline-arm",
        workload=_workload(),
        proposer=ScriptedFormalProposer(responses=[]),
        epsilon_b=1e-30,
        worker_timeout_sec=30.0,
        selection_objective="solve_time",
        fixed_proposal_horizon=True,
    )
    assert recorded["selection_objective"] == "solve_time"
    assert recorded["fixed_proposal_horizon"] is True
    assert isolated.result is not None
    assert isolated.worker_error is None

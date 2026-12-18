"""True M loop/gate/ledger tests with an offline native-worker substitute."""

from __future__ import annotations

from copy import deepcopy
import json
import pickle
from types import SimpleNamespace

import pytest

import agentic_solver.formal_protocol.unified_runtime as runtime
from agentic_solver.benchmark.cases import BenchmarkCaseSpec
from agentic_solver.cli.run_rebuttal_matched import prepare_input
from agentic_solver.formal_protocol.manifest import formal_proposal_sha256
from agentic_solver.formal_protocol.native_execution import NativeActionEvidence
from agentic_solver.formal_protocol.native_protocol import bind_contract_to_native_platform
from agentic_solver.formal_protocol.proposer import parse_formal_proposal
from agentic_solver.formal_protocol.rebuttal_portfolio import create_proposer, legal_preset_proposals
from agentic_solver.formal_protocol.schemas import FormalWorkload, WorkloadContract


def m_workload(rhs_count=2):
    contract = bind_contract_to_native_platform(
        WorkloadContract(
            contract_id="offline-matched-M", regime="M", system_count=1, rhs_count=rhs_count,
            target_tolerance=1e-8, coverage_threshold=1.0,
            admissible_solvers=["gmres", "fgmres", "direct"],
            admissible_preconditioners=["none", "ilu", "fsai", "amg"],
            available_backends=["scipy"], proposal_budget=3, trusted_execution_budget=3,
            allow_direct=True, peak_memory_bytes=2**30, workload_deadline_sec=120.0,
            incumbent_min_relative_improvement=0.0, workload_deadline_scope="trusted_numerical_worker",
        ), environment_fingerprint_sha256="a" * 64,
        backend_versions={"hypre_native_session": "offline", "superlu_serial_session": "offline"},
    )
    return FormalWorkload(
        workload_id="offline-matched-M", contract=contract,
        case_specs=[BenchmarkCaseSpec(case_id="offline-M", generator="diagonal_dominant",
                                      params={"n": 8, "seed": 3})],
        rhs_seeds=list(range(rhs_count)), provenance_sha256s=["e" * 64],
    )


class FinalizingProposer:
    def __init__(self, proposals):
        self.proposals = iter(proposals)
        self.calls = 0
        self.final_history = None

    def propose(self, card):
        self.calls += 1
        return parse_formal_proposal(next(self.proposals), proposal_origin="deterministic_control")

    def finalize_search(self, history):
        self.final_history = deepcopy(history)


@pytest.fixture
def native_m_loop(monkeypatch):
    clock = [1000.0]
    sessions = []

    def monotonic():
        clock[0] += 0.001
        return clock[0]

    class Session:
        def __init__(self, **kwargs):
            self.closed = False
            self.proposal = None
            sessions.append(self)

        @property
        def lifecycle_state(self):
            return {"retained_setup_session_available": False,
                    "cross_matrix_setup_reuse_supported": False}

        def lifecycle_violation(self, proposal):
            return None

        def execute(self, proposal):
            self.proposal = proposal
            k = proposal.lifecycle.rhs_per_setup
            solve = 0.09 / len(sessions)
            total = 0.01 + 0.02 + solve + 0.004
            clock[0] += total
            phase = {"preprocess_sec": 0.01, "setup_sec": 0.02, "solve_sec": solve,
                     "verify_sec": 0.004, "numerical_accounted_sec": total,
                     "worker_action_wall_sec": total}
            return NativeActionEvidence(
                public_event={"event_kind": "group_completed", "phase": "terminal"},
                public_card={"verified_feedback": {"latest_action": {"time": phase, "failure": None}}},
                public_result={"contract_satisfied": True, "coverage_satisfied": True,
                               "coverage": 1.0, "coverage_threshold": 1.0,
                               "accepted_rhs_count": k, "rhs_results": [],
                               "time": {"numerical_accounted_sec": total},
                               "memory": {"peak_bytes": 1024, "current_bytes": 1024},
                               "resource_contract": {"satisfied": True}, "terminal_reason": "coverage_satisfied"},
                private_audit={}, action={}, target_ordinals=tuple(range(k)),
                action_rhs_results=tuple({"ordinal": index, "status": "success", "accepted": True,
                                          "true_relative_residual": 1e-10, "iterations": 5} for index in range(k)),
            )

        def close(self):
            self.closed = True

    monkeypatch.setattr(runtime, "time", SimpleNamespace(monotonic=monotonic))
    monkeypatch.setattr(runtime, "TrustedWorkloadWorkerSession", Session)
    monkeypatch.setattr(runtime, "NativeDriverSettings", SimpleNamespace(
        from_environment=lambda root: SimpleNamespace(formal_resources=False)))

    def run(workload, proposer, *, allowed=None):
        return runtime.run_formal_workload(
            run_id="offline-M-run", protocol_sha256="a" * 64, arm_id="offline-M-arm",
            workload=workload, proposer=proposer, epsilon_b=1e-30,
            history_visibility="structured", stop_on_first_accepted=False,
            stop_policy="trusted_admissibility", selection_objective="deployment_time",
            fixed_proposal_horizon=True, allowed_action_sha256s=allowed,
        )

    return run, sessions


def _presets(workload):
    card = prepare_input({"horizon": 3, "study_kind": "m-presets"}, workload, evidence=False)[0]
    return legal_preset_proposals(card)


def test_m_gate_outside_exact_portfolio_charged_without_execution(native_m_loop):
    run, sessions = native_m_loop
    workload = m_workload()
    original = _presets(workload)["gmres_none"]
    outside = original.model_dump(mode="json")
    outside["action"]["configuration"]["solver"]["max_iter"] += 1
    proposer = FinalizingProposer([json.dumps(outside), original.model_dump_json(), '{"kind":"stop"}'])
    result = run(workload, proposer, allowed=(formal_proposal_sha256(original),))
    assert len(result.run.proposals) == proposer.calls == 3
    assert len(result.run.executions) == len(sessions) == 1
    assert result.run.proposals[0].legality_reason == "outside_frozen_action_portfolio"
    assert result.satisfied
    assert len(proposer.final_history) == 3
    assert sessions[0].closed


def test_m_stop_consumes_one_slot_without_early_termination(native_m_loop):
    run, sessions = native_m_loop
    workload = m_workload()
    valid = _presets(workload)["gmres_none"]
    proposer = FinalizingProposer(['{"kind":"stop"}', valid.model_dump_json(), '{"kind":"stop"}'])
    result = run(workload, proposer, allowed=(formal_proposal_sha256(valid),))
    assert len(result.run.proposals) == proposer.calls == 3
    assert len(result.run.executions) == len(sessions) == 1
    assert result.satisfied
    assert len(proposer.final_history) == 3


def test_m_acceptance_continues_to_third_slot_and_finalizer_receives_last_outcome(native_m_loop):
    run, sessions = native_m_loop
    workload = m_workload(8)
    proposals = [_presets(workload)[key] for key in ("gmres_none", "gmres_ilu", "gmres_amg")]
    proposer = FinalizingProposer([item.model_dump_json() for item in proposals])
    result = run(workload, proposer, allowed=tuple(formal_proposal_sha256(item) for item in proposals))
    assert len(result.run.proposals) == len(result.run.executions) == len(sessions) == 3
    assert [row["proposal_index"] for row in proposer.final_history] == [0, 1, 2]
    assert all(row["feedback"]["accepted"] for row in proposer.final_history)
    assert proposer.final_history[-1]["feedback"]["solve_time_sec"] == pytest.approx(0.03)
    assert result.accepted_action_sha256 == formal_proposal_sha256(proposals[-1])
    assert result.cost_summary.online_selected_deployment_time_sec == pytest.approx(0.06)
    assert result.cost_summary.online_selected_verification_time_sec == pytest.approx(0.004)
    assert all(session.closed and session.proposal.lifecycle.rhs_per_setup == 8 for session in sessions)


def test_m_duplicate_is_charged_not_replaced_by_hidden_trial(native_m_loop):
    run, sessions = native_m_loop
    workload = m_workload()
    presets = _presets(workload)
    proposals = [presets["gmres_none"], presets["gmres_none"], presets["gmres_ilu"]]
    proposer = FinalizingProposer([item.model_dump_json() for item in proposals])
    result = run(workload, proposer, allowed=tuple(dict.fromkeys(formal_proposal_sha256(item) for item in proposals)))
    assert len(result.run.proposals) == proposer.calls == 3
    assert len(result.run.executions) == len(sessions) == 2
    assert result.run.proposals[1].terminal_outcome == "duplicate"


def test_real_smac_final_tell_is_called_for_last_m_trial(native_m_loop, tmp_path):
    from agentic_solver.formal_protocol.rebuttal_smac import FinitePresetSMACProposer

    run, _ = native_m_loop
    workload = m_workload()
    presets = _presets(workload)
    path = tmp_path / "optimizer_trace.jsonl"
    proposer = FinitePresetSMACProposer(presets, budget=3, seed=0, trace_path=path)
    # The same uninitialized object must survive worker-spawn serialization.
    proposer = pickle.loads(pickle.dumps(proposer))
    result = run(workload, proposer, allowed=tuple(formal_proposal_sha256(item) for item in presets.values()))
    events = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(result.run.proposals) == 3
    assert len([row for row in events if row["event"] == "ask"]) == 3
    tells = [row for row in events if row["event"] == "tell"]
    assert [row["proposal_index"] for row in tells] == [0, 1, 2]
    assert proposer._pending is None


def test_workload_local_random_proposer_survives_spawn_serialization():
    workload = m_workload()
    card = prepare_input({"horizon": 3, "study_kind": "m-presets"}, workload, evidence=False)[0]
    original = create_proposer("random", seed=22)
    restored = pickle.loads(pickle.dumps(original))
    assert original.propose(card) == restored.propose(card)


def test_m_worker_spawn_forwards_frozen_allowlist(monkeypatch, native_m_loop):
    import agentic_solver.formal_protocol.worker as worker

    run, _ = native_m_loop
    workload = m_workload()
    proposal = _presets(workload)["gmres_none"]
    allowed = (formal_proposal_sha256(proposal),)
    reference = run(workload, FinalizingProposer([proposal.model_dump_json()] + ['{"kind":"stop"}'] * 2), allowed=allowed)
    messages, captured = [], {}

    class Connection:
        def send(self, value):
            messages.append(value)

        def poll(self, _timeout):
            return bool(messages)

        def recv(self):
            return messages.pop(0)

        def close(self):
            pass

    class Process:
        exitcode = 0

        def __init__(self, *, target, kwargs):
            self.target, self.kwargs = target, kwargs

        def start(self):
            self.target(**self.kwargs)

        def is_alive(self):
            return False

        def join(self, timeout):
            pass

    def capture(**kwargs):
        captured.update(kwargs)
        return reference

    monkeypatch.setattr(worker.mp, "get_context", lambda _: SimpleNamespace(
        Pipe=lambda duplex: (Connection(), Connection()), Process=Process))
    monkeypatch.setattr(worker, "run_formal_workload", capture)
    result = worker.run_formal_workload_isolated(
        run_id="offline-m-spawn", protocol_sha256="a" * 64, arm_id="random",
        workload=workload, proposer=create_proposer("random", seed=0), epsilon_b=1e-15,
        worker_timeout_sec=30.0, allowed_action_sha256s=allowed,
        fixed_proposal_horizon=True, selection_objective="deployment_time",
    )
    assert captured["allowed_action_sha256s"] == allowed
    assert captured["fixed_proposal_horizon"] is True
    assert captured["workload"].contract.regime == "M"
    assert result.worker_error is None and result.result.satisfied

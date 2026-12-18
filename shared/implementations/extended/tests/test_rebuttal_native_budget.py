"""Remaining native deadlines: real controller paths, no model/API calls."""

from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

import agentic_linear_solver.trusted_workload_worker as worker_module
import agentic_solver.formal_protocol.native_execution as native
import agentic_solver.formal_protocol.unified_runtime as runtime
from agentic_linear_solver.trusted_workload_worker import (
    ManagedWorkloadWorker, TrustedWorkloadResourceError, TrustedWorkloadWorkerError,
)
from agentic_solver.benchmark.cases import BenchmarkCaseSpec, materialize_case
from agentic_solver.formal_protocol.native_execution import (
    NativeActionEvidence, PrivateVerifiedSolutionBundle,
)
from agentic_solver.formal_protocol.native_protocol import native_fixed_default_action
from agentic_solver.formal_protocol.proposer import ScriptedFormalProposer
from agentic_solver.formal_protocol.schemas import (
    FormalActionProposal, FormalWorkload, WorkloadContract,
)


def _contract(regime="S", scope="trusted_numerical_worker"):
    return WorkloadContract(
        contract_id="remaining-native-budget", execution_platform="autopcg_native_v1",
        regime=regime, system_count=2 if regime == "Q" else 1,
        rhs_count=2 if regime == "M" else 1,
        target_tolerance=1e-8, coverage_threshold=1.0,
        admissible_solvers=["gmres"], admissible_preconditioners=["amg"],
        available_backends=["hypre_native_session"], peak_memory_bytes=2**30,
        per_action_timeout_sec=30.0, workload_deadline_sec=60.0,
        workload_deadline_scope=scope, proposal_budget=3, trusted_execution_budget=3,
    )


def _evidence(elapsed, rhs_count):
    phases = {"preprocess_sec": 0.0, "setup_sec": 0.0, "solve_sec": elapsed,
              "verify_sec": 0.0, "numerical_accounted_sec": elapsed,
              "worker_action_wall_sec": elapsed}
    return NativeActionEvidence(
        public_event={"event_kind": "group_completed", "phase": "terminal"},
        public_card={"verified_feedback": {"latest_action": {
            "time": phases, "failure": {"failure_type": "iteration_limit", "stage": "solve"},
        }}},
        public_result={
            "contract_satisfied": False, "coverage_satisfied": False,
            "coverage": 0.0, "coverage_threshold": 1.0, "accepted_rhs_count": 0,
            "rhs_results": [], "time": {"numerical_accounted_sec": elapsed},
            "memory": {"peak_bytes": 1024, "current_bytes": 1024},
            "resource_contract": {"satisfied": True}, "terminal_reason": "iteration_limit",
        }, private_audit={}, action={}, target_ordinals=tuple(range(rhs_count)),
        action_rhs_results=tuple({
            "ordinal": i, "status": "iteration_limit", "accepted": False,
            "true_relative_residual": 0.1, "iterations": 10,
        } for i in range(rhs_count)),
    )


@pytest.mark.parametrize("regime", ["S", "M"])
@pytest.mark.parametrize("timeout_kind", ["action_timeout", "workload_timeout"])
@pytest.mark.parametrize("scope,expected", [
    ("trusted_numerical_worker", [60.0, 35.0, 10.0]),
    ("end_to_end_orchestration", [58.0, 31.0, 4.0]),
])
def test_native_runtime_caps_each_fresh_session_by_cumulative_remaining(
    monkeypatch, regime, scope, expected, timeout_kind
):
    clock = [0.0]
    sessions = []
    contract = _contract(regime, scope)
    frozen_contract = contract.model_dump(mode="json")

    class Session:
        def __init__(self, **kwargs):
            self.contract = kwargs["contract"]
            self.remaining = kwargs["remaining_workload_deadline_sec"]
            self.closed = False
            sessions.append(self)

        lifecycle_state = {"retained_setup_session_available": False}

        def lifecycle_violation(self, _proposal):
            return None

        def execute(self, _proposal):
            cap = min(self.contract.per_action_timeout_sec, self.remaining)
            elapsed = min(25.0, cap)
            clock[0] += elapsed
            if cap < 25.0:
                self.failure_audit = {"controller": {
                    "effective_action_timeout_sec": cap,
                    "violation": {"kind": timeout_kind, "observed": 60.5, "limit": cap},
                    "resource_snapshot": {"action_elapsed_wall_sec": elapsed},
                }}
                raise TrustedWorkloadResourceError(timeout_kind)
            return _evidence(elapsed, self.contract.rhs_count)

        def close(self):
            self.closed = True

    class Proposer(ScriptedFormalProposer):
        def propose(self, card):
            clock[0] += 2.0  # Provider/controller delay is not numerical work.
            return super().propose(card)

    proposals = []
    for index in range(3):
        proposal = native_fixed_default_action(contract).model_dump(mode="json")
        proposal["action"]["configuration"]["solver"]["max_iter"] = 100 + index
        proposals.append(FormalActionProposal.model_validate(proposal).model_dump_json())
    monkeypatch.setattr(runtime, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(runtime, "TrustedWorkloadWorkerSession", Session)
    monkeypatch.setattr(runtime, "NativeDriverSettings", SimpleNamespace(
        from_environment=lambda _root: SimpleNamespace(formal_resources=False),
    ))
    result = runtime.run_formal_workload(
        run_id="remaining-native-budget", protocol_sha256="a" * 64, arm_id="independent",
        workload=FormalWorkload(
            workload_id="remaining-native-budget", contract=contract,
            case_specs=[BenchmarkCaseSpec(case_id="tiny", generator="diagonal_dominant",
                                          params={"n": 8, "seed": 3})],
            rhs_seeds=list(range(contract.rhs_count)),
        ), proposer=Proposer(proposals), epsilon_b=1e-30,
        stop_on_first_accepted=False, fixed_proposal_horizon=True,
    )
    assert [session.remaining for session in sessions] == pytest.approx(expected)
    assert all(session.contract is contract and session.closed for session in sessions)
    assert contract.model_dump(mode="json") == frozen_contract
    assert len(result.run.executions) == 3
    assert result.run.executions[-1].action_worker_timed_out
    worker_total = sum(row.action_worker_wall_time_sec for row in result.run.executions)
    assert worker_total == pytest.approx(60.0 if scope == "trusted_numerical_worker" else 54.0)
    assert not result.satisfied


def _bare_worker(clock, *, public_limit=30.0, elapsed=1.0, phase="terminal"):
    """Use real dispatch/limit logic; substitute only watchdog and IPC transport."""
    worker = ManagedWorkloadWorker.__new__(ManagedWorkloadWorker)
    worker.descriptor = SimpleNamespace(budget=SimpleNamespace(
        action_timeout_sec=public_limit, workload_timeout_sec=60.0,
    ))
    worker._logical_action_elapsed_sec = 0.0
    worker._logical_action_waiting = False
    worker._pending_action_violation = None
    calls = []

    def rpc(operation, payload, *, timeout_sec):
        calls.append((operation, timeout_sec))
        clock[0] += elapsed
        return {"phase": phase}

    worker._watchdog = SimpleNamespace(
        begin_action=lambda **kwargs: calls.append(("watchdog", kwargs["timeout_sec"])),
        end_action=lambda: None,
    )
    worker._rpc_raw = rpc
    return worker, calls


def test_private_cap_reaches_hard_watchdog_rpc_and_overrun_check(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(worker_module, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    worker, calls = _bare_worker(clock, elapsed=10.01)
    worker._run_action_segment("submit_action", {}, new_action=True, timeout_sec=10.0)
    assert calls == [("watchdog", 10.0), ("submit_action", 12.0)]
    assert worker._pending_action_violation.kind == "action_timeout"
    assert worker._pending_action_violation.limit == 10.0
    assert worker._pending_action_violation.observed == pytest.approx(10.01)
    assert worker.descriptor.budget.action_timeout_sec == 30.0
    assert worker.descriptor.budget.workload_timeout_sec == 60.0


def test_private_cap_persists_across_streaming_segments(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(worker_module, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    worker, calls = _bare_worker(clock, elapsed=2.0, phase="waiting_for_rhs")
    worker._run_action_segment("submit_action", {}, new_action=True, timeout_sec=5.0)
    worker._run_action_segment("release_rhs", {}, new_action=False)
    assert calls == [("watchdog", 5.0), ("submit_action", 7.0),
                     ("watchdog", 3.0), ("release_rhs", 5.0)]


@pytest.mark.parametrize("override,expected", [(60.0, 30.0), (None, 30.0), (2.0, 2.0)])
def test_controller_cap_cannot_extend_public_action_limit(monkeypatch, override, expected):
    clock = [0.0]
    monkeypatch.setattr(worker_module, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    worker, calls = _bare_worker(clock)
    worker._run_action_segment("submit_action", {}, new_action=True, timeout_sec=override)
    assert calls[0] == ("watchdog", expected)


@pytest.mark.parametrize("override", [-1, float("nan"), float("inf"), True])
def test_invalid_private_timeout_fails_before_dispatch(override):
    worker, calls = _bare_worker([0.0])
    with pytest.raises(TrustedWorkloadWorkerError, match="invalid controller"):
        worker._run_action_segment("submit_action", {}, new_action=True, timeout_sec=override)
    assert not calls


def test_zero_remaining_never_dispatches_native_work():
    worker, calls = _bare_worker([0.0])

    def enforce():
        assert worker._pending_action_violation.limit == 0.0
        assert worker._pending_action_violation.observed == 0.0
        raise TrustedWorkloadResourceError("action_timeout")

    worker._enforce_pending_action_violation = enforce
    with pytest.raises(TrustedWorkloadResourceError, match="action_timeout"):
        worker.submit_action({"kind": "stop"}, timeout_sec=0.0)
    assert not calls


@pytest.mark.parametrize("scope,expected", [
    ("trusted_numerical_worker", 10.0), ("end_to_end_orchestration", 7.0),
])
def test_adapter_scope_excludes_or_includes_session_preparation(monkeypatch, scope, expected):
    clock = [0.0]
    monkeypatch.setattr(native, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    session = native.TrustedWorkloadWorkerSession.__new__(native.TrustedWorkloadWorkerSession)
    session._contract = _contract(scope=scope)
    session._bind_controller_deadline(10.0)
    clock[0] += 3.0
    assert session._controller_action_timeout() == expected


@pytest.mark.parametrize("scope", ["trusted_numerical_worker", "end_to_end_orchestration"])
def test_retained_q_rebinds_current_allowance_and_counts_transition_once(monkeypatch, scope):
    clock = [0.0]
    monkeypatch.setattr(native, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    session = native.TrustedWorkloadWorkerSession.__new__(native.TrustedWorkloadWorkerSession)
    session._contract = _contract("Q", scope)
    session._bind_controller_deadline(60.0)
    clock[0] += 50.0  # Old retained-session lifetime is already in the outer ledger.
    session._bind_controller_deadline(10.0)
    assert session._controller_action_timeout() == 10.0
    clock[0] += 2.0
    session._current_transition_elapsed_sec = 2.0
    assert session._controller_action_timeout() == 8.0
    # The transition also consumes this proposal's per-action budget.
    session._bind_controller_deadline(40.0)
    clock[0] += 5.0
    session._current_transition_elapsed_sec = 5.0
    assert session._controller_action_timeout() == 25.0


@pytest.mark.parametrize("scope", ["trusted_numerical_worker", "end_to_end_orchestration"])
def test_adapter_q_preparation_transition_and_solve_share_remaining(
    monkeypatch, tmp_path, scope
):
    clock = [50.0]
    monkeypatch.setattr(native, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    session = native.TrustedWorkloadWorkerSession.__new__(native.TrustedWorkloadWorkerSession)
    session._contract = _contract("Q", scope)
    frozen_contract = session._contract.model_dump(mode="json")
    session._settings = SimpleNamespace()
    session._root = tmp_path
    session._solution_export_path = tmp_path / "solutions.npy"
    session._coordinate_system_sha256 = "a" * 64
    session._sequence_position = 0
    session._rhs_count = 1
    session._closed = False
    session._bind_controller_deadline(60.0)
    clock[0] += 50.0
    caps = []

    def prepare(spec, *, source_directory):
        clock[0] += 1.0
        return {}, [{"action": {"kind": "stop"}}]

    def advance(bootstrap, *, timeout_sec, **kwargs):
        caps.append(("transition", timeout_sec))
        clock[0] += 2.0
        return {"public_card": {"lifecycle_state": {"phase": "ready"}}}

    def submit(action, *, timeout_sec):
        caps.append(("solve", timeout_sec))
        return {"phase": "terminal"}

    session._worker = SimpleNamespace(advance_q_position=advance, submit_action=submit)
    monkeypatch.setattr(native, "_native_run_spec", lambda **kwargs: {})
    monkeypatch.setattr(native, "prepare_run_spec", prepare)
    case = materialize_case(BenchmarkCaseSpec(
        case_id="q-next", generator="diagonal_dominant", params={"n": 8, "seed": 4},
    ))
    session.advance_q_position(
        workload_id="q-next", cases=[case], profiles=[object()], coverage_weights=None,
        target_sequence_position=1, recycle_dimension=0, remaining_workload_deadline_sec=10.0,
    )
    # advance must use its event's validated card, not make another control RPC.
    assert session._last_public_card["lifecycle_state"]["phase"] == "ready"
    session._worker.public_card = lambda: {}
    session._worker.result = lambda: {}
    session._worker.audit = lambda: {}
    proposal = native_fixed_default_action(session._contract)
    proposal = proposal.model_copy(update={"lifecycle": proposal.lifecycle.model_copy(
        update={"setup_operation": "reuse_previous_matrix"}
    )})
    session.execute(proposal)
    assert caps == [("transition", 9.0), ("solve", 7.0)]
    assert session._contract.model_dump(mode="json") == frozen_contract


@pytest.mark.parametrize("kind", ["action_timeout", "workload_timeout", "memory_limit"])
def test_runtime_retained_q_resource_failure_is_charged_once(monkeypatch, kind):
    clock = [0.0]
    sessions = []
    remaining = []
    contract = _contract("Q")

    class Session:
        def __init__(self, **kwargs):
            self.closed = False
            sessions.append(self)

        lifecycle_state = {"retained_setup_session_available": True,
                           "cross_matrix_setup_reuse_supported": True,
                           "krylov_recycling_supported": True}

        def lifecycle_violation(self, proposal):
            return None

        def execute(self, proposal):
            clock[0] += 25.0
            evidence = _evidence(25.0, 1)
            evidence.public_card["verified_feedback"]["latest_action"]["failure"] = None
            evidence.public_result.update(
                contract_satisfied=True, coverage_satisfied=True, coverage=1.0,
                accepted_rhs_count=1, terminal_reason="coverage_satisfied",
            )
            vector = np.arange(8, dtype=np.float64)
            return replace(
                evidence, action_rhs_results=({"ordinal": 0, "status": "success",
                    "accepted": True, "true_relative_residual": 1e-12, "iterations": 1},),
                verified_solution_values=(vector,),
                private_verified_solution_bundle=PrivateVerifiedSolutionBundle(
                    values=(vector,), source_receipt_sha256s=("d" * 64,),
                    source_operator_sha256="e" * 64, coordinate_system_sha256="f" * 64,
                    source_sequence_position=0,
                ),
            )

        def advance_q_position(self, **kwargs):
            remaining.append(kwargs["remaining_workload_deadline_sec"])
            clock[0] += 2.0
            self.failure_audit = {"controller": {
                "violation": {"kind": kind, "observed": 2.0, "limit": 1.0},
                "resource_snapshot": {"peak_memory_bytes": 4096},
            }}
            raise TrustedWorkloadResourceError(kind)

        def close(self):
            self.closed = True

    cold = native_fixed_default_action(contract)
    reuse = cold.model_copy(update={"lifecycle": cold.lifecycle.model_copy(update={
        "setup_operation": "reuse_previous_matrix", "initial_guess": "previous_verified_solution",
    })})
    monkeypatch.setattr(runtime, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(runtime, "TrustedWorkloadWorkerSession", Session)
    monkeypatch.setattr(runtime, "NativeDriverSettings", SimpleNamespace(
        from_environment=lambda _root: SimpleNamespace(formal_resources=False),
    ))
    result = runtime.run_formal_workload(
        run_id="q-resource", protocol_sha256="a" * 64, arm_id="setup_reuse",
        workload=FormalWorkload(
            workload_id="q-resource", contract=contract,
            case_specs=[BenchmarkCaseSpec(case_id=f"q-{index}", generator="diagonal_dominant",
                                          params={"n": 8, "seed": index}) for index in range(2)],
            rhs_seeds=[0],
        ), proposer=ScriptedFormalProposer([cold.model_dump_json(), reuse.model_dump_json()]),
        epsilon_b=1e-15,
    )
    assert len(sessions) == 1 and sessions[0].closed
    assert remaining == [35.0]
    assert len(result.run.executions) == 2
    failure = result.run.executions[-1]
    assert failure.failure_label == kind
    assert failure.action_worker_wall_time_sec == 2.0
    assert failure.solve_time_sec is None
    assert failure.action_worker_timed_out == (kind in {"action_timeout", "workload_timeout"})
    assert sum(row.action_worker_wall_time_sec for row in result.run.executions) == 27.0


def test_q_transition_resource_failure_keeps_unknown_solve_unknown():
    contract = _contract("Q")
    proposal = native_fixed_default_action(contract)
    case = materialize_case(BenchmarkCaseSpec(
        case_id="tiny", generator="diagonal_dominant", params={"n": 8, "seed": 3},
    ))
    result = runtime._native_q_transition_failure_outcome(
        cases=[case], contract=contract, proposal=proposal, member_offset=1,
        worker_wall_time_sec=2.5, failure_label="action_timeout",
        resource_audit={"controller": {"resource_snapshot": {"peak_memory_bytes": 4096}}},
    )
    assert result.action_worker_wall_time_sec == 2.5
    assert result.action_worker_timed_out
    assert result.action_worker_error_type == "TrustedWorkloadResourceError"
    assert result.solve_time_sec is None
    assert result.feedback["failure_stage"] == "execution_setup"
    assert result.peak_rss_bytes == 4096
    assert result.member_feedback[0]["member_index"] == 1
    assert result.lifecycle_events[0].setup_validity_checked is False


@pytest.mark.parametrize("snapshot,expected", [
    ({"action_elapsed_wall_sec": 4.98}, 4.98), ({}, 5.1),
])
def test_workload_timeout_does_not_charge_retained_session_total(snapshot, expected):
    contract = _contract("Q")
    case = materialize_case(BenchmarkCaseSpec(
        case_id="q", generator="diagonal_dominant", params={"n": 8, "seed": 0},
    ))
    result = runtime._native_action_timeout_outcome(
        audit={"controller": {
            "violation": {"kind": "workload_timeout", "observed": 60.02, "limit": 60.0},
            "resource_snapshot": snapshot,
        }}, cases=[case], contract=contract, proposal=native_fixed_default_action(contract),
        member_offset=1, fallback_worker_wall_time_sec=5.1,
    )
    assert result.action_worker_wall_time_sec == expected
    assert result.action_worker_timed_out
    assert result.solve_time_sec is None
    assert result.failure_label == "workload_timeout"


def test_private_effective_limit_is_in_failure_audit_without_bootstrap_change():
    worker, _ = _bare_worker([0.0])
    worker._logical_action_timeout_sec = 4.0
    worker.bootstrap = {"public": "unchanged"}
    worker._guard = SimpleNamespace(last_snapshot=None)
    worker._watchdog = SimpleNamespace(violation=None, monitor_error=None)
    worker._process = None
    worker._source_manifest_sha256 = worker._python_executable_sha256 = None
    worker._launcher_sha256 = worker._task_limit = worker._inflight_request = None
    worker._transcript = []
    worker._last_audit_anchor = worker._last_public_event = worker._last_public_result = None
    before = deepcopy(worker.bootstrap)
    worker._record_failure_audit("test", "test")
    assert worker._failure_audit["controller"]["effective_action_timeout_sec"] == 4.0
    assert worker.bootstrap == before


def test_q_native_advance_dispatches_through_tightened_watchdog(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(worker_module, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    worker, calls = _bare_worker(clock)
    descriptor = worker.descriptor
    monkeypatch.setattr(worker_module, "validate_bootstrap", lambda bootstrap: bootstrap)
    monkeypatch.setattr(worker_module, "_descriptor_from_metadata", lambda metadata: descriptor)
    worker._sync_resource_evidence = lambda: None

    def rpc(operation, payload, *, timeout_sec):
        calls.append((operation, timeout_sec))
        clock[0] += 1.0
        return {"phase": "ready", "public_card": {"position": 1}}

    worker._rpc_raw = rpc
    worker.advance_q_position({"descriptor": {}}, target_sequence_position=1, timeout_sec=5.0)
    assert calls == [("watchdog", 5.0), ("advance_q_position", 7.0)]
    assert worker._last_public_card == {"position": 1}

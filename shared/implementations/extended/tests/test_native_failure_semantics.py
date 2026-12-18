from __future__ import annotations

from pathlib import Path
import json

import pytest

from agentic_linear_solver.hypre_native_session_backend import (
    HypreNativeBackendSession,
)
from agentic_linear_solver.native_session import NativeSessionError
from agentic_linear_solver.trusted_workload_worker import TrustedWorkloadResourceError
from agentic_solver.benchmark.cases import BenchmarkCaseSpec, materialize_case
from agentic_solver.formal_protocol.native_execution import (
    NativeActionEvidence,
    _validate_formal_process_reaper,
)
from agentic_solver.formal_protocol.proposer import ScriptedFormalProposer
from agentic_solver.formal_protocol.schemas import (
    FormalActionProposal,
    FormalWorkload,
    WorkloadContract,
)
from agentic_solver.formal_protocol.unified_runtime import (
    _native_action_memory_outcome,
    _native_action_timeout_outcome,
    _native_process_exitcode,
    run_formal_workload,
)


def _superlu_proposal() -> FormalActionProposal:
    return FormalActionProposal.model_validate(
        {
            "kind": "action",
            "action": {
                "execution_platform": "autopcg_native_v1",
                "backend": "superlu_serial_session",
                "configuration": {
                    "column_ordering": "colamd",
                    "equilibration": True,
                    "symmetric_mode": False,
                    "diagonal_pivot_threshold": 1.0,
                },
            },
            "lifecycle": {
                "initial_guess": "not_applicable",
                "setup_operation": "build",
                "rhs_per_setup": 1,
                "native_rhs_block_size": 1,
            },
        }
    )


def test_native_session_error_retains_private_process_exitcode() -> None:
    error = NativeSessionError(
        "child crashed",
        stage="session_apply",
        failure_type="native_action_crash",
        process_exitcode=-11,
    )

    assert error.process_exitcode == -11
    with pytest.raises(TypeError, match="process_exitcode"):
        NativeSessionError(
            "bad receipt",
            stage="protocol",
            failure_type="native_process_failure",
            process_exitcode=True,
        )


def test_hypre_child_exit_during_action_is_not_infrastructure_failure() -> None:
    class ExitedProcess:
        @staticmethod
        def poll() -> int:
            return -11

    session = object.__new__(HypreNativeBackendSession)
    session.watchdog = None
    session.process = ExitedProcess()
    session._action_open = True
    session._stderr_tail = lambda: ""

    error = session._resource_or_process_error(
        stage="session_apply", cause=EOFError("native event pipe closed")
    )

    assert error.failure_type == "native_action_crash"
    assert error.infrastructure_failure is False
    assert error.process_exitcode == -11


def test_hypre_child_exit_outside_action_remains_infrastructure_failure() -> None:
    class ExitedProcess:
        @staticmethod
        def poll() -> int:
            return -11

    session = object.__new__(HypreNativeBackendSession)
    session.watchdog = None
    session.process = ExitedProcess()
    session._action_open = False
    session._stderr_tail = lambda: ""

    error = session._resource_or_process_error(
        stage="session_prelaunch", cause=EOFError("native event pipe closed")
    )

    assert error.failure_type == "native_process_failure"
    assert error.infrastructure_failure is True
    assert error.process_exitcode == -11


def test_native_process_exitcode_is_read_only_from_private_receipts() -> None:
    audit = {
        "worker": {
            "private_receipts": [
                {
                    "payload": {
                        "failure_type": "native_action_crash",
                        "process_exitcode": -11,
                    }
                }
            ]
        }
    }

    assert _native_process_exitcode(audit) == -11
    assert _native_process_exitcode({}) == 0


def test_action_timeout_becomes_a_rejected_trusted_action() -> None:
    case = materialize_case(
        BenchmarkCaseSpec(
            case_id="timeout-case",
            generator="diagonal_dominant",
            params={"n": 8, "seed": 0},
        )
    )
    contract = WorkloadContract(
        contract_id="timeout-contract",
        execution_platform="autopcg_native_v1",
        regime="S",
        system_count=1,
        rhs_count=1,
        target_tolerance=1e-8,
        coverage_threshold=1.0,
        admissible_solvers=["direct"],
        admissible_preconditioners=["none"],
        available_backends=["superlu_serial_session"],
        peak_memory_bytes=2**30,
        per_action_timeout_sec=1.0,
        workload_deadline_sec=60.0,
        proposal_budget=2,
        trusted_execution_budget=2,
    )
    audit = {
        "controller": {
            "violation": {"kind": "action_timeout", "observed": 1.1, "limit": 1.0},
            "resource_snapshot": {
                "peak_memory_bytes": 4096,
                "current_memory_bytes": 2048,
            },
        }
    }

    outcome = _native_action_timeout_outcome(
        audit=audit,
        cases=[case],
        contract=contract,
        proposal=_superlu_proposal(),
        member_offset=0,
    )

    assert outcome.accepted is False
    assert outcome.failure_label == "action_timeout"
    assert outcome.action_worker_timed_out is True
    assert outcome.action_worker_wall_time_sec == pytest.approx(1.1)
    assert outcome.member_feedback[0]["accepted"] is False


@pytest.mark.parametrize(
    "violation_kind",
    ["memory_limit", "memory_limit_event", "memory_oom_event"],
)
def test_memory_termination_becomes_a_rejected_trusted_action(
    violation_kind: str,
) -> None:
    case = materialize_case(
        BenchmarkCaseSpec(
            case_id="memory-case",
            generator="diagonal_dominant",
            params={"n": 8, "seed": 0},
        )
    )
    contract = WorkloadContract(
        contract_id="memory-contract",
        execution_platform="autopcg_native_v1",
        regime="S",
        system_count=1,
        rhs_count=1,
        target_tolerance=1e-8,
        coverage_threshold=1.0,
        admissible_solvers=["direct"],
        admissible_preconditioners=["none"],
        available_backends=["superlu_serial_session"],
        peak_memory_bytes=2**30,
        per_action_timeout_sec=1.0,
        workload_deadline_sec=60.0,
        proposal_budget=2,
        trusted_execution_budget=2,
    )
    audit = {
        "controller": {
            "violation": {"kind": violation_kind, "observed": 1, "limit": 0},
            "resource_snapshot": {
                "action_elapsed_wall_sec": 0.25,
                "peak_memory_bytes": 2**30,
                "current_memory_bytes": 2048,
            },
        }
    }

    outcome = _native_action_memory_outcome(
        audit=audit,
        cases=[case],
        contract=contract,
        proposal=_superlu_proposal(),
        member_offset=0,
    )

    assert outcome.accepted is False
    assert outcome.failure_label == violation_kind
    assert outcome.feedback["failure_stage"] == "resource_contract"
    assert outcome.feedback["peak_rss_bytes"] == 2**30
    assert outcome.action_worker_wall_time_sec == pytest.approx(0.25)
    assert outcome.action_worker_timed_out is False
    assert outcome.member_feedback[0]["accepted"] is False


def test_controller_charges_timeout_then_allows_bounded_repair(monkeypatch) -> None:
    sessions = []

    class FakeNativeSession:
        def __init__(self, **_kwargs):
            self.ordinal = len(sessions)
            self.closed = False
            sessions.append(self)

        @property
        def lifecycle_state(self):
            return {
                "retained_setup_session_available": False,
                "clean_session_rebuild_required": True,
                "cross_matrix_setup_reuse_supported": False,
            }

        @property
        def failure_audit(self):
            return {
                "controller": {
                    "violation": {
                        "kind": "action_timeout",
                        "observed": 0.0001,
                        "limit": 0.00005,
                    },
                    "resource_snapshot": {
                        "peak_memory_bytes": 4096,
                        "current_memory_bytes": 2048,
                    },
                }
            }

        def lifecycle_violation(self, _proposal):
            return None

        def execute(self, _proposal):
            if self.ordinal == 0:
                raise TrustedWorkloadResourceError("action timeout")
            return NativeActionEvidence(
                public_event={"event_kind": "group_completed", "phase": "terminal"},
                public_card={
                    "verified_feedback": {
                        "latest_action": {
                            "failure": None,
                            "time": {
                                "setup_sec": 0.0001,
                                "solve_sec": 0.0001,
                                "verify_sec": 0.0001,
                                "numerical_accounted_sec": 0.0003,
                            },
                        }
                    }
                },
                public_result={
                    "contract_satisfied": True,
                    "coverage_satisfied": True,
                    "coverage": 1.0,
                    "coverage_threshold": 1.0,
                    "accepted_rhs_count": 1,
                    "rhs_results": [],
                    "time": {"numerical_accounted_sec": 0.0003},
                    "memory": {"peak_bytes": 4096, "current_bytes": 2048},
                    "resource_contract": {"satisfied": True},
                    "terminal_reason": "coverage_satisfied",
                },
                private_audit={},
                action={},
                target_ordinals=(0,),
                action_rhs_results=(
                    {
                        "ordinal": 0,
                        "status": "success",
                        "accepted": True,
                        "true_relative_residual": 1e-12,
                        "iterations": 1,
                    },
                ),
            )

        def close(self):
            self.closed = True

    monkeypatch.setattr(
        "agentic_solver.formal_protocol.unified_runtime.TrustedWorkloadWorkerSession",
        FakeNativeSession,
    )
    first = _superlu_proposal()
    second_payload = first.model_dump(mode="json")
    second_payload["action"]["configuration"]["column_ordering"] = "mmd_at_plus_a"
    workload = FormalWorkload(
        workload_id="timeout-repair",
        contract=WorkloadContract(
            contract_id="timeout-repair",
            execution_platform="autopcg_native_v1",
            regime="S",
            system_count=1,
            rhs_count=1,
            target_tolerance=1e-8,
            coverage_threshold=1.0,
            admissible_solvers=["direct"],
            admissible_preconditioners=["none"],
            available_backends=["superlu_serial_session"],
            peak_memory_bytes=2**30,
            per_action_timeout_sec=0.00005,
            workload_deadline_sec=60.0,
            proposal_budget=2,
            trusted_execution_budget=2,
        ),
        case_specs=[
            BenchmarkCaseSpec(
                case_id="timeout-repair-case",
                generator="diagonal_dominant",
                params={"n": 8, "seed": 0},
            )
        ],
        rhs_seeds=[0],
    )
    result = run_formal_workload(
        run_id="timeout-repair",
        protocol_sha256="a" * 64,
        arm_id="structured_free_parent",
        workload=workload,
        proposer=ScriptedFormalProposer(
            [
                json.dumps(first.model_dump(mode="json")),
                json.dumps(second_payload),
            ]
        ),
        epsilon_b=1e-15,
    )

    assert result.satisfied is True
    assert len(result.run.proposals) == 2
    assert len(result.run.executions) == 2
    assert result.run.executions[0].failure_label == "action_timeout"
    assert result.run.executions[0].action_worker_timed_out is True
    assert result.run.executions[1].accepted is True
    assert all(session.closed for session in sessions)


def test_controller_charges_memory_termination_then_allows_bounded_repair(
    monkeypatch,
) -> None:
    sessions = []

    class FakeNativeSession:
        def __init__(self, **_kwargs):
            self.ordinal = len(sessions)
            self.closed = False
            sessions.append(self)

        @property
        def lifecycle_state(self):
            return {
                "retained_setup_session_available": False,
                "clean_session_rebuild_required": True,
                "cross_matrix_setup_reuse_supported": False,
            }

        @property
        def failure_audit(self):
            return {
                "controller": {
                    "violation": {
                        "kind": "memory_oom_event",
                        "observed": 1,
                        "limit": 0,
                    },
                    "resource_snapshot": {
                        "action_elapsed_wall_sec": 0.0001,
                        "peak_memory_bytes": 2**30,
                        "current_memory_bytes": 2048,
                    },
                }
            }

        def lifecycle_violation(self, _proposal):
            return None

        def execute(self, _proposal):
            if self.ordinal == 0:
                raise TrustedWorkloadResourceError("memory OOM")
            return NativeActionEvidence(
                public_event={"event_kind": "group_completed", "phase": "terminal"},
                public_card={
                    "verified_feedback": {
                        "latest_action": {
                            "failure": None,
                            "time": {
                                "setup_sec": 0.0001,
                                "solve_sec": 0.0001,
                                "verify_sec": 0.0001,
                                "numerical_accounted_sec": 0.0003,
                            },
                        }
                    }
                },
                public_result={
                    "contract_satisfied": True,
                    "coverage_satisfied": True,
                    "coverage": 1.0,
                    "coverage_threshold": 1.0,
                    "accepted_rhs_count": 1,
                    "rhs_results": [],
                    "time": {"numerical_accounted_sec": 0.0003},
                    "memory": {"peak_bytes": 4096, "current_bytes": 2048},
                    "resource_contract": {"satisfied": True},
                    "terminal_reason": "coverage_satisfied",
                },
                private_audit={},
                action={},
                target_ordinals=(0,),
                action_rhs_results=(
                    {
                        "ordinal": 0,
                        "status": "success",
                        "accepted": True,
                        "true_relative_residual": 1e-12,
                        "iterations": 1,
                    },
                ),
            )

        def close(self):
            self.closed = True

    monkeypatch.setattr(
        "agentic_solver.formal_protocol.unified_runtime.TrustedWorkloadWorkerSession",
        FakeNativeSession,
    )
    first = _superlu_proposal()
    second_payload = first.model_dump(mode="json")
    second_payload["action"]["configuration"]["column_ordering"] = "mmd_at_plus_a"
    workload = FormalWorkload(
        workload_id="memory-repair",
        contract=WorkloadContract(
            contract_id="memory-repair",
            execution_platform="autopcg_native_v1",
            regime="S",
            system_count=1,
            rhs_count=1,
            target_tolerance=1e-8,
            coverage_threshold=1.0,
            admissible_solvers=["direct"],
            admissible_preconditioners=["none"],
            available_backends=["superlu_serial_session"],
            peak_memory_bytes=2**30,
            per_action_timeout_sec=1.0,
            workload_deadline_sec=60.0,
            proposal_budget=2,
            trusted_execution_budget=2,
        ),
        case_specs=[
            BenchmarkCaseSpec(
                case_id="memory-repair-case",
                generator="diagonal_dominant",
                params={"n": 8, "seed": 0},
            )
        ],
        rhs_seeds=[0],
    )
    result = run_formal_workload(
        run_id="memory-repair",
        protocol_sha256="a" * 64,
        arm_id="structured_free_parent",
        workload=workload,
        proposer=ScriptedFormalProposer(
            [
                json.dumps(first.model_dump(mode="json")),
                json.dumps(second_payload),
            ]
        ),
        epsilon_b=1e-15,
    )

    assert result.satisfied is True
    assert len(result.run.proposals) == 2
    assert len(result.run.executions) == 2
    assert result.run.executions[0].failure_label == "memory_oom_event"
    assert result.run.executions[0].failure_category == "memory"
    assert result.run.executions[1].accepted is True
    assert all(session.closed for session in sessions)


def _write_proc_entry(proc_root: Path, pid: int, *, name: str, state: str, ppid: int) -> None:
    entry = proc_root / str(pid)
    entry.mkdir(parents=True)
    (entry / "comm").write_text(f"{name}\n", encoding="utf-8")
    (entry / "stat").write_text(
        f"{pid} ({name}) {state} {ppid} 0 0 0\n", encoding="utf-8"
    )


def test_formal_container_requires_clean_pid1_reaper(tmp_path: Path) -> None:
    marker = tmp_path / ".dockerenv"
    marker.touch()
    proc_root = tmp_path / "proc"
    _write_proc_entry(proc_root, 1, name="docker-init", state="S", ppid=0)

    _validate_formal_process_reaper(
        proc_root=proc_root, container_marker=marker
    )

    _write_proc_entry(proc_root, 42, name="dead-child", state="Z", ppid=1)
    with pytest.raises(RuntimeError, match="unreaped PID 1 children"):
        _validate_formal_process_reaper(
            proc_root=proc_root, container_marker=marker
        )


def test_formal_container_rejects_nonreaping_pid1(tmp_path: Path) -> None:
    marker = tmp_path / ".dockerenv"
    marker.touch()
    proc_root = tmp_path / "proc"
    _write_proc_entry(proc_root, 1, name="sleep", state="S", ppid=0)

    with pytest.raises(RuntimeError, match="requires a PID 1 child reaper"):
        _validate_formal_process_reaper(
            proc_root=proc_root, container_marker=marker
        )

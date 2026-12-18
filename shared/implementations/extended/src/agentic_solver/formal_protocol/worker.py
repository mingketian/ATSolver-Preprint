"""Spawn-isolated formal workload execution and retained-RSS accounting."""

from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import os
import platform
import resource
import sys
import time
from importlib import metadata
from typing import Any, Literal

from agentic_solver.formal_protocol.proposer import FormalProposer
from agentic_solver.formal_protocol.cost_model import summarize_formal_costs
from agentic_solver.formal_protocol.multi_agent import EvaluationReflectionAgent, FormalAgentTrace
from agentic_solver.formal_protocol.environment import numeric_environment_snapshot
from agentic_solver.formal_protocol.schemas import (
    FormalWorkerAudit,
    FormalWorkload,
    FormalWorkloadRunResult,
    IsolatedFormalWorkloadResult,
    HistoryVisibility,
    FormalLifecycleIntent,
    SeededRepairProtocol,
    SequentialATSolverProtocol,
    StopPolicy,
)
from agentic_solver.formal_protocol.unified_runtime import run_formal_workload


def environment_fingerprint() -> str:
    payload = {
        "python": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "packages": {name: _package_version(name) for name in ("numpy", "scipy", "pyamg", "pydantic")},
        "numerical_thread_environment": numeric_environment_snapshot(),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def run_formal_workload_isolated(
    *,
    run_id: str,
    protocol_sha256: str,
    arm_id: str,
    workload: FormalWorkload,
    proposer: FormalProposer,
    epsilon_b: float,
    retrieved_experience: list[dict[str, Any]] | None = None,
    matrix_render_statistics: dict[str, Any] | None = None,
    initial_public_history: list[dict[str, Any]] | None = None,
    history_visibility: HistoryVisibility = "structured",
    stop_on_first_accepted: bool = True,
    freeze_public_budget_state: bool = False,
    validate_setup_fingerprint: bool = True,
    required_lifecycle: FormalLifecycleIntent | None = None,
    required_lifecycle_schedule: tuple[FormalLifecycleIntent, ...] | None = None,
    seeded_repair_protocol: SeededRepairProtocol | None = None,
    sequential_atsolver_protocol: SequentialATSolverProtocol | None = None,
    independent_candidate_width: int | None = None,
    stop_policy: StopPolicy = "terminal",
    worker_timeout_sec: float,
    selection_objective: Literal["deployment_time", "solve_time"] = "deployment_time",
    fixed_proposal_horizon: bool = False,
    allowed_action_sha256s: tuple[str, ...] | None = None,
) -> IsolatedFormalWorkloadResult:
    """Run one workload-arm pair in a fresh spawned process."""
    if worker_timeout_sec <= 0.0:
        raise ValueError("worker_timeout_sec must be positive")
    context = mp.get_context("spawn")
    result_reader, result_writer = context.Pipe(duplex=False)
    process = context.Process(
        target=_worker_entry,
        kwargs={
            "result_connection": result_writer,
            "run_id": run_id,
            "protocol_sha256": protocol_sha256,
            "arm_id": arm_id,
            "workload_payload": workload.model_dump(mode="json"),
            "proposer": proposer,
            "epsilon_b": epsilon_b,
            "retrieved_experience": retrieved_experience,
            "matrix_render_statistics": matrix_render_statistics,
            "initial_public_history": initial_public_history,
            "history_visibility": history_visibility,
            "stop_on_first_accepted": stop_on_first_accepted,
            "freeze_public_budget_state": freeze_public_budget_state,
            "validate_setup_fingerprint": validate_setup_fingerprint,
            "required_lifecycle": required_lifecycle.model_dump(mode="json") if required_lifecycle else None,
            "required_lifecycle_schedule": (
                [item.model_dump(mode="json") for item in required_lifecycle_schedule]
                if required_lifecycle_schedule is not None
                else None
            ),
            "seeded_repair_protocol": (
                seeded_repair_protocol.model_dump(mode="json")
                if seeded_repair_protocol is not None
                else None
            ),
            "sequential_atsolver_protocol": (
                sequential_atsolver_protocol.model_dump(mode="json")
                if sequential_atsolver_protocol is not None
                else None
            ),
            "stop_policy": stop_policy,
            "independent_candidate_width": independent_candidate_width,
            "selection_objective": selection_objective,
            "fixed_proposal_horizon": fixed_proposal_horizon,
            "allowed_action_sha256s": allowed_action_sha256s,
        },
    )
    started = time.monotonic()
    process.start()
    result_writer.close()
    deadline = started + worker_timeout_sec
    payload = None
    while payload is None:
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            break
        # Drain while the child is alive. Joining before reading can deadlock
        # when a large result fills the pipe. A one-way Connection avoids the
        # named semaphores used by multiprocessing.Queue, which are not stable
        # across nested spawn workers on some Linux/Slurm installations.
        if result_reader.poll(min(0.05, remaining)):
            try:
                payload = result_reader.recv()
            except EOFError:
                break
        elif not process.is_alive():
            if result_reader.poll(min(0.2, max(remaining, 0.01))):
                try:
                    payload = result_reader.recv()
                except EOFError:
                    pass
            break
    process.join(timeout=max(0.0, deadline - time.monotonic()))
    elapsed = time.monotonic() - started
    if payload is None and process.is_alive():
        process.terminate()
        process.join(timeout=5.0)
        result_reader.close()
        return IsolatedFormalWorkloadResult(
            worker_audit=FormalWorkerAudit(
                environment_fingerprint_sha256=environment_fingerprint(),
                worker_pid=process.pid,
                wall_time_sec=elapsed,
                timed_out=True,
            ),
            worker_error="worker_timeout",
        )
    if payload is None:
        result_reader.close()
        return IsolatedFormalWorkloadResult(
            worker_audit=FormalWorkerAudit(
                environment_fingerprint_sha256=environment_fingerprint(),
                worker_pid=process.pid,
                wall_time_sec=elapsed,
            ),
            worker_error=f"worker_exited_without_result:exitcode={process.exitcode}",
        )
    if process.is_alive():
        process.terminate()
        process.join(timeout=5.0)
        result_reader.close()
        return IsolatedFormalWorkloadResult(
            worker_audit=FormalWorkerAudit(
                environment_fingerprint_sha256=environment_fingerprint(),
                worker_pid=process.pid,
                wall_time_sec=elapsed,
                timed_out=True,
            ),
            worker_error="worker_cleanup_timeout_after_result",
        )
    result_reader.close()
    audit_payload = dict(payload["worker_audit"])
    audit_payload["wall_time_sec"] = elapsed
    return IsolatedFormalWorkloadResult(
        result=(FormalWorkloadRunResult.model_validate(payload["result"]) if payload.get("result") else None),
        worker_audit=FormalWorkerAudit.model_validate(audit_payload),
        worker_error=payload.get("worker_error"),
    )


def _worker_entry(
    *,
    result_connection,
    run_id: str,
    protocol_sha256: str,
    arm_id: str,
    workload_payload: dict[str, Any],
    proposer: FormalProposer,
    epsilon_b: float,
    retrieved_experience: list[dict[str, Any]] | None,
    matrix_render_statistics: dict[str, Any] | None,
    initial_public_history: list[dict[str, Any]] | None,
    history_visibility: HistoryVisibility,
    stop_on_first_accepted: bool,
    freeze_public_budget_state: bool,
    validate_setup_fingerprint: bool,
    required_lifecycle: dict[str, Any] | None,
    required_lifecycle_schedule: list[dict[str, Any]] | None,
    seeded_repair_protocol: dict[str, Any] | None,
    sequential_atsolver_protocol: dict[str, Any] | None,
    independent_candidate_width: int | None,
    stop_policy: StopPolicy,
    selection_objective: Literal["deployment_time", "solve_time"] = "deployment_time",
    fixed_proposal_horizon: bool = False,
    allowed_action_sha256s: tuple[str, ...] | None = None,
) -> None:
    rss_start = _current_rss_bytes()
    started = time.monotonic()
    result = None
    error = None
    try:
        result = run_formal_workload(
            run_id=run_id,
            protocol_sha256=protocol_sha256,
            arm_id=arm_id,
            workload=FormalWorkload.model_validate(workload_payload),
            proposer=proposer,
            epsilon_b=epsilon_b,
            retrieved_experience=retrieved_experience,
            matrix_render_statistics=matrix_render_statistics,
            initial_public_history=initial_public_history,
            history_visibility=history_visibility,
            stop_on_first_accepted=stop_on_first_accepted,
            freeze_public_budget_state=freeze_public_budget_state,
            selection_objective=selection_objective,
            fixed_proposal_horizon=fixed_proposal_horizon,
            allowed_action_sha256s=allowed_action_sha256s,
            validate_setup_fingerprint=validate_setup_fingerprint,
            required_lifecycle=(FormalLifecycleIntent.model_validate(required_lifecycle) if required_lifecycle else None),
            required_lifecycle_schedule=(
                tuple(
                    FormalLifecycleIntent.model_validate(item)
                    for item in required_lifecycle_schedule
                )
                if required_lifecycle_schedule is not None
                else None
            ),
            seeded_repair_protocol=(
                SeededRepairProtocol.model_validate(seeded_repair_protocol)
                if seeded_repair_protocol is not None
                else None
            ),
            sequential_atsolver_protocol=(
                SequentialATSolverProtocol.model_validate(sequential_atsolver_protocol)
                if sequential_atsolver_protocol is not None
                else None
            ),
            stop_policy=stop_policy,
            independent_candidate_width=independent_candidate_width,
        )
    except Exception as exc:
        error = f"{type(exc).__name__}:{exc}"
    rss_final = _current_rss_bytes()
    peak = _peak_rss_bytes()
    if result is not None:
        result = _apply_worker_peak_memory_contract(
            result,
            workload=FormalWorkload.model_validate(workload_payload),
            peak_rss_bytes=peak,
        )
    try:
        result_connection.send(
            {
                "result": result.model_dump(mode="json") if result else None,
                "worker_error": error,
                "worker_audit": FormalWorkerAudit(
                    environment_fingerprint_sha256=environment_fingerprint(),
                    worker_pid=os.getpid(),
                    rss_start_bytes=rss_start,
                    rss_final_bytes=rss_final,
                    peak_rss_bytes=peak,
                    retained_rss_bytes=(max(0, rss_final - rss_start) if rss_start is not None and rss_final is not None else None),
                    wall_time_sec=time.monotonic() - started,
                ).model_dump(mode="json"),
            }
        )
    finally:
        result_connection.close()


def _apply_worker_peak_memory_contract(
    result: FormalWorkloadRunResult,
    *,
    workload: FormalWorkload,
    peak_rss_bytes: int | None,
) -> FormalWorkloadRunResult:
    """Apply only process-peak contracts at the outer-worker boundary.

    Incremental/estimated numerical contracts are already enforced per action;
    the outer Python worker remains reported but cannot invalidate those V6
    scopes through interpreter/import overhead.
    """
    budget = workload.contract.peak_memory_bytes
    action_peak = result.run.physical_cost.peak_rss_bytes
    observed_peaks = [value for value in (peak_rss_bytes, action_peak) if value is not None]
    combined_peak = max(observed_peaks) if observed_peaks else None
    physical = result.run.physical_cost.model_copy(update={"peak_rss_bytes": combined_peak})
    if budget is None:
        return result.model_copy(update={"run": result.run.model_copy(update={"physical_cost": physical})})
    if workload.contract.memory_contract_scope != "process_peak_rss":
        return result.model_copy(update={"run": result.run.model_copy(update={"physical_cost": physical})})

    unavailable = combined_peak is None
    exceeded = combined_peak is not None and combined_peak > budget
    if not unavailable and not exceeded:
        return result.model_copy(update={"run": result.run.model_copy(update={"physical_cost": physical})})

    failure_label = (
        "worker_peak_rss_measurement_unavailable"
        if unavailable
        else "worker_peak_rss_contract_exceeded"
    )
    physical = physical.model_copy(update={"time_to_first_verified_solution_sec": None})
    executions = [
        execution.model_copy(
            update={
                "accepted": False,
                "failure_label": (
                    failure_label
                    if execution.accepted
                    or execution.failure_label in {None, "", "none", "accepted"}
                    else execution.failure_label
                ),
                "peak_rss_bytes": combined_peak,
            }
        )
        for execution in result.run.executions
    ]
    run = result.run.model_copy(
        update={
            "executions": executions,
            "physical_cost": physical,
            "terminal_outcome": "verification_failed",
        }
    )
    terminal_feedback = {
        **result.terminal_feedback,
        "accepted": False,
        "failure_label": failure_label,
        "failure_stage": "resource_contract",
        "peak_rss_bytes": combined_peak,
        "peak_rss_budget_bytes": budget,
        "selected_incumbent_numerical_cost_sec": None,
    }
    member_feedback = [
        {
            **row,
            "accepted": False,
            "failure_label": (
                failure_label
                if bool(row.get("accepted", False))
                or row.get("failure_label") in {None, "", "none", "accepted"}
                else row.get("failure_label")
            ),
            "failure_stage": (
                "resource_contract"
                if bool(row.get("accepted", False))
                else row.get("failure_stage")
            ),
        }
        for row in result.member_feedback
    ]
    lifecycle_events = [
        event.model_copy(update={"accepted": False, "committed_to_sequence": False})
        for event in result.lifecycle_events
    ]
    cost_summary = summarize_formal_costs(
        run=run,
        accepted_action_sha256=None,
        accepted_action_sha256s=[],
        deployment_repetitions=workload.contract.deployment_repetitions,
    )
    reflection_summary = EvaluationReflectionAgent(FormalAgentTrace()).reflect(
        run=run,
        policy_decisions=result.policy_decisions,
        selected_action_sha256s=[],
    )
    terminal_feedback["charged_search_numerical_cost_sec"] = (
        cost_summary.charged_search_numerical_cost_sec
    )
    return result.model_copy(
        update={
            "run": run,
            "satisfied": False,
            "accepted_action_sha256": None,
            "accepted_action_sha256s": [],
            "member_feedback": member_feedback,
            "lifecycle_events": lifecycle_events,
            "reflection_summary": reflection_summary,
            "terminal_feedback": terminal_feedback,
            "cost_summary": cost_summary,
        }
    )


def _current_rss_bytes() -> int | None:
    try:
        import psutil

        return int(psutil.Process().memory_info().rss)
    except Exception:
        return None


def _peak_rss_bytes() -> int | None:
    try:
        value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        return value if sys.platform == "darwin" else value * 1024
    except Exception:
        return None


def _package_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None

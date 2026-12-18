"""Unified fail-closed formal controller for S, M, and Q workloads."""

from __future__ import annotations

import hashlib
import math
import multiprocessing as mp
import time
import resource
import sys
from functools import partial
from itertools import pairwise
from pathlib import Path
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass, field, replace
from typing import Any, Literal

from agentic_solver.backends.registry import DEFAULT_BACKEND_REGISTRY
from agentic_solver.formal_protocol.action_identity import public_action_prompt_projection
from agentic_solver.formal_protocol.ledger import FormalRunLedger
from agentic_solver.formal_protocol.coverage import compute_weighted_coverage
from agentic_solver.formal_protocol.fingerprints import sparse_matrix_fingerprint
from agentic_solver.formal_protocol.feedback import project_scalar_feedback
from agentic_solver.formal_protocol.lifecycle_policy import (
    validate_lifecycle as _validate_lifecycle,
)
from agentic_solver.formal_protocol.manifest import formal_proposal_sha256
from agentic_solver.formal_protocol.multi_agent import (
    DiagnosisHandoff,
    FormalMultiAgentSystem,
    strictly_improves_incumbent as _evaluation_strictly_improves_incumbent,
)
from agentic_solver.formal_protocol.projector import project_public_feedback, project_workload_card
from agentic_solver.formal_protocol.proposer import (
    FormalProposer,
    native_schema_error_field_names,
)
from agentic_solver.formal_protocol.policy_gate import materialize_and_validate_action
from agentic_solver.formal_protocol.native_actions import (
    NATIVE_EXECUTION_PLATFORM,
    native_preconditioner_name,
    native_solver_name,
)
from agentic_solver.formal_protocol.native_execution import (
    NativeActionEvidence,
    NativeDriverSettings,
    PrivateVerifiedSolutionBundle,
    TrustedWorkloadWorkerSession,
)
from agentic_solver.formal_protocol.seeded_repair import (
    continuation_count as seeded_continuation_count,
    decision_context as seeded_repair_decision_context,
    primary_frontier_anchor as seeded_primary_frontier_anchor,
    seed_phase_complete as seeded_seed_phase_complete,
    unit_search_complete,
)
from agentic_solver.formal_protocol.sequential_policy import (
    decision_state as sequential_decision_state,
)
from agentic_solver.formal_protocol.schemas import (
    ExecutionCharge,
    FormalActionProposal,
    FormalLifecycleEvent,
    FormalLifecycleIntent,
    HistoryVisibility,
    FormalWorkload,
    FormalWorkloadRunResult,
    ProposalCharge,
    PrivateProviderAttemptRecord,
    PrivateProposalRecord,
    SeededRepairProtocol,
    SequentialATSolverProtocol,
    StopPolicy,
)
from agentic_solver.formal_protocol.verifier import validate_formal_solution
from agentic_solver.matrix_cases.rhs import case_with_rhs_seed
from agentic_solver.profiling.matrix_profile import profile_matrix
from agentic_solver.schemas import WorkflowSpec
from agentic_solver.validation.failures import classify_failure
from agentic_solver.tracing.append_audit import append_private_audit
from agentic_linear_solver.trusted_workload_worker import (
    TrustedWorkloadRemoteError,
    TrustedWorkloadResourceError,
)


@dataclass
class _TrustedActionOutcome:
    accepted: bool
    preprocess_time_sec: float | None
    setup_time_sec: float | None
    solve_time_sec: float | None
    verify_time_sec: float | None
    peak_rss_bytes: int | None
    memory_estimate_bytes: int | None
    matvec_count: int | None
    preconditioner_apply_count: int | None
    factor_nnz: int | None
    fill_ratio: float | None
    worst_true_relative_residual: float | None
    failure_label: str
    feedback: dict[str, Any]
    member_feedback: list[dict[str, Any]]
    lifecycle_events: list[FormalLifecycleEvent]
    iteration_count: int | None = None
    member_residual_histories: list[list[float]] = field(default_factory=list)
    action_worker_wall_time_sec: float | None = None
    action_worker_startup_time_sec: float | None = None
    action_worker_numerical_time_sec: float | None = None
    action_worker_exitcode: int | None = None
    action_worker_error_type: str | None = None
    action_worker_timed_out: bool = False
    baseline_rss_bytes: int | None = None
    incremental_peak_rss_bytes: int | None = None
    retained_rss_bytes: int | None = None
    verified_solutions: list[Any | None] | None = None
    private_verified_solution_bundle: PrivateVerifiedSolutionBundle | None = None

    def __post_init__(self) -> None:
        feedback_accepted = self.feedback.get("accepted")
        if feedback_accepted is not None and bool(feedback_accepted) != self.accepted:
            raise ValueError("trusted outcome acceptance disagrees with public feedback")
        if self.accepted and self.failure_label != "none":
            raise ValueError("accepted trusted outcome must use failure_label=none")
        if not self.accepted and self.failure_label in {"", "none", "accepted"}:
            raise ValueError("rejected trusted outcome requires a real failure label")


def _native_evidence_to_outcome(
    *,
    evidence: NativeActionEvidence,
    cases: list[Any],
    contract,
    proposal: FormalActionProposal,
    member_offset: int,
) -> _TrustedActionOutcome:
    """Project Trusted Workload Worker evidence into the formal ledger."""

    result = evidence.public_result
    card_feedback = dict(evidence.public_card.get("verified_feedback") or {})
    latest = dict(card_feedback.get("latest_action") or {})
    latest_time = dict(latest.get("time") or {})
    memory = dict(result.get("memory") or {})
    resource_contract = dict(result.get("resource_contract") or {})
    # The teacher result is cumulative for the workload.  Record only members
    # targeted by this action so M repair history does not duplicate outcomes
    # from earlier actions.
    rhs_results = list(evidence.action_rhs_results)
    accepted = bool(result.get("contract_satisfied", False))
    numerical_coverage_satisfied = result.get("coverage_satisfied") is True
    failure = dict(latest.get("failure") or {})
    event_kind = str(evidence.public_event.get("event_kind") or "")
    native_gate_rejected = event_kind == "proposal_rejected"
    rejected_statuses = [
        str(row.get("status") or "unknown")
        for row in rhs_results
        if not bool(row.get("accepted", False))
    ]
    if accepted:
        failure_label = "none"
    elif native_gate_rejected:
        failure_label = "native_trusted_gate_rejection"
    elif numerical_coverage_satisfied and not resource_contract.get("satisfied", False):
        failure_label = "resource_contract_unsatisfied"
    else:
        failure_label = str(
            failure.get("failure_type")
            or (rejected_statuses[0] if rejected_statuses else None)
            or result.get("terminal_reason")
            or "coverage_shortfall"
        )
    failure_stage = str(failure.get("stage") or _failure_stage(failure_label))
    weights = list(contract.coverage_weights or [1.0] * (contract.system_count * contract.rhs_count))
    if contract.regime == "Q":
        weights = weights[member_offset : member_offset + contract.rhs_count]
    member_feedback: list[dict[str, Any]] = []
    lifecycle_events: list[FormalLifecycleEvent] = []
    residuals: list[float] = []
    iteration_count = 0
    for local_index, row in enumerate(rhs_results):
        member_ordinal = int(row.get("ordinal", local_index))
        member_accepted = bool(row.get("accepted", False))
        residual = _finite_nonnegative_float(row.get("true_relative_residual"))
        if residual is not None:
            residuals.append(residual)
        iterations = int(row.get("iterations") or 0)
        iteration_count += iterations
        member_failure = (
            "none"
            if member_accepted
            else failure_label
            if native_gate_rejected
            else str(row.get("status") or failure_label)
        )
        weight = weights[member_ordinal] if member_ordinal < len(weights) else 1.0
        member_feedback.append(
            project_public_feedback(
                {
                    "member_index": member_offset + member_ordinal,
                    "accepted": member_accepted,
                    "failure_label": member_failure,
                    "failure_stage": _failure_stage(member_failure),
                    "true_relative_residual": residual,
                    "residual_ratio_to_target": (
                        residual / contract.target_tolerance if residual is not None else None
                    ),
                    "iterations": iterations,
                    "coverage_weight": weight,
                    "coverage_numerator_contribution": weight if member_accepted else 0.0,
                }
            )
        )
        lifecycle_events.append(
            FormalLifecycleEvent(
                member_index=member_offset + member_ordinal,
                matrix_fingerprint_sha256=sparse_matrix_fingerprint(
                    cases[member_ordinal].A
                ),
                setup_operation=proposal.lifecycle.setup_operation,
                krylov_recycle_dimension=proposal.lifecycle.krylov_recycle_dimension,
                setup_validity_checked=proposal.lifecycle.setup_operation
                in {"reuse_same_matrix", "reuse_previous_matrix"},
                initial_guess_used=proposal.lifecycle.initial_guess == "previous_verified_solution",
                source_previous_member_verified=(
                    proposal.lifecycle.initial_guess == "previous_verified_solution"
                ),
                accepted=member_accepted,
            )
        )
    accepted_count = sum(bool(row.get("accepted", False)) for row in rhs_results)
    member_count = len(rhs_results)
    failure_counts = Counter(
        str(row.get("status") or "unknown")
        for row in rhs_results
        if not bool(row.get("accepted", False))
    )
    feedback = project_public_feedback(
        {
            "accepted": accepted,
            "failure_label": failure_label,
            "failure_stage": failure_stage,
            "true_relative_residual": max(residuals) if residuals else None,
            "residual_ratio_to_target": (
                max(residuals) / contract.target_tolerance if residuals else None
            ),
            "iterations": iteration_count,
            "preprocess_time_sec": float(latest_time.get("preprocess_sec") or 0.0)
            + float(latest_time.get("transfer_sec") or 0.0)
            + float(latest_time.get("unattributed_sec") or 0.0),
            "setup_time_sec": float(latest_time.get("setup_sec") or 0.0),
            "solve_time_sec": float(latest_time.get("solve_sec") or 0.0),
            "verify_time_sec": float(latest_time.get("verify_sec") or 0.0),
            "peak_rss_bytes": memory.get("peak_bytes"),
            "achieved_coverage": result.get("coverage"),
            "required_coverage": result.get("coverage_threshold"),
            "coverage_scope": "native_trusted_workload_unit",
            "member_count": member_count,
            "accepted_member_count": accepted_count,
            "rejected_member_count": max(0, member_count - accepted_count),
            "failure_label_counts": dict(sorted(failure_counts.items())),
        }
    )
    preprocess = float(latest_time.get("preprocess_sec") or 0.0) + float(
        latest_time.get("transfer_sec") or 0.0
    ) + float(latest_time.get("unattributed_sec") or 0.0)
    return _TrustedActionOutcome(
        accepted=accepted,
        preprocess_time_sec=preprocess,
        setup_time_sec=float(latest_time.get("setup_sec") or 0.0),
        solve_time_sec=float(latest_time.get("solve_sec") or 0.0),
        verify_time_sec=float(latest_time.get("verify_sec") or 0.0),
        peak_rss_bytes=(int(memory["peak_bytes"]) if memory.get("peak_bytes") is not None else None),
        memory_estimate_bytes=None,
        iteration_count=iteration_count,
        matvec_count=None,
        preconditioner_apply_count=None,
        factor_nnz=None,
        fill_ratio=None,
        member_residual_histories=[],
        worst_true_relative_residual=max(residuals) if residuals else None,
        failure_label=failure_label,
        feedback=feedback,
        member_feedback=member_feedback,
        lifecycle_events=lifecycle_events,
        action_worker_wall_time_sec=float(
            latest_time.get("worker_action_wall_sec")
            or latest_time.get("numerical_accounted_sec")
            or 0.0
        ),
        action_worker_startup_time_sec=None,
        action_worker_numerical_time_sec=float(
            latest_time.get("numerical_accounted_sec") or 0.0
        ),
        action_worker_exitcode=_native_process_exitcode(evidence.private_audit),
        retained_rss_bytes=(
            int(memory["current_bytes"]) if memory.get("current_bytes") is not None else None
        ),
        verified_solutions=(
            [
                value
                if index < len(rhs_results)
                and bool(rhs_results[index].get("accepted", False))
                else None
                for index, value in enumerate(evidence.verified_solution_values)
            ]
            if evidence.verified_solution_values
            else [None] * len(rhs_results)
        ),
        private_verified_solution_bundle=evidence.private_verified_solution_bundle,
    )


def _native_process_exitcode(audit: dict[str, Any]) -> int:
    worker = dict(audit.get("worker") or {})
    for receipt in reversed(list(worker.get("private_receipts") or [])):
        payload = dict(receipt.get("payload") or {})
        value = payload.get("process_exitcode")
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    return 0


def _native_action_timeout_outcome(
    *,
    audit: dict[str, Any],
    cases: list[Any],
    contract,
    proposal: FormalActionProposal,
    member_offset: int,
    fallback_worker_wall_time_sec: float | None = None,
) -> _TrustedActionOutcome:
    return _native_action_resource_outcome(
        audit=audit,
        cases=cases,
        contract=contract,
        proposal=proposal,
        member_offset=member_offset,
        allowed_violation_kinds=frozenset({"action_timeout", "workload_timeout"}),
        fallback_worker_wall_time_sec=fallback_worker_wall_time_sec,
    )


def _native_action_memory_outcome(
    *,
    audit: dict[str, Any],
    cases: list[Any],
    contract,
    proposal: FormalActionProposal,
    member_offset: int,
) -> _TrustedActionOutcome:
    return _native_action_resource_outcome(
        audit=audit,
        cases=cases,
        contract=contract,
        proposal=proposal,
        member_offset=member_offset,
        allowed_violation_kinds=frozenset(
            {"memory_limit", "memory_limit_event", "memory_oom_event"}
        ),
    )


def _native_action_resource_outcome(
    *,
    audit: dict[str, Any],
    cases: list[Any],
    contract,
    proposal: FormalActionProposal,
    member_offset: int,
    allowed_violation_kinds: frozenset[str],
    fallback_worker_wall_time_sec: float | None = None,
) -> _TrustedActionOutcome:
    controller = dict(audit.get("controller") or {})
    violation = dict(controller.get("violation") or {})
    violation_kind = str(violation.get("kind") or "")
    if violation_kind not in allowed_violation_kinds:
        raise ValueError(
            "native resource outcome requires one of "
            f"{sorted(allowed_violation_kinds)}, observed {violation_kind!r}"
        )
    observed = _finite_nonnegative_float(violation.get("observed"))
    snapshot = dict(controller.get("resource_snapshot") or {})
    peak_memory = snapshot.get("peak_memory_bytes")
    current_memory = snapshot.get("current_memory_bytes")
    timed_out = violation_kind in {"action_timeout", "workload_timeout"}
    failure_stage = "execution_runtime" if timed_out else "resource_contract"
    action_elapsed = _finite_nonnegative_float(
        snapshot.get("action_elapsed_wall_sec")
    )
    if action_elapsed is None and violation_kind == "action_timeout":
        action_elapsed = observed
    if action_elapsed is None:
        # A workload violation's observed value is the entire retained-session
        # lifetime, not this action. Never charge earlier Q work a second time.
        action_elapsed = _finite_nonnegative_float(fallback_worker_wall_time_sec)
    solve_elapsed = action_elapsed if violation_kind == "action_timeout" else None
    weights = list(
        contract.coverage_weights
        or [1.0] * (contract.system_count * contract.rhs_count)
    )
    if contract.regime == "Q":
        weights = weights[member_offset : member_offset + contract.rhs_count]
    member_feedback: list[dict[str, Any]] = []
    lifecycle_events: list[FormalLifecycleEvent] = []
    for local_index, case in enumerate(cases):
        weight = weights[local_index] if local_index < len(weights) else 1.0
        member_feedback.append(
            project_public_feedback(
                {
                    "member_index": member_offset + local_index,
                    "accepted": False,
                    "failure_label": violation_kind,
                    "failure_stage": failure_stage,
                    "coverage_weight": weight,
                    "coverage_numerator_contribution": 0.0,
                }
            )
        )
        lifecycle_events.append(
            FormalLifecycleEvent(
                member_index=member_offset + local_index,
                matrix_fingerprint_sha256=sparse_matrix_fingerprint(case.A),
                setup_operation=proposal.lifecycle.setup_operation,
                krylov_recycle_dimension=proposal.lifecycle.krylov_recycle_dimension,
                setup_validity_checked=False,
                initial_guess_used=(
                    proposal.lifecycle.initial_guess == "previous_verified_solution"
                ),
                source_previous_member_verified=(
                    proposal.lifecycle.initial_guess == "previous_verified_solution"
                ),
                accepted=False,
            )
        )
    feedback = project_public_feedback(
        {
            "accepted": False,
            "failure_label": violation_kind,
            "failure_stage": failure_stage,
            "solve_time_sec": solve_elapsed,
            "peak_rss_bytes": peak_memory,
            "achieved_coverage": 0.0,
            "required_coverage": contract.coverage_threshold,
            "coverage_scope": "native_trusted_workload_unit",
            "member_count": len(cases),
            "accepted_member_count": 0,
            "rejected_member_count": len(cases),
            "failure_label_counts": {violation_kind: len(cases)},
        }
    )
    return _TrustedActionOutcome(
        accepted=False,
        preprocess_time_sec=None,
        setup_time_sec=None,
        solve_time_sec=solve_elapsed,
        verify_time_sec=None,
        peak_rss_bytes=(int(peak_memory) if peak_memory is not None else None),
        memory_estimate_bytes=None,
        iteration_count=None,
        matvec_count=None,
        preconditioner_apply_count=None,
        factor_nnz=None,
        fill_ratio=None,
        member_residual_histories=[],
        worst_true_relative_residual=None,
        failure_label=violation_kind,
        feedback=feedback,
        member_feedback=member_feedback,
        lifecycle_events=lifecycle_events,
        action_worker_wall_time_sec=action_elapsed,
        action_worker_numerical_time_sec=action_elapsed,
        action_worker_exitcode=None,
        action_worker_error_type="TrustedWorkloadResourceError",
        action_worker_timed_out=timed_out,
        retained_rss_bytes=(
            int(current_memory) if current_memory is not None else None
        ),
        verified_solutions=None,
    )


def _native_q_transition_failure_outcome(
    *,
    cases: list[Any],
    contract: Any,
    proposal: FormalActionProposal,
    member_offset: int,
    worker_wall_time_sec: float,
    failure_label: str = "q_native_lifecycle_transition_failure",
    resource_audit: dict[str, Any] | None = None,
) -> _TrustedActionOutcome:
    """Charge a rejected Q state transition without inventing a fallback.

    A missing/rank-deficient prior Arnoldi basis is a legitimate, bounded
    outcome of the recycling arm.  The trusted worker rejects it before a
    solve; the formal runtime records that rejection instead of aborting the
    entire workload process or silently rebuilding a fresh setup.
    """

    weights = list(
        contract.coverage_weights
        or [1.0] * (contract.system_count * contract.rhs_count)
    )
    weights = weights[member_offset : member_offset + contract.rhs_count]
    resource_snapshot = dict(
        dict((resource_audit or {}).get("controller") or {}).get("resource_snapshot")
        or {}
    )
    member_feedback: list[dict[str, Any]] = []
    lifecycle_events: list[FormalLifecycleEvent] = []
    for local_index, case in enumerate(cases):
        weight = weights[local_index] if local_index < len(weights) else 1.0
        member_feedback.append(
            project_public_feedback(
                {
                    "member_index": member_offset + local_index,
                    "accepted": False,
                    "failure_label": failure_label,
                    "failure_stage": "execution_setup",
                    "coverage_weight": weight,
                    "coverage_numerator_contribution": 0.0,
                }
            )
        )
        lifecycle_events.append(
            FormalLifecycleEvent(
                member_index=member_offset + local_index,
                matrix_fingerprint_sha256=sparse_matrix_fingerprint(case.A),
                setup_operation=proposal.lifecycle.setup_operation,
                krylov_recycle_dimension=(
                    proposal.lifecycle.krylov_recycle_dimension
                ),
                setup_validity_checked=resource_audit is None,
                initial_guess_used=False,
                source_previous_member_verified=True,
                accepted=False,
            )
        )
    feedback = project_public_feedback(
        {
            "accepted": False,
            "failure_label": failure_label,
            "failure_stage": "execution_setup",
            "peak_rss_bytes": resource_snapshot.get("peak_memory_bytes"),
            "achieved_coverage": 0.0,
            "required_coverage": contract.coverage_threshold,
            "coverage_scope": "native_trusted_workload_unit",
            "member_count": len(cases),
            "accepted_member_count": 0,
            "rejected_member_count": len(cases),
            "failure_label_counts": {failure_label: len(cases)},
        }
    )
    return _TrustedActionOutcome(
        accepted=False,
        preprocess_time_sec=None,
        setup_time_sec=None,
        solve_time_sec=None,
        verify_time_sec=None,
        peak_rss_bytes=resource_snapshot.get("peak_memory_bytes"),
        memory_estimate_bytes=None,
        iteration_count=None,
        matvec_count=None,
        preconditioner_apply_count=None,
        factor_nnz=None,
        fill_ratio=None,
        member_residual_histories=[],
        worst_true_relative_residual=None,
        failure_label=failure_label,
        feedback=feedback,
        member_feedback=member_feedback,
        lifecycle_events=lifecycle_events,
        action_worker_wall_time_sec=worker_wall_time_sec,
        action_worker_numerical_time_sec=worker_wall_time_sec,
        action_worker_exitcode=None,
        action_worker_error_type=(
            "TrustedWorkloadResourceError" if resource_audit is not None
            else "TrustedWorkloadRemoteError"
        ),
        action_worker_timed_out=failure_label in {"action_timeout", "workload_timeout"},
        verified_solutions=None,
    )


@dataclass(frozen=True)
class _QSeededCandidate:
    proposal_index: int
    execution_index: int
    action_sha256: str
    outcome: _TrustedActionOutcome
    native_session: TrustedWorkloadWorkerSession | None = None


def run_formal_workload(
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
    selection_objective: Literal["deployment_time", "solve_time"] = "deployment_time",
    fixed_proposal_horizon: bool = False,
    allowed_action_sha256s: tuple[str, ...] | None = None,
) -> FormalWorkloadRunResult:
    """Run any formal regime through one proposal, accounting, and verification loop."""
    if not isinstance(epsilon_b, (int, float)) or not math.isfinite(float(epsilon_b)) or epsilon_b <= 0.0:
        raise ValueError("epsilon_b must be finite and positive")
    started = time.monotonic()
    contract = workload.contract
    if selection_objective not in {"deployment_time", "solve_time"}:
        raise ValueError("unknown incumbent selection objective")
    if selection_objective == "solve_time":
        if contract.regime != "S" or contract.rhs_count != 1 or contract.system_count != 1:
            raise ValueError("solve-time selection requires single-RHS Regime S")
    if fixed_proposal_horizon and (contract.regime not in {"S", "M"} or contract.system_count != 1):
        raise ValueError("fixed proposal horizon requires a single-system Regime S or M")
    if allowed_action_sha256s is not None and (
        not allowed_action_sha256s or len(set(allowed_action_sha256s)) != len(allowed_action_sha256s)
        or any(not isinstance(value, str) or len(value) != 64 for value in allowed_action_sha256s)
    ):
        raise ValueError("allowed action hashes must be a nonempty unique SHA256 portfolio")
    if fixed_proposal_horizon and seeded_repair_protocol is not None:
        raise ValueError("fixed proposal horizon cannot override a seeded repair schedule")
    if required_lifecycle is not None and required_lifecycle_schedule is not None:
        raise ValueError("lifecycle intervention and lifecycle schedule are mutually exclusive")
    if required_lifecycle_schedule is not None:
        if contract.regime != "Q":
            raise ValueError("a lifecycle schedule is only defined for Regime Q")
        if len(required_lifecycle_schedule) != contract.system_count:
            raise ValueError("Q lifecycle schedule must contain one intervention per system")
    if seeded_repair_protocol is not None:
        if history_visibility != "structured":
            raise ValueError("seeded repair requires structured public history")
        if stop_policy != "trusted_admissibility":
            raise ValueError("seeded repair requires trusted STOP admissibility")
        required_units = contract.system_count if contract.regime == "Q" else 1
        required_slots = required_units * seeded_repair_protocol.proposals_per_unit
        if contract.proposal_budget != required_slots:
            raise ValueError("seeded repair proposal budget must equal the frozen per-unit schedule")
        if contract.trusted_execution_budget != required_slots:
            raise ValueError("seeded repair execution budget must equal the frozen proposal schedule")
        if (
            seeded_repair_protocol.scheduling_rule
            != "shared_sequential_full_history_v1"
        ):
            raise ValueError(
                "depth-major branch-local seeded repair is superseded and audit-only"
            )
        if sequential_atsolver_protocol is None:
            raise ValueError(
                "seeded ATSolver requires the shared sequential controller"
            )
    if independent_candidate_width is not None:
        if independent_candidate_width < 1:
            raise ValueError("independent candidate width must be positive")
        if stop_policy != "independent_abstention":
            raise ValueError("independent candidates require abstention-only STOP semantics")
        if contract.regime == "Q":
            required_slots = contract.system_count * independent_candidate_width
            if contract.proposal_budget != required_slots:
                raise ValueError("Q independent candidate budget must equal width per position")
            if contract.trusted_execution_budget != required_slots:
                raise ValueError("Q independent execution budget must equal width per position")
    if seeded_repair_protocol is not None and independent_candidate_width is not None:
        raise ValueError("seeded repair and independent-only selection are mutually exclusive")
    if sequential_atsolver_protocol is not None:
        if history_visibility != "structured":
            raise ValueError("sequential ATSolver requires structured public history")
        if stop_policy != "trusted_admissibility":
            raise ValueError("sequential ATSolver requires trusted STOP admissibility")
        if independent_candidate_width is not None:
            raise ValueError(
                "sequential ATSolver is mutually exclusive with independent-only search"
            )
        if contract.regime == "Q" and contract.proposal_budget < contract.system_count:
            raise ValueError("Q sequential ATSolver requires at least one proposal per position")
    agents = FormalMultiAgentSystem()
    analysis = agents.matrix_analysis.analyze(
        workload=workload,
        materialize_workload=_materialize_workload_cases,
    )
    private_cases = analysis.private_cases
    profiles = analysis.profiles
    workload_summary = analysis.workload_summary
    analysis_time_sec = analysis.elapsed_sec
    ledger = FormalRunLedger(
        run_id=run_id,
        protocol_sha256=protocol_sha256,
        workload_id=workload.workload_id,
        contract_id=contract.contract_id,
        arm_id=arm_id,
    )
    public_history: list[dict[str, Any]] = list(initial_public_history or [])
    last_public_feedback: dict[str, Any] = {}
    all_member_feedback: list[dict[str, Any]] = []
    all_lifecycle_events: list[FormalLifecycleEvent] = []
    private_proposals: list[PrivateProposalRecord] = []
    private_provider_attempts: list[PrivateProviderAttemptRecord] = []
    public_cards = []
    attempted_workflow_ids: list[str] = []
    seen_actions: set[str] = set()
    remaining_executions = contract.trusted_execution_budget
    terminal_outcome = "budget_exhausted"
    accepted_action: str | None = None
    best_accepted_feedback: dict[str, Any] | None = None
    best_accepted_cost = float("inf")
    any_accepted = False
    time_to_first_verified_solution_sec: float | None = None
    selected_action_sha256s: list[str] = []
    q_system_index = 0
    q_previous_verified_solutions: list[Any | None] = [None] * contract.rhs_count
    q_private_verified_solution_bundle: PrivateVerifiedSolutionBundle | None = None
    q_prior_committed_policy: dict[str, Any] | None = None
    q_coordinate_system_sha256: str | None = None
    if contract.regime == "Q":
        dimensions = {int(case.A.shape[0]) for case in private_cases}
        if len(dimensions) != 1:
            raise ValueError("Q warm-start semantics require a stable coordinate dimension")
        q_coordinate_system_sha256 = hashlib.sha256(
            (
                "atsolver-q-coordinate-system-v1\0"
                f"{workload.workload_id}\0{next(iter(dimensions))}"
            ).encode("utf-8")
        ).hexdigest()
    q_committed_member_feedback: list[dict[str, Any]] = []
    q_global_coverage = None
    trusted_session: _TrustedActionSession | None = None
    native_session: TrustedWorkloadWorkerSession | None = None
    repair_handoff: DiagnosisHandoff | None = None
    q_seeded_candidates: list[_QSeededCandidate] = []

    def commit_ready_q_deferred_unit(*, at_terminal_boundary: bool = False) -> str:
        nonlocal accepted_action
        nonlocal any_accepted
        nonlocal last_public_feedback
        nonlocal q_previous_verified_solutions
        nonlocal q_private_verified_solution_bundle
        nonlocal q_prior_committed_policy
        nonlocal q_system_index
        nonlocal repair_handoff
        nonlocal terminal_outcome
        nonlocal time_to_first_verified_solution_sec
        nonlocal native_session
        if contract.regime != "Q" or (
            seeded_repair_protocol is None and independent_candidate_width is None
        ):
            return "not_applicable"
        seeded_ready = bool(
            seeded_repair_protocol is not None
            and unit_search_complete(
                protocol=seeded_repair_protocol,
                public_history=public_history,
                sequence_position=q_system_index,
            )
        )
        independent_ready = bool(
            independent_candidate_width is not None
            and len(ledger.proposals)
            >= (q_system_index + 1) * independent_candidate_width
        )
        has_deferred_candidates = bool(q_seeded_candidates)
        if not seeded_ready and not independent_ready and not (
            at_terminal_boundary and has_deferred_candidates
        ):
            return "not_ready"
        prior_terminal_outcome = terminal_outcome
        accepted_candidates = [
            candidate for candidate in q_seeded_candidates if candidate.outcome.accepted
        ]
        if not accepted_candidates:
            all_lifecycle_events.extend(
                event.model_copy(update={"committed_to_sequence": False})
                for candidate in q_seeded_candidates
                for event in candidate.outcome.lifecycle_events
            )
            for candidate in q_seeded_candidates:
                if candidate.native_session is not None:
                    candidate.native_session.close()
            q_seeded_candidates.clear()
            if not at_terminal_boundary:
                terminal_outcome = _terminal_from_feedback(last_public_feedback)
            return "failed"
        selected = min(
            accepted_candidates,
            key=lambda candidate: (
                _known_action_component_cost(candidate.outcome),
                candidate.proposal_index,
                candidate.action_sha256,
            ),
        )
        for candidate in q_seeded_candidates:
            all_lifecycle_events.extend(
                event.model_copy(
                    update={
                        "committed_to_sequence": candidate is selected,
                    }
                )
                for event in candidate.outcome.lifecycle_events
            )
            if (
                candidate.native_session is not None
                and candidate.native_session is not selected.native_session
            ):
                candidate.native_session.close()
        if native_session is not None and native_session is not selected.native_session:
            native_session.close()
        native_session = selected.native_session
        selected_action_sha256s.append(selected.action_sha256)
        q_committed_member_feedback.extend(selected.outcome.member_feedback)
        q_previous_verified_solutions = list(
            selected.outcome.verified_solutions or [None] * contract.rhs_count
        )
        q_private_verified_solution_bundle = (
            selected.outcome.private_verified_solution_bundle
        )
        q_prior_committed_policy = _committed_policy_record(
            public_history,
            action_sha256=selected.action_sha256,
            sequence_position=q_system_index,
        )
        last_public_feedback = selected.outcome.feedback
        accepted_action = selected.action_sha256
        source_position = q_system_index
        q_system_index += 1
        q_seeded_candidates.clear()
        repair_handoff = None
        if q_system_index == contract.system_count:
            any_accepted = True
            terminal_outcome = "accepted"
            if time_to_first_verified_solution_sec is None:
                time_to_first_verified_solution_sec = time.monotonic() - started
            return "complete"
        terminal_outcome = (
            prior_terminal_outcome if at_terminal_boundary else "execution_failed"
        )
        agents.trace.handoff(
            source_agent_id=agents.evaluation_reflection.agent_id,
            source_agent_role=agents.evaluation_reflection.agent_role,
            target_agent_id=agents.recommendation.agent_id,
            handoff_type="selected_sequence_position_to_next_recommendation",
            evidence={
                "completed_sequence_position": source_position,
                "next_sequence_position": q_system_index,
                "selected_proposal_index": selected.proposal_index,
            },
            proposal_index=selected.proposal_index,
            execution_index=selected.execution_index,
            sequence_position=q_system_index,
        )
        return "advanced"

    agents.trace.handoff(
        source_agent_id=agents.matrix_analysis.agent_id,
        source_agent_role=agents.matrix_analysis.agent_role,
        target_agent_id=agents.recommendation.agent_id,
        handoff_type="analysis_to_initial_recommendation",
        evidence={"regime": contract.regime, "profile_count": len(profiles)},
        sequence_position=(0 if contract.regime == "Q" else None),
    )

    for proposal_index in range(contract.proposal_budget):
        q_commit_status = commit_ready_q_deferred_unit()
        if q_commit_status in {"complete", "failed"}:
            break
        if _workload_deadline_exceeded(started, contract, ledger):
            terminal_outcome = "workload_deadline_exceeded"
            break
        if fixed_proposal_horizon and remaining_executions <= 0:
            terminal_outcome = "budget_exhausted"
            break
        spent_provider_cost = sum(item.provider_cost_usd for item in ledger.proposals)
        remaining_provider_cost = (
            None
            if contract.provider_cost_budget_usd is None
            else max(0.0, contract.provider_cost_budget_usd - spent_provider_cost)
        )
        active_offset = q_system_index * contract.rhs_count if contract.regime == "Q" else 0
        active_profiles = (
            profiles[active_offset : active_offset + contract.rhs_count]
            if contract.regime == "Q"
            else profiles
        )
        active_cases = (
            private_cases[active_offset : active_offset + contract.rhs_count]
            if contract.regime == "Q"
            else private_cases
        )
        active_sequence_position = q_system_index if contract.regime == "Q" else None
        seed_phase_done = bool(
            seeded_repair_protocol is not None
            and seeded_seed_phase_complete(
                protocol=seeded_repair_protocol,
                public_history=public_history,
                sequence_position=active_sequence_position,
            )
        )
        current_unit_incumbent_exists = (
            any(candidate.outcome.accepted for candidate in q_seeded_candidates)
            if contract.regime == "Q" and seeded_repair_protocol is not None
            else accepted_action is not None
        )
        effective_repair_handoff = repair_handoff
        if seeded_repair_protocol is not None and seed_phase_done:
            completed_continuations = seeded_continuation_count(
                public_history=public_history,
                sequence_position=active_sequence_position,
            )
            if completed_continuations == 0:
                # Independent roots have no causal order. Start continuation
                # from the verified incumbent, or from the highest-ranked
                # trusted frontier failure when no root was accepted.
                effective_repair_handoff = None
                if not current_unit_incumbent_exists:
                    anchor = seeded_primary_frontier_anchor(
                        protocol=seeded_repair_protocol,
                        public_history=public_history,
                        sequence_position=active_sequence_position,
                    )
                    if anchor is not None:
                        anchor_feedback = dict(anchor.get("feedback") or {})
                        if anchor_feedback:
                            effective_repair_handoff = DiagnosisHandoff(
                                feedback=anchor_feedback,
                                proposal_index=int(anchor.get("proposal_index", 0)),
                                sequence_position=active_sequence_position,
                            )
        sequential_state = (
            sequential_decision_state(
                protocol=sequential_atsolver_protocol,
                public_history=public_history,
                proposal_index=proposal_index,
                sequence_position=active_sequence_position,
                regime=contract.regime,
                fixing_handoff_available=effective_repair_handoff is not None,
                incumbent_exists=current_unit_incumbent_exists,
                remaining_proposals=contract.proposal_budget - proposal_index,
                remaining_executions=remaining_executions,
                remaining_q_units=contract.system_count - q_system_index,
            )
            if sequential_atsolver_protocol is not None
            and (seeded_repair_protocol is None or seed_phase_done)
            else None
        )
        search_context = (
            seeded_repair_decision_context(
                protocol=seeded_repair_protocol,
                public_history=public_history,
                proposal_index=proposal_index,
                sequence_position=active_sequence_position,
                initial_remaining_proposals=seeded_repair_protocol.initial_width,
                sequential_state=sequential_state,
                handoff_feedback=(
                    dict(effective_repair_handoff.feedback)
                    if effective_repair_handoff is not None
                    else None
                ),
                handoff_proposal_index=(
                    effective_repair_handoff.proposal_index
                    if effective_repair_handoff is not None
                    else None
                ),
            )
            if seeded_repair_protocol is not None
            else None
        )
        if search_context is not None and getattr(search_context, "terminal", False):
            terminal_outcome = (
                "accepted"
                if any_accepted
                else _terminal_from_feedback(last_public_feedback)
            )
            break
        visible_history = (
            search_context.visible_history if search_context is not None else public_history
        )
        policy_handoff = effective_repair_handoff
        if search_context is not None:
            policy_handoff = (
                DiagnosisHandoff(
                    feedback=search_context.handoff_feedback,
                    proposal_index=int(
                        search_context.history_metadata.get("anchor_proposal_index")
                        if search_context.history_metadata.get("anchor_proposal_index") is not None
                        else max(0, proposal_index - 1)
                    ),
                    sequence_position=(q_system_index if contract.regime == "Q" else None),
                )
                if search_context.active_policy_agent == "fixing"
                else None
            )
        active_policy_agent = "fixing" if policy_handoff is not None else "recommendation"
        agent_handoff_state = (
            {
                key: policy_handoff.feedback.get(key)
                for key in (
                    "failure_label",
                    "failure_stage",
                    "diagnosis_category",
                    "revision_priority_1",
                    "revision_priority_2",
                    "stop_recommended",
                )
                if policy_handoff.feedback.get(key) is not None
            }
            if policy_handoff is not None
            else {"handoff_type": "analysis_or_verified_state_to_recommendation"}
        )
        frozen_seed_state = bool(
            freeze_public_budget_state
            or (search_context is not None and search_context.phase == "independent_seed")
        )
        active_required_lifecycle = (
            required_lifecycle_schedule[q_system_index]
            if required_lifecycle_schedule is not None
            else required_lifecycle
        )
        card = project_workload_card(
            profile=active_profiles[0],
            constraint_profiles=active_profiles,
            constraint_metadata=[case.metadata for case in active_cases],
            contract=contract,
            remaining_proposals=(
                (
                    seeded_repair_protocol.initial_width
                    if seeded_repair_protocol is not None
                    and search_context is not None
                    and search_context.phase == "independent_seed"
                    else independent_candidate_width
                    if independent_candidate_width is not None
                    else contract.proposal_budget
                )
                if frozen_seed_state
                else contract.proposal_budget - proposal_index
            ),
            remaining_executions=(
                (
                    seeded_repair_protocol.initial_width
                    if seeded_repair_protocol is not None
                    and search_context is not None
                    and search_context.phase == "independent_seed"
                    else independent_candidate_width
                    if independent_candidate_width is not None
                    else contract.trusted_execution_budget
                )
                if frozen_seed_state
                else remaining_executions
            ),
            remaining_provider_cost_budget_usd=(
                contract.provider_cost_budget_usd
                if frozen_seed_state
                else remaining_provider_cost
            ),
            public_history=visible_history,
            retrieved_experience=retrieved_experience,
            workload_summary=workload_summary,
            matrix_render_statistics=matrix_render_statistics,
            sequence_position=(q_system_index if contract.regime == "Q" else None),
            lifecycle_state=(
                {
                    "previous_verified_solution_available": any(
                        value is not None for value in q_previous_verified_solutions
                    ),
                    "cross_matrix_setup_reuse_supported": (
                        contract.execution_platform == NATIVE_EXECUTION_PLATFORM
                    ),
                    **(
                        {"krylov_recycling_supported": True}
                        if contract.execution_platform == NATIVE_EXECUTION_PLATFORM
                        else {}
                    ),
                    "remaining_systems_including_current": contract.system_count - q_system_index,
                    **(
                        native_session.lifecycle_state
                        if contract.execution_platform == NATIVE_EXECUTION_PLATFORM
                        and native_session is not None
                        else {
                            "retained_setup_session_available": False,
                            "clean_session_rebuild_required": True,
                        }
                        if contract.execution_platform == NATIVE_EXECUTION_PLATFORM
                        else {}
                    ),
                }
                if contract.regime == "Q"
                else {
                    **(
                        native_session.lifecycle_state
                        if contract.execution_platform == NATIVE_EXECUTION_PLATFORM
                        and native_session is not None
                        else {
                            "retained_setup_session_available": False,
                            "clean_session_rebuild_required": True,
                            "cross_matrix_setup_reuse_supported": False,
                        }
                        if contract.execution_platform == NATIVE_EXECUTION_PLATFORM
                        else {
                            "retained_setup_session_available": bool(
                                trusted_session is not None and trusted_session.available
                            ),
                            "clean_session_rebuild_required": bool(
                                trusted_session is not None and not trusted_session.available
                            ),
                            "cross_matrix_setup_reuse_supported": False,
                        }
                    )
                }
                if contract.regime == "M"
                else None
            ),
            active_policy_agent=active_policy_agent,
            agent_handoff_state=agent_handoff_state,
            prior_committed_policy=(
                q_prior_committed_policy if contract.regime == "Q" else None
            ),
            required_lifecycle_intervention=active_required_lifecycle,
            remaining_workload_deadline_sec=(
                contract.workload_deadline_sec
                if frozen_seed_state
                else _remaining_workload_deadline(started, contract, ledger)
            ),
            search_protocol_state=(
                search_context.public_state
                if search_context is not None
                else sequential_state.public_state
                if sequential_state is not None
                else None
            ),
        )
        public_cards.append(card)
        history_metadata = (
            dict(search_context.history_metadata)
            if search_context is not None
            else dict(sequential_state.history_metadata)
            if sequential_state is not None
            else {
                "proposal_index": proposal_index,
                "sequence_position": (q_system_index if contract.regime == "Q" else None),
            }
        )
        if policy_handoff is None:
            policy_agent = agents.recommendation
            proposal_result = policy_agent.propose(
                proposer=proposer,
                card=card,
                proposal_index=proposal_index,
                sequence_position=(q_system_index if contract.regime == "Q" else None),
            )
        else:
            policy_agent = agents.fixing
            proposal_result = policy_agent.propose(
                proposer=proposer,
                card=card,
                diagnosis=policy_handoff,
                proposal_index=proposal_index,
                sequence_position=(q_system_index if contract.regime == "Q" else None),
            )
        private_provider_attempts.append(
            PrivateProviderAttemptRecord(
                proposal_index=proposal_index,
                status=proposal_result.status,
                raw_text_sha256=proposal_result.raw_text_sha256,
                error_message=proposal_result.error_message,
                provider_trace=dict(proposal_result.provider_trace or {}),
            )
        )
        append_private_audit(
            "AGENTIC_SOLVER_RUNTIME_AUDIT_LOG",
            {
                "event": "proposal_received",
                "run_id": run_id,
                "arm_id": arm_id,
                "proposal_index": proposal_index,
                "status": proposal_result.status,
                "raw_text_sha256": proposal_result.raw_text_sha256,
                "proposal_error_category": _proposal_error_category(proposal_result),
                "proposal_error_message_sha256": (
                    hashlib.sha256(proposal_result.error_message.encode("utf-8")).hexdigest()
                    if proposal_result.error_message
                    else None
                ),
                "provider_trace": dict(proposal_result.provider_trace or {}),
            },
        )
        (
            provider_latency,
            input_tokens,
            output_tokens,
            provider_cost,
            provider_cost_known,
            provider_trace_present,
            provider_status,
            provider_name,
            provider_model,
        ) = _provider_accounting(
            proposal_result.provider_trace,
            proposal_origin=proposal_result.proposal_origin,
        )
        if proposal_result.status == "not_applicable":
            if proposal_result.proposal_origin != "deterministic_control":
                raise RuntimeError("only deterministic controls may declare not_applicable")
            terminal_outcome = "not_applicable"
            last_public_feedback = project_public_feedback(
                {
                    "accepted": False,
                    "failure_label": "not_applicable",
                    "failure_stage": "applicability",
                    "diagnosis_category": "not_applicable",
                    "policy_violation": proposal_result.error_message,
                    "stop_recommended": True,
                }
            )
            append_private_audit(
                "AGENTIC_SOLVER_RUNTIME_AUDIT_LOG",
                {
                    "event": "workload_arm_not_applicable",
                    "run_id": run_id,
                    "arm_id": arm_id,
                    "reason": proposal_result.error_message,
                },
            )
            agents.trace.handoff(
                source_agent_id=policy_agent.agent_id,
                source_agent_role=policy_agent.agent_role,
                target_agent_id=agents.evaluation_reflection.agent_id,
                handoff_type="not_applicable_to_evaluation",
                evidence={"proposal_index": proposal_index},
                proposal_index=proposal_index,
                sequence_position=(q_system_index if contract.regime == "Q" else None),
            )
            break
        provider_budget_unverifiable = (
            contract.provider_cost_budget_usd is not None and provider_trace_present and not provider_cost_known
        )
        provider_budget_exceeded = (
            contract.provider_cost_budget_usd is not None
            and sum(item.provider_cost_usd for item in ledger.proposals) + provider_cost
            > contract.provider_cost_budget_usd
        )
        deadline_exceeded_after_proposal = _workload_deadline_exceeded(started, contract, ledger)
        if proposal_result.status != "parsed" or proposal_result.proposal is None:
            raw_hash = proposal_result.raw_text_sha256
            ledger.charge_proposal(
                ProposalCharge(
                    proposal_index=proposal_index,
                    policy_sha256=raw_hash,
                    proposed_action_sha256s=[raw_hash],
                    parse_status=(
                        "not_received" if proposal_result.status == "provider_failed" else "malformed"
                    ),
                    legality_status="not_checked",
                    provider_latency_sec=provider_latency,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    provider_cost_usd=provider_cost,
                    provider_cost_known=provider_cost_known,
                    provider_trace_present=provider_trace_present,
                    provider_status=provider_status,
                    provider_name=provider_name,
                    provider_model=provider_model,
                    proposal_origin=proposal_result.proposal_origin,
                    **_proposal_search_fields(history_metadata),
                    terminal_outcome=(
                        "unaffordable"
                        if provider_budget_unverifiable
                        or provider_budget_exceeded
                        or deadline_exceeded_after_proposal
                        else ("provider_failed" if proposal_result.status == "provider_failed" else "malformed")
                    ),
                )
            )
            terminal_outcome = (
                "workload_deadline_exceeded"
                if deadline_exceeded_after_proposal
                else "proposal_unaffordable"
                if provider_budget_unverifiable or provider_budget_exceeded
                else ("provider_failed" if proposal_result.status == "provider_failed" else "proposal_invalid")
            )
            if provider_budget_unverifiable or provider_budget_exceeded or deadline_exceeded_after_proposal:
                break
            if history_visibility == "structured":
                trace_status = str(
                    dict(proposal_result.provider_trace or {}).get("status") or ""
                )
                grammar_failure = (
                    proposal_result.status == "malformed" or trace_status == "parse_error"
                )
                schema_error_fields = (
                    native_schema_error_field_names(
                        str(proposal_result.error_message or "")
                    )
                    if grammar_failure
                    else []
                )
                last_public_feedback = project_public_feedback(
                    {
                        "accepted": False,
                        "failure_label": (
                            "proposal_grammar_failure"
                            if grammar_failure
                            else "provider_call_failure"
                        ),
                        "failure_stage": (
                            "proposal_parsing" if grammar_failure else "provider_call"
                        ),
                        "diagnosis_category": (
                            "proposal_grammar_failure"
                            if grammar_failure
                            else "provider_call_failure"
                        ),
                        "revision_priority_1": (
                            (
                                "correct_declared_typed_fields:"
                                + ",".join(schema_error_fields)
                            )
                            if schema_error_fields
                            else "satisfy_exact_typed_tool_contract"
                            if grammar_failure
                            else "submit_a_new_typed_decision_only_if_budget_remains"
                        ),
                        "revision_priority_2": (
                            "do_not_infer_or_execute_the_unparsed_action"
                            if grammar_failure
                            else "preserve_the_last_trusted_numerical_search_state"
                        ),
                        "stop_recommended": False,
                    }
                )
                _append_nonaction_history(
                    public_history,
                    last_public_feedback,
                    history_visibility,
                    metadata=history_metadata,
                )
                repair_handoff = agents.diagnosis.accept_preclassified(
                    feedback=last_public_feedback,
                    proposal_index=proposal_index,
                    sequence_position=(q_system_index if contract.regime == "Q" else None),
                )
                agents.trace.handoff(
                    source_agent_id=agents.diagnosis.agent_id,
                    source_agent_role=agents.diagnosis.agent_role,
                    target_agent_id=agents.fixing.agent_id,
                    handoff_type="proposal_failure_to_fixing",
                    evidence={
                        "diagnosis_category": last_public_feedback.get("diagnosis_category")
                    },
                    proposal_index=proposal_index,
                    sequence_position=(q_system_index if contract.regime == "Q" else None),
                )
            continue

        proposal = proposal_result.proposal
        proposal_hash = formal_proposal_sha256(proposal)
        private_proposals.append(
            PrivateProposalRecord(
                proposal_index=proposal_index,
                proposal_sha256=proposal_hash,
                proposal=proposal,
                proposal_origin=proposal_result.proposal_origin,
            )
        )
        if deadline_exceeded_after_proposal:
            ledger.charge_proposal(
                _proposal_charge(
                    proposal_index,
                    proposal_hash,
                    provider_latency,
                    input_tokens,
                    output_tokens,
                    provider_cost,
                    provider_cost_known,
                    provider_trace_present,
                    provider_status,
                    provider_name,
                    provider_model,
                    proposal_origin=proposal_result.proposal_origin,
                    search_metadata=history_metadata,
                    legality="not_checked",
                    terminal="unaffordable",
                    affordable=False,
                )
            )
            terminal_outcome = "workload_deadline_exceeded"
            break
        if provider_budget_unverifiable or provider_budget_exceeded:
            ledger.charge_proposal(
                _proposal_charge(
                    proposal_index,
                    proposal_hash,
                    provider_latency,
                    input_tokens,
                    output_tokens,
                    provider_cost,
                    provider_cost_known,
                    provider_trace_present,
                    provider_status,
                    provider_name,
                    provider_model,
                    proposal_origin=proposal_result.proposal_origin,
                    search_metadata=history_metadata,
                    legality="not_checked",
                    terminal="unaffordable",
                    affordable=False,
                )
            )
            terminal_outcome = "proposal_unaffordable"
            break
        if proposal.kind == "stop":
            independent_abstention = bool(
                stop_policy == "independent_abstention"
                or (search_context is not None and search_context.phase == "independent_seed")
            )
            stop_admissible = _trusted_stop_admissible(
                contract=contract,
                any_accepted=any_accepted,
                q_system_index=q_system_index,
                remaining_proposals=max(0, contract.proposal_budget - proposal_index - 1),
                remaining_executions=remaining_executions,
                trusted_feedback=last_public_feedback,
                allow_success_stop=stop_on_first_accepted,
            )
            ledger.charge_proposal(
                _proposal_charge(
                    proposal_index,
                    proposal_hash,
                    provider_latency,
                    input_tokens,
                    output_tokens,
                    provider_cost,
                    provider_cost_known,
                    provider_trace_present,
                    provider_status,
                    provider_name,
                    provider_model,
                    proposal_origin=proposal_result.proposal_origin,
                    search_metadata=history_metadata,
                    legality="not_checked",
                    terminal="stop",
                )
            )
            agents.trace.handoff(
                source_agent_id=policy_agent.agent_id,
                source_agent_role=policy_agent.agent_role,
                target_agent_id=agents.evaluation_reflection.agent_id,
                handoff_type="stop_to_evaluation",
                evidence={"proposal_index": proposal_index},
                proposal_index=proposal_index,
                sequence_position=(q_system_index if contract.regime == "Q" else None),
            )
            if fixed_proposal_horizon:
                # A declared fixed-horizon intervention changes only the
                # stopping rule. STOP still costs one proposal, executes no
                # action, and supplies a real policy-level handoff so the full
                # sequential controller retains its normal revision state.
                last_public_feedback = project_public_feedback(
                    {
                        "accepted": False,
                        "failure_label": "policy_abstention",
                        "failure_stage": "policy_stop",
                        "diagnosis_category": "fixed_horizon_abstention",
                        "revision_priority_1": "submit_one_legal_action_if_budget_remains",
                        "revision_priority_2": "continue_remaining_charged_proposal_slots",
                        "stop_recommended": False,
                    }
                )
                _append_nonaction_history(
                    public_history,
                    last_public_feedback,
                    history_visibility,
                    metadata={**history_metadata, "decision_kind": "stop"},
                )
                repair_handoff = agents.diagnosis.accept_preclassified(
                    feedback=last_public_feedback,
                    proposal_index=proposal_index,
                    sequence_position=None,
                )
                terminal_outcome = "budget_exhausted"
                continue
            if independent_abstention:
                last_public_feedback = project_public_feedback(
                    {
                        "accepted": False,
                        "failure_label": "policy_abstention",
                        "failure_stage": "policy_stop",
                        "diagnosis_category": "independent_candidate_abstention",
                        "revision_priority_1": "none_for_independent_candidate",
                        "revision_priority_2": "continue_remaining_independent_candidates",
                        "stop_recommended": False,
                    }
                )
                _append_nonaction_history(
                    public_history,
                    last_public_feedback,
                    history_visibility,
                    metadata={**history_metadata, "decision_kind": "stop"},
                )
                terminal_outcome = "stopped"
                continue
            if stop_policy == "trusted_admissibility" and not stop_admissible:
                last_public_feedback = project_public_feedback(
                    {
                        "accepted": False,
                        "failure_label": "unsupported_stop",
                        "failure_stage": "policy_stop",
                        "diagnosis_category": "stop_not_admissible",
                        "revision_priority_1": "submit_one_legal_action_if_budget_remains",
                        "revision_priority_2": "do_not_stop_before_trusted_terminal_evidence",
                        "stop_recommended": False,
                    }
                )
                _append_nonaction_history(
                    public_history,
                    last_public_feedback,
                    history_visibility,
                    metadata={**history_metadata, "decision_kind": "stop"},
                )
                repair_handoff = agents.diagnosis.accept_preclassified(
                    feedback=last_public_feedback,
                    proposal_index=proposal_index,
                    sequence_position=(q_system_index if contract.regime == "Q" else None),
                )
                terminal_outcome = "budget_exhausted"
                continue
            terminal_outcome = "stopped"
            break
        seen_action_key = (
            f"q{q_system_index}:{proposal_hash}"
            if contract.regime == "Q"
            else (
                f"m:unit:{proposal_hash}"
                if contract.regime == "M"
                and contract.execution_platform == NATIVE_EXECUTION_PLATFORM
                else proposal_hash
            )
        )
        if seen_action_key in seen_actions:
            ledger.charge_proposal(
                _proposal_charge(
                    proposal_index,
                    proposal_hash,
                    provider_latency,
                    input_tokens,
                    output_tokens,
                    provider_cost,
                    provider_cost_known,
                    provider_trace_present,
                    provider_status,
                    provider_name,
                    provider_model,
                    proposal_origin=proposal_result.proposal_origin,
                    search_metadata=history_metadata,
                    legality="legal",
                    terminal="duplicate",
                    duplicate=True,
                )
            )
            repair_handoff = agents.diagnosis.diagnose(
                feedback={
                    "accepted": False,
                    "failure_label": "duplicate_action",
                    "failure_stage": "proposal_validation",
                },
                contract=contract,
                proposal_index=proposal_index,
                sequence_position=(q_system_index if contract.regime == "Q" else None),
            )
            last_public_feedback = project_public_feedback(repair_handoff.feedback)
            _append_history(
                public_history,
                proposal,
                last_public_feedback,
                history_visibility,
                metadata=history_metadata,
                action_sha256=proposal_hash,
            )
            terminal_outcome = "proposal_duplicate"
            agents.trace.handoff(
                source_agent_id=agents.diagnosis.agent_id,
                source_agent_role=agents.diagnosis.agent_role,
                target_agent_id=agents.fixing.agent_id,
                handoff_type="duplicate_diagnosis_to_fixing",
                evidence={"failure_label": "duplicate_action"},
                proposal_index=proposal_index,
                sequence_position=(q_system_index if contract.regime == "Q" else None),
            )
            continue
        seen_actions.add(seen_action_key)

        lifecycle_error = _validate_lifecycle(proposal, contract)
        if (
            lifecycle_error is None
            and contract.regime == "Q"
            and proposal.lifecycle is not None
            and proposal.lifecycle.initial_guess == "previous_verified_solution"
            and q_private_verified_solution_bundle is None
            and contract.execution_platform == NATIVE_EXECUTION_PLATFORM
        ):
            lifecycle_error = "previous_verified_solution_unavailable"
        if contract.execution_platform == NATIVE_EXECUTION_PLATFORM:
            if native_session is not None:
                lifecycle_error = lifecycle_error or native_session.lifecycle_violation(
                    proposal
                )
            elif proposal.lifecycle is not None:
                if proposal.lifecycle.setup_operation in {
                    "reuse_same_matrix",
                    "reuse_previous_matrix",
                }:
                    lifecycle_error = lifecycle_error or "native_setup_reuse_unavailable"
                elif proposal.lifecycle.rhs_per_setup > len(active_cases):
                    lifecycle_error = (
                        lifecycle_error
                        or "native_rhs_per_setup_exceeds_workload_unit"
                    )
        if (
            active_required_lifecycle is not None
            and proposal.lifecycle != active_required_lifecycle
        ):
            lifecycle_error = "assigned_lifecycle_intervention_mismatch"
        legality_error, workflow_spec = materialize_and_validate_action(
            proposal,
            proposal_hash,
            contract,
            active_profiles,
            [case.metadata for case in active_cases],
        )
        if lifecycle_error is not None:
            legality_error = lifecycle_error
        if allowed_action_sha256s is not None and proposal_hash not in allowed_action_sha256s:
            legality_error = "outside_frozen_action_portfolio"
        if legality_error is not None or workflow_spec is None:
            ledger.charge_proposal(
                _proposal_charge(
                    proposal_index,
                    proposal_hash,
                    provider_latency,
                    input_tokens,
                    output_tokens,
                    provider_cost,
                    provider_cost_known,
                    provider_trace_present,
                    provider_status,
                    provider_name,
                    provider_model,
                    proposal_origin=proposal_result.proposal_origin,
                    search_metadata=history_metadata,
                    legality="illegal",
                    legality_reason=legality_error,
                    terminal="illegal",
                )
            )
            append_private_audit(
                "AGENTIC_SOLVER_RUNTIME_AUDIT_LOG",
                {
                    "event": "policy_gate_rejected",
                    "run_id": run_id,
                    "arm_id": arm_id,
                    "proposal_index": proposal_index,
                    "action_sha256": proposal_hash,
                    "legality_reason": legality_error,
                },
            )
            repair_handoff = agents.diagnosis.diagnose(
                feedback={
                    "accepted": False,
                    "failure_label": "illegal_action",
                    "failure_stage": "policy_validation",
                },
                contract=contract,
                proposal_index=proposal_index,
                sequence_position=(q_system_index if contract.regime == "Q" else None),
                policy_violation=legality_error,
            )
            last_public_feedback = project_public_feedback(repair_handoff.feedback)
            _append_history(
                public_history,
                proposal,
                last_public_feedback,
                history_visibility,
                metadata=history_metadata,
                action_sha256=proposal_hash,
            )
            terminal_outcome = "proposal_illegal"
            agents.trace.handoff(
                source_agent_id=agents.diagnosis.agent_id,
                source_agent_role=agents.diagnosis.agent_role,
                target_agent_id=agents.fixing.agent_id,
                handoff_type="policy_diagnosis_to_fixing",
                evidence={"failure_label": "illegal_action"},
                proposal_index=proposal_index,
                sequence_position=(q_system_index if contract.regime == "Q" else None),
            )
            continue
        private_proposals[-1] = private_proposals[-1].model_copy(
            update={"materialized_workflow": workflow_spec}
        )
        if remaining_executions <= 0:
            ledger.charge_proposal(
                _proposal_charge(
                    proposal_index,
                    proposal_hash,
                    provider_latency,
                    input_tokens,
                    output_tokens,
                    provider_cost,
                    provider_cost_known,
                    provider_trace_present,
                    provider_status,
                    provider_name,
                    provider_model,
                    proposal_origin=proposal_result.proposal_origin,
                    search_metadata=history_metadata,
                    legality="legal",
                    terminal="execution_budget_exhausted",
                    affordable=False,
                )
            )
            terminal_outcome = "budget_exhausted"
            continue
        if _workload_deadline_exceeded(started, contract, ledger):
            ledger.charge_proposal(
                _proposal_charge(
                    proposal_index,
                    proposal_hash,
                    provider_latency,
                    input_tokens,
                    output_tokens,
                    provider_cost,
                    provider_cost_known,
                    provider_trace_present,
                    provider_status,
                    provider_name,
                    provider_model,
                    proposal_origin=proposal_result.proposal_origin,
                    search_metadata=history_metadata,
                    legality="legal",
                    terminal="unaffordable",
                    affordable=False,
                )
            )
            terminal_outcome = "workload_deadline_exceeded"
            break

        ledger.charge_proposal(
            _proposal_charge(
                proposal_index,
                proposal_hash,
                provider_latency,
                input_tokens,
                output_tokens,
                provider_cost,
                provider_cost_known,
                provider_trace_present,
                provider_status,
                provider_name,
                provider_model,
                proposal_origin=proposal_result.proposal_origin,
                search_metadata=history_metadata,
                legality="legal",
                terminal="authorized",
                affordable=True,
            )
        )
        agents.trace.handoff(
            source_agent_id=policy_agent.agent_id,
            source_agent_role=policy_agent.agent_role,
            target_agent_id=agents.execution.agent_id,
            handoff_type="authorized_action_to_execution",
            evidence={"proposal_index": proposal_index},
            proposal_index=proposal_index,
            execution_index=len(ledger.executions),
            sequence_position=(q_system_index if contract.regime == "Q" else None),
        )
        remaining_deadline_sec = _remaining_workload_deadline(started, contract, ledger)
        action_timeout_sec = _minimum_positive_timeout(
            contract.per_action_timeout_sec,
            remaining_deadline_sec,
        )
        deferred_q_candidate = bool(
            contract.regime == "Q"
            and (
                seeded_repair_protocol is not None
                or independent_candidate_width is not None
            )
        )
        executed_native_session: TrustedWorkloadWorkerSession | None = None
        candidate_native_session: TrustedWorkloadWorkerSession | None = None
        q_transition_setup_time_sec = 0.0
        if contract.execution_platform == NATIVE_EXECUTION_PLATFORM:
            active_position = q_system_index if contract.regime == "Q" else None
            native_settings = NativeDriverSettings.from_environment(
                Path(__file__).resolve().parents[3]
            )
            reuse_previous_matrix = bool(
                contract.regime == "Q"
                and proposal.lifecycle is not None
                and proposal.lifecycle.setup_operation == "reuse_previous_matrix"
            )
            transition_outcome: _TrustedActionOutcome | None = None
            if reuse_previous_matrix:
                if native_session is None or active_position is None:
                    raise RuntimeError(
                        "authorized Q cross-matrix reuse has no retained native session"
                    )
                executed_native_session = native_session
                native_session = None
                transition_started = time.monotonic()
                try:
                    executed_native_session.advance_q_position(
                        workload_id=f"{workload.workload_id}-q{active_position}",
                        cases=active_cases,
                        profiles=active_profiles,
                        coverage_weights=(
                            list(contract.coverage_weights or [])[
                                active_offset : active_offset
                                + contract.rhs_count
                            ]
                            or None
                        ),
                        target_sequence_position=active_position,
                        recycle_dimension=(
                            proposal.lifecycle.krylov_recycle_dimension
                        ),
                        remaining_workload_deadline_sec=max(
                            0.0, _remaining_workload_deadline(started, contract, ledger)
                        ),
                    )
                    q_transition_setup_time_sec = max(
                        0.0, time.monotonic() - transition_started
                    )
                    append_private_audit(
                        "AGENTIC_SOLVER_RUNTIME_AUDIT_LOG",
                        {
                            "event": "native_q_transition_completed",
                            "run_id": run_id,
                            "arm_id": arm_id,
                            "proposal_index": proposal_index,
                            "sequence_position": active_position,
                            "charged_phase": "setup_time_sec",
                            "elapsed_sec": q_transition_setup_time_sec,
                        },
                    )
                except (TrustedWorkloadRemoteError, TrustedWorkloadResourceError) as exc:
                    transition_wall = max(
                        0.0, time.monotonic() - transition_started
                    )
                    resource_audit = None
                    failure_label = "q_native_lifecycle_transition_failure"
                    if isinstance(exc, TrustedWorkloadResourceError):
                        resource_audit = executed_native_session.failure_audit
                        violation = dict(
                            dict(resource_audit.get("controller") or {}).get("violation")
                            or {}
                        )
                        failure_label = str(violation.get("kind") or "")
                        if failure_label not in {
                            "action_timeout", "workload_timeout", "memory_limit", "memory_limit_event",
                            "memory_oom_event",
                        }:
                            try:
                                executed_native_session.close()
                            finally:
                                executed_native_session = None
                            raise
                    append_private_audit(
                        "AGENTIC_SOLVER_RUNTIME_AUDIT_LOG",
                        {
                            "event": "native_q_transition_failed_closed",
                            "run_id": run_id,
                            "arm_id": arm_id,
                            "proposal_index": proposal_index,
                            "sequence_position": active_position,
                            "remote_error_kind": (
                                exc.kind if isinstance(exc, TrustedWorkloadRemoteError)
                                else failure_label
                            ),
                            "audit": resource_audit,
                        },
                    )
                    q_transition_setup_time_sec = 0.0
                    try:
                        executed_native_session.close()
                    finally:
                        executed_native_session = None
                    transition_outcome = _native_q_transition_failure_outcome(
                        cases=active_cases,
                        contract=contract,
                        proposal=proposal,
                        member_offset=active_offset,
                        worker_wall_time_sec=transition_wall,
                        failure_label=failure_label,
                        resource_audit=resource_audit,
                    )
            else:
                # A deferred Q build is a candidate-local branch.  It must not
                # discard the committed prior-position session or inherit state
                # from another unselected candidate.
                if not deferred_q_candidate and native_session is not None:
                    native_session.close()
                    native_session = None
                executed_native_session = TrustedWorkloadWorkerSession(
                    workload_id=(
                        f"{workload.workload_id}-q{active_position}"
                        if active_position is not None
                        else workload.workload_id
                    ),
                    cases=active_cases,
                    profiles=active_profiles,
                    contract=contract,
                    settings=native_settings,
                    coverage_weights=(
                        list(contract.coverage_weights or [])[active_offset : active_offset + contract.rhs_count]
                        or None
                        if contract.regime == "Q"
                        else contract.coverage_weights
                    ),
                    coordinate_system_sha256=q_coordinate_system_sha256,
                    sequence_position=active_position,
                    initial_verified_solution_bundle=(
                        q_private_verified_solution_bundle
                        if contract.regime == "Q"
                        and proposal.lifecycle is not None
                        and proposal.lifecycle.initial_guess
                        == "previous_verified_solution"
                        else None
                    ),
                    remaining_workload_deadline_sec=max(
                        0.0, _remaining_workload_deadline(started, contract, ledger)
                    ),
                )
            native_execution_started = time.monotonic()
            try:
                evidence = (
                    None
                    if transition_outcome is not None
                    else agents.execution.execute(
                        operation=partial(executed_native_session.execute, proposal),
                        proposal_index=proposal_index,
                        execution_index=len(ledger.executions),
                        sequence_position=active_position,
                    )
                )
            except TrustedWorkloadResourceError as resource_error:
                if executed_native_session is None:
                    raise RuntimeError(
                        "native execution lost its trusted session"
                    ) from resource_error
                failure_audit = executed_native_session.failure_audit
                violation = dict(
                    dict(failure_audit.get("controller") or {}).get("violation")
                    or {}
                )
                violation_kind = str(violation.get("kind") or "")
                if violation_kind in {"action_timeout", "workload_timeout"}:
                    outcome = _native_action_timeout_outcome(
                        audit=failure_audit,
                        cases=active_cases,
                        contract=contract,
                        proposal=proposal,
                        member_offset=(
                            active_offset if contract.regime == "Q" else 0
                        ),
                        fallback_worker_wall_time_sec=max(
                            0.0, time.monotonic() - native_execution_started
                        ),
                    )
                    audit_event = "native_trusted_action_timeout"
                elif violation_kind in {
                    "memory_limit",
                    "memory_limit_event",
                    "memory_oom_event",
                }:
                    outcome = _native_action_memory_outcome(
                        audit=failure_audit,
                        cases=active_cases,
                        contract=contract,
                        proposal=proposal,
                        member_offset=(
                            active_offset if contract.regime == "Q" else 0
                        ),
                    )
                    audit_event = "native_trusted_action_memory_rejected"
                else:
                    append_private_audit(
                        "AGENTIC_SOLVER_RUNTIME_AUDIT_LOG",
                        {
                            "event": "native_trusted_worker_failed_closed",
                            "run_id": run_id,
                            "arm_id": arm_id,
                            "proposal_index": proposal_index,
                            "error_type": "TrustedWorkloadResourceError",
                            "audit": failure_audit,
                        },
                    )
                    try:
                        executed_native_session.close()
                    finally:
                        executed_native_session = None
                    raise
                append_private_audit(
                    "AGENTIC_SOLVER_RUNTIME_AUDIT_LOG",
                    {
                        "event": audit_event,
                        "run_id": run_id,
                        "arm_id": arm_id,
                        "proposal_index": proposal_index,
                        "resource_mode": "formal",
                        "audit": failure_audit,
                    },
                )
            except BaseException as exc:
                append_private_audit(
                    "AGENTIC_SOLVER_RUNTIME_AUDIT_LOG",
                    {
                        "event": "native_trusted_worker_failed_closed",
                        "run_id": run_id,
                        "arm_id": arm_id,
                        "proposal_index": proposal_index,
                        "error_type": type(exc).__name__,
                    },
                )
                if executed_native_session is not None:
                    try:
                        executed_native_session.close()
                    finally:
                        executed_native_session = None
                raise
            else:
                if transition_outcome is not None:
                    outcome = transition_outcome
                    evidence = None
                else:
                    if evidence is None:
                        raise RuntimeError("native execution returned no evidence")
                    outcome = _native_evidence_to_outcome(
                        evidence=evidence,
                        cases=active_cases,
                        contract=contract,
                        proposal=proposal,
                        member_offset=(
                            active_offset if contract.regime == "Q" else 0
                        ),
                    )
                    append_private_audit(
                        "AGENTIC_SOLVER_RUNTIME_AUDIT_LOG",
                        {
                            "event": "native_trusted_worker_audit",
                            "run_id": run_id,
                            "arm_id": arm_id,
                            "proposal_index": proposal_index,
                            "resource_mode": (
                                "formal"
                                if native_settings.formal_resources
                                else "development"
                            ),
                            "audit": evidence.private_audit,
                        },
                    )
        elif contract.regime == "M":
            previous_session = trusted_session
            trusted_session = _trusted_m_session_for_proposal(
                trusted_session,
                proposal=proposal,
                workload=workload,
                epsilon_b=epsilon_b,
                validate_setup_fingerprint=validate_setup_fingerprint,
            )
            if previous_session is not None and trusted_session is not previous_session:
                append_private_audit(
                    "AGENTIC_SOLVER_RUNTIME_AUDIT_LOG",
                    {
                        "event": "trusted_m_session_restarted",
                        "run_id": run_id,
                        "arm_id": arm_id,
                        "proposal_index": proposal_index,
                        "setup_operation": proposal.lifecycle.setup_operation,
                    },
                )
            outcome = agents.execution.execute(
                operation=partial(
                    trusted_session.execute,
                    proposal=proposal,
                    workflow=workflow_spec,
                    timeout_sec=action_timeout_sec,
                ),
                proposal_index=proposal_index,
                execution_index=len(ledger.executions),
                sequence_position=None,
            )
        else:
            outcome = agents.execution.execute(
                operation=partial(
                    _execute_trusted_action_isolated,
                    workload=workload,
                    proposal=proposal,
                    workflow=workflow_spec,
                    epsilon_b=epsilon_b,
                    validate_setup_fingerprint=validate_setup_fingerprint,
                    timeout_sec=action_timeout_sec,
                    q_system_index=(q_system_index if contract.regime == "Q" else None),
                    q_previous_verified_solutions=(
                        q_previous_verified_solutions if contract.regime == "Q" else None
                    ),
                ),
                proposal_index=proposal_index,
                execution_index=len(ledger.executions),
                sequence_position=(q_system_index if contract.regime == "Q" else None),
            )
        if q_transition_setup_time_sec > 0.0:
            outcome = _charge_q_transition_setup_time(
                outcome,
                q_transition_setup_time_sec,
            )
        if _workload_deadline_exceeded_after_outcome(started, contract, ledger, outcome):
            outcome = _deadline_rejected_outcome(outcome)
        if executed_native_session is not None:
            retain_native_q_session = bool(
                contract.regime == "Q"
                and outcome.accepted
                and active_position is not None
                and active_position + 1 < contract.system_count
                and proposal.action is not None
                and native_solver_name(proposal.action) in {"gmres", "fgmres"}
                and native_preconditioner_name(proposal.action) != "none"
            )
            if retain_native_q_session:
                if deferred_q_candidate:
                    candidate_native_session = executed_native_session
                else:
                    native_session = executed_native_session
            else:
                executed_native_session.close()
            executed_native_session = None
        agents.trace.handoff(
            source_agent_id=agents.execution.agent_id,
            source_agent_role=agents.execution.agent_role,
            target_agent_id=agents.diagnosis.agent_id,
            handoff_type="verified_execution_to_diagnosis",
            evidence={
                "accepted": outcome.accepted,
                "failure_label": outcome.failure_label,
            },
            proposal_index=proposal_index,
            execution_index=len(ledger.executions),
            sequence_position=(q_system_index if contract.regime == "Q" else None),
        )
        diagnosis_handoff = agents.diagnosis.diagnose(
            feedback=outcome.feedback,
            contract=contract,
            proposal_index=proposal_index,
            sequence_position=(q_system_index if contract.regime == "Q" else None),
        )
        outcome = replace(
            outcome,
            feedback=project_public_feedback(diagnosis_handoff.feedback),
        )
        repair_handoff = None if outcome.accepted else diagnosis_handoff
        remaining_executions -= 1
        attempted_workflow_ids.append(workflow_spec.workflow_id)
        ledger.charge_execution(
            ExecutionCharge(
                execution_index=len(ledger.executions),
                action_sha256=proposal_hash,
                source_proposal_index=proposal_index,
                preprocess_time_sec=outcome.preprocess_time_sec,
                setup_time_sec=outcome.setup_time_sec,
                solve_time_sec=outcome.solve_time_sec,
                verify_time_sec=outcome.verify_time_sec,
                peak_rss_bytes=outcome.peak_rss_bytes,
                memory_estimate_bytes=outcome.memory_estimate_bytes,
                iteration_count=outcome.iteration_count,
                matvec_count=outcome.matvec_count,
                preconditioner_apply_count=outcome.preconditioner_apply_count,
                factor_nnz=outcome.factor_nnz,
                fill_ratio=outcome.fill_ratio,
                member_residual_histories=outcome.member_residual_histories,
                true_relative_residual=_finite_nonnegative_float(
                    outcome.worst_true_relative_residual
                ),
                achieved_coverage=_optional_float(outcome.feedback.get("achieved_coverage")),
                required_coverage=_optional_float(outcome.feedback.get("required_coverage")),
                coverage_denominator_weight=_optional_float(
                    outcome.feedback.get("coverage_denominator_weight")
                ),
                coverage_excluded_weight=_optional_float(
                    outcome.feedback.get("coverage_excluded_weight")
                ),
                accepted=outcome.accepted,
                failure_label=outcome.failure_label,
                failure_stage=str(outcome.feedback.get("failure_stage") or "unknown"),
                action_worker_wall_time_sec=outcome.action_worker_wall_time_sec,
                action_worker_startup_time_sec=outcome.action_worker_startup_time_sec,
                action_worker_numerical_time_sec=outcome.action_worker_numerical_time_sec,
                action_worker_exitcode=outcome.action_worker_exitcode,
                action_worker_error_type=outcome.action_worker_error_type,
                action_worker_timed_out=outcome.action_worker_timed_out,
                baseline_rss_bytes=outcome.baseline_rss_bytes,
                incremental_peak_rss_bytes=outcome.incremental_peak_rss_bytes,
                retained_rss_bytes=outcome.retained_rss_bytes,
            )
        )
        append_private_audit(
            "AGENTIC_SOLVER_RUNTIME_AUDIT_LOG",
            {
                "event": "trusted_execution_completed",
                "run_id": run_id,
                "arm_id": arm_id,
                "proposal_index": proposal_index,
                "action_sha256": proposal_hash,
                "accepted": outcome.accepted,
                "failure_label": outcome.failure_label,
                "failure_stage": outcome.feedback.get("failure_stage"),
                "failure_category": ledger.executions[-1].failure_category,
                "preprocess_time_sec": outcome.preprocess_time_sec,
                "setup_time_sec": outcome.setup_time_sec,
                "solve_time_sec": outcome.solve_time_sec,
                "verify_time_sec": outcome.verify_time_sec,
                "peak_rss_bytes": outcome.peak_rss_bytes,
                "memory_estimate_bytes": outcome.memory_estimate_bytes,
                "matvec_count": outcome.matvec_count,
                "preconditioner_apply_count": outcome.preconditioner_apply_count,
                "factor_nnz": outcome.factor_nnz,
                "fill_ratio": outcome.fill_ratio,
                "worst_true_relative_residual": outcome.worst_true_relative_residual,
            },
        )
        agents.trace.handoff(
            source_agent_id=agents.diagnosis.agent_id,
            source_agent_role=agents.diagnosis.agent_role,
            target_agent_id=agents.evaluation_reflection.agent_id,
            handoff_type="diagnosed_attempt_to_evaluation",
            evidence={
                "accepted": outcome.accepted,
                "diagnosis_category": outcome.feedback.get("diagnosis_category"),
            },
            proposal_index=proposal_index,
            execution_index=len(ledger.executions) - 1,
            sequence_position=(q_system_index if contract.regime == "Q" else None),
        )
        agents.evaluation_reflection.observe_execution(
            accepted=outcome.accepted,
            failure_label=outcome.failure_label,
            proposal_index=proposal_index,
            execution_index=len(ledger.executions) - 1,
            sequence_position=(q_system_index if contract.regime == "Q" else None),
        )
        if not outcome.accepted:
            agents.trace.handoff(
                source_agent_id=agents.diagnosis.agent_id,
                source_agent_role=agents.diagnosis.agent_role,
                target_agent_id=agents.fixing.agent_id,
                handoff_type="trusted_diagnosis_to_fixing",
                evidence={
                    "failure_label": outcome.failure_label,
                    "diagnosis_category": outcome.feedback.get("diagnosis_category"),
                },
                proposal_index=proposal_index,
                execution_index=len(ledger.executions) - 1,
                sequence_position=(q_system_index if contract.regime == "Q" else None),
            )
        _append_history(
            public_history,
            proposal,
            outcome.feedback,
            history_visibility,
            metadata=history_metadata,
            action_sha256=proposal_hash,
        )
        last_public_feedback = outcome.feedback
        all_member_feedback.extend(outcome.member_feedback)
        if (
            seeded_repair_protocol is not None or independent_candidate_width is not None
        ) and contract.regime == "Q":
            q_seeded_candidates.append(
                _QSeededCandidate(
                    proposal_index=proposal_index,
                    execution_index=len(ledger.executions) - 1,
                    action_sha256=proposal_hash,
                    outcome=outcome,
                    native_session=candidate_native_session,
                )
            )
        else:
            all_lifecycle_events.extend(
                event.model_copy(
                    update={
                        "committed_to_sequence": bool(
                            contract.regime == "Q" and outcome.accepted
                        )
                    }
                )
                for event in outcome.lifecycle_events
            )
        if (
            seeded_repair_protocol is not None or independent_candidate_width is not None
        ) and contract.regime == "Q":
            terminal_outcome = _terminal_from_feedback(outcome.feedback)
            continue
        if outcome.accepted:
            if contract.regime == "Q":
                selected_action_sha256s.append(proposal_hash)
                q_committed_member_feedback.extend(outcome.member_feedback)
                q_previous_verified_solutions = list(
                    outcome.verified_solutions or [None] * contract.rhs_count
                )
                q_private_verified_solution_bundle = (
                    outcome.private_verified_solution_bundle
                )
                q_prior_committed_policy = _committed_policy_record(
                    public_history,
                    action_sha256=proposal_hash,
                    sequence_position=q_system_index,
                )
                q_system_index += 1
                if q_system_index < contract.system_count:
                    repair_handoff = None
                    agents.trace.handoff(
                        source_agent_id=agents.evaluation_reflection.agent_id,
                        source_agent_role=agents.evaluation_reflection.agent_role,
                        target_agent_id=agents.recommendation.agent_id,
                        handoff_type="accepted_sequence_position_to_next_recommendation",
                        evidence={"next_sequence_position": q_system_index},
                        proposal_index=proposal_index,
                        execution_index=len(ledger.executions) - 1,
                        sequence_position=q_system_index,
                    )
                    terminal_outcome = "execution_failed"
                    continue
                any_accepted = True
                terminal_outcome = "accepted"
                accepted_action = proposal_hash
                if time_to_first_verified_solution_sec is None:
                    time_to_first_verified_solution_sec = time.monotonic() - started
                break
            if time_to_first_verified_solution_sec is None:
                time_to_first_verified_solution_sec = time.monotonic() - started
            any_accepted = True
            terminal_outcome = "accepted"
            accepted_cost = _selected_objective_cost(outcome, selection_objective)
            if agents.evaluation_reflection.strictly_improves_incumbent(
                candidate_cost=accepted_cost,
                incumbent_cost=best_accepted_cost,
                min_absolute_improvement_sec=contract.incumbent_min_absolute_improvement_sec,
                min_relative_improvement=contract.incumbent_min_relative_improvement,
            ):
                best_accepted_cost = accepted_cost
                accepted_action = proposal_hash
                best_accepted_feedback = dict(outcome.feedback)
                selected_action_sha256s = [proposal_hash]
            if stop_on_first_accepted and not fixed_proposal_horizon:
                break
            repair_handoff = None
            agents.trace.handoff(
                source_agent_id=agents.evaluation_reflection.agent_id,
                source_agent_role=agents.evaluation_reflection.agent_role,
                target_agent_id=agents.recommendation.agent_id,
                handoff_type="verified_incumbent_to_cost_recommendation",
                evidence={"incumbent_available": True},
                proposal_index=proposal_index,
                execution_index=len(ledger.executions) - 1,
            )
            continue
        terminal_outcome = (
            "workload_deadline_exceeded"
            if outcome.failure_label == "workload_deadline_exceeded"
            else "verification_failed"
            if outcome.failure_label == "true_residual_rejection"
            else "execution_failed"
        )

    if (
        seeded_repair_protocol is not None or independent_candidate_width is not None
    ) and contract.regime == "Q":
        # A verifier-accepted candidate remains valid even when the optional
        # repair schedule is cut short by a hard terminal boundary. Commit the
        # best observed candidate without adding, refunding, or hiding a call.
        commit_ready_q_deferred_unit(at_terminal_boundary=True)
    if contract.regime in {"S", "M"} and best_accepted_feedback is not None:
        # Later fixed-horizon attempts cannot erase a verifier-accepted
        # incumbent, regardless of the arm's model-visible history projection.
        selected_index = next(
            (
                int(row.source_proposal_index)
                for row in ledger.executions
                if row.action_sha256 == accepted_action
            ),
            -1,
        )
        if selected_index >= 0:
            last_public_feedback = {
                **best_accepted_feedback,
                "search_policy_phase": "finalize",
                "post_incumbent_proposal_count": max(
                    0, len(ledger.proposals) - selected_index - 1
                ),
                "selected_incumbent_retained": True,
            }
            terminal_outcome = "accepted"
    if trusted_session is not None:
        trusted_session.close()
    if native_session is not None:
        native_session.close()
    if contract.regime == "Q":
        expected_members = contract.system_count * contract.rhs_count
        accepted_by_member = [False] * expected_members
        observed_member_indices: set[int] = set()
        for row in q_committed_member_feedback:
            member_index = int(row["member_index"])
            if not 0 <= member_index < expected_members:
                raise ValueError("Q committed member index is outside the flattened sequence")
            if member_index in observed_member_indices:
                raise ValueError("Q committed member feedback contains a duplicate member")
            observed_member_indices.add(member_index)
            accepted_by_member[member_index] = bool(row.get("accepted", False))
        q_global_coverage = compute_weighted_coverage(
            accepted=accepted_by_member,
            weights=contract.coverage_weights,
            missing_reasons=(workload.prespecified_missing_result_reasons or None),
            missing_result_rule=contract.missing_result_rule,
        )
        any_accepted = q_global_coverage.achieved >= contract.coverage_threshold
        if any_accepted:
            terminal_outcome = "accepted"
        elif q_system_index == contract.system_count:
            terminal_outcome = "verification_failed"
        elif (
            len(ledger.proposals) >= contract.proposal_budget
            and ledger.proposals[-1].terminal_outcome == "authorized"
            and ledger.executions
            and ledger.executions[-1].accepted
        ):
            terminal_outcome = "budget_exhausted"
    if any_accepted:
        terminal_outcome = "accepted"
    # Optimizers must observe the last charged trial even when no next proposal
    # is requested. This hook cannot authorize another numerical execution.
    # Final tell/serialization time is included in the complete search wall time.
    finalize_search = getattr(proposer, "finalize_search", None)
    if callable(finalize_search):
        finalize_search(deepcopy(public_history))
    run = ledger.finalize(
        terminal_outcome=terminal_outcome,  # type: ignore[arg-type]
        workload_wall_time_sec=time.monotonic() - started,
        analysis_time_sec=analysis_time_sec,
        time_to_first_verified_solution_sec=time_to_first_verified_solution_sec,
    )
    append_private_audit(
        "AGENTIC_SOLVER_RUNTIME_AUDIT_LOG",
        {
            "event": "workload_arm_completed",
            "run_id": run_id,
            "arm_id": arm_id,
            "satisfied": any_accepted,
            "accepted_action_sha256": accepted_action,
            "run": run.model_dump(mode="json"),
        },
    )
    cost_summary = agents.evaluation_reflection.summarize_costs(
        run=run,
        accepted_action_sha256=accepted_action,
        accepted_action_sha256s=selected_action_sha256s,
        deployment_repetitions=contract.deployment_repetitions,
    )
    reflection_summary = agents.evaluation_reflection.reflect(
        run=run,
        policy_decisions=agents.policy_decisions,
        selected_action_sha256s=selected_action_sha256s,
    )
    terminal_feedback = {
        **last_public_feedback,
        "selected_incumbent_deployment_time_sec": (
            cost_summary.online_selected_deployment_time_sec
        ),
        "selected_incumbent_verification_time_sec": (
            cost_summary.online_selected_verification_time_sec
        ),
        "selected_incumbent_numerical_cost_sec": (
            cost_summary.selected_incumbent_numerical_cost_sec
        ),
        "charged_search_deployment_time_sec": cost_summary.charged_search_deployment_time_sec,
        "charged_search_verification_time_sec": cost_summary.charged_search_verification_time_sec,
        "charged_search_numerical_cost_sec": cost_summary.charged_search_numerical_cost_sec,
        "selection_semantics": (
            "shared_sequential_policy_with_verified_incumbent_refinement"
            if sequential_atsolver_protocol is not None and contract.regime in {"S", "M"}
            else "shared_sequential_policy_with_verified_commit_per_q_position"
            if sequential_atsolver_protocol is not None and contract.regime == "Q"
            else "lowest_measured_verified_candidate_within_frozen_budget"
        ),
    }
    if selection_objective != "deployment_time" or fixed_proposal_horizon:
        terminal_feedback.update(
            {
                "selection_objective": selection_objective,
                "fixed_proposal_horizon": fixed_proposal_horizon,
                "selected_incumbent_objective_time_sec": (
                    best_accepted_cost if best_accepted_feedback is not None else None
                ),
            }
        )
    if q_global_coverage is not None:
        q_diagnosis = agents.diagnosis.diagnose(
            feedback={
                "accepted": any_accepted,
                "failure_label": "none" if any_accepted else "coverage_shortfall",
                "failure_stage": "sequence_coverage_verification",
                "achieved_coverage": q_global_coverage.achieved,
                "required_coverage": contract.coverage_threshold,
                "coverage_denominator_weight": q_global_coverage.denominator_weight,
                "coverage_excluded_weight": q_global_coverage.excluded_weight,
                "coverage_scope": "complete_q_sequence",
                "completed_system_count": q_system_index,
                "required_system_count": contract.system_count,
                "missing_member_count": expected_members - len(observed_member_indices),
            },
            contract=contract,
            proposal_index=max(0, len(ledger.proposals) - 1),
            sequence_position=min(q_system_index, contract.system_count - 1),
        )
        q_feedback = project_public_feedback(q_diagnosis.feedback)
        terminal_feedback = {**terminal_feedback, **q_feedback}
    return FormalWorkloadRunResult(
        run=run,
        regime=contract.regime,
        satisfied=any_accepted,
        accepted_action_sha256=accepted_action,
        accepted_action_sha256s=selected_action_sha256s,
        attempted_workflow_ids=attempted_workflow_ids,
        public_cards=public_cards,
        member_feedback=all_member_feedback,
        lifecycle_events=all_lifecycle_events,
        private_proposals=private_proposals,
        private_provider_attempts=private_provider_attempts,
        agent_events=agents.trace.events,
        policy_decisions=agents.policy_decisions,
        reflection_summary=reflection_summary,
        terminal_feedback=terminal_feedback,
        cost_summary=cost_summary,
    )


def _strictly_improves_incumbent(
    *,
    candidate_cost: float,
    incumbent_cost: float,
    min_absolute_improvement_sec: float,
    min_relative_improvement: float,
) -> bool:
    """Backward-compatible test surface for the reflection-owned incumbent rule."""
    return _evaluation_strictly_improves_incumbent(
        candidate_cost=candidate_cost,
        incumbent_cost=incumbent_cost,
        min_absolute_improvement_sec=min_absolute_improvement_sec,
        min_relative_improvement=min_relative_improvement,
    )


def _execute_trusted_action(
    *,
    workload,
    cases,
    profiles,
    proposal,
    workflow,
    epsilon_b,
    validate_setup_fingerprint,
    q_system_index: int | None = None,
    q_previous_verified_solutions: list[Any | None] | None = None,
    retained_setup_cache: dict[str, Any] | None = None,
) -> _TrustedActionOutcome:
    contract = workload.contract
    backend = DEFAULT_BACKEND_REGISTRY.get(workflow.backend)
    runs: list[tuple[Any, Any, Any, Any | None]] = []
    lifecycle_context: list[tuple[str, bool, bool]] = []
    if contract.regime == "S":
        numerical = backend.solve(cases[0], workflow)
        runs.append((cases[0], profiles[0], numerical, None))
        lifecycle_context.append(("build", False, False))
    elif contract.regime == "M":
        rhs_cases = cases
        base_case = rhs_cases[0]
        if proposal.lifecycle.setup_operation in {"build", "reuse_same_matrix"}:
            requested_operation = proposal.lifecycle.setup_operation
            validity_check_time_sec = 0.0
            if validate_setup_fingerprint and requested_operation == "reuse_same_matrix":
                validity_started = time.monotonic()
                fingerprints = {sparse_matrix_fingerprint(case.A) for case in rhs_cases}
                validity_check_time_sec = time.monotonic() - validity_started
                if len(fingerprints) != 1:
                    raise ValueError("validated setup reuse requires identical matrix fingerprints")
            setup_cache_key = None
            prepared = None
            if retained_setup_cache is not None and all(
                hasattr(backend, name)
                for name in (
                    "multi_rhs_setup_signature",
                    "prepare_multi_rhs_setup",
                    "solve_multi_rhs_with_setup",
                )
            ):
                setup_cache_key = (
                    sparse_matrix_fingerprint(base_case.A)
                    + ":"
                    + backend.multi_rhs_setup_signature(workflow)
                )
                if requested_operation == "reuse_same_matrix":
                    prepared = retained_setup_cache.get(setup_cache_key)
            if setup_cache_key is not None and (
                prepared is None or requested_operation == "build"
            ):
                prepared = backend.prepare_multi_rhs_setup(base_case, workflow)
                retained_setup_cache[setup_cache_key] = prepared
                retained_setup_cache[f"charged:{setup_cache_key}"] = False
            if prepared is not None:
                # A newly inserted setup is charged once; subsequent proposals
                # with the same backend-owned setup signature are not rebuilt.
                setup_already_charged = bool(
                    retained_setup_cache.get(f"charged:{setup_cache_key}")
                )
                numerical_runs = backend.solve_multi_rhs_with_setup(
                    base_case,
                    workflow,
                    [case.rhs_vector() for case in rhs_cases],
                    prepared,
                    charge_setup=not setup_already_charged,
                )
                retained_setup_cache[f"charged:{setup_cache_key}"] = True
                first_operation = "reuse_same_matrix" if setup_already_charged else "build"
            else:
                numerical_runs = backend.solve_multi_rhs(
                    base_case,
                    workflow,
                    [case.rhs_vector() for case in rhs_cases],
                )
                first_operation = "build"
            if numerical_runs and validity_check_time_sec > 0.0:
                _charge_lifecycle_validation(numerical_runs[0], validity_check_time_sec)
            lifecycle_context.extend(
                [
                        (
                            first_operation if index == 0 else "reuse_same_matrix",
                            validate_setup_fingerprint
                            and requested_operation == "reuse_same_matrix",
                            False,
                        )
                    for index in range(len(rhs_cases))
                ]
            )
        else:
            numerical_runs = [backend.solve(case, workflow) for case in rhs_cases]
            lifecycle_context.extend([("rebuild", False, False) for _ in rhs_cases])
        runs.extend(
            (case, profile_matrix(case), numerical, None)
            for case, numerical in zip(rhs_cases, numerical_runs, strict=True)
        )
    else:
        rhs_count = contract.rhs_count
        previous_verified_solutions: list[Any | None] = list(
            q_previous_verified_solutions or [None] * rhs_count
        )
        system_indices = (
            [q_system_index]
            if q_system_index is not None
            else list(range(contract.system_count))
        )
        for system_index in system_indices:
            if system_index is None or not 0 <= system_index < contract.system_count:
                raise ValueError("Q system index is outside the workload sequence")
            offset = system_index * rhs_count
            system_cases = cases[offset : offset + rhs_count]
            system_profiles = profiles[offset : offset + rhs_count]
            if proposal.lifecycle.initial_guess == "zero" and rhs_count > 1:
                validity_check_time_sec = 0.0
                if validate_setup_fingerprint:
                    validity_started = time.monotonic()
                    fingerprints = {sparse_matrix_fingerprint(case.A) for case in system_cases}
                    validity_check_time_sec = time.monotonic() - validity_started
                    if len(fingerprints) != 1:
                        raise ValueError("Q batch setup reuse requires identical within-system matrices")
                numerical_runs = backend.solve_multi_rhs(
                    system_cases[0],
                    workflow,
                    [case.rhs_vector() for case in system_cases],
                )
                if numerical_runs and validity_check_time_sec > 0.0:
                    _charge_lifecycle_validation(numerical_runs[0], validity_check_time_sec)
                initial_guesses = [None] * rhs_count
                setup_context = [
                    (
                        "rebuild" if rhs_index == 0 else "reuse_same_matrix",
                        validate_setup_fingerprint,
                    )
                    for rhs_index in range(rhs_count)
                ]
            else:
                initial_guesses = (
                    list(previous_verified_solutions)
                    if proposal.lifecycle.initial_guess == "previous_verified_solution"
                    else [None] * rhs_count
                )
                numerical_runs = [
                    (
                        backend.solve_with_initial_guess(case, workflow, initial_guess)
                        if initial_guess is not None and hasattr(backend, "solve_with_initial_guess")
                        else backend.solve(case, workflow)
                    )
                    for case, initial_guess in zip(system_cases, initial_guesses, strict=True)
                ]
                setup_context = [("rebuild", False)] * rhs_count
            for rhs_index, (case, profile, numerical, initial_guess) in enumerate(
                zip(system_cases, system_profiles, numerical_runs, initial_guesses, strict=True)
            ):
                _record_process_peak_rss(numerical.trace)
                validation = _timed_formal_validation(
                    case=case,
                    profile=profile,
                    numerical=numerical,
                    workflow=workflow,
                    contract=contract,
                    epsilon_b=epsilon_b,
                )
                runs.append((case, profile, numerical, validation))
                setup_operation, validity_checked = setup_context[rhs_index]
                lifecycle_context.append(
                    (setup_operation, validity_checked, initial_guess is not None)
                )
                previous_verified_solutions[rhs_index] = (
                    numerical.x if validation.accepted else None
                )

    for _case, _profile, numerical, _validation in runs:
        _record_process_peak_rss(numerical.trace)

    member_feedback: list[dict[str, Any]] = []
    lifecycle_events: list[FormalLifecycleEvent] = []
    failure_labels: list[str] = []
    residuals: list[float] = []
    member_offset = (
        int(q_system_index) * contract.rhs_count
        if contract.regime == "Q" and q_system_index is not None
        else 0
    )
    all_coverage_weights = list(
        contract.coverage_weights
        or [1.0] * (contract.system_count * contract.rhs_count)
    )
    coverage_weights = all_coverage_weights[member_offset : member_offset + len(runs)]
    all_missing_reasons = list(
        workload.prespecified_missing_result_reasons
        or [None] * (contract.system_count * contract.rhs_count)
    )
    declared_missing_reasons = all_missing_reasons[
        member_offset : member_offset + len(runs)
    ]
    if len(coverage_weights) != len(runs):
        raise ValueError("coverage weights do not align with executed workload members")
    acceptance_flags: list[bool] = []
    missing_reasons: list[str | None] = []
    for member_index, (case, profile, numerical, cached_validation) in enumerate(runs):
        validation = cached_validation or _timed_formal_validation(
            case=case,
            profile=profile,
            numerical=numerical,
            workflow=workflow,
            contract=contract,
            epsilon_b=epsilon_b,
        )
        failure = classify_failure(numerical.trace, validation)
        declared_missing_reason = declared_missing_reasons[member_index]
        observed_failure = (
            "prespecified_missing_result"
            if declared_missing_reason is not None
            else "timeout"
            if numerical.trace.exception_type == "TimeoutError"
            else failure.primary_failure
        )
        member_accepted = bool(validation.accepted and declared_missing_reason is None)
        primary_failure = "none" if member_accepted else observed_failure
        failure_labels.append(primary_failure)
        acceptance_flags.append(member_accepted)
        # Solver failures remain observed failures. Only this trusted, frozen
        # workload field can supply an exclusion reason.
        missing_reason = declared_missing_reason
        missing_reasons.append(missing_reason)
        true_relative_residual = _finite_nonnegative_float(
            numerical.trace.true_relative_residual
        )
        if true_relative_residual is not None:
            residuals.append(true_relative_residual)
        convergence = _residual_history_summary(numerical.trace.residual_history)
        member_feedback.append(
            project_public_feedback(
                {
                    "accepted": member_accepted,
                    "sequence_position": q_system_index,
                    "member_index": member_offset + member_index,
                    "failure_label": primary_failure,
                    "true_relative_residual": true_relative_residual,
                    "residual_ratio_to_target": (
                        true_relative_residual / contract.target_tolerance
                        if true_relative_residual is not None
                        else None
                    ),
                    "iterations": numerical.trace.iterations,
                    **convergence,
                    "matvec_count": numerical.trace.matvec_count,
                    "preconditioner_apply_count": numerical.trace.preconditioner_apply_count,
                    "factor_nnz": numerical.trace.factor_nnz,
                    "fill_ratio": numerical.trace.fill_ratio,
                    "preprocess_time_sec": numerical.trace.preprocess_time_sec,
                    "setup_time_sec": numerical.trace.setup_time_sec,
                    "solve_time_sec": numerical.trace.solve_time_sec,
                    "verify_time_sec": numerical.trace.verify_time_sec,
                    "peak_rss_bytes": _trace_peak_rss_bytes(numerical.trace),
                    "failure_stage": _failure_stage(primary_failure),
                    "coverage_weight": coverage_weights[member_index],
                    "coverage_numerator_contribution": (
                        coverage_weights[member_index] if member_accepted else 0.0
                    ),
                    "excluded_from_coverage": bool(
                        contract.missing_result_rule == "exclude_with_reason"
                        and missing_reason is not None
                    ),
                    "missing_result_reason": missing_reason,
                }
            )
        )
        setup_operation, validity_checked, initial_guess_used = lifecycle_context[member_index]
        lifecycle_events.append(
            FormalLifecycleEvent(
                member_index=member_offset + member_index,
                matrix_fingerprint_sha256=sparse_matrix_fingerprint(case.A),
                setup_operation=setup_operation,
                krylov_recycle_dimension=proposal.lifecycle.krylov_recycle_dimension,
                setup_validity_checked=validity_checked,
                initial_guess_used=initial_guess_used,
                # Q warm starts are populated only from the verifier-accepted
                # solution for the same RHS in the previous system.  Flattened
                # member order is not the provenance relation when rhs_count>1.
                source_previous_member_verified=initial_guess_used,
                accepted=member_accepted,
            )
        )
    coverage = compute_weighted_coverage(
        accepted=acceptance_flags,
        weights=coverage_weights,
        missing_reasons=missing_reasons,
        missing_result_rule=contract.missing_result_rule,
    )
    achieved_coverage = coverage.achieved
    accepted = bool(runs) and achieved_coverage >= contract.coverage_threshold
    primary_failure = _aggregate_action_failure_label(
        accepted=accepted,
        acceptance_flags=acceptance_flags,
        failure_labels=failure_labels,
    )
    rejected_failure_counts = Counter(
        label
        for member_accepted, label in zip(
            acceptance_flags, failure_labels, strict=True
        )
        if not member_accepted and label not in {"", "none", "accepted"}
    )
    traces = [numerical.trace for _, _, numerical, _ in runs]
    convergence = _aggregate_residual_history_summary(
        [trace.residual_history for trace in traces]
    )
    feedback = project_public_feedback(
        {
            "accepted": accepted,
            "sequence_position": q_system_index,
            "failure_label": primary_failure,
            "true_relative_residual": max(residuals) if residuals else None,
            "residual_ratio_to_target": max(residuals) / contract.target_tolerance if residuals else None,
            "iterations": sum(int(trace.iterations or 0) for trace in traces),
            **convergence,
            "matvec_count": sum(int(trace.matvec_count or 0) for trace in traces),
            "preconditioner_apply_count": sum(int(trace.preconditioner_apply_count or 0) for trace in traces),
            "factor_nnz": max((int(trace.factor_nnz or 0) for trace in traces), default=0),
            "fill_ratio": max((float(trace.fill_ratio or 0.0) for trace in traces), default=0.0),
            "preprocess_time_sec": sum(float(trace.preprocess_time_sec or 0.0) for trace in traces),
            "setup_time_sec": sum(float(trace.setup_time_sec or 0.0) for trace in traces),
            "solve_time_sec": sum(float(trace.solve_time_sec or 0.0) for trace in traces),
            "verify_time_sec": sum(float(trace.verify_time_sec or 0.0) for trace in traces),
            "peak_rss_bytes": max((_trace_peak_rss_bytes(trace) or 0 for trace in traces), default=0),
            "failure_stage": _failure_stage(primary_failure),
            "achieved_coverage": achieved_coverage,
            "required_coverage": contract.coverage_threshold,
            "coverage_denominator_weight": coverage.denominator_weight,
            "coverage_excluded_weight": coverage.excluded_weight,
            "coverage_scope": "current_action_members",
            "member_count": len(acceptance_flags),
            "accepted_member_count": sum(acceptance_flags),
            "rejected_member_count": len(acceptance_flags) - sum(acceptance_flags),
            "failure_label_counts": dict(sorted(rejected_failure_counts.items())),
        }
    )
    verified_solutions = [
        numerical.x if acceptance_flags[index] else None
        for index, (_case, _profile, numerical, _validation) in enumerate(runs)
    ]
    return _TrustedActionOutcome(
        accepted=accepted,
        preprocess_time_sec=sum(float(trace.preprocess_time_sec or 0.0) for trace in traces),
        setup_time_sec=sum(float(trace.setup_time_sec or 0.0) for trace in traces),
        solve_time_sec=sum(float(trace.solve_time_sec or 0.0) for trace in traces),
        verify_time_sec=sum(float(trace.verify_time_sec or 0.0) for trace in traces),
        peak_rss_bytes=max((_trace_peak_rss_bytes(trace) or 0 for trace in traces), default=0),
        memory_estimate_bytes=max((trace.memory_estimate_bytes or 0 for trace in traces), default=0),
        iteration_count=sum(int(trace.iterations or 0) for trace in traces),
        matvec_count=sum(int(trace.matvec_count or 0) for trace in traces),
        preconditioner_apply_count=sum(int(trace.preconditioner_apply_count or 0) for trace in traces),
        factor_nnz=max((int(trace.factor_nnz or 0) for trace in traces), default=0),
        fill_ratio=max((float(trace.fill_ratio or 0.0) for trace in traces), default=0.0),
        member_residual_histories=[
            [
                float(value)
                for value in trace.residual_history
                if math.isfinite(float(value)) and float(value) >= 0.0
            ]
            for trace in traces
        ],
        worst_true_relative_residual=max(residuals) if residuals else None,
        failure_label=primary_failure,
        feedback=feedback,
        member_feedback=member_feedback,
        lifecycle_events=lifecycle_events,
        verified_solutions=verified_solutions,
    )


def _aggregate_action_failure_label(
    *,
    accepted: bool,
    acceptance_flags: list[bool],
    failure_labels: list[str],
) -> str:
    """Select a rejected member's real cause without leaking success sentinels."""
    if len(acceptance_flags) != len(failure_labels):
        raise ValueError("member acceptance and failure labels must align")
    if accepted:
        return "none"
    rejected_counts = Counter(
        label
        for member_accepted, label in zip(
            acceptance_flags, failure_labels, strict=True
        )
        if not member_accepted and label not in {"", "none", "accepted"}
    )
    if rejected_counts:
        return min(rejected_counts, key=lambda label: (-rejected_counts[label], label))
    return "coverage_shortfall"


def _residual_history_summary(history: list[float]) -> dict[str, Any]:
    """Return bounded convergence evidence while keeping the full trace private."""

    residuals = [float(value) for value in history if math.isfinite(float(value)) and value >= 0.0]
    if not residuals:
        return {
            "residual_history_length": 0,
            "initial_true_residual": None,
            "best_true_residual": None,
            "residual_reduction_factor": None,
            "tail_log10_residual_slope": None,
            "convergence_pattern": "no_history",
        }
    tiny = sys.float_info.min
    initial = residuals[0]
    best = min(residuals)
    reduction = initial / max(residuals[-1], tiny) if initial > 0.0 else None
    tail_start = max(0, len(residuals) // 2)
    tail = residuals[tail_start:]
    tail_slope = None
    if len(tail) >= 2:
        tail_slope = (
            math.log10(max(tail[-1], tiny)) - math.log10(max(tail[0], tiny))
        ) / (len(tail) - 1)
    if len(residuals) < 2:
        pattern = "insufficient_history"
    elif tail_slope is not None and tail_slope >= -1e-3:
        pattern = "stagnating"
    elif sum(
        right <= left for left, right in pairwise(residuals)
    ) / (len(residuals) - 1) < 0.6:
        pattern = "erratic"
    elif tail_slope is not None and tail_slope > -0.05:
        pattern = "slow_progress"
    else:
        pattern = "progressing"
    return {
        "residual_history_length": len(residuals),
        "initial_true_residual": initial,
        "best_true_residual": best,
        "residual_reduction_factor": reduction,
        "tail_log10_residual_slope": tail_slope,
        "convergence_pattern": pattern,
    }


def _aggregate_residual_history_summary(histories: list[list[float]]) -> dict[str, Any]:
    summaries = [_residual_history_summary(history) for history in histories]
    observed = [row for row in summaries if row["residual_history_length"]]
    if not observed:
        return _residual_history_summary([])
    pattern_priority = {
        "stagnating": 4,
        "erratic": 3,
        "slow_progress": 2,
        "progressing": 1,
        "insufficient_history": 0,
    }
    return {
        "residual_history_length": sum(int(row["residual_history_length"]) for row in observed),
        "initial_true_residual": max(float(row["initial_true_residual"]) for row in observed),
        "best_true_residual": max(float(row["best_true_residual"]) for row in observed),
        "residual_reduction_factor": min(
            float(row["residual_reduction_factor"])
            for row in observed
            if row["residual_reduction_factor"] is not None
        )
        if any(row["residual_reduction_factor"] is not None for row in observed)
        else None,
        "tail_log10_residual_slope": max(
            float(row["tail_log10_residual_slope"])
            for row in observed
            if row["tail_log10_residual_slope"] is not None
        )
        if any(row["tail_log10_residual_slope"] is not None for row in observed)
        else None,
        "convergence_pattern": max(
            (str(row["convergence_pattern"]) for row in observed),
            key=lambda value: pattern_priority.get(value, -1),
        ),
    }


class _TrustedActionSession:
    """Persistent, crash-contained numerical worker for one M workload arm."""

    def __init__(self, *, workload, epsilon_b: float, validate_setup_fingerprint: bool) -> None:
        context = mp.get_context("spawn")
        self._connection, worker_connection = context.Pipe(duplex=True)
        self._process = context.Process(
            target=_trusted_action_session_worker_entry,
            kwargs={
                "connection": worker_connection,
                "workload_payload": workload.model_dump(mode="json"),
                "epsilon_b": epsilon_b,
                "validate_setup_fingerprint": validate_setup_fingerprint,
            },
        )
        self._process.daemon = True
        self._request_index = 0
        self._startup_charged = False
        self._closed = False
        self._contract = workload.contract
        started = time.monotonic()
        self._process.start()
        worker_connection.close()
        self._startup_time_sec = None
        self._baseline_rss_bytes = None
        deadline = started + workload.contract.action_worker_startup_timeout_sec
        while time.monotonic() < deadline:
            if not self._connection.poll(min(0.01, deadline - time.monotonic())):
                if not self._process.is_alive():
                    break
                continue
            try:
                message = self._connection.recv()
            except EOFError:
                break
            if message.get("event") == "ready":
                self._startup_time_sec = time.monotonic() - started
                self._baseline_rss_bytes = message.get("baseline_rss_bytes")
                return
        self.close(force=True)
        raise RuntimeError("trusted M workload session failed to start")

    @property
    def available(self) -> bool:
        return not self._closed and self._process.is_alive()

    def execute(self, *, proposal, workflow, timeout_sec: float | None) -> _TrustedActionOutcome:
        if not self.available:
            return _action_worker_failure_outcome(
                label="workload_session_unavailable",
                elapsed=0.0,
                exitcode=self._process.exitcode,
            )
        request_id = self._request_index
        self._request_index += 1
        started = time.monotonic()
        self._connection.send(
            {
                "event": "execute",
                "request_id": request_id,
                "proposal": proposal.model_dump(mode="json"),
                "workflow": workflow.model_dump(mode="json"),
            }
        )
        deadline = None if timeout_sec is None else started + timeout_sec
        sampled_peak = self._baseline_rss_bytes
        payload = None
        while payload is None:
            if deadline is not None and time.monotonic() >= deadline:
                break
            sampled = _process_rss_bytes(self._process.pid)
            if sampled is not None:
                sampled_peak = max(sampled_peak or 0, sampled)
            wait = 0.002 if deadline is None else min(0.002, max(0.0, deadline - time.monotonic()))
            if not self._connection.poll(wait):
                if not self._process.is_alive():
                    break
                continue
            try:
                message = self._connection.recv()
            except EOFError:
                break
            if message.get("event") == "result" and message.get("request_id") == request_id:
                payload = message
        elapsed = time.monotonic() - started
        if payload is None:
            timed_out = self._process.is_alive()
            exitcode = self._process.exitcode
            self.close(force=True)
            return _action_worker_failure_outcome(
                label="timeout" if timed_out else "native_action_crash",
                elapsed=elapsed,
                exitcode=exitcode,
                timed_out=timed_out,
                baseline_rss_bytes=self._baseline_rss_bytes,
                incremental_peak_rss_bytes=_incremental_rss(sampled_peak, self._baseline_rss_bytes),
            )
        if payload.get("outcome") is None:
            return _action_worker_failure_outcome(
                label="action_worker_exception",
                elapsed=elapsed,
                exitcode=self._process.exitcode,
                error_type=payload.get("error_type"),
            )
        current_rss = payload.get("current_rss_bytes")
        sampled_peak = max(
            [value for value in (sampled_peak, payload.get("peak_rss_bytes")) if value is not None],
            default=None,
        )
        startup_time = 0.0 if self._startup_charged else self._startup_time_sec
        self._startup_charged = True
        outcome = replace(
            payload["outcome"],
            peak_rss_bytes=max(
                [
                    value
                    for value in (payload["outcome"].peak_rss_bytes, sampled_peak)
                    if value is not None
                ],
                default=None,
            ),
            action_worker_wall_time_sec=elapsed + float(startup_time or 0.0),
            action_worker_startup_time_sec=startup_time,
            action_worker_numerical_time_sec=payload.get("numerical_time_sec"),
            action_worker_exitcode=self._process.exitcode,
            baseline_rss_bytes=self._baseline_rss_bytes,
            incremental_peak_rss_bytes=_incremental_rss(sampled_peak, self._baseline_rss_bytes),
            retained_rss_bytes=(
                max(0, int(current_rss) - int(self._baseline_rss_bytes))
                if current_rss is not None and self._baseline_rss_bytes is not None
                else None
            ),
        )
        return _apply_action_resource_contract(outcome, self._contract)

    def close(self, *, force: bool = False) -> None:
        if self._closed:
            return
        self._closed = True
        if self._process.is_alive() and not force:
            try:
                self._connection.send({"event": "close"})
            except Exception:
                force = True
            else:
                self._process.join(timeout=2.0)
        if self._process.is_alive():
            self._process.terminate()
            self._process.join(timeout=5.0)
        try:
            self._connection.close()
        except Exception:
            pass

    def __del__(self) -> None:
        # Best-effort containment if an unexpected controller exception unwinds
        # before the explicit close at the end of the workload arm.
        try:
            self.close(force=True)
        except Exception:
            pass


def _trusted_m_session_for_proposal(
    trusted_session: _TrustedActionSession | None,
    *,
    proposal: FormalActionProposal,
    workload: FormalWorkload,
    epsilon_b: float,
    validate_setup_fingerprint: bool,
) -> _TrustedActionSession:
    """Recover a dead M worker only for actions that establish clean state."""
    if trusted_session is None:
        return _TrustedActionSession(
            workload=workload,
            epsilon_b=epsilon_b,
            validate_setup_fingerprint=validate_setup_fingerprint,
        )
    if trusted_session.available:
        return trusted_session
    if proposal.lifecycle.setup_operation == "reuse_same_matrix":
        return trusted_session
    trusted_session.close(force=True)
    return _TrustedActionSession(
        workload=workload,
        epsilon_b=epsilon_b,
        validate_setup_fingerprint=validate_setup_fingerprint,
    )


def _trusted_action_session_worker_entry(
    *,
    connection,
    workload_payload,
    epsilon_b,
    validate_setup_fingerprint,
) -> None:
    try:
        workload = FormalWorkload.model_validate(workload_payload)
        cases = _materialize_workload_cases(workload)
        profiles = [profile_matrix(case) for case in cases]
        retained_setup_cache: dict[str, Any] = {}
        connection.send(
            {
                "event": "ready",
                "baseline_rss_bytes": _current_rss_bytes(),
            }
        )
        while True:
            request = connection.recv()
            if request.get("event") == "close":
                return
            if request.get("event") != "execute":
                continue
            numerical_started = time.monotonic()
            try:
                outcome = _execute_trusted_action(
                    workload=workload,
                    cases=cases,
                    profiles=profiles,
                    proposal=FormalActionProposal.model_validate(request["proposal"]),
                    workflow=WorkflowSpec.model_validate(request["workflow"]),
                    epsilon_b=epsilon_b,
                    validate_setup_fingerprint=validate_setup_fingerprint,
                    retained_setup_cache=retained_setup_cache,
                )
                error_type = None
            except BaseException as exc:
                outcome = None
                error_type = type(exc).__name__
            connection.send(
                {
                    "event": "result",
                    "request_id": request.get("request_id"),
                    "outcome": outcome,
                    "error_type": error_type,
                    "current_rss_bytes": _current_rss_bytes(),
                    "peak_rss_bytes": _peak_rss_bytes(),
                    "numerical_time_sec": time.monotonic() - numerical_started,
                }
            )
    except BaseException as exc:
        try:
            connection.send(
                {
                    "event": "session_error",
                    "error_type": type(exc).__name__,
                }
            )
        except Exception:
            pass
    finally:
        connection.close()


def _execute_trusted_action_isolated(
    *,
    workload,
    proposal,
    workflow,
    epsilon_b,
    validate_setup_fingerprint,
    timeout_sec,
    q_system_index: int | None = None,
    q_previous_verified_solutions: list[Any | None] | None = None,
    _worker_target=None,
) -> _TrustedActionOutcome:
    """Execute one legal numerical action in a fresh process.

    Native solver crashes therefore consume exactly one trusted-execution slot
    without destroying the controller, provider ledger, or previous feedback.
    """
    context = mp.get_context("spawn")
    result_reader, result_writer = context.Pipe(duplex=False)
    process = context.Process(
        target=_worker_target or _trusted_action_worker_entry,
        kwargs={
            "result_connection": result_writer,
            "workload_payload": workload.model_dump(mode="json"),
            "proposal_payload": proposal.model_dump(mode="json"),
            "workflow_payload": workflow.model_dump(mode="json"),
            "epsilon_b": epsilon_b,
            "validate_setup_fingerprint": validate_setup_fingerprint,
            "q_system_index": q_system_index,
            "q_previous_verified_solutions": q_previous_verified_solutions,
        },
    )
    started = time.monotonic()
    process.start()
    result_writer.close()
    startup_deadline = started + workload.contract.action_worker_startup_timeout_sec
    deadline = (
        None
        if timeout_sec is None or workload.contract.time_contract_scope == "numerical_lifecycle"
        else started + timeout_sec
    )
    ready_at = None
    baseline_rss_bytes = None
    sampled_peak_rss_bytes = None
    payload = None
    while payload is None:
        now = time.monotonic()
        active_deadline = startup_deadline if ready_at is None else deadline
        if ready_at is None and deadline is not None:
            active_deadline = min(startup_deadline, deadline)
        remaining = None if active_deadline is None else active_deadline - now
        if remaining is not None and remaining <= 0.0:
            break
        if ready_at is not None:
            sampled = _process_rss_bytes(process.pid)
            if sampled is not None:
                sampled_peak_rss_bytes = max(sampled_peak_rss_bytes or 0, sampled)
        wait = 0.002 if remaining is None else min(0.002, remaining)
        if not result_reader.poll(wait):
            if not process.is_alive():
                if not result_reader.poll(0.2):
                    break
                try:
                    message = result_reader.recv()
                except EOFError:
                    break
                else:
                    if message.get("event") == "result":
                        payload = message
                    elif message.get("event") == "ready":
                        ready_at = time.monotonic()
                        baseline_rss_bytes = message.get("baseline_rss_bytes")
                    continue
            continue
        try:
            message = result_reader.recv()
        except EOFError:
            break
        if message.get("event") == "ready":
            ready_at = time.monotonic()
            baseline_rss_bytes = message.get("baseline_rss_bytes")
            sampled_peak_rss_bytes = baseline_rss_bytes
            if timeout_sec is not None and workload.contract.time_contract_scope == "numerical_lifecycle":
                deadline = ready_at + timeout_sec
            continue
        if message.get("event") == "result":
            payload = message
    join_timeout = 5.0 if deadline is None else max(0.0, deadline - time.monotonic())
    process.join(timeout=join_timeout)
    elapsed = time.monotonic() - started
    if payload is None and process.is_alive():
        process.terminate()
        process.join(timeout=5.0)
        result_reader.close()
        return _action_worker_failure_outcome(
            label=(
                "action_worker_startup_timeout"
                if ready_at is None
                and workload.contract.time_contract_scope == "numerical_lifecycle"
                else "timeout"
            ),
            elapsed=elapsed,
            exitcode=process.exitcode,
            timed_out=True,
            startup_time_sec=(elapsed if ready_at is None else ready_at - started),
            numerical_time_sec=(None if ready_at is None else elapsed - (ready_at - started)),
            baseline_rss_bytes=baseline_rss_bytes,
            incremental_peak_rss_bytes=_incremental_rss(
                sampled_peak_rss_bytes, baseline_rss_bytes
            ),
        )
    if payload is None:
        if ready_at is None:
            # The worker died before signalling readiness, so it never reached
            # the numerics: this is the session failing to launch or bind, not
            # the configuration failing to solve. The distinction matters
            # downstream, where the diagnosis would otherwise tell the policy to
            # try a different solver/preconditioner pair and attribute a launch
            # failure to a configuration that never ran. The timeout branch
            # above already separates the two on the same signal.
            label = "action_worker_session_launch_failure"
        elif (process.exitcode or 0) < 0:
            label = "native_action_crash"
        else:
            label = "action_worker_exit_nonzero"
        result_reader.close()
        return _action_worker_failure_outcome(
            label=label,
            elapsed=elapsed,
            exitcode=process.exitcode,
            startup_time_sec=(elapsed if ready_at is None else ready_at - started),
        )
    if process.is_alive():
        process.terminate()
        process.join(timeout=5.0)
        result_reader.close()
        return _action_worker_failure_outcome(
            label="action_worker_cleanup_timeout",
            elapsed=elapsed,
            exitcode=process.exitcode,
            timed_out=True,
        )
    if payload.get("outcome") is None:
        result_reader.close()
        return _action_worker_failure_outcome(
            label="action_worker_exception",
            elapsed=elapsed,
            exitcode=process.exitcode,
            error_type=payload.get("error_type"),
        )
    outcome = payload["outcome"]
    child_peak = payload.get("peak_rss_bytes")
    process_peak = max(
        [value for value in (outcome.peak_rss_bytes, sampled_peak_rss_bytes, child_peak) if value is not None],
        default=None,
    )
    # Incremental RSS is based only on post-ready parent samples. The child's
    # lifetime ru_maxrss may contain an earlier import/materialization peak and
    # would reintroduce the startup contamination this measurement removes.
    incremental_peak = _incremental_rss(sampled_peak_rss_bytes, baseline_rss_bytes)
    measured = replace(
        outcome,
        peak_rss_bytes=process_peak,
        action_worker_wall_time_sec=elapsed,
        action_worker_startup_time_sec=(
            payload.get("startup_time_sec")
            if payload.get("startup_time_sec") is not None
            else (ready_at - started if ready_at is not None else None)
        ),
        action_worker_numerical_time_sec=payload.get("numerical_time_sec"),
        action_worker_exitcode=process.exitcode,
        baseline_rss_bytes=baseline_rss_bytes,
        incremental_peak_rss_bytes=incremental_peak,
    )
    result_reader.close()
    return _apply_action_resource_contract(measured, workload.contract)


def _trusted_action_worker_entry(
    *,
    result_connection,
    workload_payload,
    proposal_payload,
    workflow_payload,
    epsilon_b,
    validate_setup_fingerprint,
    q_system_index=None,
    q_previous_verified_solutions=None,
) -> None:
    try:
        workload = FormalWorkload.model_validate(workload_payload)
        cases = _materialize_workload_cases(workload)
        profiles = [profile_matrix(case) for case in cases]
        baseline_rss_bytes = _current_rss_bytes()
        result_connection.send(
            {
                "event": "ready",
                "baseline_rss_bytes": baseline_rss_bytes,
            }
        )
        numerical_started = time.monotonic()
        outcome = _execute_trusted_action(
            workload=workload,
            cases=cases,
            profiles=profiles,
            proposal=FormalActionProposal.model_validate(proposal_payload),
            workflow=WorkflowSpec.model_validate(workflow_payload),
            epsilon_b=epsilon_b,
            validate_setup_fingerprint=validate_setup_fingerprint,
            q_system_index=q_system_index,
            q_previous_verified_solutions=q_previous_verified_solutions,
        )
        result_connection.send(
            {
                "event": "result",
                "outcome": outcome,
                "error_type": None,
                "baseline_rss_bytes": baseline_rss_bytes,
                "peak_rss_bytes": _peak_rss_bytes(),
                "numerical_time_sec": time.monotonic() - numerical_started,
            }
        )
    except BaseException as exc:
        try:
            result_connection.send(
                {
                    "event": "result",
                    "outcome": None,
                    "error_type": type(exc).__name__,
                }
            )
        except (BrokenPipeError, EOFError, OSError):
            pass
    finally:
        result_connection.close()


def _action_worker_failure_outcome(
    *,
    label: str,
    elapsed: float,
    exitcode: int | None,
    error_type: str | None = None,
    timed_out: bool = False,
    startup_time_sec: float | None = None,
    numerical_time_sec: float | None = None,
    baseline_rss_bytes: int | None = None,
    incremental_peak_rss_bytes: int | None = None,
) -> _TrustedActionOutcome:
    feedback = project_public_feedback(
        {
            "accepted": False,
            "failure_label": label,
            "solve_time_sec": elapsed if label == "timeout" else None,
            "failure_stage": "execution_runtime",
        }
    )
    return _TrustedActionOutcome(
        accepted=False,
        preprocess_time_sec=None,
        setup_time_sec=None,
        solve_time_sec=None,
        verify_time_sec=None,
        peak_rss_bytes=None,
        memory_estimate_bytes=None,
        iteration_count=None,
        matvec_count=None,
        preconditioner_apply_count=None,
        factor_nnz=None,
        fill_ratio=None,
        member_residual_histories=[],
        worst_true_relative_residual=None,
        failure_label=label,
        feedback=feedback,
        member_feedback=[feedback],
        lifecycle_events=[],
        action_worker_wall_time_sec=elapsed,
        action_worker_startup_time_sec=startup_time_sec,
        action_worker_numerical_time_sec=numerical_time_sec,
        action_worker_exitcode=exitcode,
        action_worker_error_type=error_type,
        action_worker_timed_out=timed_out,
        baseline_rss_bytes=baseline_rss_bytes,
        incremental_peak_rss_bytes=incremental_peak_rss_bytes,
    )


def _apply_action_resource_contract(
    outcome: _TrustedActionOutcome,
    contract,
) -> _TrustedActionOutcome:
    """Apply V6 resource semantics after isolated-worker telemetry is available."""

    failure_label = None
    measured_memory = None
    if contract.peak_memory_bytes is not None:
        if contract.memory_contract_scope == "process_peak_rss":
            measured_memory = outcome.peak_rss_bytes
            label = "peak_rss_contract_exceeded"
        elif contract.memory_contract_scope == "incremental_numerical_rss":
            measured_memory = outcome.incremental_peak_rss_bytes
            label = "incremental_numerical_rss_contract_exceeded"
        elif contract.memory_contract_scope == "workload_retained_rss":
            # The contract bounds how much memory the workload may hold at any
            # instant, so it is checked against the high-water mark over the
            # retained lifetime. `retained_rss_bytes` is end-of-lifetime
            # residency: it feeds the M amortization metric but is not an upper
            # bound, because a setup that spikes past the cap and then frees
            # would satisfy it while having already needed the memory. Taking
            # the maximum keeps the check conservative on every backend path,
            # including development paths whose two figures use different
            # baselines, and can only reject more than the residency alone.
            # Only the native platform may substitute the peak here. There both
            # figures are absolute charges read from the same cgroup process
            # tree, so the peak is the stricter reading of the same quantity --
            # and it is the cgroup process-tree peak that the paper claims as
            # formal RAM evidence. On the legacy session path the two figures
            # use different baselines (absolute peak versus increment over the
            # controller baseline), so mixing them would reject actions for
            # memory the interpreter had already reserved.
            if contract.execution_platform == NATIVE_EXECUTION_PLATFORM:
                measured_memory = _max_measured_memory(
                    outcome.peak_rss_bytes, outcome.retained_rss_bytes
                )
            else:
                measured_memory = outcome.retained_rss_bytes
            label = "workload_retained_rss_contract_exceeded"
        else:
            measured_memory = outcome.memory_estimate_bytes
            label = "estimated_numerical_memory_contract_exceeded"
        if measured_memory is None:
            failure_label = f"{contract.memory_contract_scope}_measurement_unavailable"
        elif measured_memory > contract.peak_memory_bytes:
            failure_label = label

    if (
        failure_label is None
        and contract.per_action_timeout_sec is not None
        and contract.time_contract_scope == "numerical_lifecycle"
    ):
        numerical_time = outcome.action_worker_numerical_time_sec
        if numerical_time is None:
            failure_label = "numerical_lifecycle_time_measurement_unavailable"
        elif numerical_time > contract.per_action_timeout_sec:
            failure_label = "numerical_lifecycle_timeout"

    feedback = project_public_feedback(
        {
            **outcome.feedback,
            "baseline_rss_bytes": outcome.baseline_rss_bytes,
            "incremental_peak_rss_bytes": outcome.incremental_peak_rss_bytes,
            "retained_rss_bytes": outcome.retained_rss_bytes,
            "memory_estimate_bytes": outcome.memory_estimate_bytes,
            "action_worker_startup_time_sec": outcome.action_worker_startup_time_sec,
            "action_worker_numerical_time_sec": outcome.action_worker_numerical_time_sec,
        }
    )
    if failure_label is None:
        return replace(outcome, feedback=feedback)
    rejected_feedback = project_public_feedback(
        {
            **feedback,
            "accepted": False,
            "failure_label": failure_label,
            "failure_stage": "resource_contract",
        }
    )
    return replace(
        outcome,
        accepted=False,
        failure_label=failure_label,
        feedback=rejected_feedback,
        member_feedback=_invalidate_member_feedback(
            outcome.member_feedback,
            failure_label=failure_label,
            failure_stage="resource_contract",
        ),
        lifecycle_events=[
            event.model_copy(update={"accepted": False, "committed_to_sequence": False})
            for event in outcome.lifecycle_events
        ],
        verified_solutions=(
            [None] * len(outcome.verified_solutions)
            if outcome.verified_solutions is not None
            else None
        ),
    )


def _max_measured_memory(*values: int | None) -> int | None:
    """Return the largest available measurement, or None when none was taken.

    A missing figure must not silently lower the bound: the caller treats None
    as unmeasured and fails closed rather than accepting the action.
    """

    observed = [int(value) for value in values if value is not None]
    return max(observed) if observed else None


def _process_rss_bytes(pid: int | None) -> int | None:
    if pid is None:
        return None
    try:
        import psutil

        return int(psutil.Process(pid).memory_info().rss)
    except Exception:
        return None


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


def _incremental_rss(peak: int | None, baseline: int | None) -> int | None:
    if peak is None or baseline is None:
        return None
    return max(0, int(peak) - int(baseline))


def _minimum_positive_timeout(*values: float | None) -> float | None:
    positive = [float(value) for value in values if value is not None and value > 0.0]
    return min(positive) if positive else None


def _selected_objective_cost(
    outcome: _TrustedActionOutcome,
    selection_objective: Literal["deployment_time", "solve_time"],
) -> float:
    """Select by the declared metric without rewriting any recorded phase."""
    deployment_cost = _known_action_component_cost(outcome)
    if selection_objective == "deployment_time":
        return deployment_cost
    if selection_objective != "solve_time":
        raise ValueError("unknown incumbent selection objective")
    value = outcome.solve_time_sec
    if value is None or not math.isfinite(float(value)) or float(value) < 0.0:
        raise ValueError("solve-time selection requires a finite nonnegative measured solve time")
    return float(value)


def _known_action_component_cost(outcome: _TrustedActionOutcome) -> float:
    values = (
        outcome.preprocess_time_sec,
        outcome.setup_time_sec,
        outcome.solve_time_sec,
    )
    if any(value is None for value in values):
        raise ValueError("accepted action must have a complete measured deployment breakdown")
    return sum(float(value) for value in values if value is not None)


def _charge_q_transition_setup_time(
    outcome: _TrustedActionOutcome,
    elapsed_sec: float,
) -> _TrustedActionOutcome:
    """Map a successful cross-matrix transition to its measured setup phase."""

    setup_time = (
        None
        if outcome.setup_time_sec is None
        else float(outcome.setup_time_sec) + elapsed_sec
    )
    feedback = project_public_feedback(
        {
            **outcome.feedback,
            "setup_time_sec": setup_time,
        }
    )
    return replace(
        outcome,
        setup_time_sec=setup_time,
        feedback=feedback,
        action_worker_wall_time_sec=(
            None
            if outcome.action_worker_wall_time_sec is None
            else float(outcome.action_worker_wall_time_sec) + elapsed_sec
        ),
        action_worker_numerical_time_sec=(
            None
            if outcome.action_worker_numerical_time_sec is None
            else float(outcome.action_worker_numerical_time_sec) + elapsed_sec
        ),
    )


def _charge_lifecycle_validation(numerical, elapsed_sec: float) -> None:
    """Charge setup-fingerprint validation to deployment preprocessing."""
    trace = numerical.trace
    trace.preprocess_time_sec = float(trace.preprocess_time_sec or 0.0) + elapsed_sec
    trace.solver_time_sec = float(trace.solver_time_sec or 0.0) + elapsed_sec
    trace.total_time_sec = float(trace.total_time_sec or 0.0) + elapsed_sec
    trace.preconditioner_metadata = {
        **dict(trace.preconditioner_metadata or {}),
        "setup_validity_check_time_sec": elapsed_sec,
    }
    if isinstance(numerical.raw_info, dict):
        cost = numerical.raw_info.get("cost")
        if isinstance(cost, dict):
            cost["preprocess_time_sec"] = float(cost.get("preprocess_time_sec") or 0.0) + elapsed_sec
            cost["solver_time_sec"] = float(cost.get("solver_time_sec") or 0.0) + elapsed_sec
            cost["total_time_sec"] = float(cost.get("total_time_sec") or 0.0) + elapsed_sec


def _timed_formal_validation(*, case, profile, numerical, workflow, contract, epsilon_b):
    started = time.monotonic()
    validation = validate_formal_solution(
        A=case.A,
        b=case.b,
        x=numerical.x,
        workflow=workflow,
        trace=numerical.trace,
        profile=profile,
        contract=contract,
        epsilon_b=epsilon_b,
    )
    numerical.trace.verify_time_sec = float(numerical.trace.verify_time_sec or 0.0) + (
        time.monotonic() - started
    )
    return validation


def _materialize_workload_cases(workload: FormalWorkload):
    from agentic_solver.benchmark.cases import materialize_case

    base_cases = [materialize_case(spec) for spec in workload.case_specs]
    if workload.rhs_paths:
        return _materialize_explicit_rhs_cases(workload, base_cases)
    if workload.contract.regime == "S":
        return base_cases
    if workload.contract.regime == "M":
        base_case = base_cases[0]
        return [
            case_with_rhs_seed(base_case, seed, suffix=f"formal_rhs{rhs_index}")
            for rhs_index, seed in enumerate(workload.rhs_seeds)
        ]
    expanded = []
    for system_index, base_case in enumerate(base_cases):
        for rhs_index, seed in enumerate(_q_rhs_seeds_for_system(workload, system_index)):
            expanded.append(
                case_with_rhs_seed(
                    base_case,
                    seed,
                    suffix=f"formal_q{system_index}_rhs{rhs_index}",
                )
            )
    return expanded


def _materialize_explicit_rhs_cases(workload: FormalWorkload, base_cases):
    from pathlib import Path
    import numpy as np
    from agentic_solver.matrix_cases.case import MatrixCase

    materialized = []
    rhs_count = workload.contract.rhs_count
    for system_index in range(workload.contract.system_count):
        base_case = base_cases[0] if workload.contract.regime == "M" else base_cases[system_index]
        for rhs_index in range(rhs_count):
            member_index = system_index * rhs_count + rhs_index
            rhs_path = Path(workload.rhs_paths[member_index])
            if not rhs_path.is_file():
                raise FileNotFoundError(f"explicit RHS path does not exist: {rhs_path}")
            rhs = (
                np.load(rhs_path, allow_pickle=False)
                if rhs_path.suffix.lower() == ".npy"
                else np.loadtxt(rhs_path, dtype=float)
            )
            rhs_vector = np.asarray(rhs, dtype=float).reshape(-1)
            if rhs_vector.shape[0] != base_case.A.shape[0]:
                raise ValueError(
                    "explicit RHS length "
                    f"{rhs_vector.shape[0]} does not match matrix dimension "
                    f"{base_case.A.shape[0]} for system {system_index}, RHS {rhs_index}"
                )
            if not np.all(np.isfinite(rhs_vector)):
                raise ValueError(
                    f"explicit RHS contains non-finite values for system {system_index}, "
                    f"RHS {rhs_index}"
                )
            materialized.append(
                MatrixCase(
                    case_id=f"{base_case.case_id}::formal_explicit_{system_index}_{rhs_index}",
                    A=base_case.A,
                    b=rhs_vector,
                    metadata=base_case.metadata,
                )
            )
    return materialized


def _q_rhs_seeds_for_system(workload: FormalWorkload, system_index: int) -> list[int]:
    rhs_count = workload.contract.rhs_count
    seeds = workload.rhs_seeds
    if rhs_count == 1:
        return [seeds[0] if len(seeds) == 1 else seeds[system_index]]
    if len(seeds) == rhs_count:
        return list(seeds)
    offset = system_index * rhs_count
    return list(seeds[offset : offset + rhs_count])


def _trace_peak_rss_bytes(trace) -> int | None:
    return int(float(trace.memory_peak_mb) * 1024 * 1024) if trace.memory_peak_mb is not None else None


def _record_process_peak_rss(trace) -> None:
    """Make process high-water RSS authoritative before contract validation."""
    try:
        raw = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        measured = raw if sys.platform == "darwin" else raw * 1024
    except Exception:
        return
    existing = _trace_peak_rss_bytes(trace) or 0
    trace.memory_peak_mb = max(existing, measured) / (1024 * 1024)


def _charged_trusted_worker_wall(ledger: FormalRunLedger) -> float:
    return sum(float(item.action_worker_wall_time_sec or 0.0) for item in ledger.executions)


def _workload_deadline_elapsed(
    started: float,
    contract,
    ledger: FormalRunLedger,
) -> float:
    if contract.workload_deadline_scope == "trusted_numerical_worker":
        return _charged_trusted_worker_wall(ledger)
    return time.monotonic() - started


def _workload_deadline_exceeded(
    started: float,
    contract,
    ledger: FormalRunLedger,
) -> bool:
    deadline = contract.workload_deadline_sec
    return deadline is not None and _workload_deadline_elapsed(started, contract, ledger) >= deadline


def _remaining_workload_deadline(
    started: float,
    contract,
    ledger: FormalRunLedger,
) -> float | None:
    if contract.workload_deadline_sec is None:
        return None
    return max(
        0.0,
        contract.workload_deadline_sec - _workload_deadline_elapsed(started, contract, ledger),
    )


def _workload_deadline_exceeded_after_outcome(
    started: float,
    contract,
    ledger: FormalRunLedger,
    outcome: _TrustedActionOutcome,
) -> bool:
    deadline = contract.workload_deadline_sec
    if deadline is None:
        return False
    elapsed = _workload_deadline_elapsed(started, contract, ledger)
    if contract.workload_deadline_scope == "trusted_numerical_worker":
        elapsed += float(outcome.action_worker_wall_time_sec or 0.0)
    return elapsed > deadline


def _proposal_error_category(proposal_result: Any) -> str | None:
    """Return a bounded diagnostic category without persisting raw model text."""
    if proposal_result.status == "provider_failed":
        trace = dict(proposal_result.provider_trace or {})
        return str(trace.get("error_type") or "provider_call_failure")
    if proposal_result.status != "malformed":
        return None
    message = str(proposal_result.error_message or "")
    if "native action tool input has missing=" in message:
        return "native_required_field_missing"
    if "native configuration" in message or (
        "configuration" in message and "valid dictionary" in message
    ):
        return "native_configuration_transport_invalid"
    if "ValidationError" in message:
        return "typed_proposal_schema_invalid"
    return "proposal_parsing_failure"


def _provider_accounting(
    trace: dict[str, Any] | None,
    *,
    proposal_origin: str = "unknown",
) -> tuple[float, int, int, float, bool, bool, str | None, str | None, str | None]:
    payload = trace or {}
    provider_cost = payload.get("provider_cost_usd")
    deterministic_zero_cost = trace is None and proposal_origin in {
        "deterministic_anchor",
        "deterministic_control",
        "scripted",
    }
    return (
        float(payload.get("latency_sec") or 0.0),
        int(payload.get("prompt_tokens") or 0),
        int(payload.get("completion_tokens") or 0),
        float(provider_cost or 0.0),
        provider_cost is not None or deterministic_zero_cost,
        trace is not None,
        str(payload["status"]) if payload.get("status") is not None else None,
        str(payload["provider"]) if payload.get("provider") is not None else None,
        str(payload["model"]) if payload.get("model") is not None else None,
    )


def _optional_float(value: Any) -> float | None:
    return None if value is None else float(value)


def _finite_nonnegative_float(value: Any) -> float | None:
    if value is None:
        return None
    parsed = float(value)
    return parsed if math.isfinite(parsed) and parsed >= 0.0 else None


def _proposal_charge(
    index,
    action_hash,
    latency,
    input_tokens,
    output_tokens,
    provider_cost,
    provider_cost_known,
    provider_trace_present,
    provider_status,
    provider_name,
    provider_model,
    *,
    proposal_origin="unknown",
    search_metadata=None,
    legality,
    legality_reason=None,
    terminal,
    duplicate=False,
    affordable=None,
):
    return ProposalCharge(
        proposal_index=index,
        policy_sha256=action_hash,
        proposed_action_sha256s=[action_hash],
        parse_status="valid",
        legality_status=legality,
        legality_reason=legality_reason,
        duplicate=duplicate,
        affordable=affordable,
        provider_latency_sec=latency,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        provider_cost_usd=provider_cost,
        provider_cost_known=provider_cost_known,
        provider_trace_present=provider_trace_present,
        provider_status=provider_status,
        provider_name=provider_name,
        provider_model=provider_model,
        proposal_origin=proposal_origin,
        **_proposal_search_fields(search_metadata),
        terminal_outcome=terminal,
    )


def _proposal_search_fields(metadata):
    row = dict(metadata or {})
    phase = str(row.get("search_phase") or "not_applicable")
    if phase not in {
        "independent_seed",
        "branch_repair",
        "seeded_continuation",
        "sequential_initial",
        "sequential_position_initial",
        "sequential_position_cost_refinement",
        "sequential_revision",
        "sequential_cost_refinement",
        "funnel_repeat",
        "funnel_repair",
        "funnel_recovery",
        "funnel_tune_once",
    }:
        phase = "not_applicable"
    return {
        "search_phase": phase,
        "search_branch_rank": row.get("repair_branch_rank"),
        "search_depth": row.get("repair_depth"),
        "sequence_position": row.get("sequence_position"),
    }


def _failure_stage(label: str) -> str:
    if "preconditioner" in label:
        return "setup"
    if label in {"timeout", "stagnation", "breakdown", "solver_exception"}:
        return "solve"
    if label in {
        "true_residual_rejection",
        "non_finite_solution",
        "non_finite_true_residual",
        "assumption_mismatch",
        "coverage_shortfall",
    }:
        return "verify"
    if label in {"illegal_action", "native_trusted_gate_rejection"}:
        return "policy_validation"
    if (
        label in {
            "workload_deadline_exceeded",
            "memory_limit_exceeded",
            "memory_measurement_unavailable",
            "numerical_lifecycle_timeout",
        }
        or "_contract_exceeded" in label
        or label.endswith("_measurement_unavailable")
    ):
        return "resource_contract"
    if label.startswith("action_worker_") or label == "native_action_crash":
        return "execution_runtime"
    return "unknown"


def _deadline_rejected_outcome(outcome: _TrustedActionOutcome) -> _TrustedActionOutcome:
    feedback = project_public_feedback(
        {
            **outcome.feedback,
            "accepted": False,
            "failure_label": "workload_deadline_exceeded",
            "failure_stage": "resource_contract",
        }
    )
    return replace(
        outcome,
        accepted=False,
        failure_label="workload_deadline_exceeded",
        feedback=feedback,
        member_feedback=_invalidate_member_feedback(
            outcome.member_feedback,
            failure_label="workload_deadline_exceeded",
            failure_stage="resource_contract",
        ),
        lifecycle_events=[
            event.model_copy(update={"accepted": False, "committed_to_sequence": False})
            for event in outcome.lifecycle_events
        ],
        verified_solutions=(
            [None] * len(outcome.verified_solutions)
            if outcome.verified_solutions is not None
            else None
        ),
    )


def _invalidate_member_feedback(
    rows: list[dict[str, Any]],
    *,
    failure_label: str,
    failure_stage: str,
) -> list[dict[str, Any]]:
    """Invalidate previously successful members while preserving real member failures."""
    if not rows:
        return [
            project_public_feedback(
                {
                    "accepted": False,
                    "failure_label": failure_label,
                    "failure_stage": failure_stage,
                }
            )
        ]
    invalidated = []
    for row in rows:
        member_was_accepted = bool(row.get("accepted", False))
        invalidated.append(
            project_public_feedback(
                {
                    **row,
                    "accepted": False,
                    "failure_label": (
                        failure_label if member_was_accepted else row.get("failure_label")
                    ),
                    "failure_stage": (
                        failure_stage if member_was_accepted else row.get("failure_stage")
                    ),
                }
            )
        )
    return invalidated


def _append_history(
    history: list[dict[str, Any]],
    proposal: FormalActionProposal,
    feedback: dict[str, Any],
    visibility: HistoryVisibility,
    *,
    metadata: dict[str, Any] | None = None,
    action_sha256: str | None = None,
) -> None:
    if visibility == "none":
        return
    if proposal.action is None or proposal.lifecycle is None:
        raise ValueError("action history requires an action and lifecycle intent")
    action_state = {
        "action": public_action_prompt_projection(
            proposal.action.model_dump(mode="json")
        ),
        "lifecycle": proposal.lifecycle.model_dump(mode="json"),
        **dict(metadata or {}),
    }
    if action_sha256 is not None:
        action_state["action_sha256"] = action_sha256
    if visibility == "state_only":
        history.append(action_state)
    elif visibility == "scalar":
        history.append({**action_state, "scalar_feedback": project_scalar_feedback(feedback)})
    else:
        history.append({**action_state, "feedback": feedback})


def _append_nonaction_history(
    history: list[dict[str, Any]],
    feedback: dict[str, Any],
    visibility: HistoryVisibility,
    *,
    metadata: dict[str, Any] | None = None,
) -> None:
    if visibility == "none":
        return
    state = dict(metadata or {})
    if visibility == "state_only":
        history.append(state)
    elif visibility == "scalar":
        history.append({**state, "scalar_feedback": project_scalar_feedback(feedback)})
    else:
        history.append({**state, "feedback": feedback})


def _committed_policy_record(
    history: list[dict[str, Any]],
    *,
    action_sha256: str,
    sequence_position: int,
) -> dict[str, Any] | None:
    """Project the selected public Q policy without carrying prior feedback forward."""

    selected = next(
        (
            entry
            for entry in reversed(history)
            if entry.get("action_sha256") == action_sha256
            and entry.get("sequence_position") == sequence_position
            and entry.get("action")
            and entry.get("lifecycle")
        ),
        None,
    )
    if selected is None:
        return None
    return {
        "sequence_position": sequence_position,
        "action_sha256": action_sha256,
        "action": dict(selected["action"]),
        "lifecycle": dict(selected["lifecycle"]),
    }


def _trusted_stop_admissible(
    *,
    contract,
    any_accepted: bool,
    q_system_index: int,
    remaining_proposals: int,
    remaining_executions: int,
    trusted_feedback: dict[str, Any],
    allow_success_stop: bool = True,
) -> bool:
    if contract.regime in {"S", "M"} and any_accepted and allow_success_stop:
        return True
    if contract.regime == "Q" and q_system_index >= contract.system_count:
        return True
    if contract.regime == "Q":
        remaining_q_units = contract.system_count - q_system_index
        if (
            remaining_proposals < remaining_q_units
            or remaining_executions < remaining_q_units
        ):
            return True
    if remaining_proposals <= 0 or remaining_executions <= 0:
        return True
    if not bool(trusted_feedback.get("stop_recommended", False)):
        return False
    return str(trusted_feedback.get("diagnosis_category") or "") in {
        "mathematical_infeasibility",
        "resource_observability_failure",
        "worker_infrastructure_failure",
        "workload_budget_exhausted",
    }


def _terminal_from_feedback(feedback: dict[str, Any]) -> str:
    failure = str(feedback.get("failure_label") or "")
    if failure == "workload_deadline_exceeded":
        return "workload_deadline_exceeded"
    if failure == "true_residual_rejection":
        return "verification_failed"
    if failure in {
        "proposal_grammar_failure",
        "provider_call_failure",
        "duplicate_action",
        "illegal_action",
        "policy_abstention",
        "unsupported_stop",
    }:
        return "budget_exhausted"
    return "execution_failed"

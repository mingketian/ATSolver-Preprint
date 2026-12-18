"""Explicit six-agent orchestration primitives for the formal ATSolver protocol.

The agents share one bounded run state. Recommendation and Fixing delegate to
the same frozen proposer interface and therefore consume exactly the proposal
slots already declared by the contract. The other agents are trusted,
deterministic roles; none can create or execute a hidden solver action.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, TypeVar

from agentic_solver.formal_protocol.cost_model import (
    execution_deployment_cost,
    summarize_formal_costs,
)
from agentic_solver.formal_protocol.diagnosis import diagnose_public_feedback
from agentic_solver.formal_protocol.manifest import formal_proposal_sha256
from agentic_solver.formal_protocol.proposer import FormalProposer
from agentic_solver.formal_protocol.schemas import (
    FormalAgentEvent,
    FormalAgentRole,
    FormalPolicyDecisionRecord,
    FormalProposalResult,
    FormalReflectionSummary,
    FormalRunRecord,
    PublicWorkloadCard,
    WorkloadContract,
)
from agentic_solver.formal_protocol.action_identity import (
    action_preconditioner_name,
    action_solver_name,
)
from agentic_solver.formal_protocol.workload_summary import build_public_workload_summary
from agentic_solver.profiling.matrix_profile import profile_matrix


T = TypeVar("T")


@dataclass(frozen=True)
class MatrixAnalysisHandoff:
    """Private analysis result handed to public projection and policy roles."""

    private_cases: list[Any]
    profiles: list[Any]
    workload_summary: dict[str, Any]
    elapsed_sec: float


@dataclass(frozen=True)
class DiagnosisHandoff:
    """Allowlisted verifier-grounded diagnosis consumed by the Fixing Agent."""

    feedback: dict[str, Any]
    proposal_index: int
    sequence_position: int | None


@dataclass
class FormalAgentTrace:
    """Deterministic, identity-free trace of agent invocations and handoffs."""

    events: list[FormalAgentEvent] = field(default_factory=list)

    def record(
        self,
        *,
        agent_id: str,
        agent_role: FormalAgentRole,
        event_type: str,
        status: str,
        evidence: dict[str, Any],
        proposal_index: int | None = None,
        execution_index: int | None = None,
        sequence_position: int | None = None,
        source_agent_id: str | None = None,
        target_agent_id: str | None = None,
        handoff_type: str | None = None,
    ) -> None:
        self.events.append(
            FormalAgentEvent(
                event_index=len(self.events),
                agent_id=agent_id,
                agent_role=agent_role,
                event_type=event_type,
                status=status,
                proposal_index=proposal_index,
                execution_index=execution_index,
                sequence_position=sequence_position,
                source_agent_id=source_agent_id,
                target_agent_id=target_agent_id,
                handoff_type=handoff_type,
                evidence_sha256=_evidence_sha256(evidence),
            )
        )

    def handoff(
        self,
        *,
        source_agent_id: str,
        source_agent_role: FormalAgentRole,
        target_agent_id: str,
        handoff_type: str,
        evidence: dict[str, Any],
        proposal_index: int | None = None,
        execution_index: int | None = None,
        sequence_position: int | None = None,
    ) -> None:
        self.record(
            agent_id=source_agent_id,
            agent_role=source_agent_role,
            event_type="handoff",
            status="completed",
            evidence=evidence,
            proposal_index=proposal_index,
            execution_index=execution_index,
            sequence_position=sequence_position,
            source_agent_id=source_agent_id,
            target_agent_id=target_agent_id,
            handoff_type=handoff_type,
        )


@dataclass
class MatrixAnalysisAgent:
    trace: FormalAgentTrace
    agent_id: str = "matrix_analysis_agent"
    agent_role: FormalAgentRole = "matrix_analysis"

    def analyze(
        self,
        *,
        workload: Any,
        materialize_workload: Callable[[Any], list[Any]],
    ) -> MatrixAnalysisHandoff:
        self.trace.record(
            agent_id=self.agent_id,
            agent_role=self.agent_role,
            event_type="invoked",
            status="running",
            evidence={"regime": workload.contract.regime},
        )
        started = time.monotonic()
        private_cases = materialize_workload(workload)
        profiles = [profile_matrix(case) for case in private_cases]
        workload_summary = build_public_workload_summary(private_cases, profiles)
        elapsed = time.monotonic() - started
        self.trace.record(
            agent_id=self.agent_id,
            agent_role=self.agent_role,
            event_type="completed",
            status="profiled",
            evidence={
                "regime": workload.contract.regime,
                "case_count": len(private_cases),
                "profile_count": len(profiles),
            },
        )
        return MatrixAnalysisHandoff(
            private_cases=private_cases,
            profiles=profiles,
            workload_summary=workload_summary,
            elapsed_sec=elapsed,
        )


@dataclass
class RecommendationAgent:
    trace: FormalAgentTrace
    decision_records: list[FormalPolicyDecisionRecord]
    agent_id: str = "recommendation_agent"
    agent_role: FormalAgentRole = "recommendation"

    def propose(
        self,
        *,
        proposer: FormalProposer,
        card: PublicWorkloadCard,
        proposal_index: int,
        sequence_position: int | None,
    ) -> FormalProposalResult:
        return _run_policy_agent(
            trace=self.trace,
            agent_id=self.agent_id,
            agent_role=self.agent_role,
            proposer=proposer,
            card=card,
            proposal_index=proposal_index,
            sequence_position=sequence_position,
            decision_records=self.decision_records,
        )


@dataclass
class FixingAgent:
    trace: FormalAgentTrace
    decision_records: list[FormalPolicyDecisionRecord]
    agent_id: str = "fixing_agent"
    agent_role: FormalAgentRole = "fixing"

    def propose(
        self,
        *,
        proposer: FormalProposer,
        card: PublicWorkloadCard,
        diagnosis: DiagnosisHandoff,
        proposal_index: int,
        sequence_position: int | None,
    ) -> FormalProposalResult:
        if diagnosis.proposal_index >= proposal_index:
            raise ValueError("Fixing Agent requires diagnosis from an earlier proposal slot")
        return _run_policy_agent(
            trace=self.trace,
            agent_id=self.agent_id,
            agent_role=self.agent_role,
            proposer=proposer,
            card=card,
            proposal_index=proposal_index,
            sequence_position=sequence_position,
            decision_records=self.decision_records,
        )


@dataclass
class ExecutionAgent:
    trace: FormalAgentTrace
    agent_id: str = "execution_agent"
    agent_role: FormalAgentRole = "execution"

    def execute(
        self,
        *,
        operation: Callable[[], T],
        proposal_index: int,
        execution_index: int,
        sequence_position: int | None,
    ) -> T:
        self.trace.record(
            agent_id=self.agent_id,
            agent_role=self.agent_role,
            event_type="invoked",
            status="trusted_execution_started",
            evidence={"proposal_index": proposal_index, "execution_index": execution_index},
            proposal_index=proposal_index,
            execution_index=execution_index,
            sequence_position=sequence_position,
        )
        outcome = operation()
        self.trace.record(
            agent_id=self.agent_id,
            agent_role=self.agent_role,
            event_type="completed",
            status="accepted" if bool(getattr(outcome, "accepted", False)) else "rejected",
            evidence={
                "accepted": bool(getattr(outcome, "accepted", False)),
                "failure_label": str(getattr(outcome, "failure_label", "unknown")),
            },
            proposal_index=proposal_index,
            execution_index=execution_index,
            sequence_position=sequence_position,
        )
        return outcome


@dataclass
class DiagnosisAgent:
    trace: FormalAgentTrace
    agent_id: str = "diagnosis_agent"
    agent_role: FormalAgentRole = "diagnosis"

    def diagnose(
        self,
        *,
        feedback: dict[str, Any],
        contract: WorkloadContract,
        proposal_index: int,
        sequence_position: int | None,
        policy_violation: str | None = None,
    ) -> DiagnosisHandoff:
        self.trace.record(
            agent_id=self.agent_id,
            agent_role=self.agent_role,
            event_type="invoked",
            status="diagnosing",
            evidence={"failure_label": feedback.get("failure_label")},
            proposal_index=proposal_index,
            sequence_position=sequence_position,
        )
        diagnosed = diagnose_public_feedback(
            feedback,
            contract=contract,
            policy_violation=policy_violation,
        )
        self.trace.record(
            agent_id=self.agent_id,
            agent_role=self.agent_role,
            event_type="completed",
            status=str(diagnosed.get("diagnosis_category") or "unclassified"),
            evidence={
                "failure_label": diagnosed.get("failure_label"),
                "diagnosis_category": diagnosed.get("diagnosis_category"),
                "stop_recommended": diagnosed.get("stop_recommended"),
            },
            proposal_index=proposal_index,
            sequence_position=sequence_position,
        )
        return DiagnosisHandoff(
            feedback=diagnosed,
            proposal_index=proposal_index,
            sequence_position=sequence_position,
        )

    def accept_preclassified(
        self,
        *,
        feedback: dict[str, Any],
        proposal_index: int,
        sequence_position: int | None,
    ) -> DiagnosisHandoff:
        """Record a fail-closed transport diagnosis already derived from safe fields."""
        category = str(feedback.get("diagnosis_category") or "unclassified")
        self.trace.record(
            agent_id=self.agent_id,
            agent_role=self.agent_role,
            event_type="invoked",
            status="diagnosing",
            evidence={"failure_label": feedback.get("failure_label")},
            proposal_index=proposal_index,
            sequence_position=sequence_position,
        )
        self.trace.record(
            agent_id=self.agent_id,
            agent_role=self.agent_role,
            event_type="completed",
            status=category,
            evidence={"diagnosis_category": category},
            proposal_index=proposal_index,
            sequence_position=sequence_position,
        )
        return DiagnosisHandoff(
            feedback=dict(feedback),
            proposal_index=proposal_index,
            sequence_position=sequence_position,
        )


@dataclass
class EvaluationReflectionAgent:
    trace: FormalAgentTrace
    agent_id: str = "evaluation_reflection_agent"
    agent_role: FormalAgentRole = "evaluation_reflection"

    def observe_execution(
        self,
        *,
        accepted: bool,
        failure_label: str,
        proposal_index: int,
        execution_index: int,
        sequence_position: int | None,
    ) -> None:
        self.trace.record(
            agent_id=self.agent_id,
            agent_role=self.agent_role,
            event_type="invoked",
            status="evaluating_attempt",
            evidence={"accepted": accepted, "failure_label": failure_label},
            proposal_index=proposal_index,
            execution_index=execution_index,
            sequence_position=sequence_position,
        )
        self.trace.record(
            agent_id=self.agent_id,
            agent_role=self.agent_role,
            event_type="completed",
            status="verified_candidate" if accepted else "rejected_candidate",
            evidence={"accepted": accepted, "failure_label": failure_label},
            proposal_index=proposal_index,
            execution_index=execution_index,
            sequence_position=sequence_position,
        )

    def summarize_costs(
        self,
        *,
        run: FormalRunRecord,
        accepted_action_sha256: str | None,
        accepted_action_sha256s: list[str],
        deployment_repetitions: int,
    ) -> Any:
        self.trace.record(
            agent_id=self.agent_id,
            agent_role=self.agent_role,
            event_type="invoked",
            status="finalizing",
            evidence={
                "proposal_count": len(run.proposals),
                "execution_count": len(run.executions),
                "terminal_outcome": run.terminal_outcome,
            },
        )
        result = summarize_formal_costs(
            run=run,
            accepted_action_sha256=accepted_action_sha256,
            accepted_action_sha256s=accepted_action_sha256s,
            deployment_repetitions=deployment_repetitions,
        )
        self.trace.record(
            agent_id=self.agent_id,
            agent_role=self.agent_role,
            event_type="completed",
            status="finalized",
            evidence={
                "terminal_outcome": run.terminal_outcome,
                "numerical_breakdown_complete": result.numerical_breakdown_complete,
            },
        )
        return result

    def strictly_improves_incumbent(
        self,
        *,
        candidate_cost: float,
        incumbent_cost: float,
        min_absolute_improvement_sec: float,
        min_relative_improvement: float,
    ) -> bool:
        """Apply the frozen incumbent rule without changing the measured objective."""
        return strictly_improves_incumbent(
            candidate_cost=candidate_cost,
            incumbent_cost=incumbent_cost,
            min_absolute_improvement_sec=min_absolute_improvement_sec,
            min_relative_improvement=min_relative_improvement,
        )

    def reflect(
        self,
        *,
        run: FormalRunRecord,
        policy_decisions: list[FormalPolicyDecisionRecord],
        selected_action_sha256s: list[str],
    ) -> FormalReflectionSummary:
        """Compare verifier-grounded attempts and emit an evaluation-safe lesson."""
        role_by_proposal = {
            record.proposal_index: record.agent_role for record in policy_decisions
        }
        ranked_attempts = []
        accepted_costs_before: list[float] = []
        fix_improved = False
        for execution in run.executions:
            cost = _execution_numerical_cost(execution)
            role = role_by_proposal.get(execution.source_proposal_index, "recommendation")
            if execution.accepted and role == "fixing" and cost is not None:
                fix_improved = fix_improved or bool(
                    accepted_costs_before and cost < min(accepted_costs_before)
                )
            if execution.accepted and cost is not None:
                accepted_costs_before.append(cost)
            ranked_attempts.append(
                {
                    "execution_index": execution.execution_index,
                    "source_proposal_index": execution.source_proposal_index,
                    "policy_agent": role,
                    "action_sha256": execution.action_sha256,
                    "accepted": execution.accepted,
                    "failure_label": execution.failure_label or "none",
                    "numerical_lifecycle_cost_sec": cost,
                    "true_relative_residual": execution.true_relative_residual,
                    "iterations": execution.iteration_count,
                    "achieved_coverage": execution.achieved_coverage,
                }
            )
        ranked_attempts.sort(
            key=lambda row: (
                not bool(row["accepted"]),
                row["numerical_lifecycle_cost_sec"] is None,
                (
                    float(row["numerical_lifecycle_cost_sec"])
                    if row["numerical_lifecycle_cost_sec"] is not None
                    else math.inf
                ),
                int(row["execution_index"]),
            )
        )
        fixing_proposals = {
            record.proposal_index
            for record in policy_decisions
            if record.agent_role == "fixing"
        }
        repair_triggered = bool(fixing_proposals)
        repair_succeeded = any(
            execution.accepted and execution.source_proposal_index in fixing_proposals
            for execution in run.executions
        )
        first_recommendation_success = any(
            execution.accepted and execution.source_proposal_index == 0
            for execution in run.executions
        )
        failures = Counter(
            str(execution.failure_label)
            for execution in run.executions
            if not execution.accepted and execution.failure_label not in {None, "", "none", "accepted"}
        )
        verified_success_count = sum(execution.accepted for execution in run.executions)
        summary = _reflection_text(
            terminal_outcome=run.terminal_outcome,
            verified_success_count=verified_success_count,
            first_recommendation_success=first_recommendation_success,
            repair_triggered=repair_triggered,
            repair_succeeded=repair_succeeded,
            failure_counts=failures,
        )
        result = FormalReflectionSummary(
            proposal_count=len(run.proposals),
            trusted_execution_count=len(run.executions),
            verified_success_count=verified_success_count,
            first_recommendation_success=first_recommendation_success,
            repair_triggered=repair_triggered,
            repair_succeeded=repair_succeeded,
            verified_fix_improved_incumbent=fix_improved,
            selected_action_sha256s=list(selected_action_sha256s),
            ranked_attempts=ranked_attempts,
            failure_label_counts=dict(sorted(failures.items())),
            reflection_summary=summary,
        )
        self.trace.record(
            agent_id=self.agent_id,
            agent_role=self.agent_role,
            event_type="completed",
            status="reflection_recorded",
            evidence={
                "verified_success_count": verified_success_count,
                "repair_triggered": repair_triggered,
                "repair_succeeded": repair_succeeded,
            },
        )
        return result


@dataclass
class FormalMultiAgentSystem:
    """One shared run state with six specialized, explicitly traced agents."""

    trace: FormalAgentTrace = field(default_factory=FormalAgentTrace)
    policy_decisions: list[FormalPolicyDecisionRecord] = field(default_factory=list)
    matrix_analysis: MatrixAnalysisAgent = field(init=False)
    recommendation: RecommendationAgent = field(init=False)
    execution: ExecutionAgent = field(init=False)
    diagnosis: DiagnosisAgent = field(init=False)
    fixing: FixingAgent = field(init=False)
    evaluation_reflection: EvaluationReflectionAgent = field(init=False)

    def __post_init__(self) -> None:
        self.matrix_analysis = MatrixAnalysisAgent(self.trace)
        self.recommendation = RecommendationAgent(self.trace, self.policy_decisions)
        self.execution = ExecutionAgent(self.trace)
        self.diagnosis = DiagnosisAgent(self.trace)
        self.fixing = FixingAgent(self.trace, self.policy_decisions)
        self.evaluation_reflection = EvaluationReflectionAgent(self.trace)


def _run_policy_agent(
    *,
    trace: FormalAgentTrace,
    agent_id: str,
    agent_role: FormalAgentRole,
    proposer: FormalProposer,
    card: PublicWorkloadCard,
    proposal_index: int,
    sequence_position: int | None,
    decision_records: list[FormalPolicyDecisionRecord],
) -> FormalProposalResult:
    trace.record(
        agent_id=agent_id,
        agent_role=agent_role,
        event_type="invoked",
        status="proposing",
        evidence={
            "remaining_proposal_slots": card.remaining_proposal_slots,
            "remaining_execution_slots": card.remaining_execution_slots,
        },
        proposal_index=proposal_index,
        sequence_position=sequence_position,
    )
    result = proposer.propose(card)
    decision_records.append(
        _policy_decision_record(
            agent_role=agent_role,
            proposal_index=proposal_index,
            result=result,
            card=card,
        )
    )
    trace.record(
        agent_id=agent_id,
        agent_role=agent_role,
        event_type="completed",
        status=result.status,
        evidence={"status": result.status, "proposal_origin": result.proposal_origin},
        proposal_index=proposal_index,
        sequence_position=sequence_position,
    )
    return result


def _policy_decision_record(
    *,
    agent_role: FormalAgentRole,
    proposal_index: int,
    result: FormalProposalResult,
    card: PublicWorkloadCard,
) -> FormalPolicyDecisionRecord:
    if agent_role not in {"recommendation", "fixing"}:
        raise ValueError("only policy-bearing agents produce decision records")
    proposal = result.proposal
    action = proposal.action if proposal and proposal.kind == "action" else None
    decision_kind = proposal.kind if proposal is not None else "unavailable"
    evidence_used = ["computed_matrix_profile", "frozen_contract", "legal_action_space"]
    if card.public_history:
        evidence_used.append("trusted_attempt_history")
    if card.retrieval_context.cards:
        evidence_used.append("frozen_read_only_retrieval")
    if card.metadata_evidence.claims or card.metadata_evidence.computed_conflicts:
        evidence_used.append("advisory_user_metadata_with_computed_conflict_checks")
    diagnosis_category = card.agent_handoff_state.get("diagnosis_category")
    if diagnosis_category:
        evidence_used.append("trusted_diagnosis_handoff")
    risk_notes: list[str] = []
    solver = action_solver_name(action) if action is not None else None
    preconditioner = action_preconditioner_name(action) if action is not None else None
    if card.metadata_evidence.computed_conflicts:
        risk_notes.append("metadata_conflicts_with_computed_profile")
    if solver in {"cg", "pcg"} and card.spd_confidence != "high":
        risk_notes.append("cg_spd_assumption_not_high_confidence")
    if solver == "minres" and (
        card.symmetry_error is None or card.symmetry_error > 1e-10
    ):
        risk_notes.append("minres_symmetry_assumption_uncertain")
    if preconditioner in {"ilu", "ilu_k"} and card.zero_diagonal_count:
        risk_notes.append("ilu_setup_risk_from_zero_diagonal")
    if solver == "direct" and card.peak_memory_bytes is not None:
        risk_notes.append("direct_factorization_must_satisfy_memory_gate")
    if result.status != "parsed":
        summary = f"{agent_role} produced no executable typed decision: {result.status}."
    elif decision_kind == "stop":
        summary = f"{agent_role} submitted STOP under the visible bounded state."
    else:
        summary = (
            f"{agent_role} selected {solver}|{preconditioner} as one charged "
            "feasibility-first typed action; trusted execution and verification remain authoritative."
        )
    return FormalPolicyDecisionRecord(
        proposal_index=proposal_index,
        agent_role=agent_role,
        proposal_status=result.status,
        decision_kind=decision_kind,
        action_sha256=(formal_proposal_sha256(proposal) if proposal is not None else None),
        solver=solver,
        preconditioner=preconditioner,
        lifecycle=(proposal.lifecycle if proposal is not None else None),
        evidence_used=evidence_used,
        metadata_claims_used=sorted(card.metadata_evidence.claims),
        diagnosis_category=str(diagnosis_category) if diagnosis_category else None,
        risk_notes=risk_notes,
        summary=summary,
    )


def _execution_numerical_cost(execution: Any) -> float | None:
    """Compatibility wrapper for deployment-time policy ranking."""
    return execution_deployment_cost(execution)


def strictly_improves_incumbent(
    *,
    candidate_cost: float,
    incumbent_cost: float,
    min_absolute_improvement_sec: float,
    min_relative_improvement: float,
) -> bool:
    """Shared frozen incumbent rule owned by Evaluation/Reflection."""
    if not math.isfinite(incumbent_cost):
        return True
    required = max(
        float(min_absolute_improvement_sec),
        float(min_relative_improvement) * float(incumbent_cost),
    )
    return float(candidate_cost) < float(incumbent_cost) - required


def _reflection_text(
    *,
    terminal_outcome: str,
    verified_success_count: int,
    first_recommendation_success: bool,
    repair_triggered: bool,
    repair_succeeded: bool,
    failure_counts: Counter[str],
) -> str:
    if first_recommendation_success:
        return "The first recommendation was verifier-accepted; later accepted attempts, if any, were cost refinements."
    if repair_succeeded:
        return "The initial decision did not succeed, and verifier-guided diagnosis plus fixing recovered a valid configuration."
    if repair_triggered:
        labels = ", ".join(f"{key}:{value}" for key, value in sorted(failure_counts.items()))
        return f"Repair was attempted but did not recover a verified solution; observed failures: {labels or 'none recorded'}."
    if verified_success_count:
        return "A verified solution was found without a Fixing Agent handoff."
    return f"No verified solution was found before terminal outcome {terminal_outcome}; no online memory update is permitted."


def _evidence_sha256(payload: dict[str, Any]) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()

"""Shared sequential ATSolver policy metadata for S, M, and Q."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from agentic_solver.formal_protocol.schemas import SequentialATSolverProtocol


@dataclass(frozen=True)
class SequentialDecisionState:
    """Auditable phase metadata; it never chooses or rewrites an action."""

    phase: str
    history_metadata: dict[str, Any]
    public_state: dict[str, Any]


def default_sequential_protocol() -> SequentialATSolverProtocol:
    """Return the frozen shared policy independently of the numeric horizon."""

    return SequentialATSolverProtocol()


def decision_state(
    *,
    protocol: SequentialATSolverProtocol,
    public_history: list[dict[str, Any]],
    proposal_index: int,
    sequence_position: int | None,
    regime: str,
    fixing_handoff_available: bool,
    incumbent_exists: bool,
    remaining_proposals: int,
    remaining_executions: int,
    remaining_q_units: int,
) -> SequentialDecisionState:
    """Describe the next charged decision from trusted public state.

    The function labels the state for audit and prompt assembly. It does not
    rank branches, reserve future slots, or impose a parent-relative action.
    """

    unit_history = _current_unit_history(
        public_history,
        regime=regime,
        sequence_position=sequence_position,
    )
    if not unit_history:
        phase = (
            "sequential_position_initial" if regime == "Q" else "sequential_initial"
        )
    elif fixing_handoff_available:
        phase = "sequential_revision"
    elif incumbent_exists:
        phase = (
            "sequential_position_cost_refinement"
            if regime == "Q"
            else "sequential_cost_refinement"
        )
    else:
        # This branch is defensive: every rejected prior decision must carry a
        # DiagnosisHandoff. A Q incumbent can remain uncommitted only inside a
        # declared multi-candidate schedule such as seeded ATSolver.
        raise ValueError("sequential controller state lacks the required trusted transition")

    public_state = {
        "mode": protocol.schema_version,
        "phase": phase,
        "controller_rule": protocol.controller_rule,
        "history_rule": protocol.history_rule,
        "failure_transition_rule": protocol.failure_transition_rule,
        "accepted_transition_rule": protocol.accepted_transition_rule,
        "q_transition_rule": protocol.q_transition_rule,
        "selection_rule": protocol.selection_rule,
        "current_unit_history_entries": len(unit_history),
        "proposal_slots_are_not_phase_partitioned": True,
    }
    if regime == "Q":
        public_state.update(
            {
                "remaining_q_units_including_current": remaining_q_units,
                "remaining_proposals_including_current_call": remaining_proposals,
                "remaining_executions": remaining_executions,
                "shared_revision_slack_remaining": max(
                    0, remaining_proposals - remaining_q_units
                ),
                "minimum_one_decision_per_uncommitted_position": True,
            }
        )
    return SequentialDecisionState(
        phase=phase,
        history_metadata={
            "proposal_index": proposal_index,
            "sequence_position": sequence_position,
            "search_phase": phase,
        },
        public_state=public_state,
    )


def selected_feedback(
    public_history: list[dict[str, Any]], action_sha256: str | None
) -> dict[str, Any] | None:
    """Return verifier feedback for the selected accepted S/M incumbent."""

    if not action_sha256:
        return None
    for row in reversed(public_history):
        feedback = dict(row.get("feedback") or {})
        if row.get("action_sha256") == action_sha256 and bool(
            feedback.get("accepted", row.get("accepted", False))
        ):
            return feedback
    return None


def _current_unit_history(
    public_history: list[dict[str, Any]], *, regime: str, sequence_position: int | None
) -> list[dict[str, Any]]:
    if regime != "Q":
        return list(public_history)
    return [
        row
        for row in public_history
        if row.get("sequence_position") == sequence_position
    ]


__all__ = [
    "SequentialDecisionState",
    "decision_state",
    "default_sequential_protocol",
    "selected_feedback",
]

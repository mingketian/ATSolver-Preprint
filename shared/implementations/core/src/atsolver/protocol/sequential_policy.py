from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from atsolver.protocol.schemas import SequentialATSolverProtocol


@dataclass(frozen=True)
class SequentialDecisionState:
    phase: str
    history_metadata: dict[str, Any]
    public_state: dict[str, Any]


def default_sequential_protocol() -> SequentialATSolverProtocol:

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

    unit_history = _current_unit_history(
        public_history,
        regime=regime,
        sequence_position=sequence_position,
    )
    if not unit_history:
        phase = "sequential_position_initial" if regime == "Q" else "sequential_initial"
    elif fixing_handoff_available:
        phase = "sequential_revision"
    elif incumbent_exists:
        phase = "sequential_position_cost_refinement" if regime == "Q" else "sequential_cost_refinement"
    else:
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
                "shared_revision_slack_remaining": max(0, remaining_proposals - remaining_q_units),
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


def _current_unit_history(
    public_history: list[dict[str, Any]], *, regime: str, sequence_position: int | None
) -> list[dict[str, Any]]:
    if regime != "Q":
        return list(public_history)
    return [row for row in public_history if row.get("sequence_position") == sequence_position]

"""Public-evidence-only driver for Best-of-N-seeded ATSolver continuation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from agentic_solver.formal_protocol.action_identity import public_action_branch_key
from agentic_solver.formal_protocol.cost_model import public_feedback_numerical_cost
from agentic_solver.formal_protocol.schemas import SeededRepairProtocol
from agentic_solver.formal_protocol.sequential_policy import SequentialDecisionState


@dataclass(frozen=True)
class SeededRepairDecisionContext:
    phase: str
    visible_history: list[dict[str, Any]]
    active_policy_agent: str
    handoff_feedback: dict[str, Any]
    history_metadata: dict[str, Any]
    public_state: dict[str, Any]


def decision_context(
    *,
    protocol: SeededRepairProtocol,
    public_history: list[dict[str, Any]],
    proposal_index: int,
    sequence_position: int | None,
    initial_remaining_proposals: int,
    sequential_state: SequentialDecisionState | None = None,
    handoff_feedback: dict[str, Any] | None = None,
    handoff_proposal_index: int | None = None,
) -> SeededRepairDecisionContext:
    """Build one auditable seed or shared-continuation decision context."""

    if protocol.scheduling_rule != "shared_sequential_full_history_v1":
        raise ValueError(
            "depth-major branch-local seeded repair is superseded and audit-only"
        )

    unit_entries = _unit_entries(public_history, sequence_position)
    base_entries = [
        row
        for row in public_history
        if row.get("search_phase")
        not in {"independent_seed", "branch_repair", "seeded_continuation"}
    ]
    seed_entries = [row for row in unit_entries if row.get("search_phase") == "independent_seed"]
    if len(seed_entries) < protocol.initial_width:
        return SeededRepairDecisionContext(
            phase="independent_seed",
            visible_history=base_entries,
            active_policy_agent="recommendation",
            handoff_feedback={},
            history_metadata={
                "proposal_index": proposal_index,
                "sequence_position": sequence_position,
                "search_phase": "independent_seed",
            },
            public_state={
                "mode": "best_of_n_seeded_atsolver",
                "phase": "independent_seed",
                "initial_width": protocol.initial_width,
                "frontier_width": protocol.frontier_width,
                "repairs_per_branch": protocol.repairs_per_branch,
                "seed_index": len(seed_entries),
                "seed_calls_are_independent": True,
                "initial_remaining_proposals": initial_remaining_proposals,
            },
        )

    if sequential_state is None:
        raise ValueError("seeded continuation requires the shared sequential controller")
    frontier = select_seed_frontier(seed_entries, protocol=protocol)
    continuation_entries = [
        row for row in unit_entries if row.get("search_phase") == "seeded_continuation"
    ]
    current_unit_history = _current_unit_history(public_history, sequence_position)
    feedback = dict(handoff_feedback or {})
    active_agent = "fixing" if feedback else "recommendation"
    public_state = dict(sequential_state.public_state)
    public_state.update(
        {
            "mode": "best_of_n_seeded_atsolver",
            "phase": "seeded_continuation",
            "sequential_controller_phase": sequential_state.phase,
            "initial_width": protocol.initial_width,
            "frontier_width": protocol.frontier_width,
            "repairs_per_branch": protocol.repairs_per_branch,
            "continuation_slots": protocol.continuation_slots,
            "completed_continuation_slots": len(continuation_entries),
            "remaining_continuation_slots_including_current": max(
                0, protocol.continuation_slots - len(continuation_entries)
            ),
            "selection_rule": protocol.selection_rule,
            "diversity_rule": protocol.diversity_rule,
            "scheduling_rule": protocol.scheduling_rule,
            "selected_frontier": [
                _frontier_summary(row, rank) for rank, row in enumerate(frontier)
            ],
            "frontier_is_advisory_not_parent_lock": True,
            "all_trusted_current_unit_history_visible": True,
        }
    )
    return SeededRepairDecisionContext(
        phase="seeded_continuation",
        visible_history=current_unit_history,
        active_policy_agent=active_agent,
        handoff_feedback=feedback,
        history_metadata={
            "proposal_index": proposal_index,
            "sequence_position": sequence_position,
            "search_phase": "seeded_continuation",
            "repair_depth": len(continuation_entries) + 1,
            "anchor_proposal_index": handoff_proposal_index,
        },
        public_state=public_state,
    )


def seed_phase_complete(
    *,
    protocol: SeededRepairProtocol,
    public_history: list[dict[str, Any]],
    sequence_position: int | None,
) -> bool:
    entries = _unit_entries(public_history, sequence_position)
    return sum(row.get("search_phase") == "independent_seed" for row in entries) >= (
        protocol.initial_width
    )


def continuation_count(
    *, public_history: list[dict[str, Any]], sequence_position: int | None
) -> int:
    return sum(
        row.get("search_phase") == "seeded_continuation"
        for row in _unit_entries(public_history, sequence_position)
    )


def primary_frontier_anchor(
    *,
    protocol: SeededRepairProtocol,
    public_history: list[dict[str, Any]],
    sequence_position: int | None,
) -> dict[str, Any] | None:
    seed_entries = [
        row
        for row in _unit_entries(public_history, sequence_position)
        if row.get("search_phase") == "independent_seed"
    ]
    frontier = select_seed_frontier(seed_entries, protocol=protocol)
    return frontier[0] if frontier else None


def select_seed_frontier(
    seed_entries: list[dict[str, Any]],
    *,
    protocol: SeededRepairProtocol,
) -> list[dict[str, Any]]:
    """Select a stable Top-K frontier using only trusted public evidence."""

    ranked = sorted(seed_entries, key=_rank_key)
    selected: list[dict[str, Any]] = []
    selected_pairs: set[str] = set()
    for row in ranked:
        pair = _pair_key(row)
        if pair in selected_pairs:
            continue
        selected.append(row)
        selected_pairs.add(pair)
        if len(selected) == protocol.frontier_width:
            return selected
    for row in ranked:
        if row in selected:
            continue
        selected.append(row)
        if len(selected) == protocol.frontier_width:
            break
    return selected


def unit_search_complete(
    *,
    protocol: SeededRepairProtocol,
    public_history: list[dict[str, Any]],
    sequence_position: int | None,
) -> bool:
    entries = _unit_entries(public_history, sequence_position)
    seeds = sum(row.get("search_phase") == "independent_seed" for row in entries)
    continuation_phase = (
        "seeded_continuation"
        if protocol.scheduling_rule == "shared_sequential_full_history_v1"
        else "branch_repair"
    )
    continuation = sum(
        row.get("search_phase") == continuation_phase for row in entries
    )
    return seeds >= protocol.initial_width and continuation >= protocol.continuation_slots


def _unit_entries(
    history: list[dict[str, Any]], sequence_position: int | None
) -> list[dict[str, Any]]:
    return [
        row
        for row in history
        if row.get("sequence_position") == sequence_position
        and row.get("search_phase")
        in {"independent_seed", "branch_repair", "seeded_continuation"}
    ]


def _current_unit_history(
    history: list[dict[str, Any]], sequence_position: int | None
) -> list[dict[str, Any]]:
    return [
        row for row in history if row.get("sequence_position") == sequence_position
    ]


def _rank_key(row: dict[str, Any]) -> tuple[Any, ...]:
    feedback = dict(row.get("feedback") or {})
    accepted = bool(feedback.get("accepted", row.get("accepted", False)))
    cost = public_feedback_numerical_cost(feedback)
    coverage = _finite(feedback.get("achieved_coverage"), default=-1.0)
    residual_ratio = _finite(feedback.get("residual_ratio_to_target"), default=math.inf)
    failure_stage = str(feedback.get("failure_stage") or "")
    no_execution = failure_stage in {
        "proposal_parsing",
        "provider_call",
        "proposal_validation",
        "policy_validation",
    }
    proposal_index = int(row.get("proposal_index", 10**9))
    action_hash = str(row.get("action_sha256") or "")
    if accepted:
        return (0, cost if cost is not None else math.inf, proposal_index, action_hash)
    return (
        1,
        -coverage,
        residual_ratio,
        int(no_execution),
        cost if cost is not None else math.inf,
        proposal_index,
        action_hash,
    )


def _pair_key(row: dict[str, Any]) -> str:
    action = dict(row.get("action") or {})
    pair = public_action_branch_key(action)
    if pair is not None:
        return f"{pair[0]}|{pair[1]}"
    return f"nonaction|{row.get('proposal_index')}"


def _frontier_summary(row: dict[str, Any], rank: int) -> dict[str, Any]:
    feedback = dict(row.get("feedback") or {})
    return {
        "branch_rank": rank,
        "anchor_proposal_index": row.get("proposal_index"),
        "solver_preconditioner_pair": _pair_key(row),
        "accepted": bool(feedback.get("accepted", row.get("accepted", False))),
        "achieved_coverage": feedback.get("achieved_coverage"),
        "residual_ratio_to_target": feedback.get("residual_ratio_to_target"),
        "numerical_lifecycle_cost_sec": public_feedback_numerical_cost(feedback),
    }


def _finite(value: Any, *, default: float) -> float:
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return float(value)
    return default

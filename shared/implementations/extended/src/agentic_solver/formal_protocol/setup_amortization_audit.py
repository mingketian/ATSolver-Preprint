"""Measure whether a multi-RHS candidate has a setup-versus-solve tradeoff at all.

RQ3-M asks whether the controller shifts from a cheap-setup workflow to a costlier
reusable one as the right-hand-side count grows. That question only has an answer
when the two workflows actually cross inside the declared batch sizes. On a
population where one workflow dominates at every K, the selected-setup-class curve
is flat no matter how good the policy is, and the mechanism outcome measures
nothing.

This audit is provider-free and outcome-blind: it times the registered portfolio
on candidate matrices before any policy sees them, and reports the crossover

    K* = (S_high - S_low) / (m_low - m_high)

where ``S`` is setup cost and ``m`` is marginal cost per right-hand side. A
candidate is usable for the amortization study when ``K*`` falls inside the
declared grid, because only then does the correct answer change across the grid.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np


@dataclass(frozen=True)
class WorkflowCost:
    """Measured setup and per-right-hand-side cost of one registered workflow."""

    workflow: str
    setup_sec: float
    marginal_sec: float
    converged: bool

    def total_sec(self, rhs_count: int) -> float:
        """Return the cost of serving ``rhs_count`` right-hand sides."""

        return self.setup_sec + rhs_count * self.marginal_sec


def crossover_rhs_count(low_setup: WorkflowCost, high_setup: WorkflowCost) -> float | None:
    """Return the batch size at which the costlier setup starts to pay for itself.

    Returns None when no crossover exists, that is when the costlier setup is not
    also cheaper per right-hand side. Such a pair is dominated and can never
    demonstrate amortization, however many right-hand sides are added.
    """

    setup_gap = high_setup.setup_sec - low_setup.setup_sec
    marginal_gain = low_setup.marginal_sec - high_setup.marginal_sec
    if setup_gap <= 0.0 or marginal_gain <= 0.0:
        return None
    return setup_gap / marginal_gain


def measure_workflow_costs(
    matrix: Any,
    rhs: np.ndarray,
    *,
    probes: Sequence[tuple[str, Callable[[Any, np.ndarray], tuple[float, float, bool]]]],
) -> list[WorkflowCost]:
    """Time each registered probe on one materialized system."""

    costs = []
    for name, probe in probes:
        try:
            setup_sec, marginal_sec, converged = probe(matrix, rhs)
        except Exception:
            # A workflow that cannot run on this operator is not a tradeoff
            # partner. It is dropped here and remains a legal action for the
            # policy, which must discover the same fact by spending a slot.
            continue
        costs.append(
            WorkflowCost(
                workflow=name,
                setup_sec=float(setup_sec),
                marginal_sec=float(marginal_sec),
                converged=bool(converged),
            )
        )
    return costs


def audit_candidate(
    costs: Sequence[WorkflowCost],
    *,
    rhs_grid: Sequence[int],
    min_setup_sec: float,
    min_marginal_sec: float,
) -> dict[str, Any]:
    """Judge one candidate against the declared batch grid.

    ``min_setup_sec`` and ``min_marginal_sec`` guard against a crossover that is
    real on paper but buried in timer noise: a K* derived from microsecond
    differences cannot be recovered from a live run on a shared machine.
    """

    usable = [cost for cost in costs if cost.converged]
    pairs = []
    for low in usable:
        for high in usable:
            if low.workflow == high.workflow:
                continue
            crossover = crossover_rhs_count(low, high)
            if crossover is None:
                continue
            pairs.append(
                {
                    "cheap_setup_workflow": low.workflow,
                    "reusable_setup_workflow": high.workflow,
                    "crossover_rhs_count": crossover,
                    "inside_declared_grid": bool(
                        min(rhs_grid) <= crossover <= max(rhs_grid)
                    ),
                    "resolvable": bool(
                        high.setup_sec - low.setup_sec >= min_setup_sec
                        and low.marginal_sec - high.marginal_sec >= min_marginal_sec
                    ),
                }
            )
    winners = {
        int(k): min(usable, key=lambda cost: cost.total_sec(k)).workflow
        for k in rhs_grid
        if usable
    }
    return {
        "workflow_costs": [
            {
                "workflow": cost.workflow,
                "setup_sec": cost.setup_sec,
                "marginal_sec": cost.marginal_sec,
                "converged": cost.converged,
            }
            for cost in costs
        ],
        "crossover_pairs": sorted(
            pairs, key=lambda row: row["crossover_rhs_count"]
        ),
        "best_workflow_by_rhs_count": winners,
        # The decisive property: the cheapest workflow must not be the same one
        # at both ends of the grid, or the grid cannot discriminate.
        "selection_changes_across_grid": bool(len(set(winners.values())) > 1),
        "usable_for_amortization_study": any(
            row["inside_declared_grid"] and row["resolvable"] for row in pairs
        ),
    }


def summarize_audit(
    candidates: dict[str, dict[str, Any]], *, rhs_grid: Sequence[int]
) -> dict[str, Any]:
    """Aggregate per-candidate verdicts into a population-level judgement."""

    usable = [
        name for name, row in candidates.items() if row["usable_for_amortization_study"]
    ]
    discriminating = [
        name for name, row in candidates.items() if row["selection_changes_across_grid"]
    ]
    return {
        "schema_version": "atsolver-setup-amortization-audit-v1",
        "declared_rhs_grid": list(rhs_grid),
        "candidate_count": len(candidates),
        "usable_for_amortization_study": sorted(usable),
        "usable_count": len(usable),
        "selection_changes_across_grid": sorted(discriminating),
        "discriminating_count": len(discriminating),
        "interpretation": (
            "A population whose discriminating_count is zero cannot support the "
            "RQ3-M mechanism outcome: the best workflow is the same at every "
            "declared batch size, so a flat selected-setup-class curve is the "
            "correct answer rather than evidence about the policy."
        ),
    }


__all__ = [
    "WorkflowCost",
    "audit_candidate",
    "crossover_rhs_count",
    "measure_workflow_costs",
    "summarize_audit",
]

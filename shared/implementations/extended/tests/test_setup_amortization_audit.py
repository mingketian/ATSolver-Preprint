"""A multi-RHS population must be able to answer the question RQ3-M asks.

Measured on the two-dimensional population the study shipped with, sparse direct
factorisation was the cheapest workflow at K = 2 and still the cheapest at
K = 32, so the selected-setup-class curve was flat before any policy ran. These
tests pin the audit that detects that condition, so a population without a
usable crossover cannot silently become the amortization evidence.
"""

from __future__ import annotations

from agentic_solver.formal_protocol.setup_amortization_audit import (
    WorkflowCost,
    audit_candidate,
    crossover_rhs_count,
    summarize_audit,
)

GRID = (2, 4, 8, 16, 32)


def _cost(workflow: str, setup: float, marginal: float, converged: bool = True) -> WorkflowCost:
    return WorkflowCost(
        workflow=workflow, setup_sec=setup, marginal_sec=marginal, converged=converged
    )


# --------------------------------------------------------------------------
# Crossover arithmetic
# --------------------------------------------------------------------------


def test_crossover_is_where_the_reusable_setup_repays_itself() -> None:
    cheap = _cost("ilu", setup=1.0, marginal=1.0)
    reusable = _cost("amg", setup=9.0, marginal=0.0)

    # 8 seconds of extra setup, 1 second saved per right-hand side.
    assert crossover_rhs_count(cheap, reusable) == 8.0


def test_a_dominated_workflow_has_no_crossover() -> None:
    """Costlier setup and costlier per-RHS: no batch size ever rescues it."""

    cheap = _cost("ilu", setup=1.0, marginal=1.0)
    dominated = _cost("amg", setup=9.0, marginal=2.0)

    assert crossover_rhs_count(cheap, dominated) is None


def test_a_uniformly_cheaper_workflow_has_no_crossover_either() -> None:
    cheap = _cost("ilu", setup=1.0, marginal=1.0)
    better = _cost("amg", setup=0.5, marginal=0.5)

    assert crossover_rhs_count(cheap, better) is None


# --------------------------------------------------------------------------
# Candidate verdicts
# --------------------------------------------------------------------------


def test_a_candidate_whose_winner_never_changes_is_rejected() -> None:
    """The condition the shipped 2-D population was in."""

    costs = [
        _cost("superlu_direct", setup=0.001, marginal=0.00001),
        _cost("gmres_amg", setup=0.005, marginal=0.002),
    ]

    verdict = audit_candidate(
        costs, rhs_grid=GRID, min_setup_sec=0.0, min_marginal_sec=0.0
    )

    assert set(verdict["best_workflow_by_rhs_count"].values()) == {"superlu_direct"}
    assert verdict["selection_changes_across_grid"] is False
    assert verdict["usable_for_amortization_study"] is False


def test_a_candidate_that_crosses_inside_the_grid_is_accepted() -> None:
    costs = [
        _cost("gmres_amg", setup=0.01, marginal=0.01),
        _cost("superlu_direct", setup=0.10, marginal=0.001),
    ]

    verdict = audit_candidate(
        costs, rhs_grid=GRID, min_setup_sec=0.01, min_marginal_sec=0.001
    )

    assert verdict["usable_for_amortization_study"] is True
    assert verdict["selection_changes_across_grid"] is True
    winners = verdict["best_workflow_by_rhs_count"]
    assert winners[2] == "gmres_amg"
    assert winners[32] == "superlu_direct"


def test_a_crossover_buried_in_timer_noise_is_not_resolvable() -> None:
    """A K* built from microsecond gaps cannot be recovered from a live run."""

    costs = [
        _cost("gmres_amg", setup=0.000_010, marginal=0.000_010),
        _cost("superlu_direct", setup=0.000_100, marginal=0.000_001),
    ]

    verdict = audit_candidate(
        costs, rhs_grid=GRID, min_setup_sec=0.01, min_marginal_sec=0.001
    )

    assert verdict["selection_changes_across_grid"] is True
    # The winner does change, but the margins are unmeasurable, so the candidate
    # must not be admitted as amortization evidence.
    assert verdict["usable_for_amortization_study"] is False


def test_a_workflow_that_did_not_converge_is_not_a_tradeoff_partner() -> None:
    costs = [
        _cost("gmres_amg", setup=0.01, marginal=0.01),
        _cost("superlu_direct", setup=0.10, marginal=0.001, converged=False),
    ]

    verdict = audit_candidate(
        costs, rhs_grid=GRID, min_setup_sec=0.01, min_marginal_sec=0.001
    )

    assert verdict["crossover_pairs"] == []
    assert verdict["usable_for_amortization_study"] is False
    # It is still reported, so the population audit can show why it was dropped.
    assert len(verdict["workflow_costs"]) == 2


# --------------------------------------------------------------------------
# Population verdict
# --------------------------------------------------------------------------


def test_population_summary_names_the_failure_mode() -> None:
    flat = audit_candidate(
        [
            _cost("superlu_direct", setup=0.001, marginal=0.00001),
            _cost("gmres_amg", setup=0.005, marginal=0.002),
        ],
        rhs_grid=GRID,
        min_setup_sec=0.0,
        min_marginal_sec=0.0,
    )
    crossing = audit_candidate(
        [
            _cost("gmres_amg", setup=0.01, marginal=0.01),
            _cost("superlu_direct", setup=0.10, marginal=0.001),
        ],
        rhs_grid=GRID,
        min_setup_sec=0.01,
        min_marginal_sec=0.001,
    )

    summary = summarize_audit({"flat": flat, "crossing": crossing}, rhs_grid=GRID)

    assert summary["candidate_count"] == 2
    assert summary["usable_for_amortization_study"] == ["crossing"]
    assert summary["discriminating_count"] == 1
    assert "flat selected-setup-class curve" in summary["interpretation"]


def test_an_entirely_flat_population_reports_zero_discriminating_candidates() -> None:
    flat = audit_candidate(
        [
            _cost("superlu_direct", setup=0.001, marginal=0.00001),
            _cost("gmres_amg", setup=0.005, marginal=0.002),
        ],
        rhs_grid=GRID,
        min_setup_sec=0.0,
        min_marginal_sec=0.0,
    )

    summary = summarize_audit({f"c{i}": flat for i in range(5)}, rhs_grid=GRID)

    assert summary["discriminating_count"] == 0
    assert summary["usable_count"] == 0

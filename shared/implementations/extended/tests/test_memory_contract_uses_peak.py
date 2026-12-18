"""A memory contract must be judged against the high-water mark, not residency.

Every contract in the formal population uses ``workload_retained_rss``. That
branch previously compared the contract limit with end-of-lifetime residency, so
an action that allocated past the cap and then freed was accepted -- while the
paper claims the process-tree peak as the formal RAM evidence. The existing
native fixtures all set ``peak_bytes == current_bytes``, which is exactly the
case that cannot distinguish the two readings, so this regression needs its own
test.
"""

from __future__ import annotations

from agentic_solver.formal_protocol.schemas import WorkloadContract
from agentic_solver.formal_protocol.unified_runtime import (
    _apply_action_resource_contract,
    _max_measured_memory,
    _TrustedActionOutcome,
)


def _contract(
    limit_bytes: int,
    *,
    scope: str = "workload_retained_rss",
    platform: str = "autopcg_native_v1",
) -> WorkloadContract:
    return WorkloadContract(
        contract_id=f"test::{scope}::{limit_bytes}",
        execution_platform=platform,  # type: ignore[arg-type]
        regime="S",
        system_count=1,
        rhs_count=1,
        target_tolerance=1e-8,
        coverage_threshold=1.0,
        admissible_solvers=["gmres"],
        admissible_preconditioners=["none"],
        available_backends=["hypre_native_session"],
        peak_memory_bytes=limit_bytes,
        proposal_budget=4,
        trusted_execution_budget=4,
        memory_contract_scope=scope,  # type: ignore[arg-type]
    )


def _accepted_outcome(
    *, peak_rss_bytes: int | None, retained_rss_bytes: int | None
) -> _TrustedActionOutcome:
    return _TrustedActionOutcome(
        accepted=True,
        preprocess_time_sec=0.0,
        setup_time_sec=0.0,
        solve_time_sec=0.0,
        verify_time_sec=0.0,
        peak_rss_bytes=peak_rss_bytes,
        memory_estimate_bytes=None,
        matvec_count=None,
        preconditioner_apply_count=None,
        factor_nnz=None,
        fill_ratio=None,
        worst_true_relative_residual=1e-12,
        failure_label="none",
        feedback={"accepted": True},
        member_feedback=[],
        lifecycle_events=[],
        retained_rss_bytes=retained_rss_bytes,
    )


def test_transient_spike_above_the_cap_is_rejected() -> None:
    """Peak over the cap must fail even when residency ends far below it."""

    outcome = _accepted_outcome(peak_rss_bytes=2_000, retained_rss_bytes=500)

    applied = _apply_action_resource_contract(outcome, _contract(1_000))

    assert applied.accepted is False
    assert applied.failure_label == "workload_retained_rss_contract_exceeded"


def test_action_that_stays_under_the_cap_is_still_accepted() -> None:
    outcome = _accepted_outcome(peak_rss_bytes=900, retained_rss_bytes=400)

    applied = _apply_action_resource_contract(outcome, _contract(1_000))

    assert applied.accepted is True
    assert applied.failure_label == "none"


def test_retained_residency_above_the_cap_is_still_rejected() -> None:
    """The retained figure must not be dropped when it is the larger reading."""

    outcome = _accepted_outcome(peak_rss_bytes=None, retained_rss_bytes=2_000)

    applied = _apply_action_resource_contract(outcome, _contract(1_000))

    assert applied.accepted is False
    assert applied.failure_label == "workload_retained_rss_contract_exceeded"


def test_missing_measurement_fails_closed() -> None:
    outcome = _accepted_outcome(peak_rss_bytes=None, retained_rss_bytes=None)

    applied = _apply_action_resource_contract(outcome, _contract(1_000))

    assert applied.accepted is False
    assert applied.failure_label == "workload_retained_rss_measurement_unavailable"


def test_boundary_value_is_within_contract() -> None:
    outcome = _accepted_outcome(peak_rss_bytes=1_000, retained_rss_bytes=1_000)

    applied = _apply_action_resource_contract(outcome, _contract(1_000))

    assert applied.accepted is True


def test_legacy_session_path_keeps_incremental_residency_semantics() -> None:
    """The legacy path's peak and residency use different baselines.

    Its ``peak_rss_bytes`` is an absolute process figure that already includes
    the interpreter baseline, while ``retained_rss_bytes`` is the increment over
    that baseline. Substituting the peak there would reject actions for memory
    the controller had reserved before the action began, so the pre-existing
    residency reading must survive untouched.
    """

    outcome = _accepted_outcome(peak_rss_bytes=2_000, retained_rss_bytes=500)

    applied = _apply_action_resource_contract(
        outcome, _contract(1_000, platform="scipy_legacy_v1")
    )

    assert applied.accepted is True
    assert applied.failure_label == "none"


def test_legacy_session_path_still_enforces_its_own_residency_bound() -> None:
    outcome = _accepted_outcome(peak_rss_bytes=2_000, retained_rss_bytes=1_500)

    applied = _apply_action_resource_contract(
        outcome, _contract(1_000, platform="scipy_legacy_v1")
    )

    assert applied.accepted is False
    assert applied.failure_label == "workload_retained_rss_contract_exceeded"


def test_max_measured_memory_ignores_missing_readings() -> None:
    assert _max_measured_memory(None, None) is None
    assert _max_measured_memory(None, 5) == 5
    assert _max_measured_memory(7, None) == 7
    assert _max_measured_memory(7, 5) == 7

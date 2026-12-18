from __future__ import annotations

import pytest
from pydantic import ValidationError

from agentic_solver.formal_protocol.failure_taxonomy import FAILURE_CATEGORIES
from agentic_solver.formal_protocol.schemas import ExecutionCharge, ProposalCharge
from agentic_solver.formal_protocol.unified_runtime import (
    _TrustedActionOutcome,
    _charge_q_transition_setup_time,
)


def _proposal(terminal_outcome: str) -> ProposalCharge:
    parse_status = "malformed" if terminal_outcome == "malformed" else "valid"
    legality_status = "illegal" if terminal_outcome == "illegal" else "not_checked"
    return ProposalCharge(
        proposal_index=0,
        policy_sha256="proposal",
        proposed_action_sha256s=["proposal"],
        parse_status=parse_status,
        legality_status=legality_status,
        terminal_outcome=terminal_outcome,
    )


def _execution(
    label: str,
    *,
    stage: str = "unknown",
    timed_out: bool = False,
    exitcode: int | None = None,
) -> ExecutionCharge:
    return ExecutionCharge(
        execution_index=0,
        action_sha256="action",
        source_proposal_index=0,
        accepted=False,
        failure_label=label,
        failure_stage=stage,
        action_worker_timed_out=timed_out,
        action_worker_exitcode=exitcode,
    )


def test_frozen_failure_categories_are_exact() -> None:
    assert FAILURE_CATEGORIES == (
        "proposal_schema",
        "gate",
        "setup",
        "solve",
        "timeout",
        "memory",
        "verification",
        "coverage",
        "stop",
        "infrastructure",
    )


@pytest.mark.parametrize(
    ("terminal_outcome", "expected"),
    [
        ("authorized", None),
        ("malformed", "proposal_schema"),
        ("provider_failed", "infrastructure"),
        ("illegal", "gate"),
        ("duplicate", "gate"),
        ("unaffordable", "gate"),
        ("stop", "stop"),
        ("execution_budget_exhausted", "stop"),
    ],
)
def test_proposal_charge_derives_fixed_failure_category(
    terminal_outcome: str, expected: str | None
) -> None:
    assert _proposal(terminal_outcome).failure_category == expected


@pytest.mark.parametrize(
    ("label", "stage", "expected"),
    [
        ("preconditioner_setup_failure", "execution_setup", "setup"),
        ("solver_exception", "solve", "solve"),
        ("workload_deadline_exceeded", "resource_contract", "timeout"),
        ("memory_limit_exceeded", "resource_contract", "memory"),
        ("true_residual_rejection", "accuracy_verification", "verification"),
        ("coverage_shortfall", "coverage_verification", "coverage"),
        ("illegal_action", "policy_validation", "gate"),
        ("policy_abstention", "policy_stop", "stop"),
        ("proposal_grammar_failure", "proposal_parsing", "proposal_schema"),
        ("native_action_crash", "execution_runtime", "infrastructure"),
    ],
)
def test_execution_charge_retains_stage_and_derives_category(
    label: str, stage: str, expected: str
) -> None:
    charge = _execution(label, stage=stage)
    assert charge.failure_stage == stage
    assert charge.failure_category == expected


def test_worker_timeout_and_exit_evidence_override_generic_label() -> None:
    assert _execution("unknown_failure", timed_out=True).failure_category == "timeout"
    assert _execution("unknown_failure", exitcode=9).failure_category == "infrastructure"


def test_accepted_execution_has_no_failure_category() -> None:
    charge = ExecutionCharge(
        execution_index=0,
        action_sha256="action",
        source_proposal_index=0,
        accepted=True,
        failure_label=None,
        failure_stage=None,
    )
    assert charge.failure_category is None


def test_explicit_category_mismatch_fails_closed() -> None:
    with pytest.raises(ValidationError, match="failure_category disagrees"):
        ProposalCharge(
            proposal_index=0,
            policy_sha256="proposal",
            proposed_action_sha256s=["proposal"],
            parse_status="malformed",
            legality_status="not_checked",
            terminal_outcome="malformed",
            failure_category="solve",
        )


def test_q_transition_time_is_charged_to_setup_not_a_new_cost_dimension() -> None:
    outcome = _TrustedActionOutcome(
        accepted=True,
        preprocess_time_sec=0.1,
        setup_time_sec=0.2,
        solve_time_sec=0.3,
        verify_time_sec=0.4,
        peak_rss_bytes=1024,
        memory_estimate_bytes=512,
        matvec_count=1,
        preconditioner_apply_count=1,
        factor_nnz=None,
        fill_ratio=None,
        worst_true_relative_residual=1e-9,
        failure_label="none",
        feedback={"accepted": True, "setup_time_sec": 0.2},
        member_feedback=[],
        lifecycle_events=[],
        action_worker_wall_time_sec=0.9,
        action_worker_numerical_time_sec=0.6,
    )
    charged = _charge_q_transition_setup_time(outcome, 0.05)
    assert charged.setup_time_sec == pytest.approx(0.25)
    assert charged.action_worker_wall_time_sec == pytest.approx(0.95)
    assert charged.action_worker_numerical_time_sec == pytest.approx(0.65)
    assert charged.preprocess_time_sec == outcome.preprocess_time_sec
    assert charged.solve_time_sec == outcome.solve_time_sec

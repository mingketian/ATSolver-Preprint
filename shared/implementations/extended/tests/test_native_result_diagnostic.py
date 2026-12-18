"""Conservative agreement at an independent residual-verifier boundary."""
from __future__ import annotations

import pytest

from agentic_linear_solver.native_session import (
    BlockSolveResult,
    RHSResult,
    VerifiedSolutionHandle,
    rhs_typed_evidence_sha256,
)
from agentic_linear_solver.workload_contract import WorkloadContractError


def _evidence(*, accepted: bool, diagnostics: dict, quality: float = 0.9348301431791696):
    rhs_norm = 305.4161095947625
    target = 1e-8 * rhs_norm
    residual = quality * target
    return {
        "rhs_ordinal": 0,
        "status": "success" if accepted else "nonconvergence",
        "verified_converged": accepted,
        "true_residual_norm": residual,
        "rhs_scale_norm": rhs_norm,
        "true_relative_residual": residual / rhs_norm,
        "target_residual_norm": target,
        "quality_ratio": quality,
        "iterations": 1000,
        "diagnostics": diagnostics,
    }


def _handle(evidence):
    return VerifiedSolutionHandle(
        handle_id="verified-test-solution", rhs_ordinal=0,
        operator_sha256="a" * 64, coordinate_system_sha256="b" * 64,
        source_receipt_sha256=rhs_typed_evidence_sha256(**evidence),
    )


def test_native_rejection_preserves_python_metrics_and_measured_solve_time():
    evidence = _evidence(accepted=False, diagnostics={
        "native_verified": False,
        "native_residual_norm": 6.163635621087593e-06,
        "native_true_relative_residual": 2.0181108420461956e-08,
    })
    result = RHSResult(**evidence)
    block = BlockSolveResult(rhs_results=(result,), solve_time_sec=4.168870232,
                             verify_time_sec=0.002147534003597684)
    assert not result.verified_converged and result.status == "nonconvergence"
    assert result.solution_handle is None
    assert result.true_relative_residual == pytest.approx(9.348301431791696e-09)
    assert result.quality_ratio < 1.0
    assert block.solve_time_sec == 4.168870232
    assert not block.receipt_metadata()["rhs_results"][0]["verified_converged"]


@pytest.mark.parametrize("diagnostics", [{}, {"native_verified": True}])
def test_passing_evidence_still_requires_a_bound_verified_handle(diagnostics):
    evidence = _evidence(accepted=True, diagnostics=diagnostics)
    with pytest.raises(WorkloadContractError, match="opaque solution handle"):
        RHSResult(**evidence)
    result = RHSResult(**evidence, solution_handle=_handle(evidence))
    assert result.verified_converged
    assert result.solution_handle.source_receipt_sha256 == result.typed_evidence_sha256


def test_native_rejection_cannot_be_promoted_to_verified_success():
    evidence = _evidence(accepted=True, diagnostics={"native_verified": False})
    with pytest.raises(WorkloadContractError, match="typed residual evidence"):
        RHSResult(**evidence, solution_handle=_handle(evidence))


def test_native_acceptance_cannot_override_python_residual_failure():
    evidence = _evidence(accepted=True, diagnostics={"native_verified": True}, quality=2.0)
    with pytest.raises(WorkloadContractError, match="typed residual evidence"):
        RHSResult(**evidence, solution_handle=_handle(evidence))


def test_diagnostics_absent_keeps_original_residual_acceptance_rule():
    with pytest.raises(WorkloadContractError, match="typed residual evidence"):
        RHSResult(**_evidence(accepted=False, diagnostics={}))
    rejected = RHSResult(**_evidence(accepted=False, diagnostics={}, quality=2.0))
    assert not rejected.verified_converged


@pytest.mark.parametrize("value", [None, 0, 1, "false"])
def test_explicit_native_verification_diagnostic_must_be_boolean(value):
    with pytest.raises(WorkloadContractError, match="native_verified diagnostic must be boolean"):
        RHSResult(**_evidence(accepted=False, diagnostics={"native_verified": value}))

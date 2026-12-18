from __future__ import annotations

import math
from typing import Literal

from pydantic import Field

from atsolver.schemas import MatrixProfile, ProblemMetadata, StrictModel, WorkflowSpec
from atsolver.workflows.constraints import (
    workflow_hard_constraint_violations,
    workflow_soft_constraint_warnings,
)
from atsolver.workflows.grammar import InvalidWorkflowError, validate_workflow_spec


class PolicyValidationIssue(StrictModel):
    code: str
    severity: Literal["error", "warning"]
    message: str


class PolicyValidationResult(StrictModel):
    workflow_id: str
    accepted: bool
    issues: list[PolicyValidationIssue] = Field(default_factory=list)

    @property
    def errors(self) -> list[PolicyValidationIssue]:
        return [issue for issue in self.issues if issue.severity == "error"]

    @property
    def warnings(self) -> list[PolicyValidationIssue]:
        return [issue for issue in self.issues if issue.severity == "warning"]


def validate_policy_workflow(
    workflow: WorkflowSpec,
    *,
    profile: MatrixProfile,
    metadata: ProblemMetadata,
) -> PolicyValidationResult:
    issues: list[PolicyValidationIssue] = []

    try:
        validate_workflow_spec(workflow)
    except InvalidWorkflowError as exc:
        issues.append(_issue("workflow_grammar_violation", "error", str(exc)))

    for violation in workflow_hard_constraint_violations(metadata, workflow):
        issues.append(
            _issue(violation, "error", f"User metadata hard constraint rejects {workflow.workflow_id}.")
        )

    for warning in workflow_soft_constraint_warnings(metadata, workflow):
        issues.append(
            _issue(warning, "warning", f"User metadata soft constraint warns on {workflow.workflow_id}.")
        )

    issues.extend(_matrix_action_compatibility_issues(profile, workflow))
    return PolicyValidationResult(
        workflow_id=workflow.workflow_id,
        accepted=not any(issue.severity == "error" for issue in issues),
        issues=issues,
    )


def _matrix_action_compatibility_issues(
    profile: MatrixProfile, workflow: WorkflowSpec
) -> list[PolicyValidationIssue]:
    issues: list[PolicyValidationIssue] = []
    if profile.structural_rhs_compatibility_status == "inconsistent":
        count = profile.zero_row_nonzero_rhs_count
        issues.append(
            _issue(
                "structural_zero_row_nonzero_rhs_inconsistent",
                "error",
                (
                    "Matrix Analysis found a zero row of A with nonzero RHS, "
                    f"so Ax=b contains a structural contradiction (count={count})."
                ),
            )
        )
    elif profile.rhs_compatibility_status == "inconsistent":
        residual = profile.rhs_compatibility_residual
        residual_text = "unknown" if residual is None else f"{residual:.6e}"
        issues.append(
            _issue(
                "linear_system_inconsistent_no_exact_solution",
                "error",
                (
                    "Matrix Analysis found min_x ||Ax-b||/||b|| above the target region "
                    f"({residual_text}); ordinary exact-solve workflows must fail closed."
                ),
            )
        )
    elif (
        profile.rhs_compatibility_status == "compatible"
        and profile.numerical_nullity_estimate is not None
        and profile.numerical_nullity_estimate > 0
    ):
        issues.append(
            _issue(
                "singular_compatible_solution_nonunique",
                "warning",
                "Matrix Analysis found a compatible singular system; execution may converge but solution is non-unique.",
            )
        )

    if workflow.solver == "cg":
        if profile.spd_confidence != "high":
            issues.append(
                _issue(
                    "cg_requires_high_spd_confidence",
                    "error",
                    f"CG requires high SPD confidence, but profile reports {profile.spd_confidence}.",
                )
            )
        if profile.symmetry_error is None or not math.isfinite(float(profile.symmetry_error)):
            issues.append(
                _issue(
                    "cg_requires_known_symmetric_matrix",
                    "error",
                    "CG requires measured symmetry evidence, but symmetry_error is unavailable or non-finite.",
                )
            )
        elif profile.symmetry_error > 1e-8:
            issues.append(
                _issue(
                    "cg_requires_symmetric_matrix",
                    "error",
                    f"CG requires symmetry, but symmetry_error={profile.symmetry_error:.6e}.",
                )
            )

    if workflow.solver == "minres":
        if profile.symmetry_error is None or not math.isfinite(float(profile.symmetry_error)):
            issues.append(
                _issue(
                    "minres_requires_known_symmetric_matrix",
                    "error",
                    "MINRES requires measured symmetry evidence, but symmetry_error is unavailable or non-finite.",
                )
            )
        elif profile.symmetry_error > 1e-8:
            issues.append(
                _issue(
                    "minres_requires_symmetric_matrix",
                    "error",
                    f"MINRES requires symmetry, but symmetry_error={profile.symmetry_error:.6e}.",
                )
            )

    if (
        workflow.preconditioner == "jacobi"
        and profile.zero_diagonal_count
        and profile.zero_diagonal_count > 0
    ):
        issues.append(
            _issue(
                "jacobi_invalid_with_zero_diagonal",
                "error",
                f"Jacobi preconditioning is unsafe because zero_diagonal_count={profile.zero_diagonal_count}.",
            )
        )

    if workflow.preconditioner == "pyamg_sa" and profile.spd_confidence == "low":
        issues.append(
            _issue(
                "pyamg_sa_requires_elliptic_or_spd_evidence",
                "error",
                "PyAMG smoothed aggregation is blocked when SPD/elliptic evidence is low.",
            )
        )
    elif workflow.preconditioner == "pyamg_sa" and profile.spd_confidence in {"unknown", "medium"}:
        issues.append(
            _issue(
                "pyamg_sa_uncertain_spd_evidence",
                "warning",
                f"PyAMG smoothed aggregation has uncertain support because spd_confidence={profile.spd_confidence}.",
            )
        )

    if (
        workflow.preconditioner == "ilu"
        and profile.scaling_severity is not None
        and profile.scaling_severity > 1e8
        and workflow.options.get("scaling", "none") == "none"
    ):
        issues.append(
            _issue(
                "ilu_without_scaling_on_severely_scaled_matrix",
                "warning",
                "ILU may be unstable on severe scaling unless row/column scaling is selected.",
            )
        )

    return issues


def _issue(code: str, severity: Literal["error", "warning"], message: str) -> PolicyValidationIssue:
    return PolicyValidationIssue(code=code, severity=severity, message=message)

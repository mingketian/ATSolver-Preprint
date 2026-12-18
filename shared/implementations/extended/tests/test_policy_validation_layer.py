import numpy as np

from agentic_solver.dependencies import scipy_available
from agentic_solver.matrix_cases.case import MatrixCase
from agentic_solver.profiling.matrix_profile import profile_matrix
from agentic_solver.schemas import ProblemMetadata, WorkflowSpec
from agentic_solver.workflows.policy_validation import validate_policy_workflow


def test_policy_validation_rejects_inconsistent_linear_system_before_execution() -> None:
    if not scipy_available():
        return
    case = MatrixCase(
        case_id="inconsistent_singular",
        A=np.diag([1.0, 1e-14, 0.0]),
        b=np.array([1.0, 1.0, 1.0]),
        metadata=ProblemMetadata(family="bad_singular", allow_direct=False),
    )
    profile = profile_matrix(case)
    workflow = WorkflowSpec(
        workflow_id="candidate_gmres_none",
        backend="scipy_pyamg",
        solver="gmres",
        preconditioner="none",
    )

    result = validate_policy_workflow(workflow, profile=profile, metadata=case.metadata)

    assert profile.rhs_compatibility_status == "inconsistent"
    assert result.accepted is False
    assert "structural_zero_row_nonzero_rhs_inconsistent" in {issue.code for issue in result.errors}


def test_policy_validation_rejects_structural_zero_row_contradiction_first() -> None:
    profile = profile_matrix(
        MatrixCase(
            case_id="zero_row_nonzero_rhs",
            A=np.array([[1.0, 0.0], [0.0, 0.0]]),
            b=np.array([1.0, 2.0]),
            metadata=ProblemMetadata(),
        )
    )
    workflow = WorkflowSpec(
        workflow_id="candidate_gmres_none",
        backend="scipy_pyamg",
        solver="gmres",
        preconditioner="none",
    )

    result = validate_policy_workflow(workflow, profile=profile, metadata=ProblemMetadata())

    assert profile.structural_rhs_compatibility_status == "inconsistent"
    assert profile.zero_row_nonzero_rhs_count == 1
    assert result.accepted is False
    assert "structural_zero_row_nonzero_rhs_inconsistent" in {issue.code for issue in result.errors}


def test_policy_validation_warns_but_allows_singular_compatible_system() -> None:
    if not scipy_available():
        return
    case = MatrixCase(
        case_id="singular_compatible",
        A=np.array([[1.0, 0.0], [0.0, 0.0]]),
        b=np.array([1.0, 0.0]),
        metadata=ProblemMetadata(family="singular_compatible"),
    )
    profile = profile_matrix(case)
    workflow = WorkflowSpec(
        workflow_id="candidate_gmres_none",
        backend="scipy_pyamg",
        solver="gmres",
        preconditioner="none",
    )

    result = validate_policy_workflow(workflow, profile=profile, metadata=case.metadata)

    assert profile.rhs_compatibility_status == "compatible"
    assert profile.numerical_nullity_estimate and profile.numerical_nullity_estimate > 0
    assert result.accepted is True
    assert "singular_compatible_solution_nonunique" in {issue.code for issue in result.warnings}


def test_policy_validation_consumes_profile_facts_without_reanalyzing_matrix() -> None:
    profile = profile_matrix(
        MatrixCase(
            case_id="zero_diag",
            A=np.array([[0.0, 1.0], [1.0, 2.0]]),
            b=np.array([1.0, 1.0]),
            metadata=ProblemMetadata(),
        )
    )
    workflow = WorkflowSpec(
        workflow_id="candidate_gmres_jacobi",
        backend="scipy_pyamg",
        solver="gmres",
        preconditioner="jacobi",
    )

    result = validate_policy_workflow(workflow, profile=profile, metadata=ProblemMetadata())

    assert result.accepted is False
    assert "jacobi_invalid_with_zero_diagonal" in {issue.code for issue in result.errors}

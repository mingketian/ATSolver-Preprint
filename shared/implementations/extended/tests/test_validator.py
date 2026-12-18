from __future__ import annotations

import numpy as np

from agentic_solver.matrix_cases.case import MatrixCase
from agentic_solver.profiling.matrix_profile import profile_matrix
from agentic_solver.schemas import ExecutionTrace, ProblemMetadata, WorkflowSpec
from agentic_solver.validation.validator import validate_solution


def _workflow() -> WorkflowSpec:
    return WorkflowSpec(
        workflow_id="test_cg_jacobi",
        backend="scipy_pyamg",
        solver="cg",
        preconditioner="jacobi",
    )


def test_validator_accepts_exact_solution() -> None:
    case = MatrixCase("identity", np.eye(2), np.ones(2), ProblemMetadata(is_spd=True, is_symmetric=True))
    workflow = _workflow()
    trace = ExecutionTrace(case_id=case.case_id, workflow_id=workflow.workflow_id, status="completed")
    validation = validate_solution(case, workflow, np.ones(2), trace, profile_matrix(case))
    assert validation.accepted is True


def test_validator_rejects_wrong_solution() -> None:
    case = MatrixCase("identity", np.eye(2), np.ones(2), ProblemMetadata(is_spd=True, is_symmetric=True))
    workflow = _workflow()
    trace = ExecutionTrace(case_id=case.case_id, workflow_id=workflow.workflow_id, status="completed")
    validation = validate_solution(case, workflow, np.zeros(2), trace, profile_matrix(case))
    assert validation.accepted is False

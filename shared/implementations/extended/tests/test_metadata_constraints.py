from __future__ import annotations

from agentic_solver.backends.scipy_backend import execute_scipy_workflow
from agentic_solver.benchmark.cases import BenchmarkCaseSpec, materialize_case
from agentic_solver.schemas import ProblemMetadata, WorkflowSpec
from agentic_solver.validation.validator import validate_solution
from agentic_solver.workflows.constraints import (
    filter_workflows_for_metadata_constraints,
    workflow_hard_constraint_violations,
)


def _workflow(*, solver: str, preconditioner: str = "none") -> WorkflowSpec:
    return WorkflowSpec(
        workflow_id=f"test_{solver}_{preconditioner}",
        backend="scipy_pyamg",
        solver=solver,
        preconditioner=preconditioner,
    )


def test_metadata_constraints_filter_direct_workflows() -> None:
    metadata = ProblemMetadata(allow_direct=False, prefer_iterative=True)
    direct = _workflow(solver="direct")
    iterative = _workflow(solver="gmres")
    workflows, excluded = filter_workflows_for_metadata_constraints([direct, iterative], metadata)
    assert all(workflow.solver != "direct" for workflow in workflows)
    assert any(row["workflow_id"] == direct.workflow_id for row in excluded)
    assert workflow_hard_constraint_violations(metadata, direct) == [
        "metadata_disallows_direct_solver"
    ]


def test_backend_fail_closes_on_metadata_disallowed_direct() -> None:
    spec = BenchmarkCaseSpec(
        case_id="constraint_bad_singular",
        generator="bad",
        params={"metadata": {"allow_direct": False, "prefer_iterative": True}},
    )
    case = materialize_case(spec)
    workflow = _workflow(solver="direct")
    run = execute_scipy_workflow(case, workflow)
    assert run.trace.status == "invalid_workflow"
    assert "metadata_disallows_direct_solver" in (run.trace.exception_message or "")


def test_validator_enforces_user_time_limit() -> None:
    case = materialize_case(
        BenchmarkCaseSpec(
            case_id="constraint_poisson",
            generator="poisson_2d",
            params={"n": 4, "metadata": {"max_solver_time_sec": 0.0}},
        )
    )
    workflow = _workflow(solver="cg")
    run = execute_scipy_workflow(case, workflow)
    validation = validate_solution(case, workflow, run.x, run.trace)
    assert not validation.accepted
    assert any(reason.startswith("solver_time_above_user_limit") for reason in validation.reasons)

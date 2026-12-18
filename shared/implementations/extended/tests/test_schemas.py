import json

from agentic_solver.schemas import (
    ExecutionTrace,
    MatrixCaseSpec,
    MatrixProfile,
    ProblemMetadata,
    SolverActionSpec,
    SolverPolicy,
    ValidationResult,
    WorkflowSpec,
)
from agentic_solver.solver_policy import (
    canonical_solver_policy,
    solver_policy_hash,
)


def test_core_schemas_are_json_serializable():
    case = MatrixCaseSpec(
        case_id="poisson_2d_small",
        metadata=ProblemMetadata(family="poisson", is_spd=True, is_symmetric=True),
    )
    profile = MatrixProfile(case_id=case.case_id, n_rows=10, n_cols=10, nnz=28, spd_confidence="high")
    workflow = WorkflowSpec(workflow_id="cg_jacobi", backend="fake", solver="cg", preconditioner="jacobi")
    trace = ExecutionTrace(case_id=case.case_id, workflow_id=workflow.workflow_id)
    validation = ValidationResult(
        trace_id=trace.trace_id,
        accepted=True,
        validator_status="accepted",
        true_residual_ok=True,
        finite_solution_ok=True,
        method_assumptions_ok=True,
        timeout_ok=True,
        memory_ok=True,
    )

    for model in [case, profile, workflow, trace, validation]:
        encoded = model.model_dump_json()
        assert json.loads(encoded)


def test_schema_rejects_extra_fields():
    try:
        ProblemMetadata(unknown_field=True)
    except Exception as exc:
        assert "unknown_field" in str(exc)
    else:
        raise AssertionError("extra field should be rejected")


def test_problem_metadata_supports_user_constraints():
    metadata = ProblemMetadata(
        budget=3,
        max_solver_time_sec=1.5,
        memory_limit_bytes=1024,
        allow_direct=False,
        prefer_iterative=True,
        target_accuracy=1e-8,
        available_backends=["scipy_pyamg"],
        risk_tolerance="conservative",
    )

    assert metadata.budget == 3
    assert metadata.allow_direct is False
    assert metadata.available_backends == ["scipy_pyamg"]


def test_solver_policy_hash_ignores_rationale_and_tolerance_hints():
    base = SolverPolicy(
        primary=SolverActionSpec(solver="gmres", preconditioner="ilu", tolerance_hint=1e-2),
        fallbacks=[SolverActionSpec(solver="direct", preconditioner="none")],
        rationale="first explanation",
    )
    same_behavior = SolverPolicy(
        primary=SolverActionSpec(solver="gmres", preconditioner="ilu", tolerance_hint=1e-12),
        fallbacks=[SolverActionSpec(solver="direct", preconditioner="none")],
        rationale="different explanation",
    )
    different_behavior = SolverPolicy(
        primary=SolverActionSpec(solver="gmres", preconditioner="ilu", restart=50),
        fallbacks=[SolverActionSpec(solver="direct", preconditioner="none")],
    )

    assert solver_policy_hash(base) == solver_policy_hash(same_behavior)
    assert solver_policy_hash(base) != solver_policy_hash(different_behavior)
    assert "rationale" not in canonical_solver_policy(base)
    assert "tolerance_hint" not in canonical_solver_policy(base)["primary"]

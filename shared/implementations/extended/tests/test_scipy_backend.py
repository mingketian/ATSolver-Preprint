from __future__ import annotations

import warnings

import numpy as np

from agentic_solver.backends import scipy_backend
from agentic_solver.backends.scipy_backend import execute_scipy_workflow, execute_scipy_workflow_multi_rhs
from agentic_solver.dependencies import pyamg_available, scipy_available
from agentic_solver.matrix_cases.case import MatrixCase
from agentic_solver.schemas import ProblemMetadata, WorkflowSpec


def _workflow(*, solver: str, preconditioner: str) -> WorkflowSpec:
    return WorkflowSpec(
        workflow_id=f"test_{solver}_{preconditioner}",
        backend="scipy_pyamg",
        solver=solver,
        preconditioner=preconditioner,
        tolerance=1e-8,
        max_iterations=1000,
    )


def test_scipy_backend_dependency_gate_when_missing() -> None:
    if scipy_available():
        return
    case = MatrixCase("identity", np.eye(2), np.ones(2), ProblemMetadata())
    run = execute_scipy_workflow(case, _workflow(solver="cg", preconditioner="jacobi"))
    assert run.trace.status == "dependency_missing"


def test_scipy_backend_reports_cost_telemetry_when_available() -> None:
    if not scipy_available():
        return
    case = MatrixCase("identity", np.eye(4), np.ones(4), ProblemMetadata())
    workflow = _workflow(solver="gmres", preconditioner="jacobi")
    run = execute_scipy_workflow(case, workflow)

    assert run.trace.status == "completed"
    assert run.trace.setup_time_sec is not None
    assert run.trace.solve_time_sec is not None
    assert run.trace.verify_time_sec is not None
    assert run.trace.solver_time_sec is not None
    assert run.trace.total_time_sec >= run.trace.solver_time_sec
    assert run.trace.matvec_count is not None
    assert run.trace.preconditioner_apply_count is not None
    assert run.trace.memory_estimate_bytes is not None
    assert run.trace.target_tolerance == workflow.tolerance
    assert "cost" in run.raw_info
    assert run.raw_info["cost"]["memory_estimate_bytes"] == run.trace.memory_estimate_bytes


def test_scipy_backend_captures_setup_warnings_in_single_and_multi_rhs_traces(monkeypatch) -> None:
    if not scipy_available():
        return
    original = scipy_backend._build_preconditioner

    def warning_preconditioner(A, workflow):
        warnings.warn("audited setup warning", RuntimeWarning, stacklevel=1)
        return original(A, workflow)

    monkeypatch.setattr(scipy_backend, "_build_preconditioner", warning_preconditioner)
    case = MatrixCase("warning_identity", np.eye(4), np.ones(4), ProblemMetadata())
    workflow = _workflow(solver="gmres", preconditioner="jacobi")

    with warnings.catch_warnings(record=True) as escaped:
        warnings.simplefilter("always")
        single = execute_scipy_workflow(case, workflow)
        multi = execute_scipy_workflow_multi_rhs(
            case,
            workflow,
            [np.ones(4), np.arange(1.0, 5.0)],
        )

    assert escaped == []
    assert single.trace.preconditioner_metadata["setup_warnings"] == [
        "RuntimeWarning: audited setup warning"
    ]
    assert "RuntimeWarning: audited setup warning" in single.raw_info["warnings"]
    assert multi[0].trace.preconditioner_metadata["setup_warnings"] == [
        "RuntimeWarning: audited setup warning"
    ]
    assert "RuntimeWarning: audited setup warning" in multi[0].raw_info["warnings"]
    assert "RuntimeWarning: audited setup warning" not in multi[1].raw_info["warnings"]


def test_scipy_backend_executes_minres_when_available() -> None:
    if not scipy_available():
        return
    case = MatrixCase("spd_identity_minres", np.eye(5), np.ones(5), ProblemMetadata(is_symmetric=True, is_spd=True))
    workflow = WorkflowSpec(
        workflow_id="test_minres_jacobi",
        backend="scipy_pyamg",
        solver="minres",
        preconditioner="jacobi",
        tolerance=1e-10,
        max_iterations=100,
        assumptions=["requires_symmetric"],
    )

    run = execute_scipy_workflow(case, workflow)

    assert run.trace.status == "completed"
    assert run.trace.true_relative_residual is not None
    assert run.trace.true_relative_residual < 1e-8


def test_scipy_backend_executes_lgmres_when_available() -> None:
    if not scipy_available():
        return
    matrix = np.array(
        [
            [4.0, 1.0, 0.0, 0.0],
            [0.0, 3.0, 1.0, 0.0],
            [0.0, 0.0, 2.0, 1.0],
            [0.0, 0.0, 0.0, 1.5],
        ]
    )
    case = MatrixCase("nonsym_lgmres", matrix, np.ones(4), ProblemMetadata(is_symmetric=False))
    workflow = WorkflowSpec(
        workflow_id="test_lgmres_none",
        backend="scipy_pyamg",
        solver="lgmres",
        preconditioner="none",
        tolerance=1e-10,
        max_iterations=100,
    )

    run = execute_scipy_workflow(case, workflow)

    assert run.trace.status == "completed"
    assert run.trace.true_relative_residual is not None
    assert run.trace.true_relative_residual < 1e-8


def test_scipy_backend_executes_pyamg_fgmres_when_available() -> None:
    if not scipy_available() or not pyamg_available():
        return
    import scipy.sparse as sp

    matrix = sp.diags(
        diagonals=[-1.0 * np.ones(5), 4.0 * np.ones(6), -1.0 * np.ones(5)],
        offsets=[-1, 0, 1],
        format="csr",
    )
    case = MatrixCase("spd_fgmres_amg", matrix, np.ones(6), ProblemMetadata(is_symmetric=True, is_spd=True))
    workflow = WorkflowSpec(
        workflow_id="test_fgmres_pyamg_sa",
        backend="scipy_pyamg",
        solver="fgmres",
        preconditioner="pyamg_sa",
        tolerance=1e-10,
        max_iterations=100,
        options={"restart": 20, "amg_cycle": "V", "amg_max_levels": 10, "amg_max_coarse": 5},
    )

    run = execute_scipy_workflow(case, workflow)

    assert run.trace.status == "completed"
    assert run.trace.true_relative_residual is not None
    assert run.trace.true_relative_residual < 1e-8
    assert run.raw_info["preconditioner"]["type"] == "pyamg_smoothed_aggregation"


def test_scipy_backend_records_ilu_reordering_when_available() -> None:
    if not scipy_available():
        return
    import scipy.sparse as sp

    matrix = np.array(
        [
            [4.0, 1.0, 0.0, 0.0],
            [1.0, 4.0, 1.0, 0.0],
            [0.0, 1.0, 4.0, 1.0],
            [0.0, 0.0, 1.0, 4.0],
        ]
    )
    case = MatrixCase("ilu_permc_metadata", sp.csr_matrix(matrix), np.ones(4), ProblemMetadata())
    workflow = WorkflowSpec(
        workflow_id="test_gmres_ilu_permc",
        backend="scipy_pyamg",
        solver="gmres",
        preconditioner="ilu",
        tolerance=1e-10,
        max_iterations=100,
        options={"drop_tol": 1e-4, "fill_factor": 8.0, "permc_spec": "MMD_AT_PLUS_A"},
    )

    run = execute_scipy_workflow(case, workflow)

    assert run.trace.status == "completed"
    assert run.raw_info["preconditioner"]["permc_spec"] == "MMD_AT_PLUS_A"


def test_scipy_backend_records_extended_ilut_options_when_available() -> None:
    if not scipy_available():
        return
    import scipy.sparse as sp

    matrix = sp.diags(
        diagonals=[-0.25 * np.ones(5), 4.0 * np.ones(6), -0.25 * np.ones(5)],
        offsets=[-1, 0, 1],
        format="csr",
    )
    case = MatrixCase("extended_ilut_metadata", matrix, np.ones(6), ProblemMetadata())
    workflow = WorkflowSpec(
        workflow_id="test_gmres_extended_ilut",
        backend="scipy_pyamg",
        solver="gmres",
        preconditioner="ilu",
        tolerance=1e-10,
        max_iterations=100,
        options={
            "drop_tol": 1e-4,
            "fill_factor": 8.0,
            "permc_spec": "COLAMD",
            "drop_rule": "basic,area",
            "diag_pivot_thresh": 0.1,
            "relax": 2,
            "panel_size": 4,
        },
    )

    run = execute_scipy_workflow(case, workflow)

    assert run.trace.status == "completed"
    metadata = run.raw_info["preconditioner"]
    assert metadata["type"] == "ilu"
    assert metadata["drop_rule"] == "basic,area"
    assert metadata["diag_pivot_thresh"] == 0.1
    assert metadata["relax"] == 2
    assert metadata["panel_size"] == 4


def test_scipy_backend_runs_natural_order_ilu_k_when_available() -> None:
    if not scipy_available():
        return
    import scipy.sparse as sp

    matrix = sp.diags(
        diagonals=[-0.5 * np.ones(5), 4.0 * np.ones(6), -0.5 * np.ones(5)],
        offsets=[-1, 0, 1],
        format="csr",
    )
    case = MatrixCase("natural_ilu_k", matrix, np.ones(6), ProblemMetadata())
    workflow = WorkflowSpec(
        workflow_id="test_gmres_ilu_k",
        backend="scipy_pyamg",
        solver="gmres",
        preconditioner="ilu_k",
        tolerance=1e-10,
        max_iterations=100,
        options={"level_of_fill": 1, "permc_spec": "NATURAL", "restart": 20},
    )

    run = execute_scipy_workflow(case, workflow)

    assert run.trace.status == "completed"
    assert run.trace.true_relative_residual is not None
    assert run.trace.true_relative_residual < 1e-8
    metadata = run.raw_info["preconditioner"]
    assert metadata["type"] == "ilu_k"
    assert metadata["level_of_fill"] == 1
    assert metadata["permc_spec"] == "NATURAL"
    assert metadata["factor_nnz"] > 0


def test_scipy_backend_applies_extended_amg_parameters_when_available() -> None:
    if not scipy_available() or not pyamg_available():
        return
    import scipy.sparse as sp

    n = 12
    matrix = sp.diags(
        diagonals=[-np.ones(n - 1), 2.0 * np.ones(n), -np.ones(n - 1)],
        offsets=[-1, 0, 1],
        format="csr",
    )
    case = MatrixCase("extended_amg", matrix, np.ones(n), ProblemMetadata())
    workflow = WorkflowSpec(
        workflow_id="test_cg_extended_amg",
        backend="scipy_pyamg",
        solver="cg",
        preconditioner="pyamg_sa",
        tolerance=1e-9,
        max_iterations=100,
        options={
            "amg_cycle": "V",
            "amg_max_levels": 8,
            "amg_max_coarse": 4,
            "amg_strength": "evolution",
            "amg_aggregate": "naive",
            "amg_smooth": "energy",
            "amg_smoother": "jacobi",
        },
    )

    run = execute_scipy_workflow(case, workflow)

    assert run.trace.status == "completed"
    metadata = run.raw_info["preconditioner"]
    assert metadata["strength"] == "evolution"
    assert metadata["aggregate"] == "naive"
    assert metadata["smooth"] == "energy"
    assert metadata["smoother"] == "jacobi"

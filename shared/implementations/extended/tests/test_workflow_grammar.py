from __future__ import annotations

import pytest

from agentic_solver.schemas import WorkflowSpec
from agentic_solver.workflows.grammar import InvalidWorkflowError, validate_workflow_spec
def test_invalid_solver_rejected() -> None:
    with pytest.raises(InvalidWorkflowError):
        validate_workflow_spec(WorkflowSpec(workflow_id="bad", backend="scipy", solver="bad", preconditioner="none"))


def test_ilu_permc_spec_guard() -> None:
    validate_workflow_spec(
        WorkflowSpec(
            workflow_id="ilu_permc_ok",
            backend="scipy_pyamg",
            solver="gmres",
            preconditioner="ilu",
            options={"drop_tol": 1e-4, "fill_factor": 8.0, "permc_spec": "MMD_AT_PLUS_A"},
        )
    )
    with pytest.raises(InvalidWorkflowError):
        validate_workflow_spec(
            WorkflowSpec(
                workflow_id="ilu_permc_bad",
                backend="scipy_pyamg",
                solver="gmres",
                preconditioner="ilu",
                options={"permc_spec": "BAD_ORDERING"},
            )
        )


def test_fgmres_amg_workflow_is_grammar_legal() -> None:
    validate_workflow_spec(
        WorkflowSpec(
            workflow_id="fgmres_amg_ok",
            backend="scipy_pyamg",
            solver="fgmres",
            preconditioner="pyamg_sa",
            options={
                "restart": 40,
                "amg_cycle": "V",
                "amg_max_levels": 10,
                "amg_max_coarse": 5,
                "amg_strength": "evolution",
                "amg_aggregate": "naive",
                "amg_smooth": "energy",
                "amg_smoother": "jacobi",
            },
        )
    )


def test_preconditioner_option_ownership_is_fail_closed() -> None:
    with pytest.raises(InvalidWorkflowError, match="does not accept ILU options"):
        validate_workflow_spec(
            WorkflowSpec(
                workflow_id="amg_with_ignored_ilu_parameter",
                backend="scipy_pyamg",
                solver="cg",
                preconditioner="pyamg_sa",
                options={"drop_tol": 1e-4},
            )
        )
    with pytest.raises(InvalidWorkflowError, match="does not accept non-ILUT options"):
        validate_workflow_spec(
            WorkflowSpec(
                workflow_id="ilu_with_ignored_amg_parameter",
                backend="scipy_pyamg",
                solver="gmres",
                preconditioner="ilu",
                options={"amg_cycle": "V"},
            )
        )

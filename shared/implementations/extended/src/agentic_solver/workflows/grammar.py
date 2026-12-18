"""Grammar guard for legal AutoPreconditioner solver/preconditioner workflows."""

from __future__ import annotations

from agentic_solver.schemas import WorkflowSpec

ALLOWED_BACKENDS = {"scipy", "scipy_pyamg"}
ALLOWED_SOLVERS = {"cg", "gmres", "fgmres", "bicgstab", "minres", "lgmres", "direct"}
ALLOWED_PRECONDITIONERS = {"none", "jacobi", "ilu", "ilu_k", "pyamg_sa"}
ALLOWED_OPTIONS = {
    "drop_tol",
    "fill_factor",
    "drop_rule",
    "permc_spec",
    "diag_pivot_thresh",
    "relax",
    "panel_size",
    "level_of_fill",
    "restart",
    "amg_cycle",
    "amg_max_levels",
    "amg_max_coarse",
    "amg_strength",
    "amg_aggregate",
    "amg_smooth",
    "amg_smoother",
    "scaling",
    "tolerance_variant",
}
ALLOWED_SCALING = {"none", "row", "column", "row_column"}
ALLOWED_TOLERANCE_VARIANTS = {"default", "loose", "strict"}
ALLOWED_ILU_PERMC_SPECS = {"NATURAL", "MMD_ATA", "MMD_AT_PLUS_A", "COLAMD"}
ILUT_OPTIONS = {
    "drop_tol", "fill_factor", "drop_rule", "permc_spec",
    "diag_pivot_thresh", "relax", "panel_size",
}
ILU_K_OPTIONS = {"level_of_fill", "permc_spec"}
AMG_OPTIONS = {
    "amg_cycle", "amg_max_levels", "amg_max_coarse", "amg_strength",
    "amg_aggregate", "amg_smooth", "amg_smoother",
}
ALLOWED_COMBINATIONS = {
    ("cg", "none"),
    ("cg", "jacobi"),
    ("cg", "pyamg_sa"),
    ("minres", "none"),
    ("minres", "jacobi"),
    ("minres", "pyamg_sa"),
    ("gmres", "none"),
    ("gmres", "jacobi"),
    ("gmres", "ilu"),
    ("gmres", "ilu_k"),
    ("gmres", "pyamg_sa"),
    ("fgmres", "none"),
    ("fgmres", "jacobi"),
    ("fgmres", "ilu"),
    ("fgmres", "ilu_k"),
    ("fgmres", "pyamg_sa"),
    ("lgmres", "none"),
    ("lgmres", "jacobi"),
    ("lgmres", "ilu"),
    ("lgmres", "ilu_k"),
    ("lgmres", "pyamg_sa"),
    ("bicgstab", "none"),
    ("bicgstab", "jacobi"),
    ("bicgstab", "ilu"),
    ("bicgstab", "ilu_k"),
    ("bicgstab", "pyamg_sa"),
    ("direct", "none"),
}


class InvalidWorkflowError(ValueError):
    """Raised when a workflow violates the fail-closed workflow grammar."""

    pass


def validate_workflow_spec(workflow: WorkflowSpec) -> None:
    """Reject unsupported backends, solver/preconditioner pairs, and unsafe options."""
    if workflow.backend not in ALLOWED_BACKENDS:
        raise InvalidWorkflowError(f"Unsupported backend: {workflow.backend}")
    if workflow.solver not in ALLOWED_SOLVERS:
        raise InvalidWorkflowError(f"Unsupported solver: {workflow.solver}")
    if workflow.preconditioner not in ALLOWED_PRECONDITIONERS:
        raise InvalidWorkflowError(f"Unsupported preconditioner: {workflow.preconditioner}")
    if (workflow.solver, workflow.preconditioner) not in ALLOWED_COMBINATIONS:
        raise InvalidWorkflowError(
            f"Unsupported solver/preconditioner combination: {workflow.solver}/{workflow.preconditioner}"
        )
    unknown_options = set(workflow.options) - ALLOWED_OPTIONS
    if unknown_options:
        raise InvalidWorkflowError(f"Unsupported workflow options: {sorted(unknown_options)}")
    if "amg_cycle" in workflow.options and workflow.options["amg_cycle"] not in {"V", "W", "F", "AMLI"}:
        raise InvalidWorkflowError("amg_cycle must be one of V, W, F, AMLI")
    if "amg_strength" in workflow.options and workflow.options["amg_strength"] not in {
        "symmetric", "classical", "evolution"
    }:
        raise InvalidWorkflowError("amg_strength must be one of symmetric, classical, evolution")
    if "amg_aggregate" in workflow.options and workflow.options["amg_aggregate"] not in {"standard", "naive"}:
        raise InvalidWorkflowError("amg_aggregate must be one of standard, naive")
    if "amg_smooth" in workflow.options and workflow.options["amg_smooth"] not in {"jacobi", "energy"}:
        raise InvalidWorkflowError("amg_smooth must be one of jacobi, energy")
    if "amg_smoother" in workflow.options and workflow.options["amg_smoother"] not in {
        "jacobi", "gauss_seidel", "block_gauss_seidel"
    }:
        raise InvalidWorkflowError(
            "amg_smoother must be one of jacobi, gauss_seidel, block_gauss_seidel"
        )
    if "scaling" in workflow.options and workflow.options["scaling"] not in ALLOWED_SCALING:
        raise InvalidWorkflowError(f"scaling must be one of {sorted(ALLOWED_SCALING)}")
    if "tolerance_variant" in workflow.options and workflow.options["tolerance_variant"] not in ALLOWED_TOLERANCE_VARIANTS:
        raise InvalidWorkflowError(f"tolerance_variant must be one of {sorted(ALLOWED_TOLERANCE_VARIANTS)}")
    if "permc_spec" in workflow.options and workflow.options["permc_spec"] not in ALLOWED_ILU_PERMC_SPECS:
        raise InvalidWorkflowError(f"permc_spec must be one of {sorted(ALLOWED_ILU_PERMC_SPECS)}")
    for positive_int_option in ["amg_max_levels", "amg_max_coarse"]:
        if positive_int_option in workflow.options and int(workflow.options[positive_int_option]) <= 0:
            raise InvalidWorkflowError(f"{positive_int_option} must be positive")
    if "restart" in workflow.options and int(workflow.options["restart"]) <= 0:
        raise InvalidWorkflowError("restart must be positive")
    if "drop_tol" in workflow.options and float(workflow.options["drop_tol"]) <= 0:
        raise InvalidWorkflowError("drop_tol must be positive")
    if "fill_factor" in workflow.options and float(workflow.options["fill_factor"]) <= 0:
        raise InvalidWorkflowError("fill_factor must be positive")
    if "diag_pivot_thresh" in workflow.options and not 0.0 <= float(workflow.options["diag_pivot_thresh"]) <= 1.0:
        raise InvalidWorkflowError("diag_pivot_thresh must be in [0, 1]")
    for positive_int_option in ["relax", "panel_size"]:
        if positive_int_option in workflow.options and int(workflow.options[positive_int_option]) <= 0:
            raise InvalidWorkflowError(f"{positive_int_option} must be positive")
    if "level_of_fill" in workflow.options and int(workflow.options["level_of_fill"]) < 0:
        raise InvalidWorkflowError("level_of_fill must be nonnegative")
    option_names = set(workflow.options)
    if workflow.preconditioner == "ilu":
        incompatible = ((ILU_K_OPTIONS - {"permc_spec"}) | AMG_OPTIONS) & option_names
        if incompatible:
            raise InvalidWorkflowError(f"ilu does not accept non-ILUT options: {sorted(incompatible)}")
    elif workflow.preconditioner == "ilu_k":
        incompatible = ((ILUT_OPTIONS - {"permc_spec"}) | AMG_OPTIONS) & option_names
        if incompatible:
            raise InvalidWorkflowError(f"ilu_k does not accept ILUT/AMG options: {sorted(incompatible)}")
    elif workflow.preconditioner == "pyamg_sa":
        incompatible = (ILUT_OPTIONS | ILU_K_OPTIONS) & option_names
        if incompatible:
            raise InvalidWorkflowError(f"pyamg_sa does not accept ILU options: {sorted(incompatible)}")
    else:
        incompatible = (ILUT_OPTIONS | ILU_K_OPTIONS | AMG_OPTIONS) & option_names
        if incompatible:
            raise InvalidWorkflowError(
                f"preconditioner={workflow.preconditioner} does not accept preconditioner options: "
                f"{sorted(incompatible)}"
            )
    if workflow.preconditioner == "ilu" and "level_of_fill" in workflow.options:
        raise InvalidWorkflowError("level_of_fill belongs to ilu_k, not SuperLU ILUT-style ilu")
    if workflow.preconditioner == "ilu_k":
        if "level_of_fill" not in workflow.options:
            raise InvalidWorkflowError("ilu_k requires level_of_fill")
        incompatible = {"drop_tol", "fill_factor", "drop_rule", "diag_pivot_thresh", "relax", "panel_size"} & set(
            workflow.options
        )
        if incompatible:
            raise InvalidWorkflowError(f"ilu_k does not accept ILUT/SuperLU options: {sorted(incompatible)}")
        if workflow.options.get("permc_spec", "NATURAL") != "NATURAL":
            raise InvalidWorkflowError("ilu_k currently supports natural ordering only; use ilu for SuperLU reordering")
    if workflow.tolerance <= 0:
        raise InvalidWorkflowError("workflow tolerance must be positive")
    if workflow.max_iterations <= 0 and workflow.solver != "direct":
        raise InvalidWorkflowError("workflow max_iterations must be positive")

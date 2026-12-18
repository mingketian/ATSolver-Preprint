from __future__ import annotations

from typing import Any


def compile_expert_prior(action_capabilities: dict[str, Any]) -> str:

    pairs = {
        tuple(str(value) for value in pair)
        for pair in action_capabilities.get("solver_preconditioner_pairs", [])
        if isinstance(pair, (list, tuple)) and len(pair) == 2
    }
    solvers = {solver for solver, _ in pairs}
    preconditioners = {preconditioner for _, preconditioner in pairs}
    if action_capabilities.get("execution_platform") == "autopcg_native_v1":
        return _compile_native_expert_prior(
            pairs=pairs,
            solvers=solvers,
            preconditioners=preconditioners,
            native_backends=set(action_capabilities.get("native_backends") or {}),
        )
    options = dict(action_capabilities.get("preconditioner_options") or {})
    clauses = [
        "Frozen Expert Prior (advisory unless explicitly identified as a mathematical necessity): "
        "sparse direct methods are often robust, while preconditioned iterative methods may use less storage or "
        "work only when the preconditioner is effective. No-preconditioner avoids setup/storage but may increase "
        "iterations. Never infer the winning method from n, nnz, or tolerance alone."
    ]
    if ("direct", "none") in pairs:
        clauses.append(
            "SuperLU factor fill and per-instance factor memory cannot be predicted from input CSR size alone. "
            "Under a tight memory contract compare legal iterative candidates, but do not assume GMRES bases or "
            "preconditioners are necessarily smaller."
        )
    if "cg" in solvers:
        clauses.append(
            "Mathematical necessity: PCG requires both A and the effective preconditioning action to be SPD. "
            "Generic ILU is not SPD. CG with AMG requires symmetric smoothing at minimum, which is necessary but "
            "not a sufficient proof of an SPD effective preconditioner. Obey the deterministic legal-action gate."
        )
    if solvers & {"gmres", "fgmres", "lgmres", "bicgstab"}:
        clauses.append(
            "Larger GMRES/FGMRES restart dimensions increase basis storage and full-cycle orthogonalization work; "
            "restarts can reduce cost but may stagnate. BiCGSTAB uses fixed work vectors but has breakdown modes "
            "and is not categorically more robust."
        )
    if "pyamg_sa" in preconditioners:
        clauses.append(
            "For the available PyAMG smoothed-aggregation action, hierarchy, strength, aggregation, interpolation "
            "smoothing, relaxation, and cycle settings are candidates rather than performance guarantees. Do not "
            "transfer unavailable HYPRE BoomerAMG hmis, extended+i, trunc_factor, or p_max fields into this schema, "
            "and do not infer an underlying PDE family from sparse statistics."
        )
    if "ilu_k" in preconditioners:
        clauses.append(
            "The available ILU(k) action uses level_of_fill. Larger fill can spend more setup and memory and may "
            "improve preconditioning, but parameter semantics do not imply monotone end-to-end performance."
        )
    if "ilu" in preconditioners:
        ilu_options = dict(options.get("ilu") or {})
        clauses.append(
            "The available SuperLU ILUT-style action uses drop_tol and fill_factor"
            + (" with permc_spec and pivot controls" if "permc_spec" in ilu_options else "")
            + ". Tune interacting controls jointly; no monotone total-time, iteration, or convergence law follows "
            "from their names. For clearly nonsymmetric structure under partial pivoting, COLAMD is a candidate "
            "starting point when legal, not a universal total-solve-time winner. Lower diagonal pivot thresholds "
            "increase stability risk."
        )
    clauses.append(
        "Unavailable HYPRE ILUT max_nnz_row, adaptive FSAI, BoomerAMG, SuperLU expert-driver equilibration, and "
        "symmetric_mode controls are not legal action fields in the current runtime and must not be proposed."
    )
    return " ".join(clauses)


def _compile_native_expert_prior(
    *,
    pairs: set[tuple[str, str]],
    solvers: set[str],
    preconditioners: set[str],
    native_backends: set[str],
) -> str:
    clauses = [
        "Frozen Expert Prior (advisory unless explicitly identified as a mathematical necessity): "
        "sparse direct methods are often robust, while preconditioned iterative methods may use less storage "
        "or work only when the preconditioner is effective. No-preconditioner avoids setup and storage but may "
        "increase iterations. Never infer the winning method from n, nnz, or tolerance alone."
    ]
    if "superlu_serial_session" in native_backends and ("direct", "none") in pairs:
        clauses.extend(
            [
                "Serial SuperLU factor fill and per-instance factor memory cannot be predicted from input CSR "
                "size alone. Under a tight memory contract compare legal iterative candidates, but do not "
                "assume GMRES bases or preconditioners are necessarily smaller.",
                "For clearly nonsymmetric structure with partial pivoting, COLAMD is an official candidate "
                "starting point, not a universal total-time winner. Equilibration=true and "
                "diagonal_pivot_threshold=1 are reproducible expert-driver starting points; reducing the pivot "
                "threshold increases stability risk. Do not enable symmetric_mode from symmetry or SPD hints "
                "alone because the public card has no diagonal-dominance certificate.",
            ]
        )
    if "hypre_native_session" in native_backends and "pcg" in solvers:
        clauses.append(
            "Mathematical necessity: PCG requires A and the effective preconditioning action to be SPD. "
            "Generic ILU is not SPD. HYPRE FSAI is defined under an SPD assumption. PCG with AMG requires "
            "transpose restriction and a symmetric relaxation cycle at minimum, which is necessary but not "
            "a sufficient proof; obey the deterministic legal-action gate."
        )
    if solvers & {"gmres", "fgmres", "bicgstab"}:
        clauses.append(
            "Larger GMRES/FGMRES krylov_dim increases basis storage and full-cycle orthogonalization work; "
            "restarts can reduce cost but may stagnate. BiCGSTAB uses fixed work vectors but has breakdown "
            "modes and is not categorically more robust."
        )
    if "amg" in preconditioners:
        clauses.extend(
            [
                "For HYPRE CPU AMG, hmis coarsening with extended+i interpolation and p_max=4 is a "
                "reproducible official starting point, not a universal optimum. Do not infer a diffusion PDE "
                "or spatial dimension from sparse statistics.",
                "AMG trunc_factor and p_max control interpolation complexity and are legal memory-pressure "
                "candidates; truncation does not guarantee lower total time, fewer iterations, or convergence.",
            ]
        )
    if "ilu" in preconditioners:
        clauses.append(
            "HYPRE ILUK uses fill_level. HYPRE ILUT uses drop_threshold together with max_nnz_row; consider "
            "those interacting controls jointly. Their parameter meanings do not imply monotone total time, "
            "iteration count, memory, or convergence."
        )
    if "fsai" in preconditioners:
        clauses.append(
            "For adaptive HYPRE FSAI, official starting candidates are max_steps in {5,10,30}, "
            "max_step_size in {1,3,6}, and kap_tolerance in {0,1e-2,1e-3}; max_steps*max_step_size<=30 is "
            "advisory, not mandatory. Denser patterns may improve quality while increasing setup and solve "
            "cost. max_nnz_row, num_levels, and threshold are static controls."
        )
    clauses.append(
        "Submit only fields present in the selected pinned native configuration contract. SuperLU_MT, MPI, "
        "OpenMP, system BLAS substitutions, hidden fallback, and fields from an unselected backend are not "
        "legal in this study."
    )
    return " ".join(clauses)

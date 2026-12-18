"""Parser-to-registry-to-executor sentinel audit for the declared formal action space."""

from __future__ import annotations

from typing import Any

from agentic_solver.backends.registry import DEFAULT_BACKEND_REGISTRY
from agentic_solver.benchmark.cases import list_suite, materialize_case
from agentic_solver.formal_protocol.manifest import formal_proposal_sha256
from agentic_solver.formal_protocol.policy_gate import materialize_and_validate_action
from agentic_solver.formal_protocol.proposer import parse_formal_proposal
from agentic_solver.formal_protocol.schemas import WorkloadContract
from agentic_solver.formal_protocol.verifier import validate_formal_solution
from agentic_solver.profiling.matrix_profile import profile_matrix
from agentic_solver.workflows.grammar import ALLOWED_BACKENDS, ALLOWED_COMBINATIONS


def audit_action_registry(*, target_tolerance: float = 1e-8, epsilon_b: float = 1e-15) -> dict[str, Any]:
    case = materialize_case(list_suite("smoke")[0])
    profile = profile_matrix(case)
    contract = WorkloadContract(
        contract_id="action-registry-sentinel",
        regime="S",
        system_count=1,
        rhs_count=1,
        target_tolerance=target_tolerance,
        coverage_threshold=1.0,
        admissible_solvers=sorted({solver for solver, _ in ALLOWED_COMBINATIONS}),
        admissible_preconditioners=sorted({preconditioner for _, preconditioner in ALLOWED_COMBINATIONS}),
        available_backends=sorted(ALLOWED_BACKENDS),
        proposal_budget=1,
        trusted_execution_budget=1,
        allow_direct=True,
    )
    rows = []
    for backend in sorted(ALLOWED_BACKENDS):
        for solver, preconditioner in sorted(ALLOWED_COMBINATIONS):
            raw = _proposal_json(backend=backend, solver=solver, preconditioner=preconditioner)
            rows.append(
                _audit_proposal(
                    raw=raw,
                    variant_id=f"pair:{backend}:{solver}:{preconditioner}",
                    backend=backend,
                    solver=solver,
                    preconditioner=preconditioner,
                    case=case,
                    profile=profile,
                    contract=contract,
                    epsilon_b=epsilon_b,
                )
            )
    for variant_id, solver, preconditioner, options in _parameter_variants():
        rows.append(
            _audit_proposal(
                raw=_proposal_json(
                    backend="scipy_pyamg",
                    solver=solver,
                    preconditioner=preconditioner,
                    options=options,
                ),
                variant_id=variant_id,
                backend="scipy_pyamg",
                solver=solver,
                preconditioner=preconditioner,
                case=case,
                profile=profile,
                contract=contract,
                epsilon_b=epsilon_b,
            )
        )
    failed = [row for row in rows if not row["exact_verifier_accepted"]]
    parameter_rows = [row for row in rows if row["variant_id"].startswith("parameter:")]
    return {
        "status": "pass" if not failed else "fail",
        "sentinel_case": "identity-redacted-spd-sentinel",
        "combination_count": len(rows),
        "parameter_variant_count": len(parameter_rows),
        "passed_count": len(rows) - len(failed),
        "failed_count": len(failed),
        "rows": rows,
    }


def _audit_proposal(
    *,
    raw: str,
    variant_id: str,
    backend: str,
    solver: str,
    preconditioner: str,
    case: Any,
    profile: Any,
    contract: WorkloadContract,
    epsilon_b: float,
) -> dict[str, Any]:
    parsed = parse_formal_proposal(raw)
    row = {
        "variant_id": variant_id,
        "backend": backend,
        "solver": solver,
        "preconditioner": preconditioner,
        "parse_passed": parsed.status == "parsed",
        "materialization_passed": False,
        "execution_completed": False,
        "exact_verifier_accepted": False,
        "error": None,
    }
    try:
        if parsed.proposal is None:
            raise ValueError(parsed.error_message or "proposal did not parse")
        action_hash = formal_proposal_sha256(parsed.proposal)
        legality_error, workflow = materialize_and_validate_action(
            parsed.proposal,
            action_hash,
            contract,
            profile,
            case.metadata,
        )
        if legality_error or workflow is None:
            raise ValueError(legality_error or "workflow missing")
        row["materialization_passed"] = True
        numerical = DEFAULT_BACKEND_REGISTRY.get(workflow.backend).solve(case, workflow)
        row["execution_completed"] = numerical.trace.status == "completed"
        validation = validate_formal_solution(
            A=case.A,
            b=case.b,
            x=numerical.x,
            workflow=workflow,
            trace=numerical.trace,
            profile=profile,
            contract=contract,
            epsilon_b=epsilon_b,
        )
        row["exact_verifier_accepted"] = validation.accepted
        if not validation.accepted:
            row["error"] = ";".join(validation.reasons)
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}:{exc}"
    return row


def _proposal_json(*, backend: str, solver: str, preconditioner: str, options: dict[str, Any] | None = None) -> str:
    import json

    options = dict(options or ({"level_of_fill": 0} if preconditioner == "ilu_k" else {}))
    return json.dumps(
        {
            "kind": "action",
            "action": {
                "solver": solver,
                "preconditioner": preconditioner,
                "backend": backend,
                "scaling": "none",
                "restart": 40 if solver in {"gmres", "fgmres"} else None,
                "maxiter": None if solver == "direct" else 1000,
                "tolerance_hint": None,
                "preconditioner_options": options,
            },
            "lifecycle": {"initial_guess": "zero", "setup_operation": "build"},
        },
        sort_keys=True,
    )


def _parameter_variants() -> list[tuple[str, str, str, dict[str, Any]]]:
    """One-at-a-time sentinels for every declared categorical tuning choice."""
    variants: list[tuple[str, str, str, dict[str, Any]]] = []
    for permc_spec in ["NATURAL", "MMD_ATA", "MMD_AT_PLUS_A", "COLAMD"]:
        variants.append((f"parameter:ilu:permc_spec:{permc_spec}", "gmres", "ilu", {"permc_spec": permc_spec}))
    for drop_rule in ["basic", "prows", "column", "area", "secondary", "dynamic", "interp"]:
        variants.append((f"parameter:ilu:drop_rule:{drop_rule}", "gmres", "ilu", {"drop_rule": drop_rule}))
    variants.append(
        (
            "parameter:ilu:drop_rule_combo:basic,area",
            "gmres",
            "ilu",
            {"drop_rule": "basic,area"},
        )
    )
    variants.append(
        (
            "parameter:ilu:extended_numeric",
            "gmres",
            "ilu",
            {
                "drop_tol": 1e-4,
                "fill_factor": 8.0,
                "diag_pivot_thresh": 0.1,
                "relax": 2,
                "panel_size": 4,
            },
        )
    )
    for level in [0, 1, 2, 3, 4]:
        variants.append(
            (f"parameter:ilu_k:level_of_fill:{level}", "gmres", "ilu_k", {"level_of_fill": level})
        )
    amg_axes = {
        "amg_cycle": ["V", "W", "F", "AMLI"],
        "amg_strength": ["symmetric", "classical", "evolution"],
        "amg_aggregate": ["standard", "naive"],
        "amg_smooth": ["jacobi", "energy"],
        "amg_smoother": ["jacobi", "gauss_seidel", "block_gauss_seidel"],
    }
    for option, values in amg_axes.items():
        for value in values:
            variants.append((f"parameter:amg:{option}:{value}", "cg", "pyamg_sa", {option: value}))
    return variants

#!/usr/bin/env python3
"""Numerically exercise native Q setup reuse and per-RHS Krylov recycling."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
import scipy.sparse as sp

from agentic_linear_solver.hypre_native_session_backend import (
    HypreNativeBackendFactory,
    normalize_configuration,
)
from agentic_linear_solver.workload_contract import CoverageRule, WorkloadBudget
from agentic_linear_solver.workload_inputs import build_bound_workload
from agentic_linear_solver.workload_session import WorkloadSession


def _bound_workload(
    workload_id: str,
    matrix: sp.csr_matrix,
    rhs_values: np.ndarray,
):
    return build_bound_workload(
        workload_id=workload_id,
        matrix=matrix,
        rhs_values=rhs_values,
        trusted_legal_class="assembled_spd",
        trusted_spd_certified=True,
        structure_authority_sha256="a" * 64,
        arrival_mode="batch",
        initially_available_rhs=2,
        expose_total_rhs=True,
        policy_mode="agentic",
        coverage=CoverageRule.all_required(2),
        budget=WorkloadBudget(
            proposal_limit=2,
            action_limit=2,
            rhs_attempt_limit=4,
            setup_build_limit=2,
            native_call_limit=4,
            rss_limit_bytes=512 * 1024 * 1024,
            action_timeout_sec=30.0,
            workload_timeout_sec=120.0,
        ),
        target_rtol=1.0e-9,
        target_atol=0.0,
        coordinate_system_sha256="b" * 64,
    )


def _factory(
    root: Path,
    name: str,
    bound,
    *,
    executable: Path,
    receipt: Path | None,
) -> HypreNativeBackendFactory:
    matrix_path = root / f"{name}.npz"
    rhs_path = root / f"{name}.npy"
    matrix = bound.matrix
    np.savez(
        matrix_path,
        data=np.asarray(matrix.data, dtype=np.float64),
        indices=np.asarray(matrix.indices, dtype=np.int64),
        indptr=np.asarray(matrix.indptr, dtype=np.int64),
        shape=np.asarray(matrix.shape, dtype=np.int64),
    )
    np.save(rhs_path, bound.rhs_values, allow_pickle=False)
    return HypreNativeBackendFactory(
        matrix_path=matrix_path,
        rhs_path=rhs_path,
        executable=executable,
        receipt_path=receipt,
        trusted_spd=True,
    )


def _action(configuration: dict, setup_operation: str) -> dict:
    return {
        "schema_version": "autopcg-workload-action-v1",
        "kind": "execute",
        "rhs_selector": "pending_in_order",
        "decision_scope": {"mode": "count", "rhs_count": 2},
        "solver": {
            "backend": "hypre_native_session",
            "configuration": configuration,
        },
        "lifecycle": {
            "setup_operation": setup_operation,
            "rhs_per_setup": 2,
            "native_rhs_block_size": 1,
            "initial_guess": (
                "zero" if setup_operation == "build" else "previous_verified"
            ),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executable", type=Path, required=True)
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--recycle-dimension", type=int, default=8)
    args = parser.parse_args(argv)
    if args.recycle_dimension < 1:
        raise ValueError("--recycle-dimension must be positive")

    n = 64
    off_diagonal = -np.ones(n - 1)
    first_matrix = sp.diags(
        (off_diagonal, 4.0 * np.ones(n), off_diagonal),
        (-1, 0, 1),
        format="csr",
    )
    second_matrix = sp.diags(
        (
            0.99 * off_diagonal,
            4.05 * np.ones(n),
            0.99 * off_diagonal,
        ),
        (-1, 0, 1),
        format="csr",
    )
    grid = np.linspace(0.1, 2.4, n)
    first = _bound_workload(
        "q-lifecycle-smoke-0",
        first_matrix,
        np.column_stack((np.sin(grid), np.cos(grid))),
    )
    second = _bound_workload(
        "q-lifecycle-smoke-1",
        second_matrix,
        np.column_stack((np.sin(grid + 0.02), np.cos(grid + 0.03))),
    )
    configuration = normalize_configuration(
        {
            "solver": {"method": "gmres", "max_iter": 200, "krylov_dim": 20},
            "preconditioner": {"family": "fsai", "fsai": {}},
        },
        trusted_spd=True,
    )

    with tempfile.TemporaryDirectory(prefix="atsolver-q-smoke-") as raw_root:
        root = Path(raw_root)
        first_factory = _factory(
            root,
            "q0",
            first,
            executable=args.executable,
            receipt=args.receipt,
        )
        second_factory = _factory(
            root,
            "q1",
            second,
            executable=args.executable,
            receipt=args.receipt,
        )
        session = WorkloadSession(
            first.descriptor,
            [first_factory],
            enable_q_cross_matrix_reuse=True,
        )
        try:
            session.submit_action(_action(configuration, "build"))
            first_result = session.result()
            if not first_result["trusted_execution_satisfied"]:
                raise RuntimeError("first Q position was not verifier accepted")
            transition = session.advance_q_position(
                second.descriptor,
                [second_factory],
                target_sequence_position=1,
                recycle_dimension=args.recycle_dimension,
            )
            session.submit_action(_action(configuration, "reuse"))
            second_result = session.result()
            if (
                transition["setup_reused"] is not True
                or not second_result["trusted_execution_satisfied"]
                or second_result["accepted_rhs_count"] != 2
                or second_result["setup_build_count"] != 0
            ):
                raise RuntimeError("Q lifecycle smoke did not preserve its contract")
            diagnostics = []
            for receipt in session.private_receipts:
                if receipt.get("event_kind") != "native_block_completed":
                    continue
                for row in receipt["payload"]["block_result"]["rhs_results"]:
                    detail = dict(row["diagnostics"])
                    if detail.get("cross_matrix_setup_reused") is True:
                        diagnostics.append(detail)
            if len(diagnostics) != 2:
                raise RuntimeError("Q lifecycle smoke lacks two reused RHS receipts")
            for detail in diagnostics:
                used = detail["krylov_recycle_dimension_used"]
                before = detail["krylov_recycle_residual_before"]
                after = detail["krylov_recycle_residual_after"]
                if (
                    detail["krylov_recycle_dimension_requested"]
                    != args.recycle_dimension
                    or not 1 <= used <= args.recycle_dimension
                    or after > before * (1.0 + 1.0e-10) + 1.0e-14
                ):
                    raise RuntimeError("Krylov recycling receipt failed its invariants")
            print(
                json.dumps(
                    {
                        "schema_version": "atsolver-native-q-lifecycle-smoke-v1",
                        "accepted_rhs_per_position": 2,
                        "cross_matrix_setup_reused": True,
                        "setup_build_count_after_advance": 0,
                        "krylov_recycle_dimension_requested": (
                            args.recycle_dimension
                        ),
                        "krylov_recycle_dimensions_used": [
                            row["krylov_recycle_dimension_used"]
                            for row in diagnostics
                        ],
                        "per_rhs_arnoldi_provenance": True,
                        "residual_monotonicity_verified": True,
                    },
                    sort_keys=True,
                )
            )
        finally:
            session.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

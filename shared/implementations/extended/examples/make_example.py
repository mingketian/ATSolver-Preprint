#!/usr/bin/env python3
"""Write a small example problem and one run spec per driver.

Run this once, then hand any generated spec to scripts/run_trusted_workload.py.
The point is to show the exact shape of a spec; replace the matrix, the RHS, and
the ``action`` block with your own.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import scipy.io
import scipy.sparse as sp

SPEC_SCHEMA = "autopcg-trusted-workload-run-spec-v1"


def build_matrix(n: int) -> sp.csr_matrix:
    """A nonsymmetric 2D convection-diffusion operator on an n x n grid."""

    side = int(round(n**0.5))
    grid = sp.diags([1.0, -2.0, 1.0], [-1, 0, 1], shape=(side, side))
    drift = sp.diags([0.35, -0.35], [-1, 1], shape=(side, side))
    eye = sp.identity(side)
    a = sp.kron(grid + drift, eye) + sp.kron(eye, grid)
    return sp.csr_matrix(-a, dtype=np.float64)


def hypre_action() -> dict:
    return {
        "schema_version": "autopcg-workload-action-v1",
        "kind": "execute",
        "decision_scope": {"mode": "count", "rhs_count": 1},
        "rhs_selector": "pending_in_order",
        "lifecycle": {
            "setup_operation": "build",
            "rhs_per_setup": 1,
            "native_rhs_block_size": 1,
            "initial_guess": "zero",
        },
        "solver": {
            "backend": "hypre_native_session",
            "configuration": {
                "solver": {"method": "gmres", "krylov_dim": 30, "max_iter": 500},
                "preconditioner": {
                    "family": "amg",
                    "amg": {
                        "coarsen_type": "hmis",
                        "interp_type": "extended+i",
                        "restriction_type": "p_transpose",
                        "strong_threshold": 0.25,
                        "trunc_factor": 0.0,
                        "p_max": 4,
                        "agg_levels": 0,
                        "relax_down": "forward-hl1gs",
                        "relax_up": "backward-hl1gs",
                        "relax_coarse": "lu_inv",
                        "num_sweeps": 1,
                        "max_levels": 25,
                    },
                },
            },
        },
    }


def superlu_action(backend: str) -> dict:
    configuration = {
        "column_ordering": "colamd",
        "equilibration": True,
        "symmetric_mode": False,
        "diagonal_pivot_threshold": 1.0,
    }
    if backend == "superlu_mt_session":
        # SuperLU_MT exposes three fields serial SuperLU does not.
        configuration |= {"threads": 1, "panel_size": 8, "relax": 4}
    return {
        "schema_version": "autopcg-workload-action-v1",
        "kind": "execute",
        "decision_scope": {"mode": "count", "rhs_count": 1},
        "rhs_selector": "pending_in_order",
        "lifecycle": {
            "setup_operation": "build",
            "rhs_per_setup": 1,
            "native_rhs_block_size": 1,
            "initial_guess": "not_applicable",
        },
        "solver": {"backend": backend, "configuration": configuration},
    }


def spec(
    *,
    backend: str,
    matrix: Path,
    rhs: Path,
    executable: Path,
    receipt: Path,
    memory_limit_bytes: int,
    action_timeout_sec: float,
    workload_timeout_sec: float,
) -> dict:
    backend_entry: dict = {
        "kind": backend,
        "executable": str(executable),
        "build_receipt": str(receipt),
    }
    if backend != "hypre_native_session":
        backend_entry["temporary_root"] = None
        action = superlu_action(backend)
    else:
        action = hypre_action()
    return {
        "schema_version": SPEC_SCHEMA,
        "workload": {
            "workload_id": f"example-{backend}",
            "matrix_path": str(matrix),
            "rhs_path": str(rhs),
            "structure_authority": {
                "schema_version": "example-structure-authority-v1",
                "source": "examples/make_example.py",
            },
            "trusted_legal_class": "assembled_nonsymmetric",
            "trusted_spd_certified": False,
            "symmetry_gate": 1.0e-10,
            "rhs_near_zero_threshold": 1.0e-300,
            "arrival": {
                "mode": "batch",
                "initially_available_rhs": 1,
                "expose_total_rhs": True,
            },
            "policy_mode": "one_shot",
            "coverage": {"mode": "all_required"},
            "budget": {
                "proposal_limit": 1,
                "action_limit": 1,
                "rhs_attempt_limit": 1,
                "setup_build_limit": 1,
                "native_call_limit": 1,
                "memory_limit_bytes": memory_limit_bytes,
                # This CLI requires an explicit positive workload timeout; both
                # limits are wall clock around trusted solver execution.
                "action_timeout_sec": action_timeout_sec,
                "workload_timeout_sec": workload_timeout_sec,
                "deadline_scope": "numerical_worker",
            },
            "target": {"rtol": 1.0e-8, "atol": 1.0e-12},
            "execution_contract": {
                "schema_version": "example-execution-contract-v1",
                "note": "example run; not paper evidence",
            },
        },
        "backends": [backend_entry],
        # A batch workload already knows its total RHS count, so there is no
        # end_of_stream step; that step belongs to a streaming arrival mode.
        "steps": [{"kind": "agent_action", "action": action}],
    }


def main() -> int:
    here = Path(__file__).resolve().parent
    root = here.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=here / "generated")
    parser.add_argument("--size", type=int, default=4096)
    parser.add_argument(
        "--memory-limit-bytes", type=int, default=4 * 1024**3
    )
    parser.add_argument("--action-timeout-sec", type=float, default=600.0)
    parser.add_argument("--workload-timeout-sec", type=float, default=900.0)
    args = parser.parse_args()

    args.out.mkdir(parents=True, mode=0o700, exist_ok=True)
    matrix = build_matrix(args.size)
    matrix_path = args.out / "operator.mtx"
    scipy.io.mmwrite(matrix_path, matrix, symmetry="general")
    rhs = matrix @ np.ones(matrix.shape[0], dtype=np.float64)
    rhs_path = args.out / "rhs.npy"
    np.save(rhs_path, rhs, allow_pickle=False)

    binaries = {
        "hypre_native_session": (
            root / ".hypre-native-deps/install/autopcg/bin/autopcg-hypre-native-solver"
        ),
        "superlu_mt_session": (
            root / ".native-deps/install/autopcg/bin/autopcg-superlu-mt-session"
        ),
        "superlu_serial_session": (
            root / ".native-deps/install/autopcg/bin/autopcg-superlu-serial-session"
        ),
    }
    for backend, executable in binaries.items():
        payload = spec(
            backend=backend,
            matrix=matrix_path,
            rhs=rhs_path,
            executable=executable,
            receipt=executable.with_suffix(executable.suffix + ".receipt.json"),
            memory_limit_bytes=args.memory_limit_bytes,
            action_timeout_sec=args.action_timeout_sec,
            workload_timeout_sec=args.workload_timeout_sec,
        )
        path = args.out / f"{backend}.spec.json"
        path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        print(f"wrote {path}")

    print(f"\nmatrix  {matrix_path}  n={matrix.shape[0]} nnz={matrix.nnz}")
    print(f"rhs     {rhs_path}  (A @ ones, so the exact solution is all ones)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

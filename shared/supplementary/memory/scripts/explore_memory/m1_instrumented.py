#!/usr/bin/env python3
"""Instrumented restart > 100 trace (no API): requested tool value -> serialized action -> wrapper -> native solver value.

1. requested:  a provider tool call `submit_native_hypre_gmres_amg` with solver_krylov_dim = K (default AMG of the
               GMRES(200) reference, max_iter 1000)
2. serialized: the student's project_formal_tool_call + parse_formal_proposal (the search path's strict parser)
3. wrapper:    normalize_configuration (what HypreNativeBackendFactory.validate_configuration calls) and the native
               argument vector from hypre_native_backend._command (the session backend frames the same vector)
4. native:     the pinned HYPRE executable's setter receipts (field, HYPRE symbol, value, readback) from one real
               solve through run_hypre_native on the given operator and RHS, plus iterations vs max_iter
Usage: m1_instrumented.py --matrix A.mtx --rhs b.txt --krylov 150 --output out.json
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from agentic_solver.formal_protocol.manifest import formal_proposal_sha256  # noqa: E402
from agentic_solver.formal_protocol.proposer import parse_formal_proposal, project_formal_tool_call  # noqa: E402
from agentic_linear_solver import hypre_native_backend as H  # noqa: E402
from agentic_linear_solver.hypre_native_session_backend import _encode_build_arguments  # noqa: E402

EXE = ROOT / ".hypre-native-deps/install/autopcg/bin/autopcg-hypre-native-solver"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--matrix", type=Path, required=True)
    ap.add_argument("--rhs", type=Path, required=True)
    ap.add_argument("--krylov", type=int, required=True)
    ap.add_argument("--max-iter", type=int, default=1000)
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    ref = json.loads((ROOT / "experiments/explore_memory/reference_configurations.json").read_text())
    amg = ref["reference_configurations"]["ref_gmres200_amg"]["preconditioner"]["amg"]
    tool_input = {"solver_krylov_dim": a.krylov, "solver_max_iter": a.max_iter, "initial_guess": "zero",
                  "setup_operation": "build", "rhs_per_setup": 1, "native_rhs_block_size": 1,
                  **{f"amg_{k}": v for k, v in amg.items()}}
    canonical = project_formal_tool_call("submit_native_hypre_gmres_amg", tool_input)
    parsed = parse_formal_proposal(json.dumps(canonical))
    assert parsed.status == "parsed", parsed.error_message
    proposal = parsed.proposal
    configuration = proposal.action.configuration
    normalized = H.normalize_configuration(configuration, trusted_spd=False)
    with tempfile.TemporaryDirectory(dir=str(ROOT / "experiments/explore_memory")) as tmp:
        t = Path(tmp)
        argv = H._command(executable=EXE, native_input=t / "in", native_result=t / "res", native_solution=t / "sol",
                          native_phase=t / "phase", configuration=normalized, rhs_per_setup=1,
                          initial_guess_policy="zero", trusted_spd=False, rtol=1e-8, atol=0.0, rhs_norm_floor=1e-300)
        frame = _encode_build_arguments(argv)
        result = H.run_hypre_native(matrix_path=a.matrix, rhs_path=a.rhs, output_path=t / "result.json", executable=EXE,
                                    configuration=configuration, trusted_spd=False, rhs_per_setup=1, rtol=1e-8,
                                    timeout_sec=300.0)
    i = argv.index("--krylov-dim")
    receipts = [r for r in result["setter_receipts"] if r["field"] in ("solver.krylov_dim", "solver.max_iter")]
    rhs = result["rhs_results"][0]
    out = {
        "1_requested_tool_call": {"tool": "submit_native_hypre_gmres_amg", "solver_krylov_dim": a.krylov,
                                  "solver_max_iter": a.max_iter},
        "2_serialized_action": {"solver": configuration["solver"], "proposal_sha256": formal_proposal_sha256(proposal)},
        "3_wrapper": {"normalized_solver": normalized["solver"], "native_argv_krylov": argv[i:i + 2],
                      "native_argv_max_iter": argv[argv.index("--max-iter"):argv.index("--max-iter") + 2],
                      "session_frame_contains_krylov_arg": f"--krylov-dim\x00{a.krylov}".encode() in frame
                      or (b"--krylov-dim" in frame and str(a.krylov).encode() in frame)},
        "4_native_solver": {"setter_receipts": receipts, "iterations": rhs.get("iterations"),
                            "verified_converged": rhs.get("verified_converged"),
                            "true_relative_residual": rhs.get("true_relative_residual"),
                            "max_iter": normalized["solver"]["max_iter"],
                            "capped_by_max_iter": rhs.get("iterations") is not None and rhs["iterations"] >= normalized["solver"]["max_iter"],
                            "restart_cycles": None if rhs.get("iterations") is None else -(-rhs["iterations"] // a.krylov),
                            "setup_time_sec": result["setup_time_sec"], "solve_time_sec": result["solve_time_sec"],
                            "native_executable_sha256": result["native_executable_sha256"],
                            "matrix_input_sha256": result["matrix_input_sha256"], "rhs_input_sha256": result["rhs_input_sha256"]},
    }
    a.output.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

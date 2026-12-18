"""Generate reviewable protocol drafts from the active implementation without claiming they are frozen."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

from agentic_solver.benchmark.cases import list_suite
from agentic_solver.formal_protocol.registry import REQUIRED_GATE_DESCRIPTIONS, default_formal_arms
from agentic_solver.workflows.grammar import (
    ALLOWED_BACKENDS,
    ALLOWED_COMBINATIONS,
    ALLOWED_OPTIONS,
    ALLOWED_PRECONDITIONERS,
    ALLOWED_SOLVERS,
)


def _write(path: Path, payload: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _sha(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _git_commit(repo_root: Path) -> str:
    result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo_root, text=True, capture_output=True, check=True)
    return result.stdout.strip()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--model-id", default="MiniMax-M2.1")
    parser.add_argument("--seeds", default="0,1,2")
    args = parser.parse_args(argv)
    root = args.repo_root.resolve()
    out = root / "configs" / "formal_protocol"
    seeds = [int(item) for item in args.seeds.split(",") if item.strip()]
    cases = list_suite("v2_unique")
    population_rows = []
    for case in cases:
        spec = case.model_dump(mode="json")
        metadata = case.params.get("metadata") if isinstance(case.params.get("metadata"), dict) else {}
        population_rows.append(
            {
                "workload_id": case.case_id,
                "family_id": metadata.get("family") or case.generator,
                "source_kind": "generated" if case.generator != "matrix_market" else "matrix_market",
                "benchmark_spec_sha256": _sha(spec),
                "matrix_sha256": None,
                "rhs_generator_sha256": None,
                "split": None,
                "license_id": None,
                "freeze_blocker": "materialize fingerprint, provenance/license, and disjoint split assignment",
            }
        )
    _write(
        out / "population_manifest.json",
        {
            "status": "draft",
            "source_suite": "v2_unique",
            "case_count": len(population_rows),
            "rows": population_rows,
            "required_before_freeze": ["matrix/RHS fingerprints", "licenses", "provenance", "development/corpus/evaluation split audit"],
        },
    )
    _write(
        out / "contract_grid.json",
        {
            "status": "draft",
            "contracts": [
                {"regime": "S", "system_count": 1, "rhs_counts": [1]},
                {"regime": "M", "system_count": 1, "rhs_counts": [2, 4, 8, 16]},
                {"regime": "Q", "system_counts": [4, 8, 16], "rhs_counts": [1, 4]},
            ],
            "shared": {
                "target_tolerances": [1e-6, 1e-8],
                "coverage_thresholds": [1.0],
                "proposal_budgets": [1, 2, 4],
                "trusted_execution_budgets": [1, 2, 4],
                "peak_memory_bytes": [268435456, 1073741824],
                "per_action_timeout_sec": [5.0, 30.0],
            },
            "freeze_blocker": "power/runtime pilot and teacher approval of the exact grid",
        },
    )
    _write(
        out / "action_registry.json",
        {
            "status": "draft",
            "backends": sorted(ALLOWED_BACKENDS),
            "solvers": sorted(ALLOWED_SOLVERS),
            "preconditioners": sorted(ALLOWED_PRECONDITIONERS),
            "combinations": [list(item) for item in sorted(ALLOWED_COMBINATIONS)],
            "option_keys": sorted(ALLOWED_OPTIONS),
            "action_identity": "canonical typed SolverPolicy action; tolerance_hint and rationale excluded",
            "freeze_blocker": "export backend translations and pass parser-registry-executor sentinel matrix",
        },
    )
    _write(
        out / "verifier_protocol.json",
        {
            "status": "draft",
            "residual": "||A*x-b||_2/max(||b||_2,1e-15)",
            "acceptance_threshold": "true_relative_residual <= frozen_target_tolerance",
            "tolerance_multiplier": 1.0,
            "epsilon_b": 1e-15,
            "original_system_validation": True,
            "finite_solution_required": True,
            "method_assumptions_required": True,
            "memory_and_timeout_enforced": True,
            "freeze_blocker": "approve epsilon and tolerance multiplier; freeze failure taxonomy, worker/RSS semantics, replay, and projections",
        },
    )
    arms = default_formal_arms(model_id=args.model_id, seeds=seeds, horizon=4)
    _write(
        out / "arm_assignments.json",
        {
            "status": "draft",
            "code_commit": _git_commit(root),
            "model_id": args.model_id,
            "arms": [arm.model_dump(mode="json") for arm in arms],
            "arm_count": len(arms),
            "freeze_blocker": "bind workloads to arms and freeze provider endpoint/settings/horizons/stopping",
        },
    )
    _write(
        out / "lifecycle_protocol.json",
        {
            "status": "draft",
            "regime_M": ["rebuild_every_rhs", "library_default_reuse", "validated_setup_reuse", "lifecycle_aware"],
            "regime_Q": ["cold_static", "warm_start", "policy_carryover", "carryover_prespecified_rebuild"],
            "cross_matrix_preconditioner_reuse": "extension_only_not_claimed",
            "krylov_recycling": "extension_only_not_claimed",
            "freeze_blocker": "backend-version-specific validity/invalidation tests and worker-lifetime audit",
        },
    )
    _write(
        out / "analysis_plan.json",
        {
            "status": "draft",
            "primary_estimands": [
                "coverage_at_budget",
                "end_to_end_time_to_verified_solution",
                "selected_policy_deployment_time",
                "trusted_search_execution_time",
                "peak_rss_fraction_of_budget",
            ],
            "secondary_estimands": ["proposal_tokens", "provider_cost_usd", "attempts", "setup_amortization", "oracle_regret"],
            "paired_design": True,
            "planned_inference": ["paired bootstrap confidence intervals", "sign test", "Wilcoxon where assumptions permit"],
            "multiplicity": "Holm correction within each RQ family",
            "freeze_blocker": "prespecify exact resampling unit, failure penalties, missing/provider rules, ties, and power sensitivity",
        },
    )
    _write(
        out / "TODOFACT_GATE_REGISTRY.json",
        {"status": "draft", "gates": REQUIRED_GATE_DESCRIPTIONS},
    )
    print(json.dumps({"output_dir": str(out), "population_count": len(cases), "arm_count": len(arms)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

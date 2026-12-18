"""Export implementation-bound protocol candidates without falsely freezing them."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

from agentic_solver.formal_protocol.action_audit import audit_action_registry
from agentic_solver.formal_protocol.campaign_plan import load_campaign_plan
from agentic_solver.formal_protocol.capabilities import public_action_capabilities
from agentic_solver.formal_protocol.manifest import canonical_sha256
from agentic_solver.formal_protocol.protocol_artifacts import (
    build_plan_action_registry,
    build_plan_arm_assignments,
    build_trusted_runtime_protocol,
)
from agentic_solver.formal_protocol.schemas import WorkloadContract
from agentic_solver.workflows.grammar import (
    ALLOWED_BACKENDS,
    ALLOWED_COMBINATIONS,
    ALLOWED_OPTIONS,
    ALLOWED_PRECONDITIONERS,
    ALLOWED_SOLVERS,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--plan",
        type=Path,
        help=(
            "Draft campaign plan whose exact native action authority, active arms, "
            "matched budgets, provider protocol, and trusted runtime are projected"
        ),
    )
    args = parser.parse_args(argv)
    root = args.repo_root.resolve()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    plan = (
        load_campaign_plan(args.plan.resolve(), require_frozen=False)
        if args.plan is not None
        else None
    )
    if plan is not None:
        action_registry = build_plan_action_registry(plan)
        trusted_runtime = build_trusted_runtime_protocol(plan)
        arm_assignments = build_plan_arm_assignments(
            plan,
            action_authority_sha256=action_registry["action_authority_sha256"],
            trusted_runtime_sha256=trusted_runtime["trusted_runtime_sha256"],
        )
        _write(
            out / "action_registry.candidate.json",
            _candidate(
                action_registry,
                blockers=["review and approve this plan-bound native action authority"],
            ),
        )
        _write(
            out / "arm_assignments.candidate.json",
            _candidate(
                arm_assignments,
                blockers=["review exact arms, roles, matched groups, and per-arm budgets"],
            ),
        )
        action_status = "plan_bound_native_contracts_projected"
    else:
        audit = audit_action_registry()
        capability_contract = WorkloadContract(
            contract_id="action-registry-capability-snapshot",
            regime="M",
            system_count=1,
            rhs_count=8,
            target_tolerance=1e-8,
            coverage_threshold=1.0,
            admissible_solvers=sorted(ALLOWED_SOLVERS),
            admissible_preconditioners=sorted(ALLOWED_PRECONDITIONERS),
            available_backends=sorted(ALLOWED_BACKENDS),
            proposal_budget=4,
            trusted_execution_budget=4,
            allow_direct=True,
        )
        _write(out / "action_registry.sentinel_audit.json", audit)
        _write(
            out / "action_registry.candidate.json",
            _candidate(
                {
                    "backends": sorted(ALLOWED_BACKENDS),
                    "solvers": sorted(ALLOWED_SOLVERS),
                    "preconditioners": sorted(ALLOWED_PRECONDITIONERS),
                    "combinations": [list(item) for item in sorted(ALLOWED_COMBINATIONS)],
                    "option_keys": sorted(ALLOWED_OPTIONS),
                    "action_capabilities_snapshot": public_action_capabilities(capability_contract),
                    "action_identity": "typed FormalActionProposal plus lifecycle; tolerance_hint excluded from behavior hash",
                    "translation": "SolverActionSpec -> WorkflowSpec -> ScipyPyAMGBackend",
                    "sentinel_audit_sha256": canonical_sha256(audit),
                    "sentinel_passed": audit["status"] == "pass",
                    "sentinel_combination_count": audit["combination_count"],
                    "sentinel_parameter_variant_count": audit["parameter_variant_count"],
                    "minres_translation": "internal rtol=0.01*frozen tolerance; acceptance remains exact original-system rho<=tau",
                },
                blockers=["teacher approval of final action bounds and option ranges"],
            ),
        )
        action_status = str(audit["status"])
    _write(
        out / "verifier_protocol.candidate.json",
        _candidate(
            {
                "residual": "||A*x-b||_2/max(||b||_2,epsilon_b)",
                "epsilon_b": 1e-15,
                "acceptance": "rho <= frozen target_tolerance",
                "tolerance_multiplier": 1.0,
                "original_system_validation": True,
                "finite_solution_required": True,
                "method_assumptions_required": True,
                "timeout": (
                    "fresh Trusted Workload Worker timeout plus independent campaign-controller "
                    "timeout"
                ),
                "memory": (
                    "maximum measured peak RSS across the outer controller worker and all "
                    "Trusted Workload Workers is authoritative; object-footprint estimate is diagnostic only"
                ),
                "provider_failure": (
                    "charged proposal with parse_status=not_received; distinct from malformed JSON; "
                    "never rescued by hidden deterministic policy"
                ),
                "execution_failure_taxonomy": [
                    "dependency_missing",
                    "invalid_workflow",
                    "preconditioner_setup_failure",
                    "solver_exception",
                    "timeout",
                    "memory_limit_exceeded",
                    "memory_measurement_unavailable",
                    "assumption_mismatch",
                    "non_finite_solution",
                    "missing_solution",
                    "true_residual_rejection",
                    "breakdown",
                    "stagnation",
                    "native_action_crash",
                    "action_worker_exit_nonzero",
                    "action_worker_exception",
                    "action_worker_cleanup_timeout",
                    "unknown_failure",
                ],
                "proposal_failure_taxonomy": [
                    "provider_failed",
                    "malformed",
                    "illegal",
                    "duplicate",
                    "unaffordable",
                    "execution_budget_exhausted",
                ],
                "public_private_projection": "public feedback exposes bounded numerical labels and costs; identities, raw exceptions, paths, and private matrices remain private",
                "replay": "every accepted action and campaign is hash-bound to the protocol and private replay certificate",
            },
            blockers=["teacher approval of epsilon_b and final failure taxonomy"],
        ),
    )
    lifecycle_payload = (
        {
            "plan_id": plan.plan_id,
            "action_authority_sha256": action_registry["action_authority_sha256"],
            "regime_lifecycle_contracts": action_registry["regime_lifecycle_contracts"],
            "trusted_runtime": trusted_runtime,
        }
        if plan is not None
        else {
                "regime_S": "one system, one RHS, one shared proposal/execution controller",
                "regime_M": ["rebuild_every_rhs", "library_default_reuse", "validated_setup_reuse", "lifecycle_aware"],
                "regime_Q": ["cold_static", "verified_warm_start", "policy_carryover", "carryover_prespecified_rebuild"],
                "rq3_action_budget": (
                    "prespecified lifecycle controls receive one proposal/action; budget-matched "
                    "joint independent and structured arms receive the frozen N-slot horizon"
                ),
                "same_matrix_reuse": "CSR fingerprint equality checked before validated reuse",
                "worker_isolation": (
                    "fresh spawn process per workload-arm plus one fresh child per legal numerical action; "
                    "native action failure consumes one trusted slot without destroying controller history; "
                    "outer/action peak RSS, action wall time, exit code, timeout, and retained outer RSS audited"
                ),
                "cross_matrix_setup_reuse": "not implemented; no claim",
                "krylov_recycling": "not implemented; no claim",
            }
    )
    _write(
        out / "lifecycle_protocol.candidate.json",
        _candidate(
            lifecycle_payload,
            blockers=[
                "review the plan-bound trusted runtime and lifecycle authority"
                if plan is not None
                else "freeze exact Q sequence families and rebuild schedule after pilot"
            ],
        ),
    )
    _write(
        out / "analysis_plan.candidate.json",
        _candidate(
            {
                "primary_estimands": [
                    "RQ1 Success@B_prop paired risk difference",
                    "RQ1 complete Success@k curve for k=1,...,B_prop",
                    "restricted mean trusted work to first acceptance",
                    "RQ2 child trusted-acceptance paired risk difference",
                    "RQ3-M complete-batch satisfaction paired risk difference",
                    "RQ3-M paired log selected-deployment-cost ratio on jointly satisfying workloads",
                ],
                "secondary_estimands": [
                    "state-only and scalar-feedback Success@k controls",
                    "full_search_lifecycle_wall_time",
                    "proposal_count",
                    "trusted_execution_count",
                    "provider_latency",
                    "tokens",
                    "provider_cost",
                    "setup_amortization",
                    "setup class by RHS count K",
                    "empirical setup-versus-solve break-even region",
                    "retained_rss",
                ],
                "provider_accounting": (
                    "solver success, clean-provider success, malformed JSON, provider not-received, "
                    "and non-provider controls reported separately"
                ),
                "inferential_unit": "workload",
                "repetition_role": (
                    "registered stochastic repetitions are nested within workloads and are not "
                    "treated as independent workloads"
                ),
                "restricted_work_horizon_sec": 180.0,
                "first_acceptance_censoring_rule": (
                    "unsuccessful trajectories are right-censored at the common frozen trusted-work "
                    "horizon; this is not a deployment-cost penalty"
                ),
                "bootstrap_samples": 10000,
                "analysis_seed": 20260810,
                "deployment_timing_source": (
                    "online verifier-accepted incumbent measured during the registered search"
                ),
                "tie_rule": "zero paired differences are excluded from the sign-test denominator and retained in effect summaries",
                "primary_contrasts": [
                    "RQ1 structured sequential minus independent Best-of-N",
                    "RQ2 structured feedback minus scalar feedback",
                    "RQ3-M ATSolver minus frozen expert break-even rule",
                ],
                "multiplicity_family": (
                    "Holm adjustment applies only within each prespecified secondary RQ family; "
                    "the three primary contrasts are reported separately"
                ),
                "inference": [
                    "paired risk difference for binary endpoints",
                    "three-level hierarchical bootstrap: provenance group -> workload -> repetition",
                    "restricted mean trusted work to first acceptance over the common horizon",
                    "paired log cost ratio on jointly satisfying workloads with unconditional satisfaction beside it",
                    "two-sided workload-level sign test and Wilcoxon where defined",
                ],
                "timing_warning_threshold_sec": 1e-4,
                "missingness": (
                    "no post-hoc exclusion; first-acceptance failures are right-censored at the "
                    "common horizon; positive deployment costs are compared only for jointly "
                    "satisfying workloads while unconditional satisfaction is always reported; "
                    "outer-worker timeout/crash is infrastructure missingness and remains an intent-to-treat "
                    "coverage failure; unavailable component costs remain null"
                ),
                "f2_eligibility": (
                    "all F2 workloads and one shared parent action are frozen before evaluation; "
                    "child-arm estimands are conditional on observed parent failure; parent-success "
                    "workloads remain reported as ineligible and are never replaced"
                ),
            },
            blockers=[
                "review the common restricted-work horizon and three-level bootstrap"
            ],
        ),
    )
    _write(
        out / "implementation_candidate_index.json",
        {
            "status": "ready_for_review",
            "code_commit": _git(root),
            "artifacts": sorted(path.name for path in out.glob("*.candidate.json")),
            "plan_id": plan.plan_id if plan is not None else None,
            "action_registry_status": action_status,
            "warning": "ready_for_review is not frozen and is not permission to run the paper experiment",
        },
    )
    print(
        json.dumps(
            {"output_dir": str(out), "action_registry": action_status},
            sort_keys=True,
        )
    )
    return 0 if plan is not None or action_status == "pass" else 2


def _candidate(payload: dict, *, blockers: list[str]) -> dict:
    result = {"status": "ready_for_review", **payload, "freeze_blockers": blockers}
    result["candidate_sha256"] = canonical_sha256(result)
    return result


def _write(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _git(root: Path) -> str:
    result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, text=True, capture_output=True, check=False)
    return result.stdout.strip() if result.returncode == 0 else "unavailable"


if __name__ == "__main__":
    raise SystemExit(main())

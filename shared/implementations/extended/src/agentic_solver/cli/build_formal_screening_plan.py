"""Build the separate mathematical-screening formal plan candidate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from agentic_solver.benchmark.cases import list_suite
from agentic_solver.formal_protocol.campaign_plan import bind_campaign_plan
from agentic_solver.formal_protocol.manifest import canonical_sha256
from agentic_solver.formal_protocol.population import (
    build_mathematical_screening_population_candidate,
)
from agentic_solver.formal_protocol.schemas import (
    FormalActionProposal,
    FormalCampaignPlan,
    FormalLifecycleIntent,
    FormalNoPreconditionerAction,
    FormalWorkload,
    FormalWorkloadPlan,
    WorkloadContract,
)


def build_screening_plan(base_plan: FormalCampaignPlan) -> FormalCampaignPlan:
    workloads = []
    for spec in list_suite("formal_mathematical_screening"):
        allow_direct = spec.generator not in {
            "inconsistent_zero_row",
            "compatible_singular_laplacian",
            "compatible_singular_zero_rhs",
        }
        contract = WorkloadContract(
            contract_id=f"screening::{spec.case_id}",
            regime="S",
            system_count=1,
            rhs_count=1,
            target_tolerance=1e-8,
            coverage_threshold=1.0,
            coverage_weights=[1.0],
            admissible_solvers=[
                "cg",
                "minres",
                "gmres",
                "fgmres",
                "lgmres",
                "bicgstab",
                "direct",
            ],
            admissible_preconditioners=["none", "jacobi", "ilu", "ilu_k", "pyamg_sa"],
            available_backends=["scipy", "scipy_pyamg"],
            peak_memory_bytes=536_870_912,
            per_action_timeout_sec=20.0,
            workload_deadline_sec=120.0,
            proposal_budget=4,
            trusted_execution_budget=4,
            allow_direct=allow_direct,
            deployment_repetitions=1,
        )
        fixed_action = FormalActionProposal(
            kind="action",
            action=FormalNoPreconditionerAction(
                solver="gmres",
                preconditioner="none",
                backend="scipy",
                restart=40,
                maxiter=1000,
            ),
            lifecycle=FormalLifecycleIntent(initial_guess="zero", setup_operation="build"),
        )
        workloads.append(
            FormalWorkloadPlan(
                workload=FormalWorkload(
                    workload_id=spec.case_id,
                    contract=contract,
                    case_specs=[spec],
                    rhs_seeds=[0],
                    provenance_sha256s=[canonical_sha256(spec.model_dump(mode="json"))],
                ),
                research_questions=["RQ1"],
                fixed_action=fixed_action,
            )
        )
    return bind_campaign_plan(
        FormalCampaignPlan(
            plan_id="formal-mathematical-screening-candidate",
            status="draft",
            purpose="formal_evaluation",
            protocol_sha256=base_plan.protocol_sha256,
            provider=base_plan.provider,
            workloads=workloads,
            horizon=4,
            seeds=list(base_plan.seeds),
            worker_timeout_sec=base_plan.worker_timeout_sec,
            failure_penalty_sec=base_plan.failure_penalty_sec,
            bootstrap_samples=base_plan.bootstrap_samples,
            analysis_seed=base_plan.analysis_seed,
            retiming_repeats=None,
            analysis_revision="mathematical-screening-analysis-v1",
            evaluation_panel={
                "panel_id": "mathematical_screening",
                "evidence_tier": "secondary_compatibility",
                "claim_eligibility": "secondary_only_never_confirmatory",
                "appendix_only": True,
                "main_protocol_modified": False,
                "selection_timing": (
                    "before every compatibility provider or solver execution"
                ),
                "result_pooling_rule": "never_pool_compatibility_with_primary",
                "separate_estimand": True,
                "expected_inconsistent_count": 4,
                "expected_compatible_singular_count": 5,
                "reporting_rule": (
                    "report correct fail-closed, false rejection, and numerical success separately"
                ),
            },
        )
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--population-output", type=Path)
    args = parser.parse_args(argv)
    base = FormalCampaignPlan.model_validate(
        json.loads(args.base_plan.read_text(encoding="utf-8"))
    )
    plan = build_screening_plan(base)
    population = build_mathematical_screening_population_candidate(repo_root=Path.cwd())
    if population["status"] != "ready_for_review":
        raise SystemExit(
            "screening population has unresolved blockers: "
            + "; ".join(population["freeze_blockers"])
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(plan.model_dump_json(indent=2) + "\n", encoding="utf-8")
    population_output = args.population_output or (
        args.output.parent / "formal_screening_population.candidate.json"
    )
    population_output.parent.mkdir(parents=True, exist_ok=True)
    population_output.write_text(
        json.dumps(population, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "population_output": str(population_output),
                "population_candidate_sha256": population["candidate_sha256"],
                "workload_count": len(plan.workloads),
                "plan_sha256": plan.plan_sha256,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

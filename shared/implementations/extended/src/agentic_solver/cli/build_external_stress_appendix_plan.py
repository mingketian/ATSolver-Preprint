"""Build a separate RQ3-M/Q external lifecycle stress appendix plan candidate."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from agentic_solver.benchmark.cases import (
    BenchmarkCaseSpec,
    list_external_lifecycle_stress_q_suite,
    list_formal_external_holdout_suite,
)
from agentic_solver.formal_protocol.campaign_plan import bind_campaign_plan
from agentic_solver.formal_protocol.arm_selection import (
    LEGACY_COMPATIBILITY_RQ3_M_ARMS,
    LEGACY_COMPATIBILITY_RQ3_Q_ARMS,
)
from agentic_solver.formal_protocol.population import build_external_stress_population_candidate
from agentic_solver.formal_protocol.schemas import (
    FormalActionProposal,
    FormalCampaignPlan,
    FormalLifecycleIntent,
    FormalProviderPlan,
    FormalWorkload,
    FormalWorkloadPlan,
    WorkloadContract,
)
from agentic_solver.schemas import SolverActionSpec


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--model-id", default="MiniMax-M2.7")
    parser.add_argument(
        "--provider-transport",
        choices=("openai_chat", "anthropic_messages"),
        default="anthropic_messages",
    )
    # Decoding temperature is a matched dimension: this tier is compared
    # against the primary plan, so it decodes at whatever the primary does.
    parser.add_argument("--temperature", type=float, default=0.01)
    parser.add_argument("--max-completion-tokens", type=int, default=8192)
    parser.add_argument("--provider-timeout-sec", type=float, default=90.0)
    parser.add_argument("--input-price-per-million-usd", type=float, required=True)
    parser.add_argument("--output-price-per-million-usd", type=float, required=True)
    parser.add_argument("--cache-read-price-per-million-usd", type=float, required=True)
    parser.add_argument("--cache-creation-price-per-million-usd", type=float, required=True)
    parser.add_argument("--pricing-source", required=True)
    parser.add_argument("--m-rhs-counts", default="2,4,8,16,32")
    parser.add_argument("--seeds", default="0,1,2")
    args = parser.parse_args(argv)

    external_specs = list_formal_external_holdout_suite(args.registry)
    sequence_specs = list_external_lifecycle_stress_q_suite()
    population = build_external_stress_population_candidate(
        external_specs=external_specs,
        sequence_specs=sequence_specs,
        repo_root=Path.cwd(),
    )
    if population["status"] != "ready_for_review":
        raise SystemExit("appendix population has unresolved blockers: " + "; ".join(population["freeze_blockers"]))

    rows = {str(row["workload_id"]): row for row in population["rows"]}
    specs = {
        workload_id: BenchmarkCaseSpec.model_validate(row["benchmark_spec"])
        for workload_id, row in rows.items()
    }
    rhs_counts = [int(value) for value in args.m_rhs_counts.split(",") if value.strip()]
    if rhs_counts != [2, 4, 8, 16, 32]:
        raise SystemExit("appendix M curve is prespecified as 2,4,8,16,32")
    workloads = _m_workloads(specs, rows, rhs_counts=rhs_counts)
    q_workloads = _q_workloads(specs, rows)
    workloads.extend(q_workloads)
    provider = FormalProviderPlan(
        provider="minimax",
        model_id=args.model_id,
        transport=args.provider_transport,
        temperature=args.temperature,
        max_completion_tokens=args.max_completion_tokens,
        timeout_sec=args.provider_timeout_sec,
        input_price_per_million_usd=args.input_price_per_million_usd,
        output_price_per_million_usd=args.output_price_per_million_usd,
        cache_read_price_per_million_usd=args.cache_read_price_per_million_usd,
        cache_creation_price_per_million_usd=args.cache_creation_price_per_million_usd,
        pricing_source=args.pricing_source,
    )
    plan = bind_campaign_plan(
        FormalCampaignPlan(
            plan_id="external-lifecycle-stress-appendix-v1-candidate",
            status="draft",
            purpose="formal_evaluation",
            protocol_sha256=args.protocol_sha256,
            provider=provider,
            workloads=workloads,
            horizon=4,
            seeds=[int(value) for value in args.seeds.split(",") if value.strip()],
            worker_timeout_sec=240.0,
            failure_penalty_sec=180.0,
            bootstrap_samples=10000,
            analysis_seed=20260811,
            retiming_repeats=None,
            analysis_revision="external-lifecycle-stress-analysis-v1",
            evaluation_panel={
                "panel_id": "external_stress_mq",
                "active_agent_arms": {
                    "RQ3_M": LEGACY_COMPATIBILITY_RQ3_M_ARMS,
                    "RQ3_Q": LEGACY_COMPATIBILITY_RQ3_Q_ARMS,
                },
                "evidence_tier": "secondary_compatibility",
                "claim_eligibility": "secondary_only_never_confirmatory",
                "appendix_only": True,
                "main_protocol_modified": False,
                "selection_timing": (
                    "before every compatibility provider or solver execution"
                ),
                "result_pooling_rule": "never_pool_compatibility_with_primary",
                "external_m_base_count": len(external_specs),
                "m_rhs_counts": rhs_counts,
                "q_sequence_family_count": len(q_workloads),
                "q_system_count": 6,
                "reporting_rule": "never pool appendix estimands into frozen main confirmatory estimands",
            },
        )
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    population_path = args.output_dir / "external_stress_population.candidate.json"
    population_path.write_text(json.dumps(population, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    plan_path = args.output_dir / "external_stress_campaign_plan.candidate.json"
    plan_path.write_text(plan.model_dump_json(indent=2) + "\n", encoding="utf-8")
    summary = {
        "status": "candidate_not_frozen",
        "main_protocol_modified": False,
        "population_path": str(population_path),
        "population_candidate_sha256": population["candidate_sha256"],
        "plan_path": str(plan_path),
        "plan_sha256": plan.plan_sha256,
        "external_m_base_count": len(external_specs),
        "m_workload_descriptor_count": len(external_specs) * len(rhs_counts),
        "q_sequence_family_count": len(q_workloads),
        "q_sequence_system_count": sum(item.workload.contract.system_count for item in q_workloads),
        "total_workload_descriptor_count": len(workloads),
        "registered_repetitions": len(plan.seeds),
        "next_gate": "bind appendix artifacts, review/freeze, preflight, then execute only after main campaign",
    }
    (args.output_dir / "external_stress_plan_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def _m_workloads(
    specs: dict[str, BenchmarkCaseSpec], rows: dict[str, dict], *, rhs_counts: list[int]
) -> list[FormalWorkloadPlan]:
    plans: list[FormalWorkloadPlan] = []
    external_ids = sorted(
        workload_id
        for workload_id, row in rows.items()
        if row["source_kind"] == "suite_sparse"
    )
    for workload_id in external_ids:
        row = rows[workload_id]
        for rhs_count in rhs_counts:
            plans.append(
                FormalWorkloadPlan(
                    workload=FormalWorkload(
                        workload_id=f"appendix-rq3m::rhs={rhs_count}::{workload_id}",
                        contract=_contract("M", system_count=1, rhs_count=rhs_count),
                        case_specs=[specs[workload_id]],
                        rhs_seeds=list(range(rhs_count)),
                        provenance_sha256s=[str(row["benchmark_spec_sha256"])],
                    ),
                    research_questions=["RQ3_M"],
                    fixed_action=_action(
                        solver="gmres",
                        preconditioner="ilu",
                        setup_operation="reuse_same_matrix",
                    ),
                )
            )
    return plans


def _q_workloads(specs: dict[str, BenchmarkCaseSpec], rows: dict[str, dict]) -> list[FormalWorkloadPlan]:
    groups: dict[str, list[tuple[BenchmarkCaseSpec, dict]]] = defaultdict(list)
    for workload_id, spec in specs.items():
        if not workload_id.startswith("appendix_q__"):
            continue
        metadata = spec.params.get("metadata", {})
        family = str(metadata.get("family"))
        groups[family].append((spec, rows[workload_id]))
    plans: list[FormalWorkloadPlan] = []
    for family, members in sorted(groups.items()):
        ordered = sorted(members, key=lambda pair: pair[0].case_id)
        if len(ordered) != 6:
            raise ValueError(f"appendix Q family {family!r} requires six systems, found {len(ordered)}")
        generators = {spec.generator for spec, _row in ordered}
        if len(generators) != 1:
            raise ValueError(f"appendix Q family {family!r} mixes generators")
        fixed = (
            _action(solver="gmres", preconditioner="none")
            if "saddle" in family
            else _action(solver="cg", preconditioner="jacobi")
        )
        plans.append(
            FormalWorkloadPlan(
                workload=FormalWorkload(
                    workload_id=f"appendix-rq3q::{family}",
                    contract=_contract("Q", system_count=6, rhs_count=1),
                    case_specs=[spec for spec, _row in ordered],
                    rhs_seeds=[0],
                    provenance_sha256s=[str(row["benchmark_spec_sha256"]) for _spec, row in ordered],
                ),
                research_questions=["RQ3_Q"],
                fixed_action=fixed,
                q_rebuild_rule="rebuild_each_system",
            )
        )
    if len(plans) != 4:
        raise ValueError(f"external stress appendix requires four Q families, found {len(plans)}")
    return plans


def _contract(regime: str, *, system_count: int, rhs_count: int) -> WorkloadContract:
    return WorkloadContract(
        contract_id=f"appendix-{regime.lower()}-{system_count}-{rhs_count}",
        regime=regime,
        system_count=system_count,
        rhs_count=rhs_count,
        target_tolerance=1e-8,
        coverage_threshold=1.0,
        admissible_solvers=["cg", "minres", "gmres", "fgmres", "lgmres", "bicgstab", "direct"],
        admissible_preconditioners=["none", "jacobi", "ilu", "ilu_k", "pyamg_sa"],
        available_backends=["scipy", "scipy_pyamg"],
        peak_memory_bytes=1_073_741_824,
        per_action_timeout_sec=30.0,
        workload_deadline_sec=180.0,
        proposal_budget=4,
        trusted_execution_budget=4,
        allow_direct=True,
    )


def _action(*, solver: str, preconditioner: str, setup_operation: str = "build") -> FormalActionProposal:
    return FormalActionProposal(
        kind="action",
        action=SolverActionSpec(
            solver=solver,
            preconditioner=preconditioner,
            backend="scipy",
            scaling="none",
            restart=40 if solver in {"gmres", "fgmres"} else None,
            maxiter=1000,
            preconditioner_options={},
        ),
        lifecycle=FormalLifecycleIntent(initial_guess="zero", setup_operation=setup_operation),
    )


if __name__ == "__main__":
    raise SystemExit(main())

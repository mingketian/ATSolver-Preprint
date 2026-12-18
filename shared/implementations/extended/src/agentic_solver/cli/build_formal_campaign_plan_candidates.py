"""Build separate corpus and evaluation campaign-plan candidates from a population candidate."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from agentic_solver.benchmark.cases import BenchmarkCaseSpec
from agentic_solver.formal_protocol.campaign_plan import bind_campaign_plan
from agentic_solver.formal_protocol.population import formal_population_violations
from agentic_solver.formal_protocol.schemas import (
    DEFAULT_RQ1_ARMS,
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
    parser.add_argument("--population", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-id", default="MiniMax-M2.7")
    parser.add_argument(
        "--provider-transport",
        choices=("openai_chat", "anthropic_messages"),
        default="anthropic_messages",
    )
    parser.add_argument("--max-completion-tokens", type=int, default=8192)
    parser.add_argument("--provider-timeout-sec", type=float, default=90.0)
    parser.add_argument("--input-price-per-million-usd", type=float)
    parser.add_argument("--output-price-per-million-usd", type=float)
    parser.add_argument("--cache-read-price-per-million-usd", type=float)
    parser.add_argument("--cache-creation-price-per-million-usd", type=float)
    parser.add_argument("--pricing-source")
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--f2-count", type=int, default=20)
    parser.add_argument("--rq4-count", type=int, default=20)
    parser.add_argument("--max-generated-evaluation", type=int, default=24)
    parser.add_argument("--contract-sensitivity-count", type=int, default=12)
    parser.add_argument("--m-base-count", type=int, default=8)
    parser.add_argument("--m-rhs-counts", default="2,4,8,16,32")
    parser.add_argument("--m-deployment-repetitions", type=int, default=100)
    parser.add_argument("--q-deployment-repetitions", type=int, default=100)
    parser.add_argument("--seeds", default="0,1,2")
    args = parser.parse_args(argv)
    population = json.loads(args.population.read_text(encoding="utf-8"))
    population_violations = formal_population_violations(
        population,
        allowed_statuses={"ready_for_review", "frozen"},
    )
    if population_violations:
        raise SystemExit(
            "population candidate violates the formal schema: "
            + "; ".join(population_violations[:20])
        )
    rows = {str(row["workload_id"]): row for row in population["rows"]}
    specs = {
        workload_id: BenchmarkCaseSpec.model_validate(row["benchmark_spec"])
        for workload_id, row in rows.items()
    }
    seeds = [int(item) for item in args.seeds.split(",") if item.strip()]
    prices = (args.input_price_per_million_usd, args.output_price_per_million_usd)
    cache_prices = (
        args.cache_read_price_per_million_usd,
        args.cache_creation_price_per_million_usd,
    )
    if (prices[0] is None) != (prices[1] is None) or (prices[0] is not None and not args.pricing_source):
        raise SystemExit("provider pricing requires both rates and --pricing-source")
    if (cache_prices[0] is None) != (cache_prices[1] is None):
        raise SystemExit("cache pricing requires both read and creation rates")
    if args.provider_transport == "anthropic_messages" and prices[0] is not None and cache_prices[0] is None:
        raise SystemExit("priced Anthropic-compatible plans require cache read and creation rates")
    provider = FormalProviderPlan(
        provider="minimax",
        model_id=args.model_id,
        transport=args.provider_transport,
        temperature=0.01,
        max_completion_tokens=args.max_completion_tokens,
        timeout_sec=args.provider_timeout_sec,
        input_price_per_million_usd=prices[0],
        output_price_per_million_usd=prices[1],
        cache_read_price_per_million_usd=cache_prices[0],
        cache_creation_price_per_million_usd=cache_prices[1],
        pricing_source=args.pricing_source,
    )

    corpus_workloads = [
        _s_plan(specs[workload_id], rows[workload_id], research_questions=["RQ1"])
        for workload_id in sorted(rows)
        if rows[workload_id]["split"] == "experience_corpus"
    ]
    all_evaluation_rows = [
        rows[workload_id]
        for workload_id in sorted(rows)
        if rows[workload_id]["split"] == "formal_evaluation"
    ]
    external_evaluation_rows = [
        row
        for row in all_evaluation_rows
        if row["source_kind"] in {"suite_sparse", "application"}
    ]
    generated_evaluation_rows = _family_diverse_generated_panel(
        [
            row
            for row in all_evaluation_rows
            if row["source_kind"] == "generated"
            and not str(row["workload_id"]).startswith("formal_sequence__")
        ],
        limit=args.max_generated_evaluation,
    )
    evaluation_rows = sorted(
        external_evaluation_rows + generated_evaluation_rows,
        key=lambda row: row["workload_id"],
    )
    sensitivity_rows = _contract_sensitivity_panel(
        external_evaluation_rows,
        generated_evaluation_rows,
        count=args.contract_sensitivity_count,
    )
    f2_ids = {
        row["workload_id"]
        for row in sorted(evaluation_rows, key=lambda item: item["benchmark_spec_sha256"])[: args.f2_count]
    }
    rq4_ids = {
        row["workload_id"]
        for row in _contract_sensitivity_panel(
            external_evaluation_rows,
            generated_evaluation_rows,
            count=args.rq4_count,
        )
    }
    rq4_rows = [row for row in evaluation_rows if row["workload_id"] in rq4_ids]
    rq4_provenance_block_map = {
        str(row["benchmark_spec_sha256"]): str(row["split_group"])
        for row in rq4_rows
    }
    if len(rq4_provenance_block_map) != len(rq4_rows) or any(
        not value for value in rq4_provenance_block_map.values()
    ):
        raise ValueError("RQ4 workloads require complete provenance-block bindings")
    evaluation_workloads: list[FormalWorkloadPlan] = []
    for row in evaluation_rows:
        questions = ["RQ1"]
        if row["workload_id"] in rq4_ids:
            questions.append("RQ4")
        if row["workload_id"] in f2_ids:
            questions.append("RQ2_F2")
        evaluation_workloads.append(_s_plan(specs[row["workload_id"]], row, research_questions=questions))
    m_rhs_counts = [int(item) for item in args.m_rhs_counts.split(",") if item.strip()]
    evaluation_workloads.extend(
        _m_plans(
            specs=specs,
            rows=all_evaluation_rows,
            rhs_counts=m_rhs_counts,
            base_count=args.m_base_count,
            deployment_repetitions=args.m_deployment_repetitions,
        )
    )
    q_plans = _q_plans(
        specs=specs,
        rows=all_evaluation_rows,
        deployment_repetitions=args.q_deployment_repetitions,
    )
    evaluation_workloads.extend(q_plans)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    corpus_plan = bind_campaign_plan(
        FormalCampaignPlan(
            plan_id="formal-rq4-corpus-build-candidate",
            status="draft",
            purpose="experience_corpus_build",
            protocol_sha256=args.protocol_sha256,
            provider=provider,
            workloads=corpus_workloads,
            horizon=4,
            rq1_arms=list(DEFAULT_RQ1_ARMS),
            seeds=seeds,
            worker_timeout_sec=240.0,
            failure_penalty_sec=180.0,
            bootstrap_samples=10000,
            analysis_seed=20260810,
            retiming_repeats=7,
            analysis_revision="formal-analysis-v6-safe-incumbent",
            evaluation_panel={
                "split": "experience_corpus",
                "rule": "all split workloads",
                "incumbent_noise_margin_policy": "disabled_zero",
                "rag_corpus_promotion_policy": (
                    "selected-incumbent-positive-only-same-policy-v1"
                ),
                "rag_corpus_eligible_arm_ids": ["structured_free_parent"],
            },
        )
    )
    evaluation_plan = bind_campaign_plan(
        FormalCampaignPlan(
            plan_id="formal-main-evaluation-candidate",
            status="draft",
            purpose="formal_evaluation",
            protocol_sha256=args.protocol_sha256,
            provider=provider,
            workloads=evaluation_workloads,
            horizon=4,
            rq1_arms=list(DEFAULT_RQ1_ARMS),
            seeds=seeds,
            worker_timeout_sec=240.0,
            failure_penalty_sec=180.0,
            bootstrap_samples=10000,
            analysis_seed=20260810,
            retiming_repeats=7,
            analysis_revision="formal-analysis-v6-safe-incumbent",
            retrieval_corpus_path="rq4_frozen_corpus.json",
            retrieval_limit=4,
            f2_eligibility_rule="prespecified_parent_failure",
            evaluation_panel={
                "split": "formal_evaluation",
                "rule": "all external matrices plus family-diverse generated mechanism panel",
                "incumbent_noise_margin_policy": "disabled_zero",
                "include_all_external": True,
                "external_s_workload_count": len(external_evaluation_rows),
                "generated_s_workload_limit": args.max_generated_evaluation,
                "generated_s_workload_count": len(generated_evaluation_rows),
                "formal_sequence_rows_excluded_from_s_panel": True,
                "rq4_workload_count": len(rq4_ids),
                "rq4_selection_rule": (
                    "source-balanced deterministic subset selected before provider execution"
                ),
                "rq4_provenance_block_map": rq4_provenance_block_map,
                "rag_protocol": {
                    "card_schema_version": "atsolver.experience-card.v2",
                    "corpus_schema_version": "atsolver.frozen-experience-corpus.v2",
                    "promotion_policy_version": (
                        "selected-incumbent-positive-only-same-policy-v1"
                    ),
                    "compatibility_policy_version": "public-contract-filter-v1",
                    "ranking_policy_version": "deterministic-public-feature-rank-v1",
                    "serialization_policy_version": (
                        "canonical-json-utf8-byte-match-v1"
                    ),
                    "primary_contrast": (
                        "rq4_off_vs_rq4_compatible"
                    ),
                    "online_updates_allowed": False,
                    "matched_card_count": 4,
                },
                "m_base_matrix_count": args.m_base_count,
                "m_rhs_counts": m_rhs_counts,
                "m_deployment_repetitions": args.m_deployment_repetitions,
                "q_deployment_repetitions": args.q_deployment_repetitions,
                "q_sequence_family_count": len(q_plans),
                "m_q_source": "complete formal-evaluation split",
                "contract_sensitivity_workload_ids": [row["workload_id"] for row in sensitivity_rows],
                "contract_sensitivity_selection_rule": (
                    "metadata-only, source-balanced deterministic panel: half external ordered by "
                    "benchmark-spec hash and half generator-diverse generated workloads"
                ),
            },
        )
    )
    for name, plan in (("corpus_campaign_plan.candidate.json", corpus_plan), ("evaluation_campaign_plan.candidate.json", evaluation_plan)):
        (args.output_dir / name).write_text(plan.model_dump_json(indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "corpus_workloads": len(corpus_workloads),
                "evaluation_workloads": len(evaluation_workloads),
                "f2_workloads": len(f2_ids),
                "rq4_workloads": len(rq4_ids),
                "m_rhs_counts": m_rhs_counts,
                "q_sequence_families": len(q_plans),
                "external_evaluation_s_workloads": len(external_evaluation_rows),
                "generated_evaluation_s_workloads": len(generated_evaluation_rows),
                "corpus_plan_sha256": corpus_plan.plan_sha256,
                "evaluation_plan_sha256": evaluation_plan.plan_sha256,
            },
            sort_keys=True,
        )
    )
    return 0


def _family_diverse_generated_panel(rows: list[dict], *, limit: int) -> list[dict]:
    if limit < 0:
        raise ValueError("max-generated-evaluation must be nonnegative")
    by_family: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_family[str(row["family_group"])].append(row)
    representatives_by_generator: dict[str, list[dict]] = defaultdict(list)
    for _family, group in sorted(by_family.items()):
        representative = sorted(
            group,
            key=lambda row: (row["benchmark_spec_sha256"], row["workload_id"]),
        )[0]
        generator = str(representative["benchmark_spec"]["generator"])
        representatives_by_generator[generator].append(representative)
    for group in representatives_by_generator.values():
        group.sort(key=lambda row: (row["benchmark_spec_sha256"], row["workload_id"]))

    # Round-robin selection prevents a fixed-size mechanism panel from being
    # dominated by whichever generator happens to have the smallest hashes.
    selected: list[dict] = []
    depth = 0
    generators = sorted(representatives_by_generator)
    while len(selected) < limit:
        added = False
        for generator in generators:
            group = representatives_by_generator[generator]
            if depth < len(group):
                selected.append(group[depth])
                added = True
                if len(selected) == limit:
                    break
        if not added:
            break
        depth += 1
    selected_ids = {row["workload_id"] for row in selected}
    remaining = sorted(
        (row for row in rows if row["workload_id"] not in selected_ids),
        key=lambda row: (row["benchmark_spec_sha256"], row["workload_id"]),
    )
    return (selected + remaining)[:limit]


def _contract_sensitivity_panel(
    external_rows: list[dict], generated_rows: list[dict], *, count: int
) -> list[dict]:
    if count < 1:
        raise ValueError("contract-sensitivity-count must be positive")
    external_count = count // 2
    generated_count = count - external_count
    external = sorted(
        external_rows,
        key=lambda row: (row["benchmark_spec_sha256"], row["workload_id"]),
    )[:external_count]
    generated = _family_diverse_generated_panel(generated_rows, limit=generated_count)
    selected = external + generated
    if len(selected) != count:
        raise ValueError(f"contract sensitivity panel requires {count} rows, found {len(selected)}")
    return selected


def _s_plan(spec, row, *, research_questions):
    fixed = _action(solver="gmres", preconditioner="none", maxiter=2)
    return FormalWorkloadPlan(
        workload=FormalWorkload(
            workload_id=spec.case_id,
            contract=_contract("S", system_count=1, rhs_count=1),
            case_specs=[spec],
            rhs_seeds=[0],
            provenance_sha256s=[row["benchmark_spec_sha256"]],
        ),
        research_questions=research_questions,
        fixed_action=fixed if "RQ2_F2" in research_questions else None,
        placebo_public_result=(
            {
                "accepted": False,
                "failure_label": "timeout",
                "true_relative_residual": 1.0,
                "residual_ratio_to_target": 1e8,
                "setup_time_sec": 0.0,
                "solve_time_sec": 1.0,
                "verify_time_sec": 0.0,
                "peak_rss_bytes": 100_000_000,
                "source_sha256": "placebo-candidate-must-be-replaced-before-freeze",
            }
            if "RQ2_F2" in research_questions
            else None
        ),
        placebo_source_provenance_sha256=(
            "placebo-candidate-must-be-replaced-before-freeze"
            if "RQ2_F2" in research_questions
            else None
        ),
    )


def _m_plans(
    *, specs, rows, rhs_counts=(2, 4, 8, 16, 32), base_count=8, deployment_repetitions=100
):
    if not rhs_counts or any(int(value) < 2 for value in rhs_counts):
        raise ValueError("M RHS counts must contain integers >= 2")
    if len(set(rhs_counts)) != len(tuple(rhs_counts)):
        raise ValueError("M RHS counts must be unique")
    candidates = []
    for row in rows:
        workload_id = str(row["workload_id"])
        prefix = workload_id.split("__", 1)[0]
        credible_fixture = prefix == "multi_rhs_fixture_proxies" and "_mm_" not in workload_id
        if prefix in {"multi_rhs", "multi_rhs_fixture_proxies_large"} or credible_fixture:
            candidates.append(row)
    selected = sorted(
        candidates,
        key=lambda row: (str(row["family_group"]), row["benchmark_spec_sha256"]),
    )[:base_count]
    if len(selected) < base_count:
        raise ValueError(f"requested {base_count} M base matrices but found {len(selected)}")
    plans = []
    for row in selected:
        for rhs_count in sorted(int(value) for value in rhs_counts):
            plans.append(
                FormalWorkloadPlan(
                    workload=FormalWorkload(
                        workload_id=f"rq3m::rhs={rhs_count}::{row['workload_id']}",
                        contract=_contract(
                            "M",
                            system_count=1,
                            rhs_count=rhs_count,
                            proposal_budget=1,
                            execution_budget=1,
                            deployment_repetitions=deployment_repetitions,
                        ),
                        case_specs=[specs[row["workload_id"]]],
                        rhs_seeds=list(range(rhs_count)),
                        provenance_sha256s=[row["benchmark_spec_sha256"]],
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


def _q_plans(*, specs, rows, deployment_repetitions=100):
    grouped = _q_sequence_groups(rows)
    plans = []
    for prefix, group in sorted(grouped.items()):
        if len(group) < 2:
            continue
        shapes = {tuple(int(value) for value in row["shape"]) for row in group}
        if len(shapes) != 1:
            raise ValueError(f"RQ3-Q main-paper sequence {prefix!r} changes state dimension: {sorted(shapes)}")
        group = sorted(group, key=lambda item: _q_sequence_order_key(prefix, item))
        plans.append(
            FormalWorkloadPlan(
                workload=FormalWorkload(
                    workload_id=f"rq3q::{prefix}",
                    contract=_contract(
                        "Q",
                        system_count=len(group),
                        rhs_count=1,
                        proposal_budget=1,
                        execution_budget=1,
                        deployment_repetitions=deployment_repetitions,
                    ),
                    case_specs=[specs[row["workload_id"]] for row in group],
                    rhs_seeds=[0],
                    provenance_sha256s=[row["benchmark_spec_sha256"] for row in group],
                ),
                research_questions=["RQ3_Q"],
                fixed_action=_q_fixed_action(prefix),
                q_rebuild_rule="rebuild_each_system",
            )
        )
    if len(plans) != 6:
        raise ValueError(f"formal RQ3-Q requires exactly six prespecified sequence families, found {len(plans)}")
    return plans


def _q_fixed_action(family_group: str) -> FormalActionProposal:
    """Prespecify a structure-compatible static control for RQ3-Q.

    This is not an oracle search. The choice uses only the declared operator
    class: symmetric positive-definite sequence families use CG+Jacobi;
    nonsymmetric sequence families use unpreconditioned GMRES.
    """
    if any(
        token in family_group
        for token in (
            "condition_drift_scaled_spd",
            "implicit_heat_timestep",
        )
    ):
        return _action(solver="cg", preconditioner="jacobi")
    return _action(solver="gmres", preconditioner="none")


def _q_sequence_groups(rows: list[dict]) -> dict[str, list[dict]]:
    """Build prespecified, semantically related Q sequences from evaluation rows.

    Every main-paper sequence has a fixed state dimension because RQ3-Q compares
    verified-solution warm starts against cold starts. Cross-dimension policy
    carryover and abrupt heterogeneous regime switches remain appendix-only.
    """
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        workload_id = str(row["workload_id"])
        if workload_id.startswith("formal_sequence__"):
            groups[str(row["family_group"])].append(row)

    # Repeated suite aliases and metadata variants can materialize the same A.
    # A sequence keeps at most one row per matrix fingerprint so repeated aliases
    # cannot inflate its length or provide duplicate evidence.
    return {
        name: _deduplicate_q_rows(group)
        for name, group in groups.items()
        if len(_deduplicate_q_rows(group)) >= 2
    }


def _deduplicate_q_rows(rows: list[dict]) -> list[dict]:
    selected: dict[str, dict] = {}
    for row in sorted(rows, key=lambda item: (item["benchmark_spec_sha256"], item["workload_id"])):
        selected.setdefault(str(row["matrix_sha256"]), row)
    return list(selected.values())


def _q_sequence_order_key(prefix: str, row: dict) -> tuple:
    """Preserve physical sequence order instead of lexicographic case-id order."""
    params = dict(row["benchmark_spec"].get("params", {}))
    if "parameter_sweep_convection" in prefix or "transport_timestep_drift" in prefix:
        return (float(params.get("convection_strength", float("inf"))), str(row["workload_id"]))
    if "simulation_seed_sweep" in prefix:
        return (int(params.get("seed", 2**63 - 1)), str(row["workload_id"]))
    if "graph_shift_sweep" in prefix:
        return (
            -float(params.get("shift", 0.0)),
            str(row["workload_id"]),
        )
    if "implicit_heat_timestep" in prefix:
        return (float(params.get("dt", float("inf"))), str(row["workload_id"]))
    if "condition_drift" in prefix:
        return (float(params.get("condition_scale", float("inf"))), str(row["workload_id"]))
    return (str(row["workload_id"]),)


def _contract(
    regime: str,
    *,
    system_count: int,
    rhs_count: int,
    proposal_budget: int = 4,
    execution_budget: int = 4,
    deployment_repetitions: int = 1,
):
    return WorkloadContract(
        contract_id=(
            f"candidate-{regime.lower()}-{system_count}-{rhs_count}"
            f"-deploy{deployment_repetitions}"
        ),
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
        proposal_budget=proposal_budget,
        trusted_execution_budget=execution_budget,
        allow_direct=True,
        memory_contract_scope="incremental_numerical_rss",
        time_contract_scope="numerical_lifecycle",
        search_stopping_rule="fixed_horizon",
        deployment_repetitions=deployment_repetitions,
    )


def _action(*, solver: str, preconditioner: str, maxiter: int = 1000, setup_operation: str = "build"):
    return FormalActionProposal(
        kind="action",
        action=SolverActionSpec(
            solver=solver,
            preconditioner=preconditioner,
            backend="scipy",
            scaling="none",
            restart=40 if solver in {"gmres", "fgmres"} else None,
            maxiter=maxiter,
            preconditioner_options={},
        ),
        lifecycle=FormalLifecycleIntent(initial_guess="zero", setup_operation=setup_operation),
    )


if __name__ == "__main__":
    raise SystemExit(main())

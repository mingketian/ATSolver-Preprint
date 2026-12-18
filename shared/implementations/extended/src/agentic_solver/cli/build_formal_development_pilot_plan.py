"""Build a small, family-diverse development-only pilot; never a paper-result plan."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from agentic_solver.benchmark.cases import BenchmarkCaseSpec
from agentic_solver.formal_protocol.campaign_plan import bind_campaign_plan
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
    parser.add_argument(
        "--exclude-plan",
        type=Path,
        action="append",
        default=[],
        help=(
            "Exclude every workload provenance used by another development plan. "
            "Repeat this option to enforce disjoint calibration/validation pilots."
        ),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--provider", choices=("minimax", "scripted"), default="minimax")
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
    parser.add_argument("--s-count", type=int, default=12)
    parser.add_argument("--calibration-s-count", type=int, default=5)
    parser.add_argument("--m-count", type=int, default=3)
    parser.add_argument("--q-count", type=int, default=2)
    parser.add_argument("--sequence-length", type=int, default=5)
    parser.add_argument("--plan-id", default="formal-development-pilot-v1")
    parser.add_argument("--horizon", type=int, default=2)
    parser.add_argument("--per-action-timeout-sec", type=float, default=30.0)
    parser.add_argument("--workload-deadline-sec", type=float, default=180.0)
    parser.add_argument("--worker-timeout-sec", type=float, default=240.0)
    args = parser.parse_args(argv)
    if args.horizon < 1:
        raise SystemExit("--horizon must be positive")
    pilot_horizon = 1 if args.provider == "scripted" else args.horizon
    if not (
        args.per_action_timeout_sec > 0.0
        and args.workload_deadline_sec > args.per_action_timeout_sec
        and args.worker_timeout_sec > args.workload_deadline_sec
    ):
        raise SystemExit("timeouts must satisfy 0 < action < workload deadline < worker timeout")
    prices = (args.input_price_per_million_usd, args.output_price_per_million_usd)
    cache_prices = (
        args.cache_read_price_per_million_usd,
        args.cache_creation_price_per_million_usd,
    )
    if args.provider == "scripted" and any(value is not None for value in prices):
        raise SystemExit("scripted development pilots must not declare provider prices")
    if (prices[0] is None) != (prices[1] is None) or (
        prices[0] is not None and not args.pricing_source
    ):
        raise SystemExit("provider pricing requires both rates and --pricing-source")
    if (cache_prices[0] is None) != (cache_prices[1] is None):
        raise SystemExit("cache pricing requires both read and creation rates")
    if args.provider_transport == "anthropic_messages" and prices[0] is not None and cache_prices[0] is None:
        raise SystemExit("priced Anthropic-compatible plans require cache read and creation rates")
    population = json.loads(args.population.read_text(encoding="utf-8"))
    excluded_provenance = _excluded_provenance(args.exclude_plan)
    rows = [
        row
        for row in population["rows"]
        if row["split"] == "development"
        and str(row["benchmark_spec_sha256"]) not in excluded_provenance
        and isinstance(row.get("benchmark_spec"), dict)
    ]
    specs = {
        str(row["workload_id"]): BenchmarkCaseSpec.model_validate(row["benchmark_spec"])
        for row in population["rows"]
        if isinstance(row.get("benchmark_spec"), dict)
    }
    calibration_rows = _calibration_rows(rows, count=args.calibration_s_count)
    calibration_ids = {str(row["workload_id"]) for row in calibration_rows}
    ordinary_s_rows = _family_diverse_rows(
        [row for row in rows if str(row["workload_id"]) not in calibration_ids],
        count=max(args.s_count - len(calibration_rows), 0),
    )
    s_rows = [*calibration_rows, *ordinary_s_rows]
    multi_rhs_rows = _multi_rhs_rows(rows)
    m_rows = sorted(
        multi_rhs_rows,
        key=lambda row: (-int(row["nnz"]), row["workload_id"]),
    )[: args.m_count]
    q_groups = _sequence_groups(multi_rhs_rows, minimum=args.sequence_length)[: args.q_count]
    selected_ids = {
        str(row["workload_id"])
        for row in [*s_rows, *m_rows, *(member for _name, group in q_groups for member in group)]
    }
    missing_specs = sorted(selected_ids - set(specs))
    if missing_specs:
        raise ValueError(f"selected development workloads lack benchmark specs: {missing_specs}")
    workloads: list[FormalWorkloadPlan] = []
    for row in s_rows:
        workloads.append(
            FormalWorkloadPlan(
                workload=FormalWorkload(
                    workload_id=f"pilot-s::{row['workload_id']}",
                    contract=_contract(
                        "S",
                        system_count=1,
                        rhs_count=1,
                        proposal_budget=pilot_horizon,
                        execution_budget=pilot_horizon,
                        per_action_timeout_sec=args.per_action_timeout_sec,
                        workload_deadline_sec=args.workload_deadline_sec,
                    ),
                    case_specs=[specs[row["workload_id"]]],
                    rhs_seeds=[0],
                    provenance_sha256s=[row["benchmark_spec_sha256"]],
                ),
                research_questions=["RQ1"],
            )
        )
    for row in m_rows:
        workloads.append(
            FormalWorkloadPlan(
                workload=FormalWorkload(
                    workload_id=f"pilot-m::{row['workload_id']}",
                    contract=_contract(
                        "M",
                        system_count=1,
                        rhs_count=8,
                        proposal_budget=1,
                        execution_budget=1,
                        deployment_repetitions=100,
                        per_action_timeout_sec=args.per_action_timeout_sec,
                        workload_deadline_sec=args.workload_deadline_sec,
                    ),
                    case_specs=[specs[row["workload_id"]]],
                    rhs_seeds=list(range(8)),
                    provenance_sha256s=[row["benchmark_spec_sha256"]],
                ),
                research_questions=["RQ3_M"],
                fixed_action=_fixed_action(),
            )
        )
    for group_name, group in q_groups:
        selected = group[: args.sequence_length]
        workloads.append(
            FormalWorkloadPlan(
                workload=FormalWorkload(
                    workload_id=f"pilot-q::{group_name}",
                    contract=_contract(
                        "Q",
                        system_count=len(selected),
                        rhs_count=1,
                        proposal_budget=1,
                        execution_budget=1,
                        deployment_repetitions=100,
                        per_action_timeout_sec=args.per_action_timeout_sec,
                        workload_deadline_sec=args.workload_deadline_sec,
                    ),
                    case_specs=[specs[row["workload_id"]] for row in selected],
                    rhs_seeds=[0],
                    provenance_sha256s=[row["benchmark_spec_sha256"] for row in selected],
                ),
                research_questions=["RQ3_Q"],
                fixed_action=_fixed_action(),
                q_rebuild_rule="rebuild_each_system",
            )
        )
    plan = bind_campaign_plan(
        FormalCampaignPlan(
            plan_id=args.plan_id,
            status="draft",
            purpose="development_pilot",
            protocol_sha256=args.protocol_sha256,
            provider=FormalProviderPlan(
                provider=args.provider,
                model_id=args.model_id,
                transport=args.provider_transport,
                temperature=0.01 if args.provider == "minimax" else 0.0,
                max_completion_tokens=args.max_completion_tokens,
                timeout_sec=args.provider_timeout_sec,
                input_price_per_million_usd=prices[0],
                output_price_per_million_usd=prices[1],
                cache_read_price_per_million_usd=cache_prices[0],
                cache_creation_price_per_million_usd=cache_prices[1],
                pricing_source=args.pricing_source,
            ),
            workloads=workloads,
            horizon=pilot_horizon,
            rq1_arms=(
                [
                    "package_default",
                    "expert_rules",
                    "random_legal_search",
                    "fixed_gmres_no_pc",
                ]
                if args.provider == "scripted"
                else list(DEFAULT_RQ1_ARMS)
            ),
            seeds=[0],
            worker_timeout_sec=args.worker_timeout_sec,
            bootstrap_samples=1000,
            analysis_seed=20260810,
            failure_penalty_sec=180.0,
            retiming_repeats=7,
            analysis_revision="development-pilot-not-claim-eligible",
            evaluation_panel={
                "claim_eligible": False,
                "incumbent_noise_margin_policy": "disabled_zero",
                "pilot_role": (
                    "numerical_contract_calibration"
                    if args.provider == "scripted"
                    else "live_provider_and_agent_mechanics"
                ),
                "scripted_actions_are_not_model_efficacy_evidence": (
                    args.provider == "scripted"
                ),
                "numerical_calibration_execution_design": (
                    {
                        "S": "one execution per distinct deterministic/seeded probe",
                        "M": [
                            "rebuild_every_rhs",
                            "library_default_reuse",
                            "validated_setup_reuse",
                        ],
                        "Q": ["cold_static", "warm_start"],
                    }
                    if args.provider == "scripted"
                    else None
                ),
            },
        )
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(plan.model_dump_json(indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "workload_count": len(workloads),
                "s_count": len(s_rows),
                "calibration_s_count": len(calibration_rows),
                "m_count": len(m_rows),
                "q_count": len(q_groups),
                "plan_sha256": plan.plan_sha256,
                "provider": args.provider,
                "claim_eligible": False,
                "excluded_provenance_count": len(excluded_provenance),
            },
            sort_keys=True,
        )
    )
    return 0


def _excluded_provenance(paths: list[Path]) -> set[str]:
    excluded: set[str] = set()
    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        for row in payload.get("workloads", []):
            workload = row.get("workload", {})
            excluded.update(str(value) for value in workload.get("provenance_sha256s", []))
    return excluded


def _family_diverse_rows(rows: list[dict], *, count: int) -> list[dict]:
    by_family: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_family[str(row["family_group"])].append(row)
    selected = [
        sorted(group, key=lambda row: (-int(row["nnz"]), row["workload_id"]))[0]
        for _family, group in sorted(by_family.items())
    ]
    selected_ids = {row["workload_id"] for row in selected}
    remaining = sorted(
        (row for row in rows if row["workload_id"] not in selected_ids),
        key=lambda row: (-int(row["nnz"]), row["workload_id"]),
    )
    return (selected + remaining)[:count]


def _calibration_rows(rows: list[dict], *, count: int) -> list[dict]:
    if count < 0:
        raise ValueError("calibration_s_count must be nonnegative")
    candidates = [
        row for row in rows if str(row["workload_id"]).startswith("formal_calibration__")
    ]
    if count == 0:
        return []
    if len(candidates) < count:
        raise ValueError(
            f"development pilot requested {count} calibration S workloads but found {len(candidates)}"
        )
    # Two sentinels cover the independent resource extremes without requiring
    # a large pilot: maximum dimension and maximum sparsity footprint.
    extremes = [
        max(candidates, key=lambda row: (int(row["shape"][0]), int(row["nnz"]))),
        max(candidates, key=lambda row: (int(row["nnz"]), int(row["shape"][0]))),
    ]
    selected = []
    selected_ids: set[str] = set()
    for row in extremes + sorted(
        candidates,
        key=lambda row: (-int(row["nnz"]), -int(row["shape"][0]), row["workload_id"]),
    ):
        workload_id = str(row["workload_id"])
        if workload_id in selected_ids:
            continue
        selected.append(row)
        selected_ids.add(workload_id)
        if len(selected) == count:
            break
    return selected


def _multi_rhs_rows(rows: list[dict]) -> list[dict]:
    selected = []
    for row in rows:
        metadata = dict(row["benchmark_spec"].get("params", {}).get("metadata", {}))
        if bool(metadata.get("multiple_rhs")):
            selected.append(row)
    return selected


def _sequence_groups(rows: list[dict], *, minimum: int) -> list[tuple[str, list[dict]]]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        prefix = str(row["workload_id"]).split("__", 1)[0]
        grouped[prefix].append(row)
    return [
        (name, sorted(group, key=_sequence_order_key))
        for name, group in sorted(grouped.items())
        if len(group) >= minimum
    ]


def _sequence_order_key(row: dict) -> tuple:
    params = dict(row["benchmark_spec"].get("params", {}))
    ordered_fields = ("step_index", "dt", "convection_strength", "seed")
    numeric = tuple(
        float(params[field]) if field in params and params[field] is not None else float("inf")
        for field in ordered_fields
    )
    return (*numeric, str(row["workload_id"]))


def _contract(
    regime: str,
    *,
    system_count: int,
    rhs_count: int,
    proposal_budget: int = 2,
    execution_budget: int = 2,
    deployment_repetitions: int = 1,
    per_action_timeout_sec: float = 30.0,
    workload_deadline_sec: float = 180.0,
) -> WorkloadContract:
    return WorkloadContract(
        contract_id=(
            f"pilot-{regime.lower()}-{system_count}-{rhs_count}"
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
        per_action_timeout_sec=per_action_timeout_sec,
        workload_deadline_sec=workload_deadline_sec,
        proposal_budget=proposal_budget,
        trusted_execution_budget=execution_budget,
        allow_direct=True,
        memory_contract_scope="incremental_numerical_rss",
        time_contract_scope="numerical_lifecycle",
        search_stopping_rule="fixed_horizon",
        deployment_repetitions=deployment_repetitions,
    )


def _fixed_action() -> FormalActionProposal:
    return FormalActionProposal(
        kind="action",
        action=SolverActionSpec(
            solver="gmres",
            preconditioner="none",
            backend="scipy",
            scaling="none",
            restart=40,
            maxiter=1000,
            preconditioner_options={},
        ),
        lifecycle=FormalLifecycleIntent(initial_guess="zero", setup_operation="build"),
    )


if __name__ == "__main__":
    raise SystemExit(main())

"""Build a V6 development regression plan over all historical v2_unique cases."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from agentic_solver.benchmark.cases import list_suite
from agentic_solver.formal_protocol.campaign_plan import bind_campaign_plan
from agentic_solver.formal_protocol.legacy_compatibility import (
    LEGACY_V2_UNIQUE_CASE_COUNT,
    build_v2_unique_inventory,
)
from agentic_solver.formal_protocol.manifest import canonical_sha256
from agentic_solver.formal_protocol.cost_estimator import estimate_campaign_cost
from agentic_solver.formal_protocol.schemas import (
    DEFAULT_RQ1_ARMS,
    FormalCampaignPlan,
    FormalProviderPlan,
    FormalWorkload,
    FormalWorkloadPlan,
    RQ1ArmId,
    WorkloadContract,
)


DEFAULT_ARMS: tuple[RQ1ArmId, ...] = DEFAULT_RQ1_ARMS


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--provider", choices=("minimax", "scripted"), default="minimax")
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
    parser.add_argument("--input-price-per-million-usd", type=float)
    parser.add_argument("--output-price-per-million-usd", type=float)
    parser.add_argument("--cache-read-price-per-million-usd", type=float)
    parser.add_argument("--cache-creation-price-per-million-usd", type=float)
    parser.add_argument("--pricing-source")
    parser.add_argument("--plan-id", default="v6-legacy-v2-unique-167-regression-v1")
    parser.add_argument("--horizon", type=int, default=4)
    parser.add_argument("--seeds", default="0")
    parser.add_argument("--arms", default=",".join(DEFAULT_ARMS))
    parser.add_argument("--target-tolerance", type=float, default=1e-8)
    parser.add_argument("--peak-memory-bytes", type=int, default=1_073_741_824)
    parser.add_argument("--per-action-timeout-sec", type=float, default=30.0)
    parser.add_argument("--workload-deadline-sec", type=float, default=180.0)
    parser.add_argument("--worker-timeout-sec", type=float, default=240.0)
    parser.add_argument("--retiming-repeats", type=int)
    parser.add_argument(
        "--legacy-summary",
        type=Path,
        help="optional historical v2_unique_167_live_summary.json identity audit",
    )
    args = parser.parse_args(argv)

    plan = build_plan(
        protocol_sha256=args.protocol_sha256,
        provider=args.provider,
        model_id=args.model_id,
        temperature=args.temperature,
        provider_transport=args.provider_transport,
        max_completion_tokens=args.max_completion_tokens,
        provider_timeout_sec=args.provider_timeout_sec,
        input_price_per_million_usd=args.input_price_per_million_usd,
        output_price_per_million_usd=args.output_price_per_million_usd,
        cache_read_price_per_million_usd=args.cache_read_price_per_million_usd,
        cache_creation_price_per_million_usd=args.cache_creation_price_per_million_usd,
        pricing_source=args.pricing_source,
        plan_id=args.plan_id,
        horizon=args.horizon,
        seeds=_parse_seeds(args.seeds),
        arms=_parse_arms(args.arms),
        target_tolerance=args.target_tolerance,
        peak_memory_bytes=args.peak_memory_bytes,
        per_action_timeout_sec=args.per_action_timeout_sec,
        workload_deadline_sec=args.workload_deadline_sec,
        worker_timeout_sec=args.worker_timeout_sec,
        retiming_repeats=args.retiming_repeats,
        legacy_summary_path=args.legacy_summary,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(plan.model_dump_json(indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "plan_sha256": plan.plan_sha256,
                "case_count": len(plan.workloads),
                "campaign_count": len(plan.workloads) * len(plan.seeds),
                "arm_count": len(plan.rq1_arms),
                "arms": plan.rq1_arms,
                "maximum_provider_calls": _maximum_provider_calls(plan),
                "maximum_trusted_executions": _maximum_trusted_executions(plan),
                "evidence_role": "development historical-regression; not confirmatory V6 evidence",
            },
            sort_keys=True,
        )
    )
    return 0


def build_plan(
    *,
    protocol_sha256: str,
    provider: str = "scripted",
    model_id: str = "MiniMax-M2.7",
    provider_transport: str = "anthropic_messages",
    temperature: float = 0.01,
    max_completion_tokens: int = 8192,
    provider_timeout_sec: float = 90.0,
    input_price_per_million_usd: float | None = None,
    output_price_per_million_usd: float | None = None,
    cache_read_price_per_million_usd: float | None = None,
    cache_creation_price_per_million_usd: float | None = None,
    pricing_source: str | None = None,
    plan_id: str = "v6-legacy-v2-unique-167-regression-v1",
    horizon: int = 4,
    seeds: list[int] | None = None,
    arms: list[RQ1ArmId] | None = None,
    target_tolerance: float = 1e-8,
    peak_memory_bytes: int = 1_073_741_824,
    per_action_timeout_sec: float = 30.0,
    workload_deadline_sec: float = 180.0,
    worker_timeout_sec: float = 240.0,
    retiming_repeats: int | None = None,
    legacy_summary_path: Path | None = None,
) -> FormalCampaignPlan:
    seeds = list(seeds or [0])
    arms = list(arms or DEFAULT_ARMS)
    if horizon < 1:
        raise ValueError("horizon must be positive")
    if len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be unique")
    if not (
        0.0 < per_action_timeout_sec < workload_deadline_sec < worker_timeout_sec
    ):
        raise ValueError("timeouts must satisfy 0 < action < workload deadline < worker timeout")
    _validate_prices(
        provider=provider,
        transport=provider_transport,
        input_price=input_price_per_million_usd,
        output_price=output_price_per_million_usd,
        cache_read_price=cache_read_price_per_million_usd,
        cache_creation_price=cache_creation_price_per_million_usd,
        pricing_source=pricing_source,
    )
    inventory = build_v2_unique_inventory(legacy_summary_path=legacy_summary_path)
    specs = list_suite("v2_unique")
    if len(specs) != LEGACY_V2_UNIQUE_CASE_COUNT:
        raise ValueError("v2_unique inventory changed while building the plan")
    workloads = [
        FormalWorkloadPlan(
            workload=FormalWorkload(
                workload_id=f"legacy167::{spec.case_id}",
                contract=_contract(
                    case_id=spec.case_id,
                    horizon=horizon,
                    target_tolerance=target_tolerance,
                    peak_memory_bytes=peak_memory_bytes,
                    per_action_timeout_sec=per_action_timeout_sec,
                    workload_deadline_sec=workload_deadline_sec,
                ),
                case_specs=[spec],
                rhs_seeds=[0],
                provenance_sha256s=[canonical_sha256(spec.model_dump(mode="json"))],
            ),
            research_questions=["RQ1"],
        )
        for spec in specs
    ]
    return bind_campaign_plan(
        FormalCampaignPlan(
            plan_id=plan_id,
            status="draft",
            purpose="development_pilot",
            protocol_sha256=protocol_sha256,
            provider=FormalProviderPlan(
                provider=provider,
                model_id=model_id,
                transport=provider_transport,
                temperature=temperature if provider == "minimax" else 0.0,
                max_completion_tokens=max_completion_tokens,
                timeout_sec=provider_timeout_sec,
                input_price_per_million_usd=input_price_per_million_usd,
                output_price_per_million_usd=output_price_per_million_usd,
                cache_read_price_per_million_usd=cache_read_price_per_million_usd,
                cache_creation_price_per_million_usd=cache_creation_price_per_million_usd,
                pricing_source=pricing_source,
            ),
            workloads=workloads,
            horizon=horizon,
            best_of_n_width=horizon,
            rq1_arms=arms,
            seeds=seeds,
            worker_timeout_sec=worker_timeout_sec,
            bootstrap_samples=10_000,
            analysis_seed=20260812,
            failure_penalty_sec=workload_deadline_sec,
            retiming_repeats=retiming_repeats,
            analysis_revision="v6-legacy-167-corrected-metric-regression-v1",
            evaluation_panel={
                "suite": "v2_unique",
                "evidence_tier": "secondary_compatibility",
                "claim_eligibility": "secondary_only_never_confirmatory",
                "appendix_only": True,
                "main_protocol_modified": False,
                "selection_timing": (
                    "before every compatibility provider or solver execution"
                ),
                "result_pooling_rule": "never_pool_compatibility_with_primary",
                "case_count": LEGACY_V2_UNIQUE_CASE_COUNT,
                "case_ids_sha256": inventory["case_ids_sha256"],
                "current_case_specs_sha256": inventory["current_case_specs_sha256"],
                "historical_case_specs_sha256": inventory["historical_case_specs_sha256"],
                "historical_identity_match_verified": inventory[
                    "historical_identity_match_verified"
                ],
                "evidence_role": (
                    "historical coverage/regression only; excluded from confirmatory V6 estimands"
                ),
                "metric_policy": (
                    "emit complete legacy-compatible metric family and strict V6 metrics separately"
                ),
            },
        )
    )


def _contract(
    *,
    case_id: str,
    horizon: int,
    target_tolerance: float,
    peak_memory_bytes: int,
    per_action_timeout_sec: float,
    workload_deadline_sec: float,
) -> WorkloadContract:
    return WorkloadContract(
        contract_id=f"legacy167-s::{case_id}",
        regime="S",
        system_count=1,
        rhs_count=1,
        target_tolerance=target_tolerance,
        coverage_threshold=1.0,
        admissible_solvers=["cg", "minres", "gmres", "fgmres", "lgmres", "bicgstab", "direct"],
        admissible_preconditioners=["none", "jacobi", "ilu", "ilu_k", "pyamg_sa"],
        available_backends=["scipy", "scipy_pyamg"],
        peak_memory_bytes=peak_memory_bytes,
        per_action_timeout_sec=per_action_timeout_sec,
        workload_deadline_sec=workload_deadline_sec,
        proposal_budget=horizon,
        trusted_execution_budget=horizon,
        allow_direct=True,
        memory_contract_scope="incremental_numerical_rss",
        time_contract_scope="numerical_lifecycle",
        search_stopping_rule="fixed_horizon",
        deployment_repetitions=1,
    )


def _parse_seeds(raw: str) -> list[int]:
    values = [int(item.strip()) for item in raw.split(",") if item.strip()]
    if not values:
        raise ValueError("at least one seed is required")
    return values


def _parse_arms(raw: str) -> list[RQ1ArmId]:
    allowed = set(DEFAULT_ARMS)
    values = [item.strip() for item in raw.split(",") if item.strip()]
    invalid = sorted(set(values) - allowed)
    if invalid:
        raise ValueError(f"unsupported legacy regression arms: {invalid}")
    if "one_shot" not in values:
        raise ValueError("legacy regression requires one_shot")
    if "fixed_gmres_no_pc" not in values:
        raise ValueError("legacy regression requires fixed_gmres_no_pc")
    return values  # type: ignore[return-value]


def _validate_prices(
    *,
    provider: str,
    transport: str,
    input_price: float | None,
    output_price: float | None,
    cache_read_price: float | None,
    cache_creation_price: float | None,
    pricing_source: str | None,
) -> None:
    prices = (input_price, output_price)
    cache_prices = (cache_read_price, cache_creation_price)
    if provider == "scripted" and any(value is not None for value in (*prices, *cache_prices)):
        raise ValueError("scripted plans must not declare provider prices")
    if (prices[0] is None) != (prices[1] is None):
        raise ValueError("input and output prices must be supplied together")
    if prices[0] is not None and not pricing_source:
        raise ValueError("provider pricing requires a pricing source")
    if (cache_prices[0] is None) != (cache_prices[1] is None):
        raise ValueError("cache read and creation prices must be supplied together")
    if transport == "anthropic_messages" and prices[0] is not None and cache_prices[0] is None:
        raise ValueError("priced Anthropic-compatible plans require cache pricing")


def _maximum_provider_calls(plan: FormalCampaignPlan) -> int:
    return int(
        estimate_campaign_cost(plan)[
            "assigned_upper_bounds"
        ]["provider_calls"]
    )


def _maximum_trusted_executions(plan: FormalCampaignPlan) -> int:
    return int(
        estimate_campaign_cost(plan)[
            "assigned_upper_bounds"
        ]["trusted_execution_opportunities"]
    )


if __name__ == "__main__":
    raise SystemExit(main())

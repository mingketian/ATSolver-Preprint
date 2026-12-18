"""Run a hash-bound S/M/Q formal campaign without hidden provider fallback."""

from __future__ import annotations

import argparse
import json
import os
import time
from io import BytesIO
from pathlib import Path

from PIL import Image

from agentic_solver.formal_protocol.environment import (
    configure_deterministic_numeric_environment,
    numeric_environment_snapshot,
)

configure_deterministic_numeric_environment()

from agentic_solver.config import (
    anthropic_api_key,
    enable_live_api_for_process,
    gemini_api_key,
    live_provider_authorization,
    minimax_api_key,
    openai_api_key,
)
from agentic_solver.cli.snapshot_formal_implementation import current_implementation_snapshot
from agentic_solver.formal_protocol.campaign_plan import load_campaign_plan
from agentic_solver.formal_protocol.contribution_context import build_c4_contexts
from agentic_solver.benchmark.cases import materialize_case
from agentic_solver.evidence.render import render_views
from agentic_solver.formal_protocol.arm_selection import (
    declared_active_arms,
    plan_requires_live_provider,
)
from agentic_solver.formal_protocol.experiments import (
    run_f2_fixed_parent_campaign,
    run_rq1_matched_campaign,
    run_rq3_m_campaign,
    run_rq3_q_campaign,
    run_rq4_frozen_retrieval_campaign,
)
from agentic_solver.formal_protocol.frozen_memory import load_frozen_corpus
from agentic_solver.formal_protocol.placebo_bank import (
    FrozenPlaceboBank,
    verify_placebo_bank,
)
from agentic_solver.formal_protocol.prompt_binding import resolve_live_prompt_condition
from agentic_solver.formal_protocol.rq3_m_controls import (
    RQ3_M_PORTFOLIO_PROBE_PREFIX,
    FrozenRQ3MControlBundle,
    FrozenRQ3MExpertProposer,
    FrozenRQ3MModelSearchProposer,
    FrozenRQ3MRankerProposer,
    NativeRQ3MPortfolioProposer,
    load_frozen_rq3_m_control_bundle,
)
from agentic_solver.formal_protocol.proposer import (
    ChatFormalProposer,
    DisabledLiveFormalProposer,
    ScriptedFormalProposer,
    ProviderInfrastructureError,
    FormalProposer,
    formal_action_tool,
    project_formal_tool_call,
)
from agentic_solver.formal_protocol.reporting import (
    atomic_write_json,
    load_completed_campaign,
    write_formal_campaign,
)
from agentic_solver.formal_protocol.schemas import (
    FormalActionProposal,
    FormalCampaignPlan,
    WorkloadContract,
)
from agentic_solver.providers.anthropic_chat import AnthropicChatClient
from agentic_solver.providers.minimax_m3 import MiniMaxChatClient
from agentic_solver.providers.openai_chat import OpenAIChatClient
from agentic_solver.providers.gemini import GeminiChatClient, ImagePart


# Keys are read from the running process only -- never from a file, a config,
# or the plan. Adding a provider means adding one row here and one client
# branch in the campaign factory.
PROVIDER_KEY_READERS = {
    "anthropic": anthropic_api_key,
    "openai": openai_api_key,
    "gemini": gemini_api_key,
    "minimax": minimax_api_key,
}

_LIVE_PROVIDERS = frozenset(PROVIDER_KEY_READERS)

_C2_CHANNELS = {
    "C": [],
    "D": ["structure_natural", "structure_rcm"],
    "E": ["magnitude_positive", "magnitude_negative"],
    "G": ["structure_natural", "structure_rcm", "magnitude_positive", "magnitude_negative"],
}


def _is_c2_plan(plan: FormalCampaignPlan) -> bool:
    protocol = str(plan.evaluation_panel.get("comparison_protocol") or "")
    if protocol.startswith("c2_multimodal_channels_"):
        if protocol not in {"c2_multimodal_channels_v1", "c2_multimodal_channels_v2"}:
            raise ValueError(f"Unsupported C2 protocol: {protocol}")
        return True
    return False


def _validate_c2_images(plan, by_arm) -> None:
    """Missing images are a failed intervention, never a text-only fallback."""
    if plan.evaluation_panel.get("channels") != _C2_CHANNELS:
        raise ValueError("C2 requires the canonical C/D/E/G 0/2/2/4 panel mapping")
    if by_arm is None or set(by_arm) != {f"channel_{c}" for c in _C2_CHANNELS}:
        raise ValueError("C2 rendered image assets are missing or incomplete")
    for channel, expected in _C2_CHANNELS.items():
        parts = by_arm[f"channel_{channel}"]
        if [p.panel_id for p in parts] != expected:
            raise ValueError(f"C2 channel {channel} image IDs/count do not match the plan")
        for part in parts:
            with Image.open(BytesIO(part.png_bytes)) as png:
                if png.format != "PNG":
                    raise ValueError("C2 input must be PNG")
                png.verify()
    shared = {p.panel_id: p.sha256 for p in by_arm["channel_G"]}
    for parts in by_arm.values():
        if any(p.sha256 != shared[p.panel_id] for p in parts):
            raise ValueError("C2 shared panel bytes differ across channels")


def _write_c2_image_audit(audit_dir, by_arm, render_time_sec):
    directory = audit_dir / "c2_images"
    directory.mkdir(parents=True, exist_ok=True)
    for part in by_arm["channel_G"]:
        (directory / f"{part.panel_id}.png").write_bytes(part.png_bytes)
    atomic_write_json(directory / "manifest.json", {
        "schema_version": "atsolver-c2-rendered-inputs-v1",
        "shared_render_time_sec": render_time_sec,
        "channels": {arm: [{"panel_id": p.panel_id, "sha256": p.sha256,
                             "bytes": len(p.png_bytes)} for p in parts]
                     for arm, parts in by_arm.items()},
    })


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--allow-live-api", action="store_true")
    parser.add_argument(
        "--allow-development-draft",
        "--allow-draft-offline",
        dest="allow_development_draft",
        action="store_true",
        help="allow an unsealed development/corpus plan; never use for formal evaluation",
    )
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    plan = load_campaign_plan(args.plan, require_frozen=not args.allow_development_draft)
    if plan.single_tune_funnel_protocol is not None:
        raise SystemExit(
            "this plan binds the superseded single-tune funnel and is audit-only; "
            "rebuild the plan with sequential_atsolver_protocol"
        )
    runtime_snapshot = current_implementation_snapshot()
    if runtime_snapshot["snapshot_sha256"] != plan.protocol_sha256:
        raise SystemExit(
            "implementation snapshot mismatch before campaign execution: "
            f"plan={plan.protocol_sha256}, runtime={runtime_snapshot['snapshot_sha256']}, "
            f"module={Path(__file__).resolve()}"
        )
    f2_placebo_bank = _load_bound_f2_placebo_bank(plan=plan, plan_path=args.plan)
    rq3_m_control_bundle = _load_bound_rq3_m_control_bundle(
        plan=plan, plan_path=args.plan
    )
    numerical_calibration = (
        plan.evaluation_panel.get("pilot_role") == "numerical_contract_calibration"
    )
    if args.allow_development_draft and plan.purpose == "formal_evaluation":
        raise SystemExit("--allow-development-draft is forbidden for formal_evaluation plans")
    live_provider_required = plan_requires_live_provider(plan)
    if live_provider_required:
        if plan.provider.provider not in _LIVE_PROVIDERS:
            raise SystemExit(
                "live arms require a configured live provider; no hidden fallback is permitted"
            )
        if not args.allow_live_api:
            raise SystemExit(
                f"{plan.provider.provider} plans require --allow-live-api; "
                "no hidden offline fallback is permitted"
            )
        enable_live_api_for_process()
        authorization = live_provider_authorization(plan.provider.provider)
        if not authorization.authorized:
            raise SystemExit(
                authorization.skip_message
                or f"{plan.provider.provider} live provider is not authorized"
            )
    elif args.allow_live_api and plan.provider.provider == "scripted":
        raise SystemExit("--allow-live-api is invalid for a scripted campaign")

    if args.output_dir.exists() and any(args.output_dir.iterdir()) and not args.resume:
        raise SystemExit("output directory is not empty; use --resume for hash-verified campaign-level resume")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    artifact_index: dict[str, dict[str, str]] = {}
    integrity_violations: list[str] = []
    total_campaigns = sum(len(item.research_questions) * len(plan.seeds) for item in plan.workloads)
    completed_campaigns = 0
    resumed_campaigns = 0
    rerun_partial_campaigns = 0
    c2_render_cache: dict[str, tuple[dict[str, object], dict[str, list[ImagePart]], float]] = {}
    c4_context_cache: dict[
        tuple[str, int],
        tuple[dict[str, list[dict[str, object]] | None], dict[str, object]],
    ] = {}
    for workload_plan in plan.workloads:
        workload = workload_plan.workload
        for seed in plan.seeds:
            for rq in workload_plan.research_questions:
                campaign_id = f"{plan.plan_id}:{workload.workload_id}:{rq}:seed{seed}"
                safe_id = campaign_id.replace(":", "__")
                campaign_dir = args.output_dir / safe_id
                if args.resume and (campaign_dir / "private" / "campaign_completion.json").is_file():
                    try:
                        campaign, artifacts = load_completed_campaign(
                            campaign_dir,
                            expected_campaign_id=campaign_id,
                            expected_protocol_sha256=plan.protocol_sha256,
                        )
                    except ValueError as exc:
                        raise SystemExit(f"resume verification failed for {campaign_id}: {exc}") from exc
                    artifact_index[safe_id] = artifacts
                    integrity_violations.extend(
                        f"{campaign_id}:{item}" for item in campaign.integrity_violations
                    )
                    resumed_campaigns += 1
                    completed_campaigns += 1
                    _write_progress(
                        args.output_dir,
                        plan=plan,
                        total=total_campaigns,
                        completed=completed_campaigns,
                        resumed=resumed_campaigns,
                        rerun_partial=rerun_partial_campaigns,
                        current_campaign=campaign_id,
                    )
                    continue
                if args.resume and campaign_dir.exists():
                    rerun_partial_campaigns += 1
                audit_dir = campaign_dir / "private"
                audit_dir.mkdir(parents=True, exist_ok=True)
                os.environ["AGENTIC_SOLVER_PROVIDER_AUDIT_LOG"] = str(
                    (audit_dir / "provider_calls.append.jsonl").resolve()
                )
                os.environ["AGENTIC_SOLVER_RUNTIME_AUDIT_LOG"] = str(
                    (audit_dir / "runtime_events.append.jsonl").resolve()
                )
                render_statistics: dict[str, object] | None = None
                image_parts_by_arm: dict[str, list[ImagePart]] | None = None
                render_time_sec = 0.0
                retrieval_context_by_arm: dict[
                    str, list[dict[str, object]] | None
                ] | None = None
                retrieval_audit: dict[str, object] | None = None
                if (
                    rq == "RQ1"
                    and _is_c2_plan(plan)
                ):
                    if workload.workload_id not in c2_render_cache:
                        c2_render_cache[workload.workload_id] = _c2_render_assets(
                            plan, workload
                        )
                    (
                        render_statistics,
                        image_parts_by_arm,
                        render_time_sec,
                    ) = c2_render_cache[workload.workload_id]
                    _validate_c2_images(plan, image_parts_by_arm)
                    _write_c2_image_audit(audit_dir, image_parts_by_arm, render_time_sec)
                if (
                    rq == "RQ1"
                    and plan.evaluation_panel.get("comparison_protocol")
                    == "c4_retrieval_channels_v1"
                ):
                    cache_key = (workload.workload_id, seed)
                    if cache_key not in c4_context_cache:
                        c4_context_cache[cache_key] = build_c4_contexts(
                            plan=plan,
                            workload=workload,
                            plan_path=args.plan,
                            seed=seed,
                        )
                    retrieval_context_by_arm, retrieval_audit = c4_context_cache[
                        cache_key
                    ]
                factory = _proposer_factory(
                    plan,
                    seed=seed,
                    image_parts_by_arm=image_parts_by_arm,
                    render_time_sec=render_time_sec,
                )
                try:
                    if rq == "RQ1":
                        campaign = run_rq1_matched_campaign(
                            campaign_id=campaign_id,
                            protocol_sha256=plan.protocol_sha256,
                            workload=workload,
                            proposer_factory=factory,
                            horizon=_contract_limited_horizon(
                                plan.horizon,
                                workload.contract,
                            ),
                            best_of_n_width=plan.best_of_n_width,
                            seeded_repair_protocol=plan.seeded_repair_protocol,
                            sequential_atsolver_protocol=plan.sequential_atsolver_protocol,
                            epsilon_b=plan.epsilon_b,
                            worker_timeout_sec=plan.worker_timeout_sec,
                            random_seed=seed,
                            active_arms=plan.rq1_arms,
                            fixed_action_response=(
                                _action_json(workload_plan.fixed_action)
                                if workload_plan.fixed_action is not None
                                else None
                            ),
                            retrieval_context_by_arm=retrieval_context_by_arm,
                            retrieval_audit=retrieval_audit,
                            matrix_render_statistics=render_statistics,
                        )
                    elif rq == "RQ2_F2":
                        campaign = run_f2_fixed_parent_campaign(
                            campaign_id=campaign_id,
                            protocol_sha256=plan.protocol_sha256,
                            workload=workload,
                            fixed_parent_response=_action_json(workload_plan.fixed_action),
                            child_proposer_factory=factory,
                            placebo_public_result=dict(workload_plan.placebo_public_result or {}),
                            placebo_bank=f2_placebo_bank,
                            epsilon_b=plan.epsilon_b,
                            worker_timeout_sec=plan.worker_timeout_sec,
                            placebo_source_provenance_sha256=workload_plan.placebo_source_provenance_sha256,
                            arm_order_seed=seed,
                        )
                    elif rq == "RQ3_M":
                        campaign = run_rq3_m_campaign(
                            campaign_id=campaign_id,
                            protocol_sha256=plan.protocol_sha256,
                            workload=workload,
                            fixed_action_response=_action_json(workload_plan.fixed_action),
                            lifecycle_proposer=factory("lifecycle_aware"),
                            joint_proposer_factory=factory,
                            joint_horizon=plan.horizon,
                            best_of_n_width=plan.best_of_n_width,
                            seeded_repair_protocol=plan.seeded_repair_protocol,
                            sequential_atsolver_protocol=plan.sequential_atsolver_protocol,
                            rq3_control_proposers=_rq3_m_control_proposers(
                                plan=plan,
                                bundle=rq3_m_control_bundle,
                            ),
                            epsilon_b=plan.epsilon_b,
                            worker_timeout_sec=plan.worker_timeout_sec,
                            arm_order_seed=seed,
                            active_arms=(
                                (
                                    [
                                        "native_setup_per_rhs",
                                        "native_full_batch",
                                        "native_full_batch_verified_rhs_warm_start",
                                    ]
                                    if workload.contract.execution_platform
                                    == "autopcg_native_v1"
                                    else [
                                        "rebuild_every_rhs",
                                        "library_default_reuse",
                                        "validated_setup_reuse",
                                    ]
                                )
                                if numerical_calibration
                                else declared_active_arms(plan, "RQ3_M")
                            ),
                        )
                    elif rq == "RQ3_Q":
                        campaign = run_rq3_q_campaign(
                            campaign_id=campaign_id,
                            protocol_sha256=plan.protocol_sha256,
                            workload=workload,
                            fixed_action_response=_action_json(workload_plan.fixed_action),
                            policy_carryover_proposer=factory("policy_carryover"),
                            carryover_rebuild_proposer=factory("carryover_prespecified_rebuild"),
                            joint_proposer_factory=factory,
                            joint_horizon=plan.horizon,
                            best_of_n_width=plan.best_of_n_width,
                            seeded_repair_protocol=plan.seeded_repair_protocol,
                            sequential_atsolver_protocol=plan.sequential_atsolver_protocol,
                            prespecified_rebuild_rule=str(workload_plan.q_rebuild_rule),
                            epsilon_b=plan.epsilon_b,
                            worker_timeout_sec=plan.worker_timeout_sec,
                            arm_order_seed=seed,
                            active_arms=(
                                [
                                    "cold_static",
                                    "warm_start",
                                    "cross_matrix_setup_reuse",
                                    "setup_reuse_krylov_recycling",
                                ]
                                if numerical_calibration
                                else declared_active_arms(plan, "RQ3_Q")
                            ),
                        )
                    else:
                        if not plan.retrieval_corpus_path:
                            raise ValueError("RQ4 requires retrieval_corpus_path")
                        corpus_path = Path(plan.retrieval_corpus_path)
                        if not corpus_path.is_absolute():
                            corpus_path = args.plan.parent / corpus_path
                        corpus = load_frozen_corpus(corpus_path)
                        evaluation_hashes = set(workload.provenance_sha256s)
                        provenance_block_map = dict(
                            plan.evaluation_panel.get("rq4_provenance_block_map") or {}
                        )
                        evaluation_blocks = {
                            str(provenance_block_map[value])
                            for value in evaluation_hashes
                            if value in provenance_block_map
                        }
                        campaign = run_rq4_frozen_retrieval_campaign(
                            campaign_id=campaign_id,
                            protocol_sha256=plan.protocol_sha256,
                            workload=workload,
                            corpus=corpus,
                            evaluation_provenance_sha256s=evaluation_hashes,
                            evaluation_provenance_block_sha256s=evaluation_blocks,
                            proposer_factory=factory,
                            retrieval_limit=plan.retrieval_limit,
                            seed=seed,
                            epsilon_b=plan.epsilon_b,
                            worker_timeout_sec=plan.worker_timeout_sec,
                        )
                except ProviderInfrastructureError as exc:
                    incident_path = args.output_dir / "provider_infrastructure_failure.json"
                    atomic_write_json(
                        incident_path,
                        {
                            "status": "aborted_provider_infrastructure_failure",
                            "campaign_id": campaign_id,
                            "plan_id": plan.plan_id,
                            "plan_sha256": plan.plan_sha256,
                            "protocol_sha256": plan.protocol_sha256,
                            "provider_trace": exc.trace.model_dump(mode="json"),
                            "completed_campaign_count": completed_campaigns,
                            "scientific_interpretation": (
                                "provider access or local transport infrastructure is unavailable; "
                                "do not classify remaining workloads as model or solver failures"
                            ),
                        },
                    )
                    raise SystemExit(
                        f"provider infrastructure failure; campaign aborted: {incident_path}"
                    ) from exc
                campaign = campaign.model_copy(update={"evidence_tier": _evidence_tier(plan)})
                artifact_index[safe_id] = write_formal_campaign(campaign, campaign_dir)
                os.environ.pop("AGENTIC_SOLVER_PROVIDER_AUDIT_LOG", None)
                os.environ.pop("AGENTIC_SOLVER_RUNTIME_AUDIT_LOG", None)
                integrity_violations.extend(f"{campaign_id}:{item}" for item in campaign.integrity_violations)
                completed_campaigns += 1
                _write_progress(
                    args.output_dir,
                    plan=plan,
                    total=total_campaigns,
                    completed=completed_campaigns,
                    resumed=resumed_campaigns,
                    rerun_partial=rerun_partial_campaigns,
                    current_campaign=campaign_id,
                )

    index_payload = {
        "plan_id": plan.plan_id,
        "plan_sha256": plan.plan_sha256,
        "protocol_sha256": plan.protocol_sha256,
        "provider": plan.provider.model_dump(mode="json"),
        "campaign_count": len(artifact_index),
        "integrity_violations": integrity_violations,
        "artifacts": artifact_index,
        "live_api_enabled": bool(args.allow_live_api and live_provider_required),
        "api_key_recorded": False,
        "resumed_campaign_count": resumed_campaigns,
        "rerun_partial_campaign_count": rerun_partial_campaigns,
        "numerical_thread_environment": numeric_environment_snapshot(),
        "runtime_implementation_snapshot_sha256": runtime_snapshot["snapshot_sha256"],
        "runtime_module_path": str(Path(__file__).resolve()),
    }
    index_path = args.output_dir / "formal_campaign_index.json"
    atomic_write_json(index_path, index_payload)
    f2_campaigns = [key for key in artifact_index if "__RQ2_F2__" in key]
    if f2_campaigns:
        f2_dir = args.output_dir / "f2"
        f2_dir.mkdir(exist_ok=True)
        f2_violations = [item for item in integrity_violations if ":RQ2_F2:" in item]
        atomic_write_json(
            f2_dir / "integrity_gate.json",
            {
                "status": "pass" if not f2_violations else "fail",
                "campaign_count": len(f2_campaigns),
                "integrity_violations": f2_violations,
                "fixed_parent": True,
                "feedback_arms": ["none", "scalar", "structured", "placebo_structured"],
            },
        )
    print(json.dumps({"index": str(index_path), "campaign_count": len(artifact_index), "integrity_violations": len(integrity_violations)}, sort_keys=True))
    return 0 if not integrity_violations else 2


def _proposer_factory(
    plan: FormalCampaignPlan,
    *,
    seed: int,
    image_parts_by_arm: dict[str, list[ImagePart]] | None = None,
    render_time_sec: float = 0.0,
):
    is_c2 = _is_c2_plan(plan)
    if is_c2:
        _validate_c2_images(plan, image_parts_by_arm)
        if plan.provider.provider not in {"openai", "anthropic", "gemini"}:
            raise ValueError("C2 requires a vision-capable live provider")
    if plan.provider.provider == "scripted":
        response_count = _scripted_response_count(plan)
        return lambda arm: ScriptedFormalProposer(
            responses=[_default_scripted_action(arm)] * response_count
        )

    if not plan_requires_live_provider(plan):
        return lambda arm: DisabledLiveFormalProposer(
            reason=(
                "deterministic-only plan reached an unregistered live arm; "
                f"arm={arm}"
            )
        )

    provider = plan.provider.provider
    reader = PROVIDER_KEY_READERS.get(provider)
    if reader is None:
        raise RuntimeError(f"unsupported live provider: {provider}")
    key = reader()
    if key is None:
        raise RuntimeError(
            f"live {provider} campaign requires a process-level API key"
        )

    prompt_condition = resolve_live_prompt_condition(plan.evaluation_panel)

    def factory(arm: str):
        if is_c2 and arm not in image_parts_by_arm:
            raise ValueError(f"C2 received an undeclared arm: {arm}")
        if provider == "anthropic":
            client = AnthropicChatClient(
                api_key=key,
                model=plan.provider.model_id,
                temperature=plan.provider.temperature,
                max_output_tokens=plan.provider.max_completion_tokens,
                timeout_sec=plan.provider.timeout_sec,
                retry_policy=plan.provider.retry_policy,
                effort=plan.provider.effort,
                input_price_per_million_usd=plan.provider.input_price_per_million_usd,
                output_price_per_million_usd=plan.provider.output_price_per_million_usd,
                cache_read_price_per_million_usd=plan.provider.cache_read_price_per_million_usd,
                cache_creation_price_per_million_usd=plan.provider.cache_creation_price_per_million_usd,
                pricing_source=plan.provider.pricing_source,
                response_tool_call_adapter=project_formal_tool_call,
            )
            client.attach_images(
                list((image_parts_by_arm or {}).get(arm, [])),
                render_time_sec=render_time_sec,
                canonical_panel_order=(
                    list(plan.evaluation_panel["channels"]["G"])
                    if image_parts_by_arm is not None
                    else None
                ),
            )
        elif provider == "openai":
            client = OpenAIChatClient(
                api_key=key,
                model=plan.provider.model_id,
                temperature=plan.provider.temperature,
                max_output_tokens=plan.provider.max_completion_tokens,
                timeout_sec=plan.provider.timeout_sec,
                retry_policy=plan.provider.retry_policy,
                reasoning_effort=plan.provider.effort,
                input_price_per_million_usd=plan.provider.input_price_per_million_usd,
                output_price_per_million_usd=plan.provider.output_price_per_million_usd,
                cache_read_price_per_million_usd=plan.provider.cache_read_price_per_million_usd,
                cache_creation_price_per_million_usd=plan.provider.cache_creation_price_per_million_usd,
                pricing_source=plan.provider.pricing_source,
                response_tool_call_adapter=project_formal_tool_call,
            )
            client.attach_images(
                list((image_parts_by_arm or {}).get(arm, [])),
                render_time_sec=render_time_sec,
                canonical_panel_order=(
                    list(plan.evaluation_panel["channels"]["G"])
                    if image_parts_by_arm is not None
                    else None
                ),
            )
        elif provider == "gemini":
            client = GeminiChatClient(
                api_key=key,
                model=plan.provider.model_id,
                temperature=plan.provider.temperature,
                max_output_tokens=plan.provider.max_completion_tokens,
                timeout_sec=plan.provider.timeout_sec,
                retry_policy=plan.provider.retry_policy,
                thinking_level=plan.provider.thinking_level,
                input_price_per_million_usd=plan.provider.input_price_per_million_usd,
                output_price_per_million_usd=plan.provider.output_price_per_million_usd,
                pricing_source=plan.provider.pricing_source,
                response_tool_call_adapter=project_formal_tool_call,
            )
            client.attach_images(
                list((image_parts_by_arm or {}).get(arm, [])),
                render_time_sec=render_time_sec,
                canonical_panel_order=(
                    list(plan.evaluation_panel["channels"]["G"])
                    if image_parts_by_arm is not None
                    else None
                ),
            )
        else:
            client = MiniMaxChatClient(
                api_key=key,
                model=plan.provider.model_id,
                transport=plan.provider.transport,
                timeout_sec=plan.provider.timeout_sec,
                temperature=plan.provider.temperature,
                max_completion_tokens=plan.provider.max_completion_tokens,
                input_price_per_million_usd=plan.provider.input_price_per_million_usd,
                output_price_per_million_usd=plan.provider.output_price_per_million_usd,
                cache_read_price_per_million_usd=plan.provider.cache_read_price_per_million_usd,
                cache_creation_price_per_million_usd=plan.provider.cache_creation_price_per_million_usd,
                pricing_source=plan.provider.pricing_source,
                retry_policy=plan.provider.retry_policy,
                response_tool=formal_action_tool(),
                response_tool_call_adapter=project_formal_tool_call,
            )
        return ChatFormalProposer(
            client=client,
            arm_instruction=_arm_instruction(
                arm,
                prompt_condition=prompt_condition,
                comparison_protocol=str(
                    plan.evaluation_panel.get("comparison_protocol") or ""
                ),
            ),
            expert_prior_enabled=prompt_condition == "expert_guided",
        )

    return factory


def _c2_render_assets(
    plan: FormalCampaignPlan,
    workload,
) -> tuple[dict[str, object], dict[str, list[ImagePart]], float]:
    """Render once, then select pixels without perturbing numeric evidence."""

    if plan.provider.provider not in {"gemini", "anthropic", "openai"}:
        raise ValueError("C2 requires a frozen vision-capable provider")
    if plan.evaluation_panel.get("panel_identification_protocol") != (
        "shared_four_text_slots_then_selected_png_v1"
    ):
        raise ValueError("C2 panel-identification protocol is not frozen")
    started = time.perf_counter()
    case = materialize_case(workload.case_specs[0])
    views = render_views(
        case.A,
        bins=int(plan.evaluation_panel["renderer_bins"]),
        resolution=int(plan.evaluation_panel["renderer_resolution"]),
    )
    render_time_sec = time.perf_counter() - started
    available = {
        "structure_natural": views.structure_png,
        "structure_rcm": views.structure_rcm_png,
        "magnitude_positive": views.positive_png,
        "magnitude_negative": views.negative_png,
    }
    declared = dict(plan.evaluation_panel.get("channels") or {})
    if set(declared) != {"C", "D", "E", "G"}:
        raise ValueError("C2 channel declaration must be exactly C/D/E/G")
    by_arm: dict[str, list[ImagePart]] = {}
    for channel, panel_ids in declared.items():
        unknown = sorted(set(panel_ids) - set(available))
        if unknown:
            raise ValueError(f"C2 channel {channel} names unknown panels: {unknown}")
        by_arm[f"channel_{channel}"] = [
            ImagePart(panel_id=panel_id, png_bytes=available[panel_id])
            for panel_id in panel_ids
        ]
    _validate_c2_images(plan, by_arm)
    return dict(views.stats), by_arm, render_time_sec


def build_formal_proposer_factory(plan: FormalCampaignPlan, *, seed: int):
    """Public factory shared by hash-bound formal and RAG deployment entry points."""
    return _proposer_factory(plan, seed=seed)


def _scripted_response_count(plan: FormalCampaignPlan) -> int:
    """Cover the largest proposal horizon, including per-system Q decisions."""
    longest_q = max(
        (
            item.workload.contract.system_count
            for item in plan.workloads
            if item.workload.contract.regime == "Q"
        ),
        default=0,
    )
    candidates = [1, plan.horizon, plan.horizon + longest_q]
    best_of_n_width = getattr(plan, "best_of_n_width", None)
    if best_of_n_width is not None:
        candidates.append(int(best_of_n_width) * max(1, longest_q))
    seeded = getattr(plan, "seeded_repair_protocol", None)
    if seeded is not None:
        candidates.append(int(seeded.proposals_per_unit) * max(1, longest_q))
    return max(candidates)


def _contract_limited_horizon(
    method_horizon: int,
    contract: WorkloadContract,
) -> int:
    """Apply the method cap without exceeding either trusted contract budget."""
    if method_horizon < 1:
        raise ValueError("method horizon must be positive")
    return min(
        method_horizon,
        contract.proposal_budget,
        contract.trusted_execution_budget,
    )


def _evidence_tier(plan: FormalCampaignPlan) -> str:
    return {
        "development_pilot": "development",
        "experience_corpus_build": "experience_corpus",
        "formal_evaluation": "formal_evaluation",
    }[plan.purpose]


def _arm_instruction(
    arm: str,
    *,
    prompt_condition: str = "direct",
    comparison_protocol: str = "",
) -> str | None:
    if comparison_protocol in {
        "rq1_matched_feedback_v2",
        "rq1_matched_feedback_v3",
    } and arm in {
        "one_shot",
        "independent_best_of_n",
        "state_only_sequential",
        "scalar_sequential",
        "structured_free_parent",
    }:
        return (
            "Assigned matched-budget solver-configuration search: submit exactly one legal typed "
            "action or STOP per charged provider call. Contract feasibility is primary and measured "
            "deployment cost is secondary. Use only the public decision state supplied in this call; "
            "do not infer hidden outcomes, actions, or private numerical state. Never output multiple "
            "actions or invoke an implicit fallback."
        )
    instructions = {
        "structured_free_parent": (
            "Assigned adaptive intervention: use structured verified history for bounded global-local search. "
            "Treat each solver/preconditioner pair as a global branch and its scaling, iteration, and setup "
            "parameters as local repair. At every proposal, rank legal nonduplicate global and local revisions "
            "by expected contract feasibility using only the public profile and trusted history. Compare an "
            "untried legal pair when the current branch lacks evidence that a local correction can cross the "
            "contract threshold; retain the current pair when feedback supports a specific causal correction. "
            "On the last remaining slot, still choose the highest-feasibility revision rather than mechanically "
            "reserving it for either exploration or local tuning. Treat direct|none as an ordinary candidate "
            "only when publicly legal, never as an "
            "automatic fallback. STOP without an incumbent only when no legal executable pair or execution "
            "slot remains, or trusted diagnosis reports mathematical infeasibility or a terminal resource failure."
        ),
        "best_of_n_seeded_atsolver": (
            "Assigned seeded ATSolver intervention: first submit the declared number of independent typed "
            "candidates. After trusted ranking, use the complete current-unit seed and continuation history, "
            "the advisory diverse frontier, verifier feedback, diagnosis, incumbent, and remaining budget in "
            "search_protocol_state. Each paid continuation call must choose the best legal nonduplicate local "
            "repair, global branch change, verified cost refinement, or admissible STOP; the frontier does not "
            "lock the action to a branch. Do not infer hidden candidates or output multiple actions."
        ),
        "policy_carryover": (
            "Assigned Q intervention: propose one typed action for the current sequence position with "
            "initial_guess='zero' and setup_operation='rebuild'."
        ),
        "carryover_prespecified_rebuild": (
            "Assigned Q intervention: propose one typed action for the current sequence position with "
            "initial_guess='previous_verified_solution' and setup_operation='rebuild'. "
            "Trusted code independently verifies every warm-start source and rebuilds each system."
        ),
        "rq3m_joint_independent_best_of_n": (
            "Assigned M intervention: jointly tune solver, preconditioner parameters, and setup lifecycle. "
            "Each proposal is independent and receives no execution history; optimize the full multi-RHS batch."
        ),
        "rq3m_joint_one_shot": (
            "Assigned M one-shot intervention: submit exactly one typed solver, preconditioner, parameter, and "
            "setup-lifecycle action for the full multi-RHS batch without execution feedback."
        ),
        "rq3m_joint_structured": (
            "Assigned M intervention: jointly tune solver, preconditioner parameters, and setup lifecycle. "
            "Use structured verified history to revise the previous action and optimize the full multi-RHS batch. "
            "Treat solver/preconditioner pairs as global branches and parameter or lifecycle changes as local "
            "repair; compare legal nonduplicate global and local revisions by expected batch contract feasibility."
        ),
        "rq3m_joint_seeded_atsolver": (
            "Assigned seeded M intervention: independent roots each evaluate the isolated full multi-RHS batch. "
            "Then continue with the shared ATSolver controller using all trusted current-batch evidence and the "
            "advisory diverse frontier; dynamically choose repair, branch change, or verified cost refinement. "
            "Preserve same-matrix lifecycle rules and never carry candidate setup state across proposals."
        ),
        "rq3q_joint_independent_best_of_n": (
            "Assigned Q intervention: jointly tune solver, preconditioner parameters, initial guess, and rebuild "
            "lifecycle. Each proposal is independent and receives no execution history."
        ),
        "rq3q_joint_one_shot": (
            "Assigned Q one-shot intervention: submit exactly one typed action for the current sequence position "
            "without repair feedback; the trusted driver advances only after verifier acceptance."
        ),
        "rq3q_joint_structured": (
            "Assigned Q intervention: jointly tune solver, preconditioner parameters, initial guess, and rebuild "
            "lifecycle. Use structured verified history to revise the action for the current sequence position. "
            "Treat solver/preconditioner pairs as global branches and parameter or lifecycle changes as local "
            "repair; scope revisions to the current sequence position and compare legal nonduplicate global and "
            "local revisions by expected current-position contract feasibility."
        ),
        "rq3q_joint_seeded_atsolver": (
            "Assigned seeded Q intervention: run the declared independent roots for the current sequence position, "
            "then continue with the shared ATSolver controller using all trusted evidence from that position and "
            "the advisory diverse frontier. A trusted driver selects the lowest-cost verified candidate and commits "
            "it before advancing; do not use failure history from earlier positions."
        ),
    }
    arm_specific = instructions.get(arm)
    if prompt_condition == "direct":
        return arm_specific
    if prompt_condition != "expert_guided":
        raise ValueError(
            "expert_prior_condition must be direct or expert_guided"
        )
    return arm_specific


def _action_json(action: FormalActionProposal | None) -> str:
    if action is None:
        raise ValueError("prespecified action is missing")
    return action.model_dump_json()


def _load_bound_f2_placebo_bank(
    *,
    plan: FormalCampaignPlan,
    plan_path: Path,
) -> FrozenPlaceboBank | None:
    questions = {
        question
        for workload_plan in plan.workloads
        for question in workload_plan.research_questions
    }
    if "RQ2_F2" not in questions:
        return None
    if not plan.f2_placebo_bank_path:
        if plan.purpose == "formal_evaluation":
            raise SystemExit("formal RQ2 requires a frozen feedback bank")
        return None
    bank_path = Path(plan.f2_placebo_bank_path)
    if not bank_path.is_absolute():
        bank_path = plan_path.resolve().parent / bank_path
    bank = FrozenPlaceboBank.model_validate_json(
        bank_path.read_text(encoding="utf-8")
    )
    if not verify_placebo_bank(bank):
        raise SystemExit("RQ2 feedback bank hash verification failed")
    expected = (
        plan.artifact_bindings.f2_placebo_bank_sha256
        if plan.artifact_bindings is not None
        else plan.evaluation_panel.get("placebo_bank_sha256")
    )
    if expected is not None and bank.bank_sha256 != expected:
        raise SystemExit("RQ2 feedback bank does not match the campaign plan")
    return bank


def _load_bound_rq3_m_control_bundle(
    *, plan: FormalCampaignPlan, plan_path: Path
) -> FrozenRQ3MControlBundle | None:
    active = set(declared_active_arms(plan, "RQ3_M") or [])
    required = active & {
        "frozen_expert_break_even",
        "supervised_ranker",
        "model_based_search",
    }
    if not required:
        return None
    if not plan.rq3_m_control_bundle_path:
        raise SystemExit("primary RQ3-M requires a frozen development control bundle")
    bundle_path = Path(plan.rq3_m_control_bundle_path)
    if not bundle_path.is_absolute():
        bundle_path = plan_path.resolve().parent / bundle_path
    bundle = load_frozen_rq3_m_control_bundle(bundle_path)
    expected = (
        plan.artifact_bindings.rq3_m_control_bundle_sha256
        if plan.artifact_bindings is not None
        else None
    )
    if expected is not None and bundle.artifact_sha256 != expected:
        raise SystemExit("RQ3-M control bundle does not match the campaign plan")
    return bundle


def _rq3_m_control_proposers(
    *, plan: FormalCampaignPlan, bundle: FrozenRQ3MControlBundle | None
) -> dict[str, FormalProposer]:
    active = declared_active_arms(plan, "RQ3_M") or []
    proposers: dict[str, FormalProposer] = {}
    for arm_id in active:
        if arm_id.startswith(RQ3_M_PORTFOLIO_PROBE_PREFIX):
            action_id = arm_id.removeprefix(RQ3_M_PORTFOLIO_PROBE_PREFIX)
            proposers[arm_id] = NativeRQ3MPortfolioProposer(action_id=action_id)
    if bundle is not None:
        proposers.update(
            {
                "frozen_expert_break_even": FrozenRQ3MExpertProposer(bundle),
                "supervised_ranker": FrozenRQ3MRankerProposer(bundle),
                "model_based_search": FrozenRQ3MModelSearchProposer(bundle),
            }
        )
    return proposers


def _default_scripted_action(arm: str | None = None) -> str:
    initial_guess = (
        "previous_verified_solution"
        if arm in {
            "carryover_prespecified_rebuild",
            "rq3q_joint_structured",
        }
        else "zero"
    )
    setup_operation = (
        "reuse_same_matrix"
        if arm in {
            "lifecycle_aware",
            "rq3m_joint_independent_best_of_n",
            "rq3m_joint_one_shot",
            "rq3m_joint_structured",
            "rq3m_joint_seeded_atsolver",
        }
        else "rebuild"
        if arm
        in {
            "policy_carryover",
            "carryover_prespecified_rebuild",
            "rq3q_joint_independent_best_of_n",
            "rq3q_joint_one_shot",
            "rq3q_joint_structured",
            "rq3q_joint_seeded_atsolver",
        }
        else "build"
    )
    return json.dumps(
        {
            "kind": "action",
            "action": {
                "solver": "gmres",
                "preconditioner": "none",
                "backend": "scipy",
                "scaling": "none",
                "restart": 40,
                "maxiter": 1000,
                "tolerance_hint": None,
                "preconditioner_options": {},
            },
            "lifecycle": {
                "initial_guess": initial_guess,
                "setup_operation": setup_operation,
            },
        },
        sort_keys=True,
    )


def _write_progress(
    output_dir: Path,
    *,
    plan: FormalCampaignPlan,
    total: int,
    completed: int,
    resumed: int,
    rerun_partial: int,
    current_campaign: str,
) -> None:
    atomic_write_json(
        output_dir / "formal_campaign_progress.json",
        {
            "status": "complete" if completed == total else "running",
            "plan_id": plan.plan_id,
            "plan_sha256": plan.plan_sha256,
            "protocol_sha256": plan.protocol_sha256,
            "total_campaigns": total,
            "completed_campaigns": completed,
            "resumed_campaigns": resumed,
            "rerun_partial_campaigns": rerun_partial,
            "current_campaign": current_campaign,
        },
    )


if __name__ == "__main__":
    raise SystemExit(main())

"""Run one frozen compatible-RAG workload as non-efficacy deployment evidence."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from agentic_solver.cli.run_formal_campaign import build_formal_proposer_factory
from agentic_solver.cli.snapshot_formal_implementation import current_implementation_snapshot
from agentic_solver.config import enable_live_api_for_process, live_provider_authorization
from agentic_solver.formal_protocol.campaign_plan import load_campaign_plan
from agentic_solver.formal_protocol.environment import configure_deterministic_numeric_environment
from agentic_solver.formal_protocol.experiments import run_frozen_rag_deployment_campaign
from agentic_solver.formal_protocol.frozen_memory import load_frozen_corpus
from agentic_solver.formal_protocol.rag_audit import audit_formal_rag_artifacts
from agentic_solver.formal_protocol.reporting import atomic_write_json, write_formal_campaign
from agentic_solver.formal_protocol.proposer import ProviderInfrastructureError
from agentic_solver.formal_protocol.native_execution import (
    NativeDriverSettings,
    validate_native_driver_binding,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--population", type=Path, required=True)
    parser.add_argument("--workload-id", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--allow-live-api", action="store_true")
    args = parser.parse_args(argv)

    configure_deterministic_numeric_environment()
    plan = load_campaign_plan(args.plan, require_frozen=True)
    snapshot = current_implementation_snapshot()
    if snapshot["snapshot_sha256"] != plan.protocol_sha256:
        raise SystemExit(
            "implementation snapshot mismatch before RAG deployment: "
            f"plan={plan.protocol_sha256}, runtime={snapshot['snapshot_sha256']}"
        )
    if plan.purpose != "formal_evaluation":
        raise SystemExit("RAG deployment requires a frozen formal_evaluation plan")
    if not plan.retrieval_corpus_path:
        raise SystemExit("RAG deployment requires retrieval_corpus_path")
    if any(
        item.workload.contract.execution_platform != "autopcg_native_v1"
        for item in plan.workloads
    ):
        raise SystemExit("RAG deployment plan must use only autopcg_native_v1")
    if os.environ.get("ATSOLVER_NATIVE_RESOURCE_MODE") != "formal":
        raise SystemExit("formal RAG deployment requires native formal resource mode")
    native_settings = NativeDriverSettings.from_environment(
        Path(__file__).resolve().parents[3]
    )
    native_settings.validate_for_backends(
        sorted(
            {
                backend
                for item in plan.workloads
                for backend in item.workload.contract.available_backends
            }
        )
    )
    try:
        validate_native_driver_binding(
            dict(plan.evaluation_panel.get("native_driver_binding") or {}),
            native_settings,
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    artifact_audit = audit_formal_rag_artifacts(
        corpus_path=_resolve_corpus_path(args.plan, plan.retrieval_corpus_path),
        population_path=args.population,
        plan_path=args.plan,
    )
    if artifact_audit["status"] != "pass":
        raise SystemExit("RAG artifact audit failed; no provider call was made")

    candidates = [
        item
        for item in plan.workloads
        if item.workload.workload_id == args.workload_id
        and item.research_questions == ["RQ4"]
    ]
    if len(candidates) != 1:
        raise SystemExit("workload-id must identify exactly one RQ4 workload in the plan")
    seed = plan.seeds[0] if args.seed is None else args.seed
    if seed not in plan.seeds:
        raise SystemExit("deployment seed must be one of the frozen plan seeds")

    if plan.provider.provider == "minimax":
        if not args.allow_live_api:
            raise SystemExit("MiniMax deployment requires --allow-live-api")
        enable_live_api_for_process()
        authorization = live_provider_authorization("minimax")
        if not authorization.authorized:
            raise SystemExit(authorization.skip_message or "MiniMax is not authorized")
    elif args.allow_live_api:
        raise SystemExit("--allow-live-api is invalid for a scripted deployment")

    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise SystemExit("deployment output directory must be empty")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    private_dir = args.output_dir / "private"
    private_dir.mkdir(exist_ok=True)
    os.environ["AGENTIC_SOLVER_PROVIDER_AUDIT_LOG"] = str(
        (private_dir / "provider_calls.append.jsonl").resolve()
    )
    os.environ["AGENTIC_SOLVER_RUNTIME_AUDIT_LOG"] = str(
        (private_dir / "runtime_events.append.jsonl").resolve()
    )
    try:
        workload = candidates[0].workload
        block_map = {
            str(key): str(value)
            for key, value in dict(
                plan.evaluation_panel.get("rq4_provenance_block_map") or {}
            ).items()
        }
        query_hashes = set(workload.provenance_sha256s)
        query_blocks = {
            block_map[value] for value in query_hashes if value in block_map
        }
        try:
            campaign = run_frozen_rag_deployment_campaign(
                campaign_id=f"{plan.plan_id}:{workload.workload_id}:RAG_DEPLOY:seed{seed}",
                protocol_sha256=plan.protocol_sha256,
                workload=workload,
                corpus=load_frozen_corpus(
                    _resolve_corpus_path(args.plan, plan.retrieval_corpus_path)
                ),
                query_provenance_sha256s=query_hashes,
                query_provenance_block_sha256s=query_blocks,
                proposer=build_formal_proposer_factory(plan, seed=seed)(
                    "rq4_compatible"
                ),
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
                    "plan_id": plan.plan_id,
                    "plan_sha256": plan.plan_sha256,
                    "protocol_sha256": plan.protocol_sha256,
                    "provider_trace": exc.trace.model_dump(mode="json"),
                    "scientific_interpretation": (
                        "deployment infrastructure failure; not a retrieval, model, or solver failure"
                    ),
                },
            )
            raise SystemExit(
                f"provider infrastructure failure; deployment aborted: {incident_path}"
            ) from exc
        artifacts = write_formal_campaign(campaign, args.output_dir)
        atomic_write_json(args.output_dir / "RAG_ARTIFACT_AUDIT.json", artifact_audit)
    finally:
        os.environ.pop("AGENTIC_SOLVER_PROVIDER_AUDIT_LOG", None)
        os.environ.pop("AGENTIC_SOLVER_RUNTIME_AUDIT_LOG", None)

    print(
        json.dumps(
            {
                "output": str(args.output_dir),
                "campaign_id": campaign.campaign_id,
                "satisfied": bool(
                    campaign.arm_results["rag_compatible_deployment"][0].result
                    and campaign.arm_results["rag_compatible_deployment"][0].result.satisfied
                ),
                "eligibility_status": campaign.eligibility_status,
                "eligibility_reason": campaign.eligibility_reason,
                "artifact_count": len(artifacts),
            },
            sort_keys=True,
        )
    )
    return 0 if not campaign.integrity_violations else 2


def _resolve_corpus_path(plan_path: Path, corpus_path: str) -> Path:
    path = Path(corpus_path)
    return path if path.is_absolute() else (plan_path.parent / path).resolve()


if __name__ == "__main__":
    raise SystemExit(main())

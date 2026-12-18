#!/usr/bin/env python3
"""Freeze development-only RQ3-M controls and bind the primary plan candidate."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from agentic_solver.formal_protocol.campaign_plan import (
    bind_campaign_plan,
    load_campaign_plan,
)
from agentic_solver.formal_protocol.final_study import (
    FinalStudySpec,
    load_final_study_spec,
)
from agentic_solver.formal_protocol.manifest import canonical_sha256
from agentic_solver.formal_protocol.advisor_population import (
    advisor_population_identity_sha256,
    advisor_population_violations,
    is_advisor_population,
)
from agentic_solver.formal_protocol.reporting import (
    atomic_write_json,
    load_completed_campaign_path,
)
from agentic_solver.formal_protocol.rq3_m_controls import (
    RQ3_M_PORTFOLIO_PROBE_PREFIX,
    RQ3MDevelopmentObservation,
    build_frozen_rq3_m_control_bundle,
    rq3_m_public_features,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--source-plan", type=Path, required=True)
    parser.add_argument("--source-campaign-root", type=Path, required=True)
    parser.add_argument("--source-population", type=Path, required=True)
    parser.add_argument("--primary-template", type=Path, required=True)
    parser.add_argument("--output-bundle", type=Path, required=True)
    parser.add_argument("--output-plan", type=Path, required=True)
    parser.add_argument("--study-spec", type=Path)
    parser.add_argument("--output-spec", type=Path)
    parser.add_argument("--output-label", default="rq3m-controls")
    parser.add_argument("--ridge-penalty", type=float, default=1.0)
    parser.add_argument("--expert-minimum-acceptance-rate", type=float, default=0.5)
    parser.add_argument("--crossover-rhs-count-min", type=int, default=2)
    parser.add_argument("--crossover-rhs-count-max", type=int, default=32)
    parser.add_argument("--minimum-feasible-class-groups", type=int, default=3)
    parser.add_argument("--minimum-crossover-groups", type=int, default=2)
    args = parser.parse_args(argv)

    if (args.study_spec is None) != (args.output_spec is None):
        raise SystemExit("--study-spec and --output-spec must be supplied together")

    source_plan = load_campaign_plan(args.source_plan, require_frozen=True)
    primary = load_campaign_plan(args.primary_template, require_frozen=False)
    if source_plan.purpose != "development_pilot":
        raise SystemExit("RQ3-M control source must be a development plan")
    if primary.purpose != "formal_evaluation":
        raise SystemExit("RQ3-M primary template must be a formal-evaluation plan")
    if source_plan.protocol_sha256 != primary.protocol_sha256:
        raise SystemExit("RQ3-M source and primary plans must bind the same implementation")

    population = json.loads(args.source_population.read_text(encoding="utf-8"))
    if is_advisor_population(population):
        violations = advisor_population_violations(
            population, allowed_statuses={"frozen"}
        )
        if violations:
            raise SystemExit(
                "RQ3-M advisor development population is invalid: "
                + ";".join(violations)
            )
        population_sha256 = advisor_population_identity_sha256(population)
    else:
        population_sha256 = str(population.get("artifact_sha256") or "")
        if canonical_sha256(
            {key: value for key, value in population.items() if key != "artifact_sha256"}
        ) != population_sha256:
            raise SystemExit("RQ3-M development population seal is invalid")

    expected_campaigns = len(source_plan.workloads) * len(source_plan.seeds)
    expected_workload_sha256s = {
        canonical_sha256(item.workload) for item in source_plan.workloads
    }
    expected_arm_ids = {
        str(arm_id)
        for arm_id in source_plan.evaluation_panel["active_agent_arms"]["RQ3_M"]
    }
    expected_result_counts = {
        (workload_sha256, arm_id)
        for workload_sha256 in expected_workload_sha256s
        for arm_id in expected_arm_ids
    }
    campaign_paths = sorted(args.source_campaign_root.glob("**/private/campaign.json"))
    if len(campaign_paths) != expected_campaigns:
        raise SystemExit(
            f"RQ3-M source is incomplete: expected {expected_campaigns}, found {len(campaign_paths)}"
        )
    observations = []
    observed_result_counts: Counter[tuple[str, str]] = Counter()
    campaign_hashes = []
    source_provenance = set()
    for path in campaign_paths:
        campaign, _ = load_completed_campaign_path(path)
        if campaign.protocol_sha256 != source_plan.protocol_sha256:
            raise SystemExit("RQ3-M source campaign implementation hash mismatch")
        if campaign.integrity_violations:
            raise SystemExit(f"RQ3-M source integrity violation: {campaign.campaign_id}")
        if len(campaign.private_workloads) != 1:
            raise SystemExit("RQ3-M source campaign must contain exactly one workload")
        workload = campaign.private_workloads[0]
        workload_sha256 = canonical_sha256(workload)
        if workload_sha256 not in expected_workload_sha256s:
            raise SystemExit("RQ3-M source campaign contains an unplanned workload")
        campaign_sha256 = canonical_sha256(campaign)
        campaign_hashes.append(campaign_sha256)
        source_provenance.update(workload.provenance_sha256s)
        if set(campaign.arm_results) != expected_arm_ids:
            raise SystemExit("RQ3-M source campaign does not contain the exact probe arms")
        for arm_id, isolated_rows in campaign.arm_results.items():
            if not arm_id.startswith(RQ3_M_PORTFOLIO_PROBE_PREFIX):
                raise SystemExit(f"unexpected RQ3-M source arm: {arm_id}")
            action_id = arm_id.removeprefix(RQ3_M_PORTFOLIO_PROBE_PREFIX)
            if len(isolated_rows) != 1:
                raise SystemExit("RQ3-M source probe arm must have exactly one isolated run")
            for isolated in isolated_rows:
                result = isolated.result
                if result is None:
                    raise SystemExit(f"RQ3-M source worker failure: {campaign.campaign_id}:{arm_id}")
                key = (workload_sha256, arm_id)
                observed_result_counts[key] += 1
                if observed_result_counts[key] > len(source_plan.seeds):
                    raise SystemExit(
                        "duplicate RQ3-M development workload/arm/repetition result"
                    )
                if result.run.terminal_outcome == "not_applicable":
                    continue
                if not result.public_cards:
                    raise SystemExit("RQ3-M source result is missing its public card")
                executions = result.run.executions
                observations.append(
                    RQ3MDevelopmentObservation(
                        source_campaign_sha256=campaign_sha256,
                        source_workload_sha256=workload_sha256,
                        source_provenance_sha256s=list(workload.provenance_sha256s),
                        action_id=action_id,
                        public_features=rq3_m_public_features(result.public_cards[0]),
                        accepted=result.satisfied,
                        achieved_coverage=max(
                            [float(row.achieved_coverage or 0.0) for row in executions]
                            or [0.0]
                        ),
                        setup_time_sec=sum(float(row.setup_time_sec or 0.0) for row in executions),
                        solve_time_sec=sum(float(row.solve_time_sec or 0.0) for row in executions),
                        verify_time_sec=sum(float(row.verify_time_sec or 0.0) for row in executions),
                        peak_rss_bytes=max(
                            [int(row.peak_rss_bytes or 0) for row in executions] or [0]
                        ),
                    )
                )
    missing = sorted(
        key
        for key in expected_result_counts
        if observed_result_counts[key] != len(source_plan.seeds)
    )
    if missing:
        raise SystemExit(f"RQ3-M development evidence is incomplete: {missing[:3]}")

    primary_provenance = {
        value
        for item in primary.workloads
        for value in item.workload.provenance_sha256s
    }
    overlap = sorted(source_provenance & primary_provenance)
    if overlap:
        raise SystemExit(f"RQ3-M development/evaluation provenance overlap: {overlap[:3]}")

    bundle = build_frozen_rq3_m_control_bundle(
        observations,
        source_plan_sha256=str(source_plan.plan_sha256),
        source_evidence_sha256=canonical_sha256(sorted(campaign_hashes)),
        source_population_sha256=population_sha256,
        ridge_penalty=args.ridge_penalty,
        expert_minimum_acceptance_rate=args.expert_minimum_acceptance_rate,
        crossover_rhs_count_min=args.crossover_rhs_count_min,
        crossover_rhs_count_max=args.crossover_rhs_count_max,
        minimum_feasible_class_groups=args.minimum_feasible_class_groups,
        minimum_crossover_groups=args.minimum_crossover_groups,
    )
    atomic_write_json(args.output_bundle, bundle.model_dump(mode="json"))
    try:
        relative_bundle = str(
            args.output_bundle.resolve().relative_to(args.output_plan.parent.resolve())
        )
    except ValueError:
        relative_bundle = str(args.output_bundle.resolve())
    panel = {
        **dict(primary.evaluation_panel),
        "execution_readiness": "runnable_after_core_artifact_sealing",
        "rq3_m_control_bundle_sha256": bundle.artifact_sha256,
        "rq3_m_control_source_plan_sha256": source_plan.plan_sha256,
        "rq3_m_control_source_population_sha256": population_sha256,
        "rq3_m_control_source_evidence_sha256": bundle.source_evidence_sha256,
        "rq3_m_development_tradeoff_audit": (
            bundle.development_tradeoff_audit.model_dump(mode="json")
        ),
    }
    successor = bind_campaign_plan(
        primary.model_copy(
            update={
                "rq3_m_control_bundle_path": relative_bundle,
                "evaluation_panel": panel,
                "artifact_bindings": None,
                "plan_sha256": None,
            }
        )
    )
    atomic_write_json(args.output_plan, successor.model_dump(mode="json"))
    successor_spec_path = None
    if args.study_spec is not None:
        study_spec = load_final_study_spec(args.study_spec)
        successor_spec = rq3_m_successor_study_spec(
            source=study_spec,
            rq3_candidate=args.output_plan,
            repo_root=args.repo_root.resolve(),
            output_label=args.output_label,
        )
        successor_spec_path = args.output_spec
        atomic_write_json(
            successor_spec_path,
            json.loads(successor_spec.model_dump_json()),
        )
    print(
        json.dumps(
            {
                "control_bundle": str(args.output_bundle),
                "control_bundle_sha256": bundle.artifact_sha256,
                "primary_plan": str(args.output_plan),
                "primary_plan_sha256": successor.plan_sha256,
                "successor_study_spec": (
                    str(successor_spec_path)
                    if successor_spec_path is not None
                    else None
                ),
                "development_observations": len(observations),
                "development_tradeoff_audit": (
                    bundle.development_tradeoff_audit.model_dump(mode="json")
                ),
            },
            sort_keys=True,
        )
    )
    return 0


def rq3_m_successor_study_spec(
    *,
    source: FinalStudySpec,
    rq3_candidate: Path,
    repo_root: Path,
    output_label: str,
) -> FinalStudySpec:
    """Bind the audited RQ3-M candidate without mutating other checkpoints."""

    jobs = []
    for job in source.jobs:
        if job.job_id == "mechanism_rq3_m_amortization":
            jobs.append(
                job.model_copy(
                    update={
                        "candidate_plan": _path_for_spec(
                            rq3_candidate, repo_root
                        ),
                        "frozen_plan": None,
                        "dependencies": ["rq3_m_control_calibration"],
                        "blocked_reason": None,
                    }
                )
            )
        else:
            jobs.append(job)
    # Keep one study identity across the checkpoint chain so completion
    # markers from earlier jobs remain verifiable under the successor spec.
    return source.model_copy(update={"jobs": jobs})


def _path_for_spec(path: Path, root: Path) -> str:
    try:
        return str(path.resolve().relative_to(root))
    except ValueError:
        return str(path.resolve())


if __name__ == "__main__":
    raise SystemExit(main())

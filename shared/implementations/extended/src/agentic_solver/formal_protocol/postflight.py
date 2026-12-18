"""Fail-closed postflight checks for a completed final-native campaign tree."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from agentic_solver.cli.snapshot_formal_implementation import build_implementation_snapshot
from agentic_solver.formal_protocol.campaign_plan import load_campaign_plan
from agentic_solver.formal_protocol.cost_estimator import estimate_campaign_cost
from agentic_solver.formal_protocol.metric_registry import formal_metric_registry
from agentic_solver.formal_protocol.reporting import load_completed_campaign


_REQUIRED_AGGREGATE_ARTIFACTS = (
    "formal_evaluation_summary.json",
    "formal_metric_registry.json",
    "paired_comparisons.json",
    "private_run_metrics.csv",
    "public_run_metrics.csv",
)


def audit_final_native_campaign_tree(
    *,
    plan_path: Path,
    campaigns_dir: Path,
    aggregate_dir: Path,
    repo_root: Path,
) -> dict[str, Any]:
    plan = load_campaign_plan(plan_path, require_frozen=False)
    expected = {
        f"{plan.plan_id}:{item.workload.workload_id}:{rq}:seed{seed}": item
        for item in plan.workloads
        for seed in plan.seeds
        for rq in item.research_questions
    }
    checks: list[dict[str, Any]] = []

    def check(name: str, passed: bool, detail: Any) -> None:
        checks.append({"name": name, "passed": bool(passed), "detail": detail})

    index_path = campaigns_dir / "formal_campaign_index.json"
    index = _load_json(index_path) if index_path.is_file() else {}
    check("index_exists", index_path.is_file(), str(index_path))
    check("plan_hash", index.get("plan_sha256") == plan.plan_sha256, index.get("plan_sha256"))
    check(
        "protocol_hash",
        index.get("protocol_sha256") == plan.protocol_sha256,
        index.get("protocol_sha256"),
    )
    runtime_hash = build_implementation_snapshot(
        repo_root=repo_root,
        label="final-native-postflight",
    )["snapshot_sha256"]
    check("runtime_implementation_hash", runtime_hash == plan.protocol_sha256, runtime_hash)
    check(
        "index_runtime_implementation_hash",
        index.get("runtime_implementation_snapshot_sha256") == plan.protocol_sha256,
        index.get("runtime_implementation_snapshot_sha256"),
    )
    check("campaign_count", index.get("campaign_count") == len(expected), index.get("campaign_count"))
    check("index_integrity", not index.get("integrity_violations"), index.get("integrity_violations", []))
    check("api_key_not_recorded", index.get("api_key_recorded") is False, index.get("api_key_recorded"))

    violations: list[str] = []
    observed_ids: set[str] = set()
    counts: Counter[str] = Counter()
    provider_statuses: Counter[str] = Counter()
    failure_labels: Counter[str] = Counter()
    native_exitcodes: Counter[str] = Counter()
    for campaign_id, workload_plan in expected.items():
        campaign_dir = campaigns_dir / campaign_id.replace(":", "__")
        try:
            campaign, _ = load_completed_campaign(
                campaign_dir,
                expected_campaign_id=campaign_id,
                expected_protocol_sha256=str(plan.protocol_sha256),
            )
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            violations.append(f"{campaign_id}:campaign_load:{type(exc).__name__}:{exc}")
            continue
        observed_ids.add(campaign.campaign_id)
        violations.extend(f"{campaign_id}:integrity:{item}" for item in campaign.integrity_violations)
        summary_budgets = {
            row.arm_id: (
                row.declared_proposal_budget,
                row.declared_trusted_execution_budget,
            )
            for row in campaign.summaries
        }
        for arm_id, isolated_rows in campaign.arm_results.items():
            for isolated in isolated_rows:
                counts["runs"] += 1
                if isolated.worker_error is not None or isolated.result is None:
                    violations.append(
                        f"{campaign_id}:{arm_id}:worker_error:{isolated.worker_error or 'missing_result'}"
                    )
                    continue
                result = isolated.result
                run = result.run
                proposals = run.proposals
                executions = run.executions
                counts["logical_proposal_slots"] += len(proposals)
                counts["trusted_execution_opportunities"] += len(executions)
                counts["backend_member_solve_opportunities"] += len(result.member_feedback)
                counts["provider_calls"] += sum(
                    item.proposal_origin == "live_provider" for item in proposals
                )
                counts["malformed_proposals"] += sum(
                    item.parse_status != "valid" for item in proposals
                )
                counts["illegal_proposals"] += sum(
                    item.legality_status == "illegal" for item in proposals
                )
                counts["accepted_executions"] += sum(item.accepted for item in executions)
                for item in proposals:
                    provider_statuses[str(item.provider_status or "not_applicable")] += 1
                for item in executions:
                    failure_labels[str(item.failure_label or "none")] += 1
                    if item.action_worker_exitcode not in (None, 0):
                        native_exitcodes[str(item.action_worker_exitcode)] += 1
                proposal_budget, execution_budget = summary_budgets.get(arm_id, (None, None))
                violations.extend(
                    _run_violations(
                        result=result,
                        contract=workload_plan.workload.contract,
                        proposal_budget=proposal_budget,
                        execution_budget=execution_budget,
                        prefix=f"{campaign_id}:{arm_id}",
                    )
                )

    check(
        "campaign_id_set",
        observed_ids == set(expected),
        {
            "missing": sorted(set(expected) - observed_ids),
            "extra": sorted(observed_ids - set(expected)),
        },
    )
    estimate = estimate_campaign_cost(plan)
    upper = Counter(estimate["assigned_upper_bounds"])
    bound_detail = {
        key: {"observed": int(counts[key]), "upper_bound": int(upper[key])}
        for key in (
            "provider_calls",
            "logical_proposal_slots",
            "trusted_execution_opportunities",
            "backend_member_solve_opportunities",
        )
    }
    check(
        "assigned_budget_upper_bounds",
        all(row["observed"] <= row["upper_bound"] for row in bound_detail.values()),
        bound_detail,
    )
    check("campaign_semantics", not violations, violations[:100])
    missing_aggregate = [
        name for name in _REQUIRED_AGGREGATE_ARTIFACTS if not (aggregate_dir / name).is_file()
    ]
    check("aggregate_artifacts", not missing_aggregate, missing_aggregate)
    registry = formal_metric_registry()
    metric_ids = [row["metric_id"] for row in registry["metrics"]]
    registry_detail = {
        "declared_count": registry.get("metric_count"),
        "observed_count": len(metric_ids),
        "unique_count": len(set(metric_ids)),
        "schema_version": registry.get("schema_version"),
    }
    check(
        "canonical_metric_registry",
        registry_detail["declared_count"]
        == registry_detail["observed_count"]
        == registry_detail["unique_count"],
        registry_detail,
    )

    passed = all(item["passed"] for item in checks)
    return {
        "schema_version": "final-native-postflight-v1",
        "status": "passed" if passed else "failed",
        "plan_sha256": plan.plan_sha256,
        "protocol_sha256": plan.protocol_sha256,
        "campaign_count": len(observed_ids),
        "observed_counts": dict(sorted(counts.items())),
        "provider_statuses": dict(sorted(provider_statuses.items())),
        "failure_labels": dict(sorted(failure_labels.items())),
        "native_exitcodes": dict(sorted(native_exitcodes.items())),
        "checks_passed": sum(item["passed"] for item in checks),
        "checks_total": len(checks),
        "checks": checks,
    }


def _run_violations(
    *, result, contract, proposal_budget: int | None, execution_budget: int | None, prefix: str
) -> list[str]:
    violations: list[str] = []
    run = result.run
    if [item.proposal_index for item in run.proposals] != list(range(len(run.proposals))):
        violations.append(f"{prefix}:proposal_indices_not_contiguous")
    if [item.execution_index for item in run.executions] != list(range(len(run.executions))):
        violations.append(f"{prefix}:execution_indices_not_contiguous")
    if proposal_budget is None or len(run.proposals) > proposal_budget:
        violations.append(f"{prefix}:proposal_budget_exceeded_or_missing")
    if execution_budget is None or len(run.executions) > execution_budget:
        violations.append(f"{prefix}:execution_budget_exceeded_or_missing")
    proposals = {item.proposal_index: item for item in run.proposals}
    accepted_action_sha256s = {
        item.action_sha256 for item in run.executions if item.accepted
    }
    for execution in run.executions:
        source = proposals.get(execution.source_proposal_index)
        if source is None or source.terminal_outcome != "authorized":
            violations.append(f"{prefix}:execution_without_authorized_proposal")
        if execution.accepted and execution.failure_label not in {None, "none"}:
            violations.append(f"{prefix}:accepted_execution_has_failure_label")
        if not execution.accepted and execution.failure_label in {None, "none", "accepted"}:
            violations.append(f"{prefix}:rejected_execution_has_nonfailure_label")
    if not set(result.accepted_action_sha256s) <= accepted_action_sha256s:
        violations.append(f"{prefix}:selected_action_not_verifier_accepted")
    if result.accepted_action_sha256 is not None and (
        result.accepted_action_sha256 not in accepted_action_sha256s
    ):
        violations.append(f"{prefix}:accepted_action_not_verifier_accepted")
    if len(result.lifecycle_events) != len(result.member_feedback):
        violations.append(f"{prefix}:dangling_member_lifecycle_events")
    if contract.regime == "Q":
        committed = [item for item in result.lifecycle_events if item.committed_to_sequence]
        committed_indices = [item.member_index for item in committed]
        if len(committed_indices) != len(set(committed_indices)):
            violations.append(f"{prefix}:duplicate_q_committed_member")
        accepted_committed = {item.member_index for item in committed if item.accepted}
        weights = list(
            contract.coverage_weights
            or [1.0] * (contract.system_count * contract.rhs_count)
        )
        achieved = sum(weights[index] for index in accepted_committed) / sum(weights)
        if result.satisfied != (achieved >= contract.coverage_threshold):
            violations.append(f"{prefix}:q_satisfaction_commit_mismatch")
    return violations


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value

"""Development-only calibration of genuinely binding formal resource contracts."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from agentic_solver.formal_protocol.manifest import canonical_sha256
from agentic_solver.formal_protocol.reporting import load_completed_campaign_path


def calibrate_contract_grid(
    *,
    campaign_root: Path,
    strict_quantile: float = 0.4,
    memory_strict_quantile: float | None = None,
    time_strict_quantile: float | None = None,
    relaxed_margin: float = 0.1,
    minimum_accepted_executions: int = 8,
    retiming_summary: Path | None = None,
    minimum_retiming_groups: int = 8,
) -> dict[str, Any]:
    """Propose, but never freeze, RAM/time contracts from development evidence."""
    memory_quantile = strict_quantile if memory_strict_quantile is None else memory_strict_quantile
    time_quantile = strict_quantile if time_strict_quantile is None else time_strict_quantile
    if not 0.0 < memory_quantile < 1.0:
        raise ValueError("memory_strict_quantile must be between zero and one")
    if not 0.0 < time_quantile < 1.0:
        raise ValueError("time_strict_quantile must be between zero and one")
    if relaxed_margin <= 0.0:
        raise ValueError("relaxed_margin must be positive")
    memory_groups: dict[tuple[str, str], list[int]] = {}
    time_groups: dict[tuple[str, str], list[float]] = {}
    provider_latency_values: list[float] = []
    execution_overhead_values: list[float] = []
    memory_contract_scopes: set[str] = set()
    time_contract_scopes: set[str] = set()
    campaign_hashes: list[str] = []
    campaign_count = 0
    rejected_tiers: set[str] = set()
    for path in sorted(campaign_root.glob("**/private/campaign.json")):
        campaign, _artifacts = load_completed_campaign_path(path)
        if campaign.integrity_violations:
            raise ValueError(f"development campaign has integrity violations: {campaign.campaign_id}")
        if campaign.evidence_tier != "development":
            rejected_tiers.add(campaign.evidence_tier)
            continue
        campaign_count += 1
        campaign_hashes.append(canonical_sha256(campaign))
        for isolated_rows in campaign.arm_results.values():
            for isolated in isolated_rows:
                if isolated.result is None:
                    continue
                contract = campaign.private_workloads[0].contract
                memory_contract_scopes.add(str(contract.memory_contract_scope))
                time_contract_scopes.add(str(contract.time_contract_scope))
                for proposal in isolated.result.run.proposals:
                    if proposal.provider_trace_present and proposal.provider_status == "success":
                        if math.isfinite(proposal.provider_latency_sec) and proposal.provider_latency_sec > 0.0:
                            provider_latency_values.append(float(proposal.provider_latency_sec))
                for execution in isolated.result.run.executions:
                    if not execution.accepted:
                        continue
                    observation_key = (
                        isolated.result.run.workload_id,
                        execution.action_sha256,
                    )
                    memory_value = _memory_observation(
                        execution,
                        str(contract.memory_contract_scope),
                    )
                    if memory_value is not None:
                        memory_groups.setdefault(observation_key, []).append(int(memory_value))
                    numerical_time = (
                        execution.action_worker_numerical_time_sec
                        if contract.time_contract_scope == "numerical_lifecycle"
                        else execution.action_worker_wall_time_sec
                    )
                    if numerical_time is not None and math.isfinite(numerical_time) and numerical_time > 0.0:
                        time_groups.setdefault(observation_key, []).append(float(numerical_time))
                    execution_overhead = _next_execution_overhead_observation(execution)
                    if execution_overhead is not None:
                        execution_overhead_values.append(execution_overhead)

    memory_values = [int(value) for value in _grouped_medians(memory_groups)]
    time_values = _grouped_medians(time_groups)
    blockers: list[str] = []
    if campaign_count == 0:
        blockers.append("no_development_campaigns")
    if len(memory_values) < minimum_accepted_executions:
        blockers.append("insufficient_accepted_memory_observations")
    if len(time_values) < minimum_accepted_executions:
        blockers.append("insufficient_accepted_time_observations")
    if not provider_latency_values:
        blockers.append("no_successful_live_provider_latency_observations")
    if not execution_overhead_values:
        blockers.append("no_next_execution_overhead_observations")
    if len(memory_contract_scopes) != 1:
        blockers.append("mixed_or_missing_memory_contract_scope")
    if len(time_contract_scopes) != 1:
        blockers.append("mixed_or_missing_time_contract_scope")
    incumbent_margin = _calibrate_incumbent_margin(
        retiming_summary,
        minimum_groups=minimum_retiming_groups,
    )
    if incumbent_margin["status"] != "candidate":
        blockers.append(f"incumbent_margin:{incumbent_margin['blocking_reason']}")
    memory = _calibrate_axis(
        memory_values,
        strict_quantile=memory_quantile,
        relaxed_margin=relaxed_margin,
        integer_threshold=True,
    )
    timing = _calibrate_axis(
        time_values,
        strict_quantile=time_quantile,
        relaxed_margin=relaxed_margin,
        integer_threshold=False,
    )
    if memory["status"] != "candidate":
        blockers.append(f"memory_axis:{memory['blocking_reason']}")
    if timing["status"] != "candidate":
        blockers.append(f"time_axis:{timing['blocking_reason']}")
    payload: dict[str, Any] = {
        "status": "ready_for_review" if not blockers else "draft",
        "claim_eligible": False,
        "source_evidence_tier": "development",
        "source_campaign_count": campaign_count,
        "source_campaign_sha256s": sorted(campaign_hashes),
        "ignored_non_development_tiers": sorted(rejected_tiers),
        "calibration_rule": {
            "memory_strict_quantile": memory_quantile,
            "time_strict_quantile": time_quantile,
            "relaxed_margin": relaxed_margin,
            "minimum_accepted_executions": minimum_accepted_executions,
            "observation_unit": (
                "median per unique (workload_id, typed action SHA-256); repeated arm labels "
                "and provider replicates do not duplicate numerical calibration weight"
            ),
            "strict_threshold": "midpoint around the prespecified quantile of distinct accepted values",
            "relaxed_threshold": "ceil(max accepted value * (1 + relaxed_margin))",
        },
        "target_tolerances": [1e-6, 1e-8],
        "memory_axis_bytes": memory,
        "per_action_time_axis_sec": timing,
        "search_overhead_estimates_sec": {
            "provider_latency_p10": _quantile_or_none(provider_latency_values, 0.1),
            "provider_latency_median": _quantile_or_none(provider_latency_values, 0.5),
            "next_execution_overhead_p10": _quantile_or_none(
                execution_overhead_values, 0.1
            ),
            "next_execution_overhead_median": _quantile_or_none(
                execution_overhead_values, 0.5
            ),
            "rule": (
                "development-only empirical estimates; fresh-action workers use measured "
                "startup, while persistent native workers use non-numerical per-action "
                "dispatch overhead; not theoretical lower bounds"
            ),
        },
        "incumbent_replacement_margin": incumbent_margin,
        "memory_contract_scope": (
            next(iter(memory_contract_scopes)) if len(memory_contract_scopes) == 1 else None
        ),
        "time_contract_scope": (
            next(iter(time_contract_scopes)) if len(time_contract_scopes) == 1 else None
        ),
        "recommended_resource_conditions": (
            [
                {
                    "condition_id": "relaxed",
                    "peak_memory_bytes": memory.get("relaxed_threshold"),
                    "per_action_timeout_sec": timing.get("relaxed_threshold"),
                },
                {
                    "condition_id": "ram_constrained",
                    "peak_memory_bytes": memory.get("strict_threshold"),
                    "per_action_timeout_sec": timing.get("relaxed_threshold"),
                },
                {
                    "condition_id": "time_constrained",
                    "peak_memory_bytes": memory.get("relaxed_threshold"),
                    "per_action_timeout_sec": timing.get("strict_threshold"),
                },
            ]
            if not blockers
            else []
        ),
        "freeze_blockers": blockers or ["teacher approval and independent replay of binding-rate audit"],
    }
    payload["candidate_sha256"] = canonical_sha256(payload)
    return payload


def _memory_observation(execution: Any, scope: str) -> int | None:
    if scope == "incremental_numerical_rss":
        return execution.incremental_peak_rss_bytes
    if scope == "estimated_numerical_bytes":
        return execution.memory_estimate_bytes
    if scope == "workload_retained_rss":
        return execution.retained_rss_bytes
    if scope == "process_peak_rss":
        return execution.peak_rss_bytes
    raise ValueError(f"unsupported memory contract scope: {scope}")


def _next_execution_overhead_observation(execution: Any) -> float | None:
    """Return the charged overhead before the next trusted numerical action.

    Legacy actions spawn a fresh worker and expose startup directly. Native
    formal actions run inside an already-started trusted workload worker, so
    their per-action overhead is the non-numerical part of worker action wall
    time. A zero value is a valid observation for that persistent-worker path.
    """

    startup = getattr(execution, "action_worker_startup_time_sec", None)
    if startup is not None:
        value = float(startup)
        return value if math.isfinite(value) and value >= 0.0 else None

    wall = getattr(execution, "action_worker_wall_time_sec", None)
    numerical = getattr(execution, "action_worker_numerical_time_sec", None)
    if wall is None or numerical is None:
        return None
    wall_value = float(wall)
    numerical_value = float(numerical)
    if not math.isfinite(wall_value) or not math.isfinite(numerical_value):
        return None
    if wall_value < 0.0 or numerical_value < 0.0:
        return None
    # Tolerate only floating-point roundoff when both clocks cover the same
    # native action interval; a materially negative value is invalid evidence.
    tolerance = 1e-12 * max(1.0, wall_value, numerical_value)
    if wall_value + tolerance < numerical_value:
        return None
    return max(0.0, wall_value - numerical_value)


def _calibrate_incumbent_margin(path: Path | None, *, minimum_groups: int) -> dict[str, Any]:
    """Estimate a conservative replacement margin from development retiming CIs."""

    if path is None or not path.exists():
        return {
            "status": "blocked",
            "blocking_reason": "development_retiming_summary_missing",
            "group_count": 0,
        }
    payload = json.loads(path.read_text(encoding="utf-8"))
    observed_hash = str(payload.get("retiming_sha256") or "")
    unsigned = {key: value for key, value in payload.items() if key != "retiming_sha256"}
    if observed_hash != canonical_sha256(unsigned):
        return {
            "status": "blocked",
            "blocking_reason": "development_retiming_hash_mismatch",
            "group_count": 0,
        }
    repeat_count = int(payload.get("repeat_count") or 0)
    if repeat_count < 5:
        return {
            "status": "blocked",
            "blocking_reason": "fewer_than_five_fresh_worker_repeats",
            "group_count": len(payload.get("summary") or []),
            "repeat_count": repeat_count,
        }
    absolute_half_widths: list[float] = []
    relative_half_widths: list[float] = []
    for row in payload.get("summary") or []:
        median = row.get("median_deployment_time_sec")
        low = row.get("median_ci_low_sec")
        high = row.get("median_ci_high_sec")
        if median is None or low is None or high is None:
            continue
        median_value = float(median)
        half_width = max(0.0, (float(high) - float(low)) / 2.0)
        if not math.isfinite(median_value) or median_value <= 0.0 or not math.isfinite(half_width):
            continue
        absolute_half_widths.append(half_width)
        relative_half_widths.append(half_width / median_value)
    if len(absolute_half_widths) < minimum_groups:
        return {
            "status": "blocked",
            "blocking_reason": "insufficient_retimed_candidate_groups",
            "group_count": len(absolute_half_widths),
            "repeat_count": repeat_count,
        }
    return {
        "status": "candidate",
        "blocking_reason": None,
        "source_retiming_sha256": observed_hash,
        "group_count": len(absolute_half_widths),
        "repeat_count": repeat_count,
        "quantile": 0.9,
        "absolute_improvement_sec": float(np.quantile(absolute_half_widths, 0.9)),
        "relative_improvement_fraction": min(
            0.95,
            float(np.quantile(relative_half_widths, 0.9)),
        ),
        "rule": (
            "candidate replaces incumbent only if its single-run measured lifecycle cost clears "
            "both the frozen absolute and relative development-retiming noise margins"
        ),
        "claim": "empirical noise guard, not a proof that the replacement is faster",
    }


def _quantile_or_none(values: list[float], quantile: float) -> float | None:
    return float(np.quantile(values, quantile)) if values else None


def _grouped_medians(
    groups: dict[tuple[str, str], list[int] | list[float]],
) -> list[float]:
    """Give each unique workload/action pair one calibration observation."""
    return [float(np.median(groups[key])) for key in sorted(groups)]


def _calibrate_axis(
    values: list[int] | list[float],
    *,
    strict_quantile: float,
    relaxed_margin: float,
    integer_threshold: bool,
) -> dict[str, Any]:
    if not values:
        return {"status": "blocked", "observation_count": 0, "blocking_reason": "no_observations"}
    ordered = sorted(float(value) for value in values)
    unique = sorted(set(ordered))
    summary = {
        "observation_count": len(ordered),
        "unique_value_count": len(unique),
        "minimum": min(ordered),
        "median": float(np.median(ordered)),
        "p90": float(np.quantile(ordered, 0.9)),
        "maximum": max(ordered),
    }
    if len(unique) < 2:
        return {"status": "blocked", **summary, "blocking_reason": "no_resolvable_resource_variation"}
    split = min(max(1, int(math.ceil(strict_quantile * len(unique)))), len(unique) - 1)
    strict_raw = (unique[split - 1] + unique[split]) / 2.0
    relaxed_raw = unique[-1] * (1.0 + relaxed_margin)
    strict = math.floor(strict_raw) if integer_threshold else strict_raw
    relaxed = math.ceil(relaxed_raw) if integer_threshold else relaxed_raw
    strict_rate = sum(value > strict for value in ordered) / len(ordered)
    relaxed_rate = sum(value > relaxed for value in ordered) / len(ordered)
    if not 0.1 <= strict_rate <= 0.9:
        return {
            "status": "blocked",
            **summary,
            "strict_threshold": strict,
            "relaxed_threshold": relaxed,
            "strict_predicted_rejection_rate": strict_rate,
            "relaxed_predicted_rejection_rate": relaxed_rate,
            "blocking_reason": "strict_condition_not_genuinely_binding",
        }
    return {
        "status": "candidate",
        **summary,
        "strict_threshold": strict,
        "relaxed_threshold": relaxed,
        "strict_predicted_rejection_rate": strict_rate,
        "relaxed_predicted_rejection_rate": relaxed_rate,
        "blocking_reason": None,
    }

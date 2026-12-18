"""Independent development audit for calibrated RAM/time contract binding."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from agentic_solver.formal_protocol.contract_grid import verify_calibration_candidate
from agentic_solver.formal_protocol.manifest import canonical_sha256
from agentic_solver.formal_protocol.reporting import load_completed_campaign_path


def audit_contract_binding(
    *,
    calibration: dict[str, Any],
    calibration_campaign_root: Path,
    validation_campaign_root: Path,
    minimum_axis_executions: int = 8,
    maximum_relaxed_rejection_rate: float = 0.1,
) -> dict[str, Any]:
    """Audit disjoint replay evidence without recalibrating any threshold."""
    if not verify_calibration_candidate(calibration):
        raise ValueError("calibration candidate hash is invalid")
    calibration_provenance = _campaign_provenance(calibration_campaign_root)
    validation_provenance = _campaign_provenance(validation_campaign_root)
    overlap = sorted(calibration_provenance & validation_provenance)
    conditions = {
        str(row["condition_id"]): (
            int(row["peak_memory_bytes"]),
            float(row["per_action_timeout_sec"]),
        )
        for row in calibration.get("recommended_resource_conditions", [])
    }
    rows: dict[str, list[dict[str, bool]]] = {name: [] for name in conditions}
    campaign_hashes: list[str] = []
    wrong_tiers: set[str] = set()
    integrity_errors: list[str] = []
    unknown_contracts: list[str] = []
    for path in sorted(validation_campaign_root.glob("**/private/campaign.json")):
        campaign, _artifacts = load_completed_campaign_path(path)
        campaign_hashes.append(canonical_sha256(campaign))
        if campaign.evidence_tier != "development":
            wrong_tiers.add(campaign.evidence_tier)
            continue
        integrity_errors.extend(campaign.integrity_violations)
        contract = campaign.private_workloads[0].contract
        observed = (int(contract.peak_memory_bytes or 0), float(contract.per_action_timeout_sec or 0.0))
        condition_id = next((name for name, expected in conditions.items() if expected == observed), None)
        if condition_id is None:
            unknown_contracts.append(contract.contract_id)
            continue
        for isolated_rows in campaign.arm_results.values():
            for isolated in isolated_rows:
                if isolated.result is None:
                    continue
                for execution in isolated.result.run.executions:
                    rows[condition_id].append(
                        {
                            "ram_rejected": _ram_rejected(execution, contract),
                            "time_rejected": _time_rejected(execution, contract),
                        }
                    )

    summaries = {
        name: _condition_summary(values)
        for name, values in sorted(rows.items())
    }
    blockers: list[str] = []
    if overlap:
        blockers.append("calibration_validation_provenance_overlap")
    if wrong_tiers:
        blockers.append("non_development_evidence_present")
    if integrity_errors:
        blockers.append("campaign_integrity_violations")
    if unknown_contracts:
        blockers.append("unrecognized_resource_contracts")
    for name in ("relaxed", "ram_constrained", "time_constrained"):
        if summaries.get(name, {}).get("execution_count", 0) < minimum_axis_executions:
            blockers.append(f"{name}:insufficient_executions")
    relaxed = summaries.get("relaxed", {})
    relaxed_ram_rate = _rate_or_default(relaxed.get("ram_rejection_rate"), 1.0)
    relaxed_time_rate = _rate_or_default(relaxed.get("time_rejection_rate"), 1.0)
    if relaxed_ram_rate > maximum_relaxed_rejection_rate:
        blockers.append("relaxed:ram_rejection_rate_too_high")
    if relaxed_time_rate > maximum_relaxed_rejection_rate:
        blockers.append("relaxed:time_rejection_rate_too_high")
    ram_rate = _rate_or_default(
        summaries.get("ram_constrained", {}).get("ram_rejection_rate"), 0.0
    )
    time_rate = _rate_or_default(
        summaries.get("time_constrained", {}).get("time_rejection_rate"), 0.0
    )
    if not 0.1 <= ram_rate <= 0.9:
        blockers.append("ram_constrained:not_genuinely_binding")
    if not 0.1 <= time_rate <= 0.9:
        blockers.append("time_constrained:not_genuinely_binding")

    payload: dict[str, Any] = {
        "status": "pass" if not blockers else "blocked",
        "claim_eligible": False,
        "purpose": "development_only_contract_binding_validation",
        "calibration_candidate_sha256": calibration["candidate_sha256"],
        "calibration_provenance_count": len(calibration_provenance),
        "validation_provenance_count": len(validation_provenance),
        "provenance_overlap": overlap,
        "validation_campaign_sha256s": sorted(campaign_hashes),
        "condition_summaries": summaries,
        "minimum_axis_executions": minimum_axis_executions,
        "maximum_relaxed_rejection_rate": maximum_relaxed_rejection_rate,
        "wrong_evidence_tiers": sorted(wrong_tiers),
        "integrity_errors": sorted(integrity_errors),
        "unrecognized_contract_ids": sorted(unknown_contracts),
        "freeze_blockers": blockers,
        "interpretation": (
            "This audit validates only that frozen resource thresholds bind on disjoint "
            "development workloads. It is not a solver-quality result and cannot enter paper statistics."
        ),
    }
    payload["audit_sha256"] = canonical_sha256(payload)
    return payload


def _campaign_provenance(root: Path) -> set[str]:
    values: set[str] = set()
    for path in sorted(root.glob("**/private/campaign.json")):
        campaign, _artifacts = load_completed_campaign_path(path)
        for workload in campaign.private_workloads:
            values.update(workload.provenance_sha256s)
    return values


def _ram_rejected(execution: Any, contract: Any) -> bool:
    labels = {
        "memory_limit_exceeded",
        "memory_measurement_unavailable",
        "incremental_numerical_rss_contract_exceeded",
        "estimated_numerical_bytes_contract_exceeded",
        "process_peak_rss_contract_exceeded",
    }
    if execution.failure_label in labels:
        return True
    measured = (
        execution.incremental_peak_rss_bytes
        if contract.memory_contract_scope == "incremental_numerical_rss"
        else execution.memory_estimate_bytes
        if contract.memory_contract_scope == "estimated_numerical_bytes"
        else execution.peak_rss_bytes
    )
    return bool(
        measured is not None
        and contract.peak_memory_bytes is not None
        and int(measured) > int(contract.peak_memory_bytes)
    )


def _time_rejected(execution: Any, contract: Any) -> bool:
    if bool(
        execution.action_worker_timed_out
        or execution.failure_label in {"timeout", "numerical_lifecycle_timeout"}
    ):
        return True
    measured = (
        execution.action_worker_numerical_time_sec
        if contract.time_contract_scope == "numerical_lifecycle"
        else execution.action_worker_wall_time_sec
    )
    return bool(
        measured is not None
        and contract.per_action_timeout_sec is not None
        and float(measured) > float(contract.per_action_timeout_sec)
    )


def _condition_summary(rows: list[dict[str, bool]]) -> dict[str, Any]:
    count = len(rows)
    return {
        "execution_count": count,
        "ram_rejection_count": sum(row["ram_rejected"] for row in rows),
        "ram_rejection_rate": (
            sum(row["ram_rejected"] for row in rows) / count if count else None
        ),
        "time_rejection_count": sum(row["time_rejected"] for row in rows),
        "time_rejection_rate": (
            sum(row["time_rejected"] for row in rows) / count if count else None
        ),
    }


def _rate_or_default(value: Any, default: float) -> float:
    return default if value is None else float(value)

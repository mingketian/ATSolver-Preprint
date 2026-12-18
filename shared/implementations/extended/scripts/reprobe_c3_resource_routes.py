#!/usr/bin/env python3
"""Prepare and audit the provider-free C3 formal-host route re-probe."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from agentic_solver.formal_protocol.arm_selection import plan_requires_live_provider
from agentic_solver.formal_protocol.campaign_plan import (
    bind_campaign_plan,
    load_campaign_plan,
)
from agentic_solver.formal_protocol.manifest import canonical_sha256
from agentic_solver.formal_protocol.reporting import (
    atomic_write_json,
    load_completed_campaign_path,
)


def _external_provider_attempt_count(attempts: list[Any]) -> int:
    """Count only attempts backed by an actual provider transport trace.

    Deterministic controls deliberately use the same private attempt ledger so
    their proposal parsing remains auditable, but they never cross a provider
    boundary and therefore have an empty ``provider_trace``.
    """

    return sum(bool(dict(attempt.provider_trace or {})) for attempt in attempts)


def _historical_route_probe(panel: dict[str, Any]) -> dict[str, Any]:
    """Return the preregistered family/cap route map from the C3 plan."""

    raw = panel.get("historical_development_probe")
    if not isinstance(raw, dict) or not raw:
        raise SystemExit("C3 re-probe plan lacks its historical route map")
    return dict(raw)


def _formal_host_route_grid(
    route_rows: list[dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Build and validate the complete current-host C3 route map."""

    route_map: dict[str, dict[str, Any]] = {}
    for row in route_rows:
        # Statistical families are not unique matrices: the six MFEM cases
        # form three two-case families.  Route feasibility is case-specific,
        # so key the required 35 x 3 grid by the stable case identifier.
        case_id = str(row["case_id"])
        record = route_map.setdefault(
            case_id,
            {"family": str(row["family"]), "routes": {}},
        )
        if record["family"] != str(row["family"]):
            raise SystemExit("C3 case identifier maps to multiple families")
        record["routes"][str(row["memory_cap_mib"])] = row[
            "observed_route_class"
        ]
    expected_caps = {"192", "512", "4096"}
    if len(route_map) != 35 or any(
        set(record["routes"]) != expected_caps for record in route_map.values()
    ):
        raise SystemExit("C3 formal-host route map is not a complete 35 x 3 grid")

    route_transition_matrix_count = sum(
        len(set(record["routes"].values())) > 1 for record in route_map.values()
    )
    iterative_only_cell_count = sum(
        route == "iterative_only"
        for record in route_map.values()
        for route in record["routes"].values()
    )
    direct_separation_matrix_count = sum(
        record["routes"]["192"] in {"iterative_only", "none_legal"}
        and record["routes"]["4096"] in {"direct_only", "both"}
        for record in route_map.values()
    )
    metrics = {
        "route_transition_matrix_count": route_transition_matrix_count,
        "iterative_only_cell_count": iterative_only_cell_count,
        "direct_separation_matrix_count": direct_separation_matrix_count,
    }
    metrics["cap_grid_informative"] = bool(all(metrics.values()))
    return route_map, metrics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare = subparsers.add_parser("prepare")
    prepare.add_argument("--source-plan", type=Path, required=True)
    prepare.add_argument("--output-plan", type=Path, required=True)

    summarize = subparsers.add_parser("summarize")
    summarize.add_argument("--plan", type=Path, required=True)
    summarize.add_argument("--campaign-root", type=Path, required=True)
    summarize.add_argument("--output", type=Path, required=True)

    args = parser.parse_args(argv)
    if args.command == "prepare":
        _prepare(source_path=args.source_plan, output_path=args.output_plan)
        return 0
    return _summarize(
        plan_path=args.plan,
        campaign_root=args.campaign_root,
        output_path=args.output,
    )


def _prepare(*, source_path: Path, output_path: Path) -> None:
    source = load_campaign_plan(source_path, require_frozen=False)
    panel = dict(source.evaluation_panel)
    if panel.get("comparison_protocol") != "c3_memory_sweep_v2":
        raise SystemExit("C3 re-probe source must be the memory-cap sweep")
    if (
        len(source.workloads) != 105
        or panel.get("population_scope") != "all_35_advisor_research_workloads"
        or panel.get("population_workload_count") != 35
    ):
        raise SystemExit("C3 re-probe requires the complete 35 x 3 cap grid")
    if sorted({
        int(item.workload.contract.peak_memory_bytes // (1024**2))
        for item in source.workloads
    }) != [192, 512, 4096]:
        raise SystemExit("C3 re-probe cap grid drifted")

    probe_panel = {
        **panel,
        "comparison_protocol": "c3_formal_host_reprobe_v1",
        "comparison_system_id": "c3_formal_host_reprobe",
        "comparison_system_class": "provider_free_design_reproduction",
        "evidence_tier": "development_resource_reproduction_not_efficacy",
        "execution_readiness": "provider_free_formal_host_reprobe",
        "model_in_loop": False,
        "formal_native_resources_required": True,
        "source_plan_id": source.plan_id,
        "source_plan_sha256": source.plan_sha256,
        "reprobe_policy": (
            "execute the frozen three-action expert portfolio at every prespecified "
            "case/cap point before any claim-bearing Gemini call"
        ),
        "result_use": (
            "confirm or redesign RAM levels before study freeze; never pool these "
            "development observations with efficacy outcomes"
        ),
        "active_agent_arms": {},
    }
    probe = bind_campaign_plan(
        source.model_copy(
            update={
                "plan_id": "c3-formal-host-route-reprobe",
                "status": "draft",
                "purpose": "development_pilot",
                "seeds": [0],
                "rq1_arms": ["fixed_expert"],
                "evaluation_panel": probe_panel,
                "artifact_bindings": None,
                "plan_sha256": None,
                "analysis_revision": "c3_formal_host_reprobe_v1",
            }
        )
    )
    if plan_requires_live_provider(probe):
        raise AssertionError("C3 host re-probe must not require a provider")
    if output_path.exists():
        raise SystemExit(f"refusing to replace C3 re-probe plan: {output_path}")
    atomic_write_json(output_path, probe.model_dump(mode="json"))
    print(
        json.dumps(
            {
                "status": "provider_free_c3_reprobe_plan_ready",
                "output_plan": str(output_path),
                "plan_sha256": probe.plan_sha256,
                "workload_count": len(probe.workloads),
                "provider_calls": 0,
            },
            sort_keys=True,
        )
    )


def _summarize(
    *, plan_path: Path, campaign_root: Path, output_path: Path
) -> int:
    plan = load_campaign_plan(plan_path, require_frozen=False)
    panel = dict(plan.evaluation_panel)
    if panel.get("comparison_protocol") != "c3_formal_host_reprobe_v1":
        raise SystemExit("not a C3 formal-host re-probe plan")
    paths = sorted(campaign_root.glob("**/private/campaign.json"))
    if len(paths) != len(plan.workloads):
        raise SystemExit(
            f"incomplete C3 re-probe: expected {len(plan.workloads)}, found {len(paths)}"
        )

    observations: dict[tuple[str, str, int], list[dict[str, Any]]] = {}
    campaign_hashes: list[str] = []
    provider_attempt_count = 0
    for path in paths:
        campaign, _ = load_completed_campaign_path(path)
        if campaign.protocol_sha256 != plan.protocol_sha256:
            raise SystemExit("C3 re-probe implementation binding mismatch")
        if campaign.integrity_violations:
            raise SystemExit(
                f"C3 re-probe integrity violation: {campaign.campaign_id}"
            )
        workload = campaign.private_workloads[0]
        case_spec = workload.case_specs[0]
        case_id = str(case_spec.case_id)
        family = str(case_spec.params["metadata"]["family"])
        cap_mib = int(workload.contract.peak_memory_bytes // (1024**2))
        isolated = campaign.arm_results["fixed_expert"][0]
        if isolated.result is None:
            raise SystemExit(f"C3 re-probe worker failed: {campaign.campaign_id}")
        result = isolated.result
        provider_attempt_count += _external_provider_attempt_count(
            result.private_provider_attempts
        )
        proposals = {
            row.proposal_index: row for row in result.private_proposals
        }
        runtime_audit_path = path.parent / "runtime_events.append.jsonl"
        if not runtime_audit_path.is_file():
            raise SystemExit("C3 re-probe runtime audit is missing")
        native_audits: dict[int, dict[str, Any]] = {}
        for line in runtime_audit_path.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            if record.get("event") not in {
                "native_trusted_worker_audit",
                "native_trusted_action_timeout",
                "native_trusted_action_memory_rejected",
            }:
                continue
            proposal_index = int(record["proposal_index"])
            if proposal_index in native_audits:
                raise SystemExit("duplicate C3 native audit for one proposal")
            native_audits[proposal_index] = record
        rows: list[dict[str, Any]] = []
        for execution in result.run.executions:
            proposal_record = proposals.get(execution.source_proposal_index)
            if proposal_record is None or proposal_record.proposal.action is None:
                raise SystemExit("C3 re-probe execution lacks its private action")
            if proposal_record.proposal_origin != "deterministic_control":
                raise SystemExit("C3 re-probe contains a non-control proposal")
            action = proposal_record.proposal.action
            native_audit = native_audits.get(execution.source_proposal_index)
            if native_audit is None:
                raise SystemExit("C3 re-probe execution lacks its native audit")
            resource = dict(
                dict(native_audit.get("audit") or {})
                .get("controller", {})
                .get("resource_snapshot", {})
            )
            if native_audit.get("resource_mode") != "formal":
                raise SystemExit("C3 re-probe used development resource mode")
            if resource.get("formal") is not True or "cgroup" not in str(
                resource.get("measurement_source") or ""
            ):
                raise SystemExit("C3 re-probe lacks kernel cgroup-v2 evidence")
            backend = str(getattr(action, "backend", ""))
            rows.append(
                {
                    "backend": backend,
                    "route_class": (
                        "direct"
                        if backend == "superlu_serial_session"
                        else "iterative"
                    ),
                    "accepted": bool(execution.accepted),
                    "failure_label": execution.failure_label,
                    "peak_rss_bytes": execution.peak_rss_bytes,
                    "baseline_rss_bytes": execution.baseline_rss_bytes,
                    "action_worker_wall_time_sec": execution.action_worker_wall_time_sec,
                    "resource_method": resource.get("measurement_source"),
                }
            )
        observations[(case_id, family, cap_mib)] = rows
        campaign_hashes.append(canonical_sha256(campaign))

    if provider_attempt_count:
        raise SystemExit("C3 provider-free re-probe contains provider attempts")

    expected_probe = _historical_route_probe(panel)
    route_rows = []
    mismatches = []
    for (case_id, family, cap_mib), executions in sorted(observations.items()):
        iterative = any(
            row["accepted"] and row["route_class"] == "iterative"
            for row in executions
        )
        direct = any(
            row["accepted"] and row["route_class"] == "direct"
            for row in executions
        )
        observed = (
            "both"
            if iterative and direct
            else "iterative_only"
            if iterative
            else "direct_only"
            if direct
            else "none_legal"
        )
        historical = expected_probe.get(family)
        expected = None
        matches = None
        if historical is not None:
            raw_expected = str(historical["routes"][str(cap_mib)])
            expected = (
                "none_legal"
                if raw_expected.startswith("none_legal")
                else raw_expected
            )
            matches = observed == expected
        row = {
            "case_id": case_id,
            "family": family,
            "memory_cap_mib": cap_mib,
            "expected_route_class": expected,
            "observed_route_class": observed,
            "matches_prespecified_route": matches,
            "executions": executions,
        }
        route_rows.append(row)
        if matches is False:
            mismatches.append(
                {
                    "family": family,
                    "memory_cap_mib": cap_mib,
                    "expected": expected,
                    "observed": observed,
                }
            )

    formal_host_route_map, grid_metrics = _formal_host_route_grid(route_rows)
    cap_grid_informative = bool(grid_metrics["cap_grid_informative"])

    payload = {
        "schema_version": "atsolver-c3-formal-host-reprobe-v1",
        "status": (
            "formal_host_route_map_ready"
            if cap_grid_informative
            else "cap_grid_uninformative_refreeze_required_before_gemini"
        ),
        "source_plan": str(plan_path.resolve()),
        "source_plan_sha256": panel["source_plan_sha256"],
        "reprobe_plan_sha256": plan.plan_sha256,
        "campaign_count": len(paths),
        "campaign_set_sha256": canonical_sha256(sorted(campaign_hashes)),
        "provider_attempt_count": 0,
        "route_rows": route_rows,
        "formal_host_route_map": formal_host_route_map,
        "route_mismatches": mismatches,
        "historical_route_drift_count": len(mismatches),
        "historical_route_cells_checked": sum(
            row["matches_prespecified_route"] is not None for row in route_rows
        ),
        "cap_grid_informative": cap_grid_informative,
        **grid_metrics,
        "efficacy_pooling_allowed": False,
        "next_step": (
            "bind this current-host route map into regenerated plans before freeze"
            if cap_grid_informative
            else "revise only the C3 cap grid under the prespecified rule, regenerate all plans, and rerun this probe before freeze"
        ),
    }
    payload["artifact_sha256"] = canonical_sha256(payload)
    if output_path.exists():
        raise SystemExit(f"refusing to replace C3 re-probe audit: {output_path}")
    atomic_write_json(output_path, payload)
    print(
        json.dumps(
            {
                "status": payload["status"],
                "output": str(output_path),
                "route_mismatch_count": len(mismatches),
                "provider_attempt_count": 0,
            },
            sort_keys=True,
        )
    )
    return 0 if cap_grid_informative else 3


if __name__ == "__main__":
    raise SystemExit(main())

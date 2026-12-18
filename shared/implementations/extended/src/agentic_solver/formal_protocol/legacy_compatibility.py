"""Preserve legacy V3 coverage metrics without weakening formal V6 semantics."""

from __future__ import annotations

import hashlib
import json
import csv
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median
from typing import Any

from agentic_solver.benchmark.cases import list_suite
from agentic_solver.formal_protocol.manifest import canonical_sha256


LEGACY_V2_UNIQUE_CASE_COUNT = 167
LEGACY_V2_UNIQUE_SPEC_SHA256 = "463a9aad3a0ef56ba22cff7062234b1e325e671fa76c36a682ec9360a91dbbf4"

# Keys emitted by the July 2026 full-evaluation summary. Every key is retained
# in the crosswalk even when V6 deliberately replaces an ambiguous definition.
LEGACY_FULL_EVAL_KEYS = (
    "accepted_workflow_top10",
    "budget",
    "case_count",
    "correct_fail_closed_count",
    "correct_fail_closed_rate",
    "evaluation_id",
    "failure_recovered_count",
    "failure_recovered_rate",
    "final_failure_taxonomy",
    "first_recommendation_success_count",
    "first_recommendation_success_rate",
    "first_workflow_top10",
    "invalid_proposal_count",
    "invalid_proposal_rate",
    "llm_call_count",
    "llm_completion_tokens",
    "llm_failure_count",
    "llm_fallback_count",
    "llm_fallback_rate",
    "llm_prompt_tokens",
    "llm_success_count",
    "llm_total_tokens",
    "mean_attempt_count",
    "mean_failed_attempt_count",
    "mean_llm_latency_sec_per_call",
    "mean_llm_latency_sec_per_case",
    "mean_time_to_success_sec",
    "mean_total_time_sec",
    "median_attempt_count",
    "median_total_time_sec",
    "no_success_count",
    "proposal_decision_count",
    "provider",
    "provider_clean_case_count",
    "provider_clean_case_rate",
    "provider_failure_case_count",
    "provider_failure_case_rate",
    "recommendation_fallback_count",
    "recommendation_fallback_rate",
    "repair_success_count",
    "repair_success_rate_given_trigger",
    "repair_trigger_count",
    "repair_trigger_rate",
    "runtime",
    "success_count",
    "success_rate",
    "suite",
    "task_correct_count",
    "task_correct_rate",
    "top1_success_count",
    "top1_success_rate",
    "top3_success_count",
    "top3_success_rate",
    "total_llm_latency_sec",
    "unexpected_failure_count",
    "unexpected_failure_rate",
)


def build_v2_unique_inventory(*, legacy_summary_path: Path | None = None) -> dict[str, Any]:
    """Return a hash-auditable inventory of all historical ``v2_unique`` cases."""

    specs = list_suite("v2_unique")
    if len(specs) != LEGACY_V2_UNIQUE_CASE_COUNT:
        raise ValueError(f"v2_unique must contain 167 cases, observed {len(specs)}")
    case_ids = [spec.case_id for spec in specs]
    if len(set(case_ids)) != len(case_ids):
        raise ValueError("v2_unique case IDs are not unique")
    legacy_case_ids: list[str] | None = None
    if legacy_summary_path is not None:
        payload = json.loads(legacy_summary_path.read_text(encoding="utf-8"))
        legacy_case_ids = [str(row["case_id"]) for row in payload.get("case_results", [])]
        if legacy_case_ids != case_ids:
            missing = sorted(set(legacy_case_ids) - set(case_ids))
            extra = sorted(set(case_ids) - set(legacy_case_ids))
            raise ValueError(
                "current v2_unique identities do not match the historical 167 run: "
                f"missing={missing[:10]} extra={extra[:10]}"
            )
    rows = []
    for index, spec in enumerate(specs):
        payload = spec.model_dump(mode="json")
        rows.append(
            {
                "index": index,
                "case_id": spec.case_id,
                "generator": spec.generator,
                "params": payload["params"],
                "case_spec_sha256": canonical_sha256(payload),
            }
        )
    current_spec_sha256 = _sha256_json([spec.model_dump(mode="json") for spec in specs])
    return {
        "schema_version": "legacy-v2-unique-inventory-v1",
        "suite": "v2_unique",
        "case_count": len(rows),
        "unique_case_id_count": len(set(case_ids)),
        "case_ids_sha256": _sha256_json(case_ids),
        "current_case_specs_sha256": current_spec_sha256,
        "historical_case_specs_sha256": LEGACY_V2_UNIQUE_SPEC_SHA256,
        "historical_identity_match_verified": legacy_case_ids is not None,
        "numerical_compatibility_note": (
            "All 167 case IDs and numerical generators are retained. The current registry adds "
            "source_kind, source_uri, and rhs_protocol provenance to three local MatrixMarket "
            "fixtures; these fields do not change A or b."
        ),
        "evidence_role": "legacy coverage and regression panel; separate from confirmatory V6 population",
        "cases": rows,
    }


def legacy_metric_crosswalk() -> dict[str, Any]:
    """Describe how every historical metric is retained or corrected in V6."""

    direct = {
        "case_count": "run_count/workload_count",
        "success_count": "online verifier-accepted run count",
        "success_rate": "coverage_at_budget",
        "correct_fail_closed_count": "correct_fail_closed_count",
        "correct_fail_closed_rate": "correct_fail_closed_rate",
        "task_correct_count": "task_correct_count",
        "task_correct_rate": "task_correct_rate",
        "unexpected_failure_count": "unexpected_failure_count",
        "unexpected_failure_rate": "unexpected_failure_rate",
        "first_recommendation_success_count": "first_execution_accepted_count",
        "first_recommendation_success_rate": "first_execution_accepted_rate",
        "top1_success_count": "accepted_by_proposal_1_count",
        "top1_success_rate": "accepted_by_proposal_1_rate",
        "top3_success_count": "accepted_by_proposal_3_count",
        "top3_success_rate": "accepted_by_proposal_3_rate",
        "repair_trigger_count": "execution_recovery_trigger_count",
        "repair_trigger_rate": "execution_recovery_trigger_rate",
        "repair_success_count": "execution_recovery_success_count",
        "repair_success_rate_given_trigger": "execution_recovery_success_rate_given_trigger",
        "failure_recovered_count": "execution_recovery_success_count",
        "failure_recovered_rate": "execution_recovery_success_rate",
        "invalid_proposal_count": "malformed_plus_illegal_proposal_count",
        "invalid_proposal_rate": "malformed_plus_illegal_proposal_rate",
        "llm_call_count": "provider_call_count",
        "llm_prompt_tokens": "input_tokens",
        "llm_completion_tokens": "output_tokens",
        "llm_total_tokens": "input_tokens_plus_output_tokens",
        "llm_failure_count": "provider_failure_count",
        "llm_success_count": "provider_success_count",
        "total_llm_latency_sec": "provider_latency_sec",
        "mean_llm_latency_sec_per_call": "mean_provider_latency_sec_per_call",
        "mean_llm_latency_sec_per_case": "mean_provider_latency_sec_per_run",
        "mean_attempt_count": "mean_trusted_execution_count",
        "median_attempt_count": "median_trusted_execution_count",
        "mean_failed_attempt_count": "mean_rejected_execution_count",
        "proposal_decision_count": "proposal_count",
        "provider_clean_case_count": "clean_provider_task_correct_count",
        "provider_clean_case_rate": "clean_provider_task_correct_rate",
        "provider_failure_case_count": "provider_failure_run_count",
        "provider_failure_case_rate": "provider_failure_run_rate",
        "no_success_count": "numerical_no_success_count",
        "final_failure_taxonomy": "terminal_outcome_counts plus failure_label_counts",
        "accepted_workflow_top10": "selected_typed_action_top10",
        "first_workflow_top10": "first_typed_action_top10",
        "budget": "declared proposal and trusted-execution budgets",
        "evaluation_id": "protocol SHA plus campaign IDs",
        "provider": "provider names/models recorded per proposal",
        "runtime": "formal unified S/M/Q runtime",
        "suite": "frozen workload inventory or legacy v2_unique compatibility inventory",
    }
    corrected = {
        "mean_time_to_success_sec": {
            "replacement": "mean_end_to_end_time_to_first_verified_solution_sec",
            "reason": "includes provider, execution, and controller time rather than solver time only",
        },
        "mean_total_time_sec": {
            "replacement": [
                "mean_numerical_lifecycle_time_sec",
                "mean_full_online_search_wall_time_sec",
                "mean_selected_incumbent_deployment_time_sec",
            ],
            "reason": "the historical name mixed incompatible numerical and end-to-end clocks",
        },
        "median_total_time_sec": {
            "replacement": [
                "median_numerical_lifecycle_time_sec",
                "median_full_online_search_wall_time_sec",
                "median_selected_incumbent_deployment_time_sec",
            ],
            "reason": "V6 reports search and deployment clocks separately",
        },
        "llm_fallback_count": {
            "replacement": "hidden_fallback_count=0",
            "reason": "formal V6 forbids hidden provider rescue",
        },
        "llm_fallback_rate": {
            "replacement": "hidden_fallback_rate=0",
            "reason": "provider failure is charged rather than rescued",
        },
        "recommendation_fallback_count": {
            "replacement": "hidden_fallback_count=0",
            "reason": "static workflow fallback is excluded from formal V6 agent arms",
        },
        "recommendation_fallback_rate": {
            "replacement": "hidden_fallback_rate=0",
            "reason": "deterministic baselines remain separate experimental arms",
        },
    }
    entries = []
    for key in LEGACY_FULL_EVAL_KEYS:
        if key in direct:
            entries.append({"legacy_metric": key, "status": "retained", "v6_metric": direct[key]})
        else:
            entries.append({"legacy_metric": key, "status": "corrected", **corrected[key]})
    return {
        "schema_version": "legacy-v3-to-formal-v6-metric-crosswalk-v1",
        "legacy_metric_count": len(LEGACY_FULL_EVAL_KEYS),
        "all_legacy_metrics_accounted_for": len(entries) == len(LEGACY_FULL_EVAL_KEYS),
        "entries": entries,
        "separate_appendix_metrics": {
            "offline_parameter_oracle_speedup": (
                "real candidate executions with retrospective best-candidate selection; appendix upper bound only"
            ),
            "single_repeat_setup_reuse_delta": (
                "historical mechanism evidence; replaced by repeated matched RQ3-M lifecycle comparisons"
            ),
        },
    }


def build_legacy_artifact_metric_catalog(*, legacy_artifact_dir: Path) -> dict[str, Any]:
    """Inventory every metric field in the preserved old-repository 167 artifacts."""

    sources = [
        _artifact_schema(
            legacy_artifact_dir / "v2_unique_167_full_eval_summary.json",
            artifact_id="legacy_full_eval_summary",
            format="json",
            scope="top_level",
            evidence_class="historical_live_agent_diagnostic",
        ),
        _artifact_schema(
            legacy_artifact_dir / "old_repo_final_method_case_results_167.jsonl",
            artifact_id="old_repo_online_case_results",
            format="jsonl",
            scope="row",
            evidence_class="historical_live_agent_diagnostic",
        ),
        _artifact_schema(
            legacy_artifact_dir / "old_repo_final_method_summary_167.json",
            artifact_id="old_repo_online_summary",
            format="json",
            scope="summary",
            evidence_class="historical_live_agent_diagnostic",
        ),
        _artifact_schema(
            legacy_artifact_dir / "old_repo_case_comparison_167.csv",
            artifact_id="old_repo_online_vs_oracle_case_comparison",
            format="csv",
            scope="header",
            evidence_class="legacy_online_vs_candidate_set_oracle_comparison_appendix_only",
        ),
        _artifact_schema(
            legacy_artifact_dir / "offline_parameter_oracle_167_summary.json",
            artifact_id="old_repo_online_vs_oracle_summary",
            format="json",
            scope="top_level",
            evidence_class="candidate_set_oracle_appendix_only",
        ),
        _artifact_schema(
            legacy_artifact_dir / "old_repo_hierarchical_case_summaries_167.csv",
            artifact_id="old_repo_hierarchical_oracle_case_summary",
            format="csv",
            scope="header",
            evidence_class="candidate_set_oracle_appendix_only",
        ),
        _artifact_schema(
            legacy_artifact_dir / "offline_parameter_oracle_167_selected_workflows.csv",
            artifact_id="old_repo_hierarchical_oracle_selected_actions",
            format="csv",
            scope="header",
            evidence_class="candidate_set_oracle_appendix_only",
        ),
    ]
    source_by_field: dict[str, list[dict[str, str]]] = defaultdict(list)
    for source in sources:
        for field in source["fields"]:
            source_by_field[field].append(
                {
                    "artifact_id": source["artifact_id"],
                    "evidence_class": source["evidence_class"],
                }
            )
    entries = []
    for field, field_sources in sorted(source_by_field.items()):
        entries.append(
            {
                "legacy_field": field,
                "sources": field_sources,
                **_legacy_artifact_field_handling(field, field_sources),
            }
        )
    status_counts = Counter(str(entry["v6_status"]) for entry in entries)
    return {
        "schema_version": "legacy-v3-artifact-metric-catalog-v1",
        "legacy_artifact_count": len(sources),
        "legacy_field_occurrence_count": sum(len(source["fields"]) for source in sources),
        "legacy_unique_field_count": len(entries),
        "all_legacy_fields_accounted_for": all(entry["v6_status"] != "unaccounted" for entry in entries),
        "unaccounted_field_count": sum(entry["v6_status"] == "unaccounted" for entry in entries),
        "status_counts": dict(sorted(status_counts.items())),
        "evidence_boundary": {
            "historical_live_agent_diagnostic": (
                "preserved and reproducible as historical coverage; not pooled with V6"
            ),
            "candidate_set_oracle_appendix_only": (
                "real numerical executions with retrospective candidate selection; upper bound only"
            ),
            "current_v6": (
                "recomputed from immutable online ledgers, strict verifier, matched arms, and online selected-incumbent timing"
            ),
        },
        "artifacts": sources,
        "fields": entries,
    }
def legacy_compatible_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute corrected counterparts of the old metric family from formal rows."""

    by_arm: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_arm[str(row["arm_id"])].append(row)
    summaries = {arm: _arm_legacy_summary(arm_rows) for arm, arm_rows in sorted(by_arm.items())}
    return {
        "schema_version": "formal-v6-legacy-compatible-metrics-v1",
        "semantics": {
            "numerical_success": "the online selected run passed the exact verifier contract",
            "task_correct": "numerical success, or deterministic correct fail-closed on an inconsistent system",
            "repair": "a rejected trusted execution followed by a later verifier-accepted execution",
            "costs": "numerical lifecycle, online wall, provider, and selected deployment timing remain separate",
            "fallback": "hidden fallback is prohibited and therefore always zero for formal V6 agent arms",
        },
        "arm_summaries": summaries,
    }


def write_legacy_compatibility_assets(
    *,
    output_dir: Path,
    legacy_summary_path: Path | None = None,
    legacy_artifact_dir: Path | None = None,
) -> dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    payloads = {
        "v2_unique_167_inventory.json": build_v2_unique_inventory(
            legacy_summary_path=legacy_summary_path
        ),
        "legacy_metric_crosswalk.json": legacy_metric_crosswalk(),
    }
    if legacy_artifact_dir is not None:
        payloads["legacy_artifact_metric_catalog.json"] = build_legacy_artifact_metric_catalog(
            legacy_artifact_dir=legacy_artifact_dir
        )
    hashes = {}
    for name, payload in payloads.items():
        path = output_dir / name
        path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes


def _artifact_schema(
    path: Path,
    *,
    artifact_id: str,
    format: str,
    scope: str,
    evidence_class: str,
) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"legacy artifact missing: {path}")
    row_count: int | None = None
    if format == "csv":
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            fields = list(reader.fieldnames or [])
            row_count = sum(1 for _ in reader)
    elif format == "jsonl":
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        fields = sorted({key for row in rows for key in row})
        row_count = len(rows)
    elif format == "json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        selected = payload if scope == "top_level" else payload[scope]
        if not isinstance(selected, dict):
            raise ValueError(f"legacy artifact scope must be an object: {path}:{scope}")
        fields = sorted(selected)
        if isinstance(payload, dict) and isinstance(payload.get("case_results"), list):
            row_count = len(payload["case_results"])
    else:
        raise ValueError(f"unsupported legacy artifact format: {format}")
    return {
        "artifact_id": artifact_id,
        "file": path.name,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "format": format,
        "scope": scope,
        "evidence_class": evidence_class,
        "row_count": row_count,
        "field_count": len(fields),
        "fields": fields,
    }


def _legacy_artifact_field_handling(
    field: str, sources: list[dict[str, str]]
) -> dict[str, str]:
    evidence_classes = {source["evidence_class"] for source in sources}
    if evidence_classes <= {
        "candidate_set_oracle_appendix_only",
        "legacy_online_vs_candidate_set_oracle_comparison_appendix_only",
    }:
        return {
            "v6_status": "preserved_appendix_only",
            "v6_replacement": _oracle_field_replacement(field),
            "reason": "retrospective candidate selection is not online agent performance",
        }
    metadata_fields = {
        "agent_mode",
        "budget",
        "case_id",
        "evaluation_id",
        "memory_store_path",
        "policy_artifact_path",
        "provider",
        "route_policy_artifact_path",
        "run_id",
        "runtime",
        "started_at",
        "suite",
        "summary_json_path",
        "workflow_policy_artifact_path",
    }
    retired_fields = {
        "adaptive_tool_call_count",
        "diagnosis_fix_fallback_count",
        "information_gap_count",
        "llm_fallback_count",
        "llm_fallback_rate",
        "memory_added_count",
        "policy_decision_count",
        "policy_fallback_count",
        "policy_selected_count",
        "recommendation_fallback_reason",
        "recommendation_fallback_used",
    }
    if field in metadata_fields:
        return {
            "v6_status": "metadata_or_provenance",
            "v6_replacement": "immutable campaign plan, private provenance ledger, and artifact manifest",
            "reason": "recorded for replay but not interpreted as a performance estimand",
        }
    if field in retired_fields:
        return {
            "v6_status": "retired_or_corrected",
            "v6_replacement": _retired_field_replacement(field),
            "reason": "the old learned-policy/hidden-fallback/online-write semantics are outside V6",
        }
    return {
        "v6_status": "retained_or_strictly_redefined",
        "v6_replacement": _online_field_replacement(field),
        "reason": "recomputed from current typed proposals, trusted executions, verifier, and provider ledgers",
    }


def _online_field_replacement(field: str) -> str:
    if field in {"total_time_sec", "mean_total_time_sec", "median_total_time_sec"}:
        return "separate numerical_lifecycle, full_online_search_wall, and selected_incumbent_deployment clocks"
    if "time_to_success" in field:
        return "end_to_end_time_to_first_verified_solution with frozen failure penalty"
    if field.startswith("llm_") or "llm_latency" in field:
        return "provider call ledger: status, input/output tokens, latency, and known USD cost"
    if "workflow" in field:
        return "canonical typed SolverActionSpec plus lifecycle intent and proposal hash"
    if "repair" in field or "diagnosis" in field or "fix_event" in field or "failure_recover" in field:
        return "rejected trusted execution followed by a later verifier-accepted structured-feedback action"
    if "memory_hit" in field:
        return "evaluation-disjoint frozen RQ4 retrieval count; no online memory write"
    if "invalid_proposal" in field:
        return "separate malformed, illegal, duplicate, unaffordable, and provider-failed proposal counts"
    if "success" in field or field in {"top1_success", "top3_success"}:
        return "exact verifier success, task correctness, and correct fail-closed reported separately"
    if "attempt" in field:
        return "charged proposal count and trusted-execution count reported separately"
    return "current per-run strict metric ledger or legacy-compatible derived field"


def _retired_field_replacement(field: str) -> str:
    if "fallback" in field:
        return "hidden fallback prohibited; deterministic controls are separate arms"
    if field == "memory_added_count":
        return "zero online writes; RQ4 uses a frozen evaluation-disjoint corpus"
    if field.startswith("policy_") or field == "adaptive_tool_call_count":
        return "one dynamic typed action per charged MiniMax proposal; no trained/fixed workflow policy"
    return "structured public feedback and typed-action revision ledger"


def _oracle_field_replacement(field: str) -> str:
    if field in {"case_id", "full_system", "single_agent"}:
        return "appendix provenance/arm metadata"
    if "memory" in field or "process_peak" in field:
        return "strict V6 peak RSS fraction and per-action memory ledger; old value retained only as oracle diagnostic"
    if "residual" in field:
        return "exact original-system verifier residual; old oracle value retained in appendix"
    if "setup" in field or "solve" in field or "verify" in field or "time" in field:
        return "RQ3 lifecycle components or online selected-incumbent timing; old value remains appendix-only"
    if "speedup" in field or "break_even" in field or "amortized" in field:
        return "matched RQ3 effect/break-even analysis; retrospective oracle counterpart remains appendix-only"
    if field in {"solver", "preconditioner", "backend"} or "parameter" in field or field in {
        "drop_tol",
        "fill_factor",
        "ilu_permc_spec",
        "scaling",
        "restart",
        "amg_cycle",
        "amg_max_levels",
        "amg_max_coarse",
        "amg_strength",
        "amg_smooth",
        "amg_presmoother",
        "amg_postsmoother",
    }:
        return "typed proposal and parameter-revision ledger; oracle-selected value remains appendix-only"
    return "preserved raw appendix diagnostic; no direct online V6 claim"


def _arm_legacy_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    count = len(rows)
    success = sum(bool(row.get("satisfied")) for row in rows)
    task_correct = sum(bool(row.get("task_correct")) for row in rows)
    fail_closed = sum(bool(row.get("correct_fail_closed")) for row in rows)
    recovery_triggered = sum(bool(row.get("execution_recovery_triggered")) for row in rows)
    recovery_success = sum(bool(row.get("execution_recovery_success")) for row in rows)
    provider_failure_runs = sum(int(row.get("provider_failure_count") or 0) > 0 for row in rows)
    provider_calls = sum(int(row.get("provider_call_count") or 0) for row in rows)
    provider_failures = sum(int(row.get("provider_failure_count") or 0) for row in rows)
    proposals = sum(int(row.get("proposal_count") or 0) for row in rows)
    invalid = sum(
        int(row.get("malformed_proposal_count") or 0) + int(row.get("illegal_proposal_count") or 0)
        for row in rows
    )
    trusted = [int(row.get("trusted_execution_count") or 0) for row in rows]
    rejected = [
        int(row.get("trusted_execution_count") or 0) - int(row.get("accepted_execution_count") or 0)
        for row in rows
    ]
    provider_latency = sum(float(row.get("provider_latency_sec") or 0.0) for row in rows)
    numerical = [
        float(row["action_worker_numerical_time_sec"])
        for row in rows
        if row.get("action_worker_numerical_time_sec") is not None
    ]
    online_wall = [
        float(row["workload_wall_time_sec"])
        for row in rows
        if row.get("workload_wall_time_sec") is not None
    ]
    deployment = [
        float(row["best_verified_execution_time_sec"])
        for row in rows
        if row.get("best_verified_execution_time_sec") is not None
    ]
    time_to_success = [
        float(row["time_to_first_verified_solution_sec"])
        for row in rows
        if row.get("time_to_first_verified_solution_sec") is not None
    ]
    selected_actions = Counter(
        str(row["selected_action_label"])
        for row in rows
        if row.get("selected_action_label")
    )
    first_actions = Counter(
        str(row["first_action_label"])
        for row in rows
        if row.get("first_action_label")
    )
    provider_participating = [
        row for row in rows if int(row.get("provider_call_count") or 0) > 0
    ]
    provider_clean = sum(
        bool(row.get("task_correct")) and int(row.get("provider_failure_count") or 0) == 0
        for row in provider_participating
    )
    first_recommendation_success = sum(bool(row.get("top1_success")) for row in rows)
    protocol_hashes = sorted(
        {str(row.get("protocol_sha256")) for row in rows if row.get("protocol_sha256")}
    )
    campaign_ids = sorted(
        {str(row.get("campaign_id")) for row in rows if row.get("campaign_id")}
    )
    workload_ids = [str(row.get("workload_id") or "") for row in rows]
    suite = (
        "v2_unique"
        if workload_ids and all(value.startswith("legacy167::") for value in workload_ids)
        else "formal_workload_panel"
    )
    proposal_budgets = sorted(
        {
            int(row["declared_proposal_budget"])
            for row in rows
            if row.get("declared_proposal_budget") is not None
        }
    )
    execution_budgets = sorted(
        {
            int(row["declared_trusted_execution_budget"])
            for row in rows
            if row.get("declared_trusted_execution_budget") is not None
        }
    )
    return {
        "evaluation_id": {
            "protocol_sha256s": protocol_hashes,
            "campaign_count": len(campaign_ids),
        },
        "suite": suite,
        "budget": {
            "proposal_budgets": proposal_budgets,
            "trusted_execution_budgets": execution_budgets,
        },
        "case_count": count,
        "success_count": success,
        "success_rate": _rate(success, count),
        "task_correct_count": task_correct,
        "task_correct_rate": _rate(task_correct, count),
        "correct_fail_closed_count": fail_closed,
        "correct_fail_closed_rate": _rate(fail_closed, count),
        "unexpected_failure_count": count - task_correct,
        "unexpected_failure_rate": _rate(count - task_correct, count),
        "first_recommendation_success_count": first_recommendation_success,
        "first_recommendation_success_rate": _rate(first_recommendation_success, count),
        "top1_success_count": sum(bool(row.get("top1_success")) for row in rows),
        "top1_success_rate": _rate(sum(bool(row.get("top1_success")) for row in rows), count),
        "top3_success_count": sum(bool(row.get("top3_success")) for row in rows),
        "top3_success_rate": _rate(sum(bool(row.get("top3_success")) for row in rows), count),
        "repair_trigger_count": recovery_triggered,
        "repair_trigger_rate": _rate(recovery_triggered, count),
        "repair_success_count": recovery_success,
        "repair_success_rate_given_trigger": _rate(recovery_success, recovery_triggered),
        "failure_recovered_count": recovery_success,
        "failure_recovered_rate": _rate(recovery_success, count),
        "no_success_count": count - success,
        "invalid_proposal_count": invalid,
        "invalid_proposal_rate": _rate(invalid, proposals),
        "proposal_decision_count": proposals,
        "llm_call_count": provider_calls,
        "llm_success_count": provider_calls - provider_failures,
        "llm_failure_count": provider_failures,
        "llm_prompt_tokens": sum(int(row.get("input_tokens") or 0) for row in rows),
        "llm_completion_tokens": sum(int(row.get("output_tokens") or 0) for row in rows),
        "llm_total_tokens": sum(
            int(row.get("input_tokens") or 0) + int(row.get("output_tokens") or 0) for row in rows
        ),
        "llm_fallback_count": 0,
        "llm_fallback_rate": 0.0,
        "recommendation_fallback_count": 0,
        "recommendation_fallback_rate": 0.0,
        "provider_clean_case_count": provider_clean,
        "provider_clean_case_rate": _rate(provider_clean, count),
        "provider_failure_case_count": provider_failure_runs,
        "provider_failure_case_rate": _rate(provider_failure_runs, count),
        "mean_attempt_count": mean(trusted) if trusted else None,
        "median_attempt_count": median(trusted) if trusted else None,
        "mean_failed_attempt_count": mean(rejected) if rejected else None,
        "total_llm_latency_sec": provider_latency,
        "mean_llm_latency_sec_per_call": provider_latency / provider_calls if provider_calls else None,
        "mean_llm_latency_sec_per_case": provider_latency / count if count else None,
        "mean_time_to_success_sec": mean(time_to_success) if time_to_success else None,
        "mean_numerical_lifecycle_time_sec": mean(numerical) if numerical else None,
        "median_numerical_lifecycle_time_sec": median(numerical) if numerical else None,
        "mean_full_online_search_wall_time_sec": mean(online_wall) if online_wall else None,
        "median_full_online_search_wall_time_sec": median(online_wall) if online_wall else None,
        "mean_selected_incumbent_deployment_time_sec": mean(deployment) if deployment else None,
        "median_selected_incumbent_deployment_time_sec": median(deployment) if deployment else None,
        "mean_total_time_sec": None,
        "median_total_time_sec": None,
        "ambiguous_total_time_metric_status": "deprecated; use the three separated time families",
        "accepted_workflow_top10": selected_actions.most_common(10),
        "first_workflow_top10": first_actions.most_common(10),
        "final_failure_taxonomy": dict(
            sorted(Counter(str(row.get("terminal_outcome") or "unknown") for row in rows).items())
        ),
        "provider": sorted(
            {
                str(name)
                for row in rows
                for name in str(row.get("provider_names") or "").split(";")
                if name
            }
        ),
        "runtime": "formal_unified_runtime",
        "hidden_fallback_count": 0,
    }


def _rate(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _sha256_json(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()

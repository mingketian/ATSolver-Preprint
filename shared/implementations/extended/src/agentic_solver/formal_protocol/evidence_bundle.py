"""Build claim-auditable ledgers and publication artifacts from formal campaigns."""

from __future__ import annotations

import csv
import hashlib
import html
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

from agentic_solver.formal_protocol.analysis import hierarchical_bootstrap_mean_ci
from agentic_solver.formal_protocol.campaign_plan import load_campaign_plan
from agentic_solver.formal_protocol.manifest import canonical_sha256
from agentic_solver.formal_protocol.native_actions import (
    NativeSolverConfigurationAction,
    native_preconditioner_name,
)
from agentic_solver.formal_protocol.reporting import load_completed_campaign_path
from agentic_solver.formal_protocol.schemas import FormalCampaignResult
from agentic_solver.formal_protocol.tuning_analysis import analyze_formal_tuning


def build_formal_evidence_bundle(
    *,
    campaign_root: Path,
    aggregate_dir: Path,
    output_dir: Path,
    allow_development_artifacts: bool,
    bootstrap_samples: int,
    seed: int,
    campaign_plan: Path | None = None,
) -> dict[str, Any]:
    """Create all claim-facing tables from immutable campaign artifacts.

    The builder never reruns a solver and never repairs missing measurements.
    It fails closed on mixed protocol hashes or incomplete aggregate inputs.
    """
    campaigns = _load_campaigns(campaign_root, allow_development_artifacts)
    metrics = _read_csv(aggregate_dir / "private_run_metrics.csv")
    comparisons = json.loads((aggregate_dir / "paired_comparisons.json").read_text(encoding="utf-8"))
    summary = json.loads((aggregate_dir / "formal_evaluation_summary.json").read_text(encoding="utf-8"))
    legacy_compatible_metrics = json.loads(
        (aggregate_dir / "legacy_compatible_metrics.json").read_text(encoding="utf-8")
    )
    legacy_metric_crosswalk = json.loads(
        (aggregate_dir / "legacy_metric_crosswalk.json").read_text(encoding="utf-8")
    )
    paper320_metric_crosswalk = json.loads(
        (aggregate_dir / "paper320_metric_crosswalk.json").read_text(encoding="utf-8")
    )
    unified_metric_registry = json.loads(
        (aggregate_dir / "unified_metric_registry.json").read_text(encoding="utf-8")
    )
    legacy_catalog_path = aggregate_dir / "legacy_artifact_metric_catalog.json"
    legacy_artifact_metric_catalog = (
        json.loads(legacy_catalog_path.read_text(encoding="utf-8"))
        if legacy_catalog_path.is_file()
        else None
    )
    protocol_sha256 = _one({campaign.protocol_sha256 for campaign in campaigns}, "protocol hash")
    plan = (
        load_campaign_plan(campaign_plan, require_frozen=not allow_development_artifacts)
        if campaign_plan is not None
        else None
    )
    if plan is not None and plan.protocol_sha256 != protocol_sha256:
        raise ValueError("evidence campaign plan and campaign tree have different protocol hashes")
    metric_protocols = {str(row["protocol_sha256"]) for row in metrics}
    if metric_protocols != {protocol_sha256}:
        raise ValueError("aggregate metrics and campaign tree have different protocol hashes")

    output_dir.mkdir(parents=True, exist_ok=True)
    private_dir = output_dir / "private"
    public_dir = output_dir / "public"
    figures_dir = output_dir / "figures"
    html_dir = output_dir / "html"
    for path in (private_dir, public_dir, figures_dir, html_dir):
        path.mkdir(parents=True, exist_ok=True)

    workload_alias = _workload_aliases(campaigns)
    case_rows, failure_rows = _case_ledgers(campaigns, metrics, workload_alias)
    tuning_rows, tuning_summary = _tuning_ledgers(campaigns, workload_alias)
    f2_rows = _f2_ledger(campaigns, workload_alias)
    matrix_alias = _matrix_aliases(metrics)
    rq3m_rows = _member_ledger(campaigns, workload_alias, matrix_alias, metrics, regime="M")
    rq3q_rows = _member_ledger(campaigns, workload_alias, matrix_alias, metrics, regime="Q")
    rq3m_break_even_rows = _rq3m_break_even(rq3m_rows)
    rq3m_primary_rows = _rq3m_primary_amortization(
        campaigns,
        workload_alias,
        metrics,
    )
    rq3m_setup_class_rows = _rq3m_setup_class_by_k(rq3m_primary_rows)
    rq4_rows = _rq4_ledger(campaigns, workload_alias)
    convergence_rows = _convergence_ledger(campaigns, workload_alias)
    success_rows = _success_at_k(metrics)
    effect_rows = _extended_effects(
        metrics,
        comparisons,
        bootstrap_samples=bootstrap_samples,
        seed=seed,
    )
    c2_rows = _c2_channel_ledger(metrics, workload_alias)
    c3_rows, c3_adaptation_rows = _c3_resource_ledgers(
        metrics,
        evaluation_panel=dict(plan.evaluation_panel) if plan is not None else None,
    )
    c4_rows = _c4_retrieval_ledger(metrics, workload_alias)

    private_mapping = [
        {"workload_id": private, "anonymous_workload": public}
        for private, public in sorted(workload_alias.items())
    ]
    _write_csv(private_dir / "identity_mapping.csv", private_mapping)
    _write_csv(private_dir / "per_case_ledger_private.csv", case_rows)
    public_case_rows = [_public_case_row(row) for row in case_rows]
    public_failure_rows = [_public_case_row(row) for row in failure_rows]
    tables = {
        "per_case_ledger_anonymous.csv": public_case_rows,
        "failure_ledger_anonymous.csv": public_failure_rows,
        "parameter_revision_ledger.csv": tuning_rows,
        "parameter_revision_arm_summary.csv": tuning_summary,
        "f2_parent_child_ledger.csv": f2_rows,
        "rq3m_member_amortization.csv": rq3m_rows,
        "rq3m_break_even.csv": rq3m_break_even_rows,
        "rq3m_primary_amortization.csv": rq3m_primary_rows,
        "rq3m_setup_class_by_k.csv": rq3m_setup_class_rows,
        "rq3q_sequence_steps.csv": rq3q_rows,
        "rq4_retrieval_ledger.csv": rq4_rows,
        "convergence_trace_ledger.csv": convergence_rows,
        "success_at_k.csv": success_rows,
        "extended_effect_sizes.csv": effect_rows,
        "c2_channel_ledger.csv": c2_rows,
        "c3_resource_condition_ledger.csv": c3_rows,
        "c3_cap_conditioned_adaptation_ledger.csv": c3_adaptation_rows,
        "c4_retrieval_channel_ledger.csv": c4_rows,
    }
    for name, rows in tables.items():
        _write_csv(public_dir / name, rows)
    (public_dir / "primary_rq1_matched_feedback_table.tex").write_text(
        _render_primary_rq1_table(
            metrics=metrics,
            success_rows=success_rows,
            effect_rows=effect_rows,
        ),
        encoding="utf-8",
    )
    (public_dir / "primary_rq2_fixed_parent_feedback_table.tex").write_text(
        _render_primary_rq2_table(f2_rows, effect_rows=effect_rows),
        encoding="utf-8",
    )
    (public_dir / "primary_c2_multimodal_channel_table.tex").write_text(
        _render_primary_c2_table(c2_rows, effect_rows=effect_rows),
        encoding="utf-8",
    )
    (public_dir / "primary_c3_memory_adaptation_table.tex").write_text(
        _render_primary_c3_table(
            c3_rows,
            c3_adaptation_rows,
            effect_rows=effect_rows,
        ),
        encoding="utf-8",
    )
    (public_dir / "primary_c4_retrieval_table.tex").write_text(
        _render_primary_c4_table(c4_rows, effect_rows=effect_rows),
        encoding="utf-8",
    )
    (public_dir / "primary_rq3m_setup_amortization_table.tex").write_text(
        _render_primary_rq3m_table(rq3m_primary_rows),
        encoding="utf-8",
    )
    # Appendix E requires a table per reported family, not only for the three
    # primary contrasts. These four cover the Q lifecycle, the matched retrieval
    # arms, the evidence-bounded failure attribution and the separate provider
    # ledger; each renders empty for a campaign that did not run that family.
    (public_dir / "primary_c5q_sequence_lifecycle_table.tex").write_text(
        _render_rq3q_sequence_table(metrics),
        encoding="utf-8",
    )
    (public_dir / "rq4_compatible_retrieval_table.tex").write_text(
        _render_rq4_retrieval_table(metrics),
        encoding="utf-8",
    )
    (public_dir / "failure_evidence_class_table.tex").write_text(
        _render_failure_class_table(metrics),
        encoding="utf-8",
    )
    (public_dir / "provider_accounting_table.tex").write_text(
        _render_provider_accounting_table(metrics),
        encoding="utf-8",
    )
    representative_traces = _representative_traces(campaigns, metrics, workload_alias)
    (public_dir / "representative_traces.json").write_text(
        json.dumps(
            {
                "schema_version": "atsolver-representative-traces-v1",
                "selection_rule": (
                    "deterministic by anonymous workload alias within each "
                    "research question and evidence class; never by measured outcome"
                ),
                "traces": representative_traces,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    (public_dir / "legacy_compatible_metrics.json").write_text(
        json.dumps(legacy_compatible_metrics, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (public_dir / "legacy_metric_crosswalk.json").write_text(
        json.dumps(legacy_metric_crosswalk, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (public_dir / "paper320_metric_crosswalk.json").write_text(
        json.dumps(paper320_metric_crosswalk, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (public_dir / "unified_metric_registry.json").write_text(
        json.dumps(unified_metric_registry, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    if legacy_artifact_metric_catalog is not None:
        (public_dir / "legacy_artifact_metric_catalog.json").write_text(
            json.dumps(legacy_artifact_metric_catalog, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    for rq in ("RQ1", "RQ2_F2", "RQ3_M", "RQ3_Q", "RQ4"):
        _write_csv(
            public_dir / f"{rq.lower()}_run_metrics.csv",
            [
                {
                    "anonymous_workload": workload_alias[str(row["workload_id"])],
                    **_public_metric_row(row),
                }
                for row in metrics
                if row["research_question"] == rq
            ],
        )

    figure_paths = _write_figures(
        figures_dir=figures_dir,
        metrics=metrics,
        success_rows=success_rows,
        f2_rows=f2_rows,
        rq3m_rows=rq3m_rows,
        rq3m_primary_rows=rq3m_primary_rows,
        rq3q_rows=rq3q_rows,
        rq4_rows=rq4_rows,
        convergence_rows=convergence_rows,
        tuning_summary=tuning_summary,
        c2_rows=c2_rows,
        c3_rows=c3_rows,
        c3_adaptation_rows=c3_adaptation_rows,
        c4_rows=c4_rows,
    )
    claim_rows = _claim_evidence_matrix(
        effect_rows=effect_rows,
        summary=summary,
        evidence_tier=_one({campaign.evidence_tier for campaign in campaigns}, "evidence tier"),
    )
    claim_payload = {
        "protocol_sha256": protocol_sha256,
        "claims": claim_rows,
        "artifact_sha256s": {},
    }
    claim_path = public_dir / "claim_evidence_matrix.json"
    claim_path.write_text(json.dumps(claim_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    bundle_summary = {
        "protocol_sha256": protocol_sha256,
        "evidence_tier": _one({campaign.evidence_tier for campaign in campaigns}, "evidence tier"),
        "campaign_count": len(campaigns),
        "run_count": len(metrics),
        "anonymous_workload_count": len(workload_alias),
        "failure_ledger_count": len(public_failure_rows),
        "parameter_revision_count": len(tuning_rows),
        "rq3m_member_count": len(rq3m_rows),
        "rq3q_member_count": len(rq3q_rows),
        "convergence_trace_count": len(convergence_rows),
        "claim_status_counts": dict(sorted(Counter(row["status"] for row in claim_rows).items())),
        "legacy_metric_count": legacy_metric_crosswalk["legacy_metric_count"],
        "legacy_metrics_fully_accounted": legacy_metric_crosswalk[
            "all_legacy_metrics_accounted_for"
        ],
        "legacy_compatibility_semantics": legacy_compatible_metrics["semantics"],
        "legacy_artifact_unique_field_count": (
            legacy_artifact_metric_catalog["legacy_unique_field_count"]
            if legacy_artifact_metric_catalog is not None
            else None
        ),
        "legacy_artifact_fields_fully_accounted": (
            legacy_artifact_metric_catalog["all_legacy_fields_accounted_for"]
            if legacy_artifact_metric_catalog is not None
            else None
        ),
        "canonical_metric_count": unified_metric_registry["canonical_metric_count"],
        "source_metric_alias_count": unified_metric_registry["source_alias_count"],
        "all_source_metric_names_accounted_for": unified_metric_registry[
            "all_source_names_accounted_for"
        ],
        "source_aggregate_summary": summary,
    }
    summary_path = public_dir / "evidence_bundle_summary.json"
    summary_path.write_text(json.dumps(bundle_summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _write_html_report(
        path=html_dir / "FORMAL_EVALUATION_REPORT_EN.html",
        language="en",
        summary=bundle_summary,
        claims=claim_rows,
        effects=effect_rows,
        figures=figure_paths,
    )
    _write_html_report(
        path=html_dir / "FORMAL_EVALUATION_REPORT_ZH.html",
        language="zh",
        summary=bundle_summary,
        claims=claim_rows,
        effects=effect_rows,
        figures=figure_paths,
    )

    artifact_hashes = _hash_tree(output_dir, exclude={claim_path})
    claim_payload["artifact_sha256s"] = artifact_hashes
    claim_path.write_text(json.dumps(claim_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    artifact_hashes[str(claim_path.relative_to(output_dir))] = _file_sha256(claim_path)
    manifest = {
        "schema_version": "formal-evidence-bundle-v1",
        "protocol_sha256": protocol_sha256,
        "source_campaign_root": str(campaign_root),
        "source_aggregate_dir": str(aggregate_dir),
        "artifact_sha256s": artifact_hashes,
    }
    manifest["manifest_sha256"] = canonical_sha256(manifest)
    (output_dir / "evidence_bundle_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return bundle_summary | {
        "output_dir": str(output_dir),
        "figure_count": len(figure_paths),
        "artifact_count": len(artifact_hashes) + 1,
    }


def _load_campaigns(root: Path, allow_development: bool) -> list[FormalCampaignResult]:
    paths = sorted(root.glob("**/private/campaign.json"))
    if not paths:
        raise ValueError(f"no completed campaigns found under {root}")
    campaigns = []
    for path in paths:
        campaign, _ = load_completed_campaign_path(path)
        if campaign.integrity_violations:
            raise ValueError(f"campaign has integrity violations: {campaign.campaign_id}")
        if campaign.evidence_tier != "formal_evaluation" and not allow_development:
            raise ValueError(f"non-formal campaign rejected: {campaign.campaign_id}")
        campaigns.append(campaign)
    _one({campaign.protocol_sha256 for campaign in campaigns}, "protocol hash")
    _one({campaign.evidence_tier for campaign in campaigns}, "evidence tier")
    return campaigns


def _case_ledgers(
    campaigns: list[FormalCampaignResult],
    metrics: list[dict[str, Any]],
    aliases: dict[str, str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    metrics_by_key = {
        (row["campaign_id"], row["arm_id"], int(row["repetition"])): row for row in metrics
    }
    rows = []
    for campaign in campaigns:
        rq_by_arm = {row.arm_id: row.research_question for row in campaign.summaries}
        contract = campaign.private_workloads[0].contract
        for arm_id, isolated_runs in campaign.arm_results.items():
            for repetition, isolated in enumerate(isolated_runs):
                metric = metrics_by_key[(campaign.campaign_id, arm_id, repetition)]
                result = isolated.result
                proposals = result.run.proposals if result else []
                executions = result.run.executions if result else []
                failures = sorted({row.failure_label for row in executions if row.failure_label})
                rows.append(
                    {
                        "campaign_id": campaign.campaign_id,
                        "workload_id": metric["workload_id"],
                        "anonymous_workload": aliases[metric["workload_id"]],
                        "research_question": rq_by_arm.get(arm_id, metric["research_question"]),
                        "arm_id": arm_id,
                        "repetition": repetition,
                        "regime": contract.regime,
                        "system_count": contract.system_count,
                        "rhs_count": contract.rhs_count,
                        "target_tolerance": contract.target_tolerance,
                        "peak_memory_budget_bytes": contract.peak_memory_bytes,
                        "per_action_timeout_sec": contract.per_action_timeout_sec,
                        "workload_deadline_sec": contract.workload_deadline_sec,
                        "proposal_budget": contract.proposal_budget,
                        "trusted_execution_budget": contract.trusted_execution_budget,
                        "satisfied": bool(result and result.satisfied),
                        "applicable": metric.get("applicable", True),
                        "not_applicable_reason": metric.get("not_applicable_reason", ""),
                        "terminal_outcome": result.run.terminal_outcome if result else "worker_error",
                        "proposal_count": len(proposals),
                        "trusted_execution_count": len(executions),
                        "provider_failure_count": sum(row.terminal_outcome == "provider_failed" for row in proposals),
                        "malformed_count": sum(row.parse_status == "malformed" for row in proposals),
                        "illegal_count": sum(row.legality_status == "illegal" for row in proposals),
                        "duplicate_count": sum(row.duplicate for row in proposals),
                        "accepted_execution_count": sum(row.accepted for row in executions),
                        "first_accept_proposal_index": metric.get("first_accept_proposal_index"),
                        "failure_labels": ";".join(failures),
                        "failure_stages": metric.get("failure_stages", ""),
                        "terminal_failure_category": metric.get(
                            "terminal_failure_category"
                        ),
                        "proposal_failure_category_counts": metric.get(
                            "proposal_failure_category_counts", "{}"
                        ),
                        "execution_failure_category_counts": metric.get(
                            "execution_failure_category_counts", "{}"
                        ),
                        "failure_category_counts": metric.get(
                            "failure_category_counts", "{}"
                        ),
                        "failure_stage_counts": metric.get("failure_stage_counts", "{}"),
                        "action_worker_abnormal_exit_count": metric.get(
                            "action_worker_abnormal_exit_count"
                        ),
                        "action_worker_failure_details": metric.get(
                            "action_worker_failure_details", ""
                        ),
                        "worst_true_relative_residual": metric.get("worst_true_relative_residual"),
                        "worst_attempted_true_relative_residual": metric.get(
                            "worst_attempted_true_relative_residual"
                        ),
                        "iteration_count": metric.get("iteration_count"),
                        "selected_incumbent_iteration_count": metric.get(
                            "selected_incumbent_iteration_count"
                        ),
                        "residual_history_point_count": metric.get("residual_history_point_count"),
                        "residual_reduction_factor_min": metric.get("residual_reduction_factor_min"),
                        "convergence_pattern_counts": metric.get("convergence_pattern_counts"),
                        "preprocess_time_sec": metric.get("preprocess_time_sec"),
                        "setup_time_sec": metric.get("setup_time_sec"),
                        "solve_time_sec": metric.get("solve_time_sec"),
                        "verify_time_sec": metric.get("verify_time_sec"),
                        "time_to_first_verified_solution_sec": metric.get("time_to_first_verified_solution_sec"),
                        "selected_policy_deployment_time_sec": metric.get("best_verified_execution_time_sec"),
                        "candidate_set_oracle_deployment_time_sec": metric.get(
                            "oracle_best_verified_execution_time_sec"
                        ),
                        "provider_latency_sec": metric.get("provider_latency_sec"),
                        "input_tokens": metric.get("input_tokens"),
                        "output_tokens": metric.get("output_tokens"),
                        "provider_cost_usd": metric.get("provider_cost_usd"),
                        "provider_pricing_complete": metric.get("provider_pricing_complete"),
                        "peak_rss_bytes": metric.get("peak_rss_bytes"),
                        "retained_rss_bytes": metric.get("retained_rss_bytes"),
                        "worker_error": isolated.worker_error or "",
                    }
                )
    failures = [
        row
        for row in rows
        if bool(row.get("applicable", True))
        and (
            not row["satisfied"]
        or row["provider_failure_count"]
        or row["malformed_count"]
        or row["illegal_count"]
        or row["duplicate_count"]
        )
    ]
    return rows, failures


def _c2_channel_ledger(
    metrics: list[dict[str, Any]], aliases: dict[str, str]
) -> list[dict[str, Any]]:
    """Return the complete anonymous run ledger for the pixel-only C2 intervention."""

    arms = {"channel_C", "channel_D", "channel_E", "channel_G"}
    rows = []
    for row in metrics:
        arm = str(row.get("arm_id") or "")
        if arm not in arms:
            continue
        workload = str(row["workload_id"])
        rows.append(
            {
                "anonymous_workload": aliases[workload],
                "provenance_block_id": row.get("provenance_block_id"),
                "arm_id": arm,
                "channel": arm.removeprefix("channel_"),
                "repetition": int(row["repetition"]),
                "provider_repetition_label": _provider_repetition_label(
                    row,
                    required=True,
                ),
                "applicable": _as_bool(row.get("applicable", True)),
                "satisfied": _as_bool(row.get("satisfied")),
                "first_action_accepted": _as_bool(row.get("top1_success")),
                "invalid_proposal_rate": _float_or_none(
                    row.get("invalid_proposal_rate")
                ),
                "selected_action_label": row.get("selected_action_label"),
                "selected_setup_class": row.get("selected_setup_class"),
                "selected_policy_deployment_time_sec": row.get(
                    "best_verified_execution_time_sec"
                ),
                "input_tokens": row.get("input_tokens"),
                "output_tokens": row.get("output_tokens"),
                "image_input_tokens": row.get("image_input_tokens"),
                "image_token_accounting_complete": row.get(
                    "image_token_accounting_complete"
                ),
                "image_panel_count": row.get("image_panel_count"),
                "image_panel_ids": row.get("image_panel_ids"),
                "shared_render_time_sec": row.get("render_time_sec"),
                "provider_latency_sec": row.get("provider_latency_sec"),
                "provider_cost_usd": row.get("provider_cost_usd"),
                "workload_failure_class": row.get("workload_failure_class"),
                "terminal_failure_category": row.get("terminal_failure_category"),
            }
        )
    return rows


def _provider_repetition_label(
    row: dict[str, Any], *, required: bool = False
) -> int | None:
    """Return the independent provider seed required for a public run ledger.

    ``repetition`` identifies repeated isolated executions *inside* one
    campaign. It is not sufficient to distinguish independent Gemini
    repetitions, which are carried by separate seed-labelled campaigns.
    Claim-facing public ledgers retain both axes for a unique, auditable row.
    """

    value = row.get("provider_repetition_label")
    if value in (None, "") and required:
        raise ValueError(
            "claim-facing public ledger row is missing provider_repetition_label"
        )
    if value in (None, ""):
        return None
    return int(value)


def _c3_axis_point(workload_id: str) -> tuple[str | None, str | None, str]:
    base, separator, suffix = workload_id.partition("::")
    if not separator:
        return None, None, workload_id
    if suffix.startswith("ram"):
        return "memory", suffix.removeprefix("ram"), base
    if suffix.startswith("tol") and "-k" in suffix:
        tolerance, fill = suffix.removeprefix("tol").split("-k", 1)
        return "fill", f"tau={tolerance};k={fill}", base
    if suffix.startswith("tol"):
        return "tolerance", suffix.removeprefix("tol"), base
    return None, suffix, base


def _c3_resource_ledgers(
    metrics: list[dict[str, Any]],
    *,
    evaluation_panel: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build cap/tolerance/fill rows and paired within-case RAM transitions."""

    allowed = {"fixed_expert", "single_call", "full", "scripted_ilu_k"}
    selected = [row for row in metrics if str(row.get("arm_id")) in allowed]
    base_ids = sorted(
        {
            _c3_axis_point(str(row["workload_id"]))[2]
            for row in selected
            if _c3_axis_point(str(row["workload_id"]))[0] is not None
        }
    )
    base_alias = {value: f"mechanism_case_{index:02d}" for index, value in enumerate(base_ids)}
    probe = dict((evaluation_panel or {}).get("probe") or {})

    def route_status(base: str, cap_mib: int | None) -> str | None:
        if cap_mib is None:
            return None
        matrix_name = base.removeprefix("ss-").split("/")[-1]
        record = next(
            (
                value
                for key, value in probe.items()
                if str(key).split("/")[-1] == matrix_name
            ),
            None,
        )
        if not isinstance(record, dict):
            return None
        routes = dict(record.get("routes") or {})
        value = routes.get(str(cap_mib))
        return str(value) if value is not None else None

    rows = []
    for row in selected:
        axis, level, base = _c3_axis_point(str(row["workload_id"]))
        if axis is None:
            continue
        cap_mib = (
            int(float(row["peak_rss_budget_bytes"])) // 1024**2
            if row.get("peak_rss_budget_bytes") not in (None, "")
            else None
        )
        prespecified_route = route_status(base, cap_mib)
        no_legal_route = bool(
            prespecified_route and prespecified_route.startswith("none")
        )
        correct_resource_abstention = bool(
            no_legal_route
            and int(float(row.get("stop_proposal_count") or 0)) > 0
            and str(row.get("terminal_outcome") or "") == "stopped"
        )
        rows.append(
            {
                "anonymous_mechanism_case": base_alias[base],
                "provenance_block_id": row.get("provenance_block_id"),
                "sweep_axis": axis,
                "sweep_level": level,
                "arm_id": row.get("arm_id"),
                "repetition": int(row["repetition"]),
                "target_tolerance": row.get("target_tolerance"),
                "memory_cap_mib": cap_mib,
                "prespecified_route_status": prespecified_route,
                "prespecified_no_legal_route": no_legal_route,
                "correct_resource_abstention": correct_resource_abstention,
                "resource_decision_correct": (
                    _as_bool(row.get("satisfied")) or correct_resource_abstention
                ),
                "applicable": _as_bool(row.get("applicable", True)),
                "satisfied": _as_bool(row.get("satisfied")),
                "selected_backend": row.get("selected_backend"),
                "selected_solver": row.get("selected_solver"),
                "selected_preconditioner": row.get("selected_preconditioner"),
                "selected_setup_class": row.get("selected_setup_class"),
                "selected_ilu_fill_level": row.get("selected_ilu_fill_level"),
                "selected_action_label": row.get("selected_action_label"),
                "contract_memory_observed_bytes": row.get(
                    "contract_memory_observed_bytes"
                ),
                "peak_rss_fraction_of_budget": row.get(
                    "peak_rss_fraction_of_budget"
                ),
                "selected_policy_deployment_time_sec": row.get(
                    "best_verified_execution_time_sec"
                ),
                "setup_time_sec": row.get("setup_time_sec"),
                "solve_time_sec": row.get("solve_time_sec"),
                "iteration_count": row.get("selected_incumbent_iteration_count"),
                "factor_nnz": row.get("factor_nnz_max"),
                "fill_ratio": row.get("fill_ratio_max"),
                "worst_true_relative_residual": row.get(
                    "worst_true_relative_residual"
                ),
                "workload_failure_class": row.get("workload_failure_class"),
                "terminal_failure_category": row.get("terminal_failure_category"),
                "terminal_outcome": row.get("terminal_outcome"),
                "stop_proposal_count": row.get("stop_proposal_count"),
            }
        )

    memory_rows = [row for row in rows if row["sweep_axis"] == "memory"]
    by_unit: dict[tuple[str, str, int], dict[int, dict[str, Any]]] = defaultdict(dict)
    for row in memory_rows:
        cap = int(row["memory_cap_mib"])
        key = (
            str(row["anonymous_mechanism_case"]),
            str(row["arm_id"]),
            int(row["repetition"]),
        )
        if cap in by_unit[key]:
            raise ValueError(f"duplicate C3 RAM point for {key} at {cap} MiB")
        by_unit[key][cap] = row
    adaptation = []
    for (case, arm, repetition), points in sorted(by_unit.items()):
        caps = sorted(points)
        satisfying_classes = [
            str(points[cap].get("selected_setup_class"))
            for cap in caps
            if _as_bool(points[cap].get("satisfied"))
            and points[cap].get("selected_setup_class") not in (None, "")
        ]
        highest = max(caps) if caps else None
        for cap in caps:
            current = points[cap]
            reference = points.get(highest) if highest is not None else None
            joint = bool(
                reference is not None
                and _as_bool(current.get("satisfied"))
                and _as_bool(reference.get("satisfied"))
            )
            adaptation.append(
                {
                    "anonymous_mechanism_case": case,
                    "arm_id": arm,
                    "repetition": repetition,
                    "memory_cap_mib": cap,
                    "reference_cap_mib": highest,
                    "satisfied": current.get("satisfied"),
                    "selected_setup_class": current.get("selected_setup_class"),
                    "reference_satisfied": (
                        reference.get("satisfied") if reference is not None else None
                    ),
                    "reference_selected_setup_class": (
                        reference.get("selected_setup_class")
                        if reference is not None
                        else None
                    ),
                    "jointly_satisfying_with_reference_cap": joint,
                    "setup_class_changed_vs_reference_cap": (
                        str(current.get("selected_setup_class"))
                        != str(reference.get("selected_setup_class"))
                        if joint and reference is not None
                        else None
                    ),
                    "any_setup_class_change_across_satisfying_caps": (
                        len(set(satisfying_classes)) > 1
                    ),
                    "direct_selected": current.get("selected_setup_class") == "direct",
                    "reference_direct_selected": (
                        reference.get("selected_setup_class") == "direct"
                        if reference is not None
                        else None
                    ),
                }
            )
    return rows, adaptation


def _c4_retrieval_ledger(
    metrics: list[dict[str, Any]], aliases: dict[str, str]
) -> list[dict[str, Any]]:
    """Return the C4 intent-to-treat ledger, including censored wasted slots."""

    arms = {
        "no_rag",
        "knowledge",
        "knowledge_experience",
        "static_text",
        "knowledge_static_experience_control",
    }
    rows = []
    for row in metrics:
        arm = str(row.get("arm_id") or "")
        if arm not in arms:
            continue
        workload = str(row["workload_id"])
        rows.append(
            {
                "anonymous_workload": aliases[workload],
                "provenance_block_id": row.get("provenance_block_id"),
                "arm_id": arm,
                "repetition": int(row["repetition"]),
                "applicable": _as_bool(row.get("applicable", True)),
                "satisfied": _as_bool(row.get("satisfied")),
                "unsuccessful_proposal_slots_before_first_acceptance": row.get(
                    "unsuccessful_proposal_slots_before_first_acceptance"
                ),
                "first_acceptance_censored_at_proposal_budget": row.get(
                    "first_acceptance_censored_at_proposal_budget"
                ),
                "proposal_budget": row.get("declared_proposal_budget"),
                "proposal_count": row.get("proposal_count"),
                "trusted_execution_count": row.get("trusted_execution_count"),
                "rejected_execution_count": row.get("rejected_execution_count"),
                "invalid_proposal_rate": row.get("invalid_proposal_rate"),
                "retrieved_card_count": row.get("retrieved_experience_count"),
                "canonical_context_bytes": (
                    row.get("retrieval_context_declared_bytes")
                    if row.get("retrieval_context_declared_bytes") not in (None, "")
                    else row.get("retrieval_context_bytes")
                ),
                "knowledge_retrieval_score": row.get(
                    "retrieval_knowledge_mean_score"
                ),
                "experience_match_score": row.get(
                    "retrieval_experience_mean_score"
                ),
                "family_overlap_count": row.get("retrieval_family_overlap_count"),
                "knowledge_static_exact_byte_match": row.get(
                    "retrieval_knowledge_static_exact_byte_match"
                ),
                "input_tokens": row.get("input_tokens"),
                "output_tokens": row.get("output_tokens"),
                "provider_latency_sec": row.get("provider_latency_sec"),
                "provider_cost_usd": row.get("provider_cost_usd"),
                "selected_action_label": row.get("selected_action_label"),
                "workload_failure_class": row.get("workload_failure_class"),
                "terminal_failure_category": row.get("terminal_failure_category"),
            }
        )
    return rows


def _tuning_ledgers(
    campaigns: list[FormalCampaignResult], aliases: dict[str, str]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    for campaign in campaigns:
        analysis = analyze_formal_tuning(campaign)
        workload_id = campaign.private_workloads[0].workload_id
        for row in analysis.transitions:
            rows.append(
                {
                    "anonymous_workload": aliases[workload_id],
                    **row.model_dump(mode="json"),
                }
            )
        for row in analysis.arm_summaries:
            summaries.append(
                {
                    "anonymous_workload": aliases[workload_id],
                    **row.model_dump(mode="json"),
                }
            )
    return rows, summaries


def _f2_ledger(campaigns: list[FormalCampaignResult], aliases: dict[str, str]) -> list[dict[str, Any]]:
    rows = []
    for campaign in campaigns:
        if not any(row.research_question == "RQ2_F2" for row in campaign.summaries):
            continue
        workload_id = campaign.private_workloads[0].workload_id
        parent = campaign.arm_results.get("fixed_parent", [])
        parent_result = parent[0].result if parent else None
        parent_failure = (
            parent_result.run.executions[-1].failure_label
            if parent_result and parent_result.run.executions
            else "not_executed"
        )
        endpoint_by_arm = {
            row.arm_id: row
            for row in (
                campaign.rq2_analysis.children
                if campaign.rq2_analysis is not None
                else []
            )
        }
        for arm in ("f2_none", "f2_scalar", "f2_structured", "f2_placebo_structured"):
            for repetition, isolated in enumerate(campaign.arm_results.get(arm, [])):
                result = isolated.result
                endpoint = endpoint_by_arm.get(arm)
                rows.append(
                    {
                        "anonymous_workload": aliases[workload_id],
                        "arm_id": arm,
                        "repetition": repetition,
                        "eligible": campaign.eligibility_status == "eligible",
                        "parent_accepted": bool(parent_result and parent_result.satisfied),
                        "parent_failure_label": parent_failure,
                        "parent_artifact_sha256": (
                            campaign.fixed_parent_artifact.artifact_sha256
                            if campaign.fixed_parent_artifact is not None
                            else None
                        ),
                        "placebo_bank_sha256": (
                            campaign.rq2_analysis.placebo_bank_sha256
                            if campaign.rq2_analysis is not None
                            else None
                        ),
                        "placebo_record_sha256": (
                            campaign.rq2_analysis.placebo_record_sha256
                            if campaign.rq2_analysis is not None
                            else None
                        ),
                        "placebo_source_provenance_sha256": (
                            campaign.rq2_analysis.placebo_source_provenance_sha256
                            if campaign.rq2_analysis is not None
                            else None
                        ),
                        "placebo_matching_policy": (
                            campaign.rq2_analysis.placebo_matching_policy
                            if campaign.rq2_analysis is not None
                            else None
                        ),
                        "primary_endpoint": "child_trusted_acceptance",
                        "child_accepted": bool(result and result.satisfied),
                        "child_terminal_outcome": result.run.terminal_outcome if result else "worker_error",
                        "child_execution_count": len(result.run.executions) if result else 0,
                        "child_cost_sec": _run_execution_cost(result),
                        "secondary_proposal_valid": (
                            endpoint.proposal_valid if endpoint is not None else None
                        ),
                        "secondary_proposal_legal": (
                            endpoint.proposal_legal if endpoint is not None else None
                        ),
                        "secondary_proposal_affordable": (
                            endpoint.proposal_affordable
                            if endpoint is not None
                            else None
                        ),
                        "secondary_proposal_nonduplicate": (
                            endpoint.proposal_nonduplicate
                            if endpoint is not None
                            else None
                        ),
                        "secondary_branch_changed": (
                            endpoint.branch_changed if endpoint is not None else None
                        ),
                        "secondary_diagnosis_relevant_change": (
                            endpoint.diagnosis_relevant_change
                            if endpoint is not None
                            else None
                        ),
                        "secondary_residual_reduction": (
                            endpoint.residual_reduction
                            if endpoint is not None
                            else None
                        ),
                        "secondary_residual_reduction_factor": (
                            endpoint.residual_reduction_factor
                            if endpoint is not None
                            else None
                        ),
                        "secondary_child_numerical_cost_sec": (
                            endpoint.child_numerical_cost_sec
                            if endpoint is not None
                            else None
                        ),
                    }
                )
    return rows


def _convergence_ledger(
    campaigns: list[FormalCampaignResult], aliases: dict[str, str]
) -> list[dict[str, Any]]:
    """Preserve execution/member residual curves without exposing private identities."""

    rows: list[dict[str, Any]] = []
    for campaign in campaigns:
        rq_by_arm = {row.arm_id: row.research_question for row in campaign.summaries}
        workload_id = campaign.private_workloads[0].workload_id
        for arm_id, isolated_runs in campaign.arm_results.items():
            for repetition, isolated in enumerate(isolated_runs):
                result = isolated.result
                if result is None:
                    continue
                for execution in result.run.executions:
                    for member_index, history in enumerate(execution.member_residual_histories):
                        if not history:
                            continue
                        rows.append(
                            {
                                "anonymous_workload": aliases[workload_id],
                                "research_question": rq_by_arm.get(arm_id, "unknown"),
                                "arm_id": arm_id,
                                "repetition": repetition,
                                "execution_index": execution.execution_index,
                                "source_proposal_index": execution.source_proposal_index,
                                "member_index": member_index,
                                "execution_accepted": execution.accepted,
                                "failure_label": execution.failure_label or "none",
                                "iteration_count": len(history),
                                "initial_true_residual": float(history[0]),
                                "final_callback_true_residual": float(history[-1]),
                                "best_callback_true_residual": float(min(history)),
                                "residual_history_json": json.dumps(
                                    [float(value) for value in history],
                                    separators=(",", ":"),
                                ),
                            }
                        )
    return rows


def _member_ledger(
    campaigns: list[FormalCampaignResult],
    aliases: dict[str, str],
    matrix_aliases: dict[str, str],
    metrics: list[dict[str, Any]],
    *,
    regime: str,
) -> list[dict[str, Any]]:
    rows = []
    matrix_by_campaign = {
        str(row["campaign_id"]): matrix_aliases[str(row["matrix_group_id"])] for row in metrics
    }
    for campaign in campaigns:
        workload = campaign.private_workloads[0]
        if workload.contract.regime != regime:
            continue
        members_per_execution = workload.contract.rhs_count * workload.contract.system_count
        for arm_id, isolated_runs in campaign.arm_results.items():
            for repetition, isolated in enumerate(isolated_runs):
                result = isolated.result
                if result is None:
                    continue
                for execution_index, execution in enumerate(result.run.executions):
                    start = execution_index * members_per_execution
                    feedback_rows = result.member_feedback[start : start + members_per_execution]
                    lifecycle_rows = result.lifecycle_events[start : start + members_per_execution]
                    for local_index, feedback in enumerate(feedback_rows):
                        lifecycle = lifecycle_rows[local_index] if local_index < len(lifecycle_rows) else None
                        system_index = local_index // workload.contract.rhs_count
                        rhs_index = local_index % workload.contract.rhs_count
                        member_cost = sum(
                            float(feedback.get(field) or 0.0)
                            for field in (
                                "preprocess_time_sec",
                                "setup_time_sec",
                                "solve_time_sec",
                                "verify_time_sec",
                            )
                        )
                        member_deployment_cost = sum(
                            float(feedback.get(field) or 0.0)
                            for field in (
                                "preprocess_time_sec",
                                "setup_time_sec",
                                "solve_time_sec",
                            )
                        )
                        member_verification_cost = float(
                            feedback.get("verify_time_sec") or 0.0
                        )
                        rows.append(
                            {
                                "anonymous_workload": aliases[workload.workload_id],
                                "anonymous_matrix_group": matrix_by_campaign[campaign.campaign_id],
                                "arm_id": arm_id,
                                "repetition": repetition,
                                "execution_index": execution_index,
                                "source_proposal_index": execution.source_proposal_index,
                                "system_count": workload.contract.system_count,
                                "rhs_count": workload.contract.rhs_count,
                                "system_index": system_index,
                                "rhs_index": rhs_index,
                                "member_index": local_index,
                                "accepted": bool(feedback.get("accepted")),
                                "failure_label": feedback.get("failure_label"),
                                "true_relative_residual": feedback.get("true_relative_residual"),
                                "preprocess_time_sec": feedback.get("preprocess_time_sec"),
                                "setup_time_sec": feedback.get("setup_time_sec"),
                                "solve_time_sec": feedback.get("solve_time_sec"),
                                "verify_time_sec": feedback.get("verify_time_sec"),
                                "member_deployment_cost_sec": member_deployment_cost,
                                "member_verification_cost_sec": member_verification_cost,
                                "member_lifecycle_cost_sec": member_cost,
                                "cumulative_deployment_cost_sec": sum(
                                    sum(
                                        float(previous.get(field) or 0.0)
                                        for field in (
                                            "preprocess_time_sec",
                                            "setup_time_sec",
                                            "solve_time_sec",
                                        )
                                    )
                                    for previous in feedback_rows[: local_index + 1]
                                ),
                                "cumulative_verification_cost_sec": sum(
                                    float(previous.get("verify_time_sec") or 0.0)
                                    for previous in feedback_rows[: local_index + 1]
                                ),
                                "cumulative_lifecycle_cost_sec": sum(
                                    sum(
                                        float(previous.get(field) or 0.0)
                                        for field in (
                                            "preprocess_time_sec",
                                            "setup_time_sec",
                                            "solve_time_sec",
                                            "verify_time_sec",
                                        )
                                    )
                                    for previous in feedback_rows[: local_index + 1]
                                ),
                                "matvec_count": feedback.get("matvec_count"),
                                "preconditioner_apply_count": feedback.get("preconditioner_apply_count"),
                                "peak_rss_bytes": feedback.get("peak_rss_bytes"),
                                "setup_operation": lifecycle.setup_operation if lifecycle else "missing",
                                "setup_validity_checked": lifecycle.setup_validity_checked if lifecycle else None,
                                "initial_guess_used": lifecycle.initial_guess_used if lifecycle else None,
                                "source_previous_member_verified": (
                                    lifecycle.source_previous_member_verified if lifecycle else None
                                ),
                            }
                        )
    return rows


def _rq3m_break_even(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not rows:
        return []
    completed: dict[tuple[str, str, int, str, int, int], float] = {}
    for row in rows:
        key = (
            str(row["anonymous_matrix_group"]),
            str(row["arm_id"]),
            int(row["rhs_count"]),
            str(row["anonymous_workload"]),
            int(row["repetition"]),
            int(row["execution_index"]),
        )
        deployment_cost = row.get(
            "cumulative_deployment_cost_sec",
            row["cumulative_lifecycle_cost_sec"],
        )
        completed[key] = max(completed.get(key, 0.0), float(deployment_cost))
    medians: dict[tuple[str, str, int], float] = {}
    grouped: dict[tuple[str, str, int], list[float]] = defaultdict(list)
    for key, value in completed.items():
        grouped[key[:3]].append(value)
    for key, values in grouped.items():
        medians[key] = float(np.median(values))
    output = []
    matrix_groups = sorted({key[0] for key in medians})
    arms = sorted({key[1] for key in medians if key[1] != "rebuild_every_rhs"})
    for matrix_group in matrix_groups:
        for arm in arms:
            rhs_counts = sorted(
                rhs
                for group, candidate_arm, rhs in medians
                if group == matrix_group and candidate_arm == arm
                and (matrix_group, "rebuild_every_rhs", rhs) in medians
            )
            break_even = next(
                (
                    rhs
                    for rhs in rhs_counts
                    if medians[(matrix_group, arm, rhs)]
                    < medians[(matrix_group, "rebuild_every_rhs", rhs)]
                ),
                None,
            )
            for rhs in rhs_counts:
                rebuild = medians[(matrix_group, "rebuild_every_rhs", rhs)]
                candidate = medians[(matrix_group, arm, rhs)]
                output.append(
                    {
                        "anonymous_matrix_group": matrix_group,
                        "arm_id": arm,
                        "rhs_count": rhs,
                        "median_rebuild_cost_sec": rebuild,
                        "median_candidate_cost_sec": candidate,
                        "candidate_speedup_over_rebuild": rebuild / candidate if candidate > 0 else None,
                        "break_even_rhs_count": break_even,
                    }
                )
    return output


def _cluster_log_ratio_ci(
    values: list[tuple[float, str]], *, bootstrap_samples: int, seed: int
) -> tuple[float | None, float | None, float | None]:
    """Compatibility helper for diagnostic speedup summaries.

    Claim-facing cost effects use the three-level workload bootstrap in
    ``_extended_effects``; this wrapper retains the historical test/API surface.
    """

    if not values:
        return None, None, None
    logs = {f"unit-{index}": [math.log(ratio)] for index, (ratio, _) in enumerate(values)}
    provenance = {
        f"unit-{index}": cluster for index, (_, cluster) in enumerate(values)
    }
    low, high = hierarchical_bootstrap_mean_ci(
        logs,
        provenance_by_workload=provenance,
        bootstrap_samples=bootstrap_samples,
        seed=seed,
    )
    observed = math.exp(float(np.mean([row[0] for row in logs.values()])))
    return observed, math.exp(low), math.exp(high)


def _rq3m_primary_amortization(
    campaigns: list[FormalCampaignResult],
    aliases: dict[str, str],
    metrics: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    metrics_by_key = {
        (str(row["campaign_id"]), str(row["arm_id"]), int(row["repetition"])): row
        for row in metrics
    }
    rows = []
    for campaign in campaigns:
        workload = campaign.private_workloads[0]
        if workload.contract.regime != "M":
            continue
        rhs_count = workload.contract.rhs_count
        for arm_id, isolated_runs in campaign.arm_results.items():
            for repetition, isolated in enumerate(isolated_runs):
                metric = metrics_by_key[(campaign.campaign_id, arm_id, repetition)]
                result = isolated.result
                if result is None:
                    continue
                selected_hash = result.accepted_action_sha256
                selected_proposal = next(
                    (
                        row.proposal
                        for row in result.private_proposals
                        if row.proposal_sha256 == selected_hash
                    ),
                    None,
                )
                setup_class = _proposal_setup_class(selected_proposal)
                selected_execution = next(
                    (
                        row
                        for row in result.run.executions
                        if row.action_sha256 == selected_hash
                    ),
                    None,
                )
                selected_setup = (
                    float(selected_execution.setup_time_sec or 0.0)
                    if selected_execution is not None
                    else None
                )
                selected_solve = (
                    float(selected_execution.solve_time_sec or 0.0)
                    if selected_execution is not None
                    else None
                )
                selected_verify = (
                    float(selected_execution.verify_time_sec or 0.0)
                    if selected_execution is not None
                    else None
                )
                rows.append(
                    {
                        "anonymous_workload": aliases[workload.workload_id],
                        "arm_id": arm_id,
                        "repetition": repetition,
                        "provider_repetition_label": _provider_repetition_label(metric),
                        "rhs_count": rhs_count,
                        "complete_batch_satisfied": result.satisfied,
                        "complete_batch_coverage": (
                            selected_execution.achieved_coverage
                            if selected_execution is not None
                            else None
                        ),
                        "selected_setup_class": setup_class,
                        "selected_setup_time_sec": selected_setup,
                        "selected_batch_solve_time_sec": selected_solve,
                        "selected_marginal_solve_time_sec_per_rhs": (
                            selected_solve / rhs_count
                            if selected_solve is not None
                            else None
                        ),
                        "selected_verification_time_sec": selected_verify,
                        "selected_deployment_time_sec": (
                            result.cost_summary.online_selected_deployment_time_sec
                        ),
                        "search_numerical_time_sec": sum(
                            float(row.preprocess_time_sec or 0.0)
                            + float(row.setup_time_sec or 0.0)
                            + float(row.solve_time_sec or 0.0)
                            + float(row.verify_time_sec or 0.0)
                            for row in result.run.executions
                        ),
                        "controller_overhead_sec": (
                            result.run.physical_cost.controller_overhead_sec
                        ),
                        "search_end_to_end_time_sec": (
                            result.run.physical_cost.workload_wall_time_sec
                        ),
                        "provider_latency_sec": sum(
                            row.provider_latency_sec for row in result.run.proposals
                        ),
                        "input_tokens": result.run.physical_cost.input_tokens,
                        "output_tokens": result.run.physical_cost.output_tokens,
                        "provider_cost_usd": result.run.physical_cost.provider_cost_usd,
                        "proposal_count": len(result.run.proposals),
                        "trusted_execution_count": len(result.run.executions),
                        "peak_rss_bytes": result.run.physical_cost.peak_rss_bytes,
                        "failure_category_counts": json.dumps(
                            dict(
                                sorted(
                                    Counter(
                                        row.failure_category
                                        for row in (
                                            list(result.run.proposals)
                                            + list(result.run.executions)
                                        )
                                        if row.failure_category is not None
                                    ).items()
                                )
                            ),
                            sort_keys=True,
                        ),
                    }
                )
    return rows


def _rq3m_setup_class_by_k(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, int, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[
            (
                str(row["arm_id"]),
                int(row["rhs_count"]),
                str(row.get("selected_setup_class") or "none_selected"),
            )
        ].append(row)
    output = []
    for (arm_id, rhs_count, setup_class), group in sorted(grouped.items()):
        accepted = [row for row in group if row["complete_batch_satisfied"]]
        deployments = [
            float(row["selected_deployment_time_sec"])
            for row in accepted
            if row.get("selected_deployment_time_sec") is not None
        ]
        setups = [
            float(row["selected_setup_time_sec"])
            for row in accepted
            if row.get("selected_setup_time_sec") is not None
        ]
        marginal_solves = [
            float(row["selected_marginal_solve_time_sec_per_rhs"])
            for row in accepted
            if row.get("selected_marginal_solve_time_sec_per_rhs") is not None
        ]
        output.append(
            {
                "arm_id": arm_id,
                "rhs_count": rhs_count,
                "selected_setup_class": setup_class,
                "run_count": len(group),
                "complete_batch_satisfaction_rate": len(accepted) / len(group),
                "median_selected_deployment_time_sec": (
                    float(np.median(deployments)) if deployments else None
                ),
                "median_selected_setup_time_sec": (
                    float(np.median(setups)) if setups else None
                ),
                "median_marginal_solve_time_sec_per_rhs": (
                    float(np.median(marginal_solves)) if marginal_solves else None
                ),
            }
        )
    return output


def _proposal_setup_class(proposal: Any) -> str | None:
    if proposal is None or proposal.action is None:
        return None
    action = proposal.action
    if isinstance(action, NativeSolverConfigurationAction):
        if action.backend == "superlu_serial_session":
            return "direct"
        return native_preconditioner_name(action)
    preconditioner = getattr(action, "preconditioner", None)
    return str(preconditioner) if preconditioner is not None else None


def _rq4_ledger(campaigns: list[FormalCampaignResult], aliases: dict[str, str]) -> list[dict[str, Any]]:
    rows = []
    for campaign in campaigns:
        workload = campaign.private_workloads[0]
        if not any(row.research_question == "RQ4" for row in campaign.summaries):
            continue
        campaign_rows = []
        context_balance = dict(campaign.retrieval_audit.get("context_balance") or {})
        context_bytes = dict(
            context_balance.get("canonical_context_bytes_after_padding") or {}
        )
        for arm_id, isolated_runs in campaign.arm_results.items():
            for repetition, isolated in enumerate(isolated_runs):
                result = isolated.result
                cards = result.public_cards if result else []
                retrieved = [
                    item
                    for card in cards
                    for item in card.retrieval_context.cards
                    if isinstance(item, dict)
                ]
                proposals = list(result.run.proposals) if result else []
                executions = list(result.run.executions) if result else []
                condition = arm_id.removeprefix("rq4_")
                selection = dict(campaign.retrieval_audit.get(condition) or {})
                selected_action_label = _selected_action_label(result)
                failure_counts = Counter(
                    execution.failure_label or "accepted"
                    for execution in executions
                )
                failure_category_counts = Counter(
                    row.failure_category
                    for row in proposals + executions
                    if row.failure_category is not None
                )
                if result is None:
                    failure_category_counts["infrastructure"] += 1
                campaign_rows.append(
                    {
                        "anonymous_workload": aliases[workload.workload_id],
                        "arm_id": arm_id,
                        "retrieval_condition": condition,
                        "repetition": repetition,
                        "corpus_sha256": campaign.retrieval_audit.get("corpus_sha256"),
                        "retrieved_card_count": max(
                            (len(card.retrieval_context.cards) for card in cards), default=0
                        ),
                        "eligible_card_count": selection.get("eligible_card_count"),
                        "excluded_card_count": selection.get("excluded_card_count"),
                        "excluded_reason_counts": json.dumps(
                            selection.get("excluded_reason_counts") or {}, sort_keys=True
                        ),
                        "mean_memory_match_score": (
                            float(np.mean([float(item["match_score"]) for item in retrieved if "match_score" in item]))
                            if any("match_score" in item for item in retrieved)
                            else None
                        ),
                        "canonical_context_bytes": (
                            0
                            if condition == "off"
                            else context_bytes.get(condition)
                        ),
                        "context_exact_byte_match": context_balance.get(
                            "exact_byte_match"
                        ),
                        "satisfied": bool(result and result.satisfied),
                        "terminal_outcome": (
                            result.run.terminal_outcome if result else "worker_failed"
                        ),
                        "achieved_coverage": (
                            result.terminal_feedback.get("achieved_coverage")
                            if result
                            else None
                        ),
                        "proposal_count": len(proposals),
                        "parsed_proposal_count": sum(
                            proposal.parse_status == "valid" for proposal in proposals
                        ),
                        "legal_proposal_count": sum(
                            proposal.legality_status == "legal" for proposal in proposals
                        ),
                        "affordable_proposal_count": sum(
                            proposal.affordable is True for proposal in proposals
                        ),
                        "nonduplicate_proposal_count": sum(
                            not proposal.duplicate for proposal in proposals
                        ),
                        "trusted_execution_count": len(executions),
                        "accepted_execution_count": sum(
                            execution.accepted for execution in executions
                        ),
                        "rejected_execution_count": sum(
                            not execution.accepted for execution in executions
                        ),
                        "failure_label_counts": json.dumps(
                            dict(sorted(failure_counts.items())), sort_keys=True
                        ),
                        "failure_category_counts": json.dumps(
                            dict(sorted(failure_category_counts.items())), sort_keys=True
                        ),
                        "selected_action_label": selected_action_label,
                        "selected_action_changed_vs_off": None,
                        "input_tokens": sum(row.input_tokens for row in proposals),
                        "output_tokens": sum(row.output_tokens for row in proposals),
                        "provider_tokens": sum(
                            row.input_tokens + row.output_tokens for row in proposals
                        ),
                        "provider_latency_sec": sum(
                            row.provider_latency_sec for row in proposals
                        ),
                        "provider_cost_usd": sum(
                            row.provider_cost_usd for row in proposals
                        ),
                        "provider_pricing_complete": bool(proposals)
                        and all(row.provider_cost_known for row in proposals),
                        "preprocess_time_sec": sum(
                            float(row.preprocess_time_sec or 0.0) for row in executions
                        ),
                        "setup_time_sec": sum(
                            float(row.setup_time_sec or 0.0) for row in executions
                        ),
                        "solve_time_sec": sum(
                            float(row.solve_time_sec or 0.0) for row in executions
                        ),
                        "verify_time_sec": sum(
                            float(row.verify_time_sec or 0.0) for row in executions
                        ),
                        "peak_rss_bytes": max(
                            (int(row.peak_rss_bytes or 0) for row in executions),
                            default=0,
                        ),
                        "time_to_first_verified_solution_sec": (
                            result.run.physical_cost.time_to_first_verified_solution_sec if result else None
                        ),
                    }
                )
        off_by_repetition = {
            int(row["repetition"]): row.get("selected_action_label")
            for row in campaign_rows
            if row["arm_id"] == "rq4_off"
        }
        for row in campaign_rows:
            if row["arm_id"] != "rq4_off":
                off_action = off_by_repetition.get(int(row["repetition"]))
                row["selected_action_changed_vs_off"] = (
                    row.get("selected_action_label") != off_action
                )
        rows.extend(campaign_rows)
    return rows


def _selected_action_label(result) -> str | None:
    if result is None or result.accepted_action_sha256 is None:
        return None
    proposal = next(
        (
            item.proposal
            for item in result.private_proposals
            if item.proposal_sha256 == result.accepted_action_sha256
        ),
        None,
    )
    if proposal is None or proposal.action is None:
        return None
    lifecycle = proposal.lifecycle
    setup = lifecycle.setup_operation if lifecycle is not None else "unspecified"
    action = proposal.action
    from agentic_solver.formal_protocol.action_identity import action_display_name

    return action_display_name(action, setup_operation=setup)


def _success_at_k(metrics: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in metrics:
        grouped[(row["research_question"], row["arm_id"])].append(row)
    output = []
    for (rq, arm), rows in sorted(grouped.items()):
        by_workload: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            by_workload[str(row["workload_id"])].append(row)
        max_k = max(int(row.get("declared_proposal_budget") or row.get("proposal_count") or 1) for row in rows)
        total_tokens = sum(int(row.get("input_tokens") or 0) + int(row.get("output_tokens") or 0) for row in rows)
        accepted = sum(_as_bool(row.get("satisfied")) for row in rows)
        for k in range(1, max_k + 1):
            workload_success = [
                float(
                    np.mean(
                        [
                            _as_bool(row.get("satisfied"))
                            and row.get("first_accept_proposal_index") not in (None, "")
                            and int(row["first_accept_proposal_index"]) < k
                            for row in repetitions
                        ]
                    )
                )
                for repetitions in by_workload.values()
            ]
            output.append(
                {
                    "research_question": rq,
                    "arm_id": arm,
                    "k": k,
                    "assigned_n": len(by_workload),
                    "assigned_workload_count": len(by_workload),
                    "assigned_repetition_count": len(rows),
                    "success_count": float(sum(workload_success)),
                    "success_rate": float(np.mean(workload_success)),
                    "inferential_unit": "workload",
                    "accepted_per_1000_tokens": (
                        accepted / (total_tokens / 1000.0) if total_tokens else None
                    ),
                    "accepted_per_proposal": accepted
                    / max(1, sum(int(row.get("proposal_count") or 0) for row in rows)),
                    "accepted_per_execution": accepted
                    / max(1, sum(int(row.get("trusted_execution_count") or 0) for row in rows)),
                }
            )
    return output


_PRIMARY_RQ1_ARMS = (
    "one_shot",
    "independent_best_of_n",
    "state_only_sequential",
    "scalar_sequential",
    "structured_free_parent",
)


def _render_primary_rq1_table(
    *,
    metrics: list[dict[str, Any]],
    success_rows: list[dict[str, Any]],
    effect_rows: list[dict[str, Any]] | None = None,
) -> str:
    """Render the claim-facing matched-budget RQ1 table from measured rows."""
    rq1 = [
        row
        for row in metrics
        if row.get("research_question") == "RQ1"
        and row.get("arm_id") in _PRIMARY_RQ1_ARMS
        and _as_bool(row.get("applicable", True))
    ]
    by_arm: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rq1:
        by_arm[str(row["arm_id"])].append(row)
    success = {
        (str(row["arm_id"]), int(row["k"])): float(row["success_rate"])
        for row in success_rows
        if row.get("research_question") == "RQ1"
        and row.get("arm_id") in _PRIMARY_RQ1_ARMS
    }
    labels = {
        "one_shot": r"One-shot ($B=1$ reference)",
        "independent_best_of_n": r"Independent Best-of-$N$",
        "state_only_sequential": "Sequential, state only",
        "scalar_sequential": "Sequential, scalar feedback",
        "structured_free_parent": r"\textbf{Structured sequential}",
    }
    lines = [
        "% Generated by evidence_bundle.py; do not edit measured values manually.",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Primary RQ1 feedback ladder. Structured sequential feedback and independent Best-of-$N$ form the matched-$B$ primary contrast; state-only and scalar-feedback rows are matched mechanism controls. The one-shot row is an explicitly unmatched $B=1$ floor. All rows otherwise use identical workloads, model authority, action schema, and decoding configuration.}",
        r"\label{tab:primary-rq1-matched-feedback}",
        r"\begin{tabular}{lrrrrrrrr}",
        r"\toprule",
        r"Method & Succ.@1 $\uparrow$ & Succ.@decl. $B$ $\uparrow$ & Prop. & Exec. & Invalid $\downarrow$ & Deploy (s) $\downarrow$ & Tokens & Cost (USD) & Peak GiB $\downarrow$ \\",
        r"\midrule",
    ]
    common_budget: int | None = None
    for arm in _PRIMARY_RQ1_ARMS:
        rows = by_arm.get(arm, [])
        if not rows:
            continue
        budgets = {int(row["declared_proposal_budget"]) for row in rows}
        execution_budgets = {
            int(row["declared_trusted_execution_budget"]) for row in rows
        }
        if len(budgets) != 1 or budgets != execution_budgets:
            raise ValueError(f"RQ1 table requires one matched dual budget for {arm}")
        budget = next(iter(budgets))
        if arm != "one_shot":
            if common_budget is None:
                common_budget = budget
            elif budget != common_budget:
                raise ValueError("RQ1 matched feedback arms do not share the same dual budget")
        deployments = [
            float(row["best_verified_execution_time_sec"])
            for row in rows
            if _as_bool(row.get("satisfied"))
            and row.get("best_verified_execution_time_sec") not in (None, "")
        ]
        lines.append(
            "{} & {} & {} & {} & {} & {} & {} & {} & {} & {} \\\\".format(
                labels[arm],
                _latex_rate(success.get((arm, 1))),
                _latex_rate(success.get((arm, budget))),
                _latex_number(_mean(rows, "proposal_count")),
                _latex_number(_mean(rows, "trusted_execution_count")),
                _latex_rate(_mean(rows, "invalid_proposal_rate")),
                _latex_number(float(np.median(deployments)) if deployments else None),
                _latex_number(
                    _mean_token_total(rows), digits=0
                ),
                _latex_number(_mean(rows, "provider_cost_usd"), digits=4),
                _latex_number(
                    max(float(row.get("peak_rss_bytes") or 0.0) for row in rows)
                    / (1024.0**3)
                ),
            )
        )
    primary = _find_effect(
        effect_rows or [],
        arm_a="independent_best_of_n",
        arm_b="structured_free_parent",
        estimand="coverage_at_budget",
    )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    if primary is not None:
        lines.extend(
            [
                r"\vspace{0.35em}",
                r"\begin{tabular}{lrrrr}",
                r"\toprule",
                r"Primary paired effect & Workloads & Repetitions & $\Delta$ success (pp) & 95\% cluster bootstrap CI (pp) \\",
                r"\midrule",
                "Structured $-$ Best-of-$N$ & {} & {} & {} & {} \\\\".format(
                    primary.get("assigned_workload_count", "--"),
                    primary.get("assigned_repetition_count", "--"),
                    _latex_number(
                        100.0 * float(primary["mean_delta_b_minus_a"]), digits=1
                    ),
                    _latex_interval(primary, scale=100.0, digits=1),
                ),
                r"\bottomrule",
                r"\end{tabular}",
            ]
        )
    lines.extend([r"\end{table*}", ""])
    return "\n".join(lines)


def _render_primary_rq3m_table(rows: list[dict[str, Any]]) -> str:
    labels = {
        "package_default": "Package default",
        "frozen_expert_break_even": "Frozen expert rule",
        "supervised_ranker": "Supervised ranker",
        "model_based_search": "Model-based search",
        "one_shot_lifecycle_aware": "One-shot LLM",
        "atsolver": r"\textbf{ATSolver}",
        "rebuild_every_rhs": "Rebuild every RHS (check)",
    }
    lines = [
        "% Generated by evidence_bundle.py; do not edit measured values manually.",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Primary RQ3-M setup-amortization comparison. Satisfaction requires the complete RHS batch. Timing summaries use verifier-accepted selected candidates only; rebuild-every-RHS is an accounting check rather than a competitive baseline.}",
        r"\label{tab:primary-rq3m-amortization}",
        r"\begin{tabular}{lrrrrrrrrr}",
        r"\toprule",
        r"Method & $K$ & Batch sat. $\uparrow$ & Setup (s) $\downarrow$ & Solve/RHS (s) $\downarrow$ & Deploy (s) $\downarrow$ & Search num. (s) $\downarrow$ & Ctrl. (s) $\downarrow$ & Prop. & Exec. \\",
        r"\midrule",
    ]
    arm_order = [arm for arm in labels if any(row["arm_id"] == arm for row in rows)]
    for arm in arm_order:
        for rhs_count in sorted(
            {
                int(row["rhs_count"])
                for row in rows
                if row["arm_id"] == arm
            }
        ):
            arm_rows = [
                row
                for row in rows
                if row["arm_id"] == arm and int(row["rhs_count"]) == rhs_count
            ]
            accepted = [
                row
                for row in arm_rows
                if _as_bool(row["complete_batch_satisfied"])
            ]

            def accepted_median(
                field: str, accepted: list[dict[str, Any]] = accepted
            ) -> float | None:
                values = [
                    float(row[field])
                    for row in accepted
                    if row.get(field) not in (None, "")
                ]
                return float(np.median(values)) if values else None

            lines.append(
                "{} & {} & {} & {} & {} & {} & {} & {} & {} & {} \\\\".format(
                    labels[arm],
                    rhs_count,
                    _latex_rate(
                        float(
                            np.mean(
                                [
                                    _as_bool(row["complete_batch_satisfied"])
                                    for row in arm_rows
                                ]
                            )
                        )
                        if arm_rows
                        else None
                    ),
                    _latex_number(accepted_median("selected_setup_time_sec")),
                    _latex_number(
                        accepted_median("selected_marginal_solve_time_sec_per_rhs")
                    ),
                    _latex_number(accepted_median("selected_deployment_time_sec")),
                    _latex_number(_mean(arm_rows, "search_numerical_time_sec")),
                    _latex_number(_mean(arm_rows, "controller_overhead_sec")),
                    _latex_number(_mean(arm_rows, "proposal_count")),
                    _latex_number(_mean(arm_rows, "trusted_execution_count")),
                )
            )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])
    return "\n".join(lines)


def _render_primary_rq2_table(
    rows: list[dict[str, Any]], *, effect_rows: list[dict[str, Any]] | None = None
) -> str:
    """Render the fixed-parent feedback table without replacing the causal endpoint."""

    labels = {
        "f2_none": "No outcome feedback",
        "f2_scalar": "Scalar feedback",
        "f2_structured": r"\textbf{Structured feedback}",
        "f2_placebo_structured": "Matched placebo feedback",
    }
    eligible = [row for row in rows if _as_bool(row.get("eligible"))]
    candidate_units = {
        (row.get("anonymous_workload"), row.get("repetition")) for row in rows
    }
    eligible_units = {
        (row.get("anonymous_workload"), row.get("repetition")) for row in eligible
    }
    lines = [
        "% Generated by evidence_bundle.py; do not edit measured values manually.",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Primary fixed-parent RQ2 comparison. Every child receives the same frozen parent action and trusted parent outcome; only the feedback projection changes. Child trusted acceptance is the causal endpoint. Proposal and residual diagnostics are secondary mechanism measures.}",
        r"\label{tab:primary-rq2-fixed-parent}",
        r"\begin{tabular}{lrrrrrrrr}",
        r"\toprule",
        rf"\multicolumn{{9}}{{l}}{{Eligible fixed-parent failures: {len(eligible_units)} of {len(candidate_units)} workload--repetition units.}} \\",
        r"Feedback & Child sat. $\uparrow$ & Valid $\uparrow$ & Legal $\uparrow$ & Affordable $\uparrow$ & Nondup. $\uparrow$ & Branch change & Diag. change & Child num. (s) $\downarrow$ \\",
        r"\midrule",
    ]
    for arm, label in labels.items():
        arm_rows = [row for row in eligible if row.get("arm_id") == arm]
        if not arm_rows:
            continue
        lines.append(
            "{} & {} & {} & {} & {} & {} & {} & {} & {} \\\\".format(
                label,
                _latex_rate(_mean_boolean(arm_rows, "child_accepted")),
                _latex_rate(_mean_boolean(arm_rows, "secondary_proposal_valid")),
                _latex_rate(_mean_boolean(arm_rows, "secondary_proposal_legal")),
                _latex_rate(_mean_boolean(arm_rows, "secondary_proposal_affordable")),
                _latex_rate(_mean_boolean(arm_rows, "secondary_proposal_nonduplicate")),
                _latex_rate(_mean_boolean(arm_rows, "secondary_branch_changed")),
                _latex_rate(
                    _mean_boolean(arm_rows, "secondary_diagnosis_relevant_change")
                ),
                _latex_number(_mean(arm_rows, "secondary_child_numerical_cost_sec")),
            )
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    rq2_effects = [
        effect
        for effect in (effect_rows or [])
        if effect.get("research_question") == "RQ2_F2"
        and effect.get("estimand") == "coverage_at_budget"
        and effect.get("contrast_role") in {
            "prespecified_primary",
            "prespecified_secondary",
        }
    ]
    if rq2_effects:
        lines.extend(
            [
                r"\vspace{0.35em}",
                r"\begin{tabular}{lrrrr}",
                r"\toprule",
                r"Paired child-acceptance contrast & Workloads & Repetitions & $\Delta$ (pp) & 95\% cluster bootstrap CI (pp) \\",
                r"\midrule",
            ]
        )
        for effect in rq2_effects:
            lines.append(
                "{} $-$ {} & {} & {} & {} & {} \\\\".format(
                    str(effect["arm_b"]).replace("_", r"\_"),
                    str(effect["arm_a"]).replace("_", r"\_"),
                    effect.get("assigned_workload_count", "--"),
                    effect.get("assigned_repetition_count", "--"),
                    _latex_number(
                        100.0 * float(effect["mean_delta_b_minus_a"]), digits=1
                    ),
                    _latex_interval(effect, scale=100.0, digits=1),
                )
            )
        lines.extend([r"\bottomrule", r"\end{tabular}"])
    lines.extend([r"\end{table*}", ""])
    return "\n".join(lines)


def _render_primary_c2_table(
    rows: list[dict[str, Any]], *, effect_rows: list[dict[str, Any]]
) -> str:
    """Render C2 arm outcomes and the predeclared pixel-channel contrasts."""

    labels = {
        "channel_C": "C: numeric evidence only",
        "channel_D": "D: structure pixels",
        "channel_E": "E: magnitude/sign pixels",
        "channel_G": r"\textbf{G: all pixels}",
    }
    lines = [
        "% Generated by evidence_bundle.py; do not edit measured values manually.",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{C2 pixel-only multimodal comparison. Every arm receives the same numerical card, render statistics, system instruction, user text and four panel labels; only PNG insertion changes. Success is contract satisfaction. Deployment time is conditioned on satisfaction, while failures and provider/image accounting remain intent-to-treat.}",
        r"\label{tab:primary-c2-multimodal}",
        r"\begin{tabular}{lrrrrrrrrr}",
        r"\toprule",
        r"Channel & Workloads & Runs & Success $\uparrow$ & Invalid $\downarrow$ & Panels & Image tok. & Deploy (s) $\downarrow$ & Infra. \\",
        r"\midrule",
    ]
    for arm, label in labels.items():
        arm_rows = [row for row in rows if row.get("arm_id") == arm]
        if not arm_rows:
            continue
        deployments = [
            float(row["selected_policy_deployment_time_sec"])
            for row in arm_rows
            if _as_bool(row.get("satisfied"))
            and row.get("selected_policy_deployment_time_sec") not in (None, "")
        ]
        lines.append(
            "{} & {} & {} & {} & {} & {} & {} & {} & {} \\\\".format(
                label,
                len({row["anonymous_workload"] for row in arm_rows}),
                len(arm_rows),
                _latex_rate(_mean_boolean(arm_rows, "satisfied")),
                _latex_rate(_mean(arm_rows, "invalid_proposal_rate")),
                _latex_number(_mean(arm_rows, "image_panel_count"), digits=1),
                _latex_number(_mean(arm_rows, "image_input_tokens"), digits=0),
                _latex_number(float(np.median(deployments)) if deployments else None),
                sum(
                    str(row.get("terminal_failure_category") or "")
                    == "infrastructure"
                    for row in arm_rows
                ),
            )
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\vspace{0.35em}",
            r"\begin{tabular}{lrrrrr}",
            r"\toprule",
            r"Paired contrast & Role & Workloads & Repetitions & $\Delta$ success (pp) & 95\% cluster bootstrap CI (pp) \\",
            r"\midrule",
        ]
    )
    for effect in _effects_for_arms(
        effect_rows,
        {"channel_C", "channel_D", "channel_E", "channel_G"},
        estimand="coverage_at_budget",
    ):
        lines.append(
            "{} $-$ {} & {} & {} & {} & {} & {} \\\\".format(
                str(effect["arm_b"]).removeprefix("channel_"),
                str(effect["arm_a"]).removeprefix("channel_"),
                str(effect.get("contrast_role") or "").replace("_", r"\_"),
                effect.get("assigned_workload_count", "--"),
                effect.get("assigned_repetition_count", "--"),
                _latex_number(100.0 * float(effect["mean_delta_b_minus_a"]), digits=1),
                _latex_interval(effect, scale=100.0, digits=1),
            )
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])
    return "\n".join(lines)


def _render_primary_c3_table(
    rows: list[dict[str, Any]],
    adaptation_rows: list[dict[str, Any]],
    *,
    effect_rows: list[dict[str, Any]],
) -> str:
    """Render feasibility and selected-class transitions at every RAM cap."""

    memory = [row for row in rows if row.get("sweep_axis") == "memory"]
    labels = {
        "fixed_expert": "Fixed expert portfolio",
        "single_call": "Single-call model",
        "full": r"\textbf{Full ATSolver}",
    }
    lines = [
        "% Generated by evidence_bundle.py; do not edit measured values manually.",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Primary C3 RAM-aware configuration experiment. Contract satisfaction is intent-to-treat within each kernel-enforced cap. Direct-selection rate is conditioned on a verifier-accepted selected incumbent. Class-change rates compare a cap with 4096 MiB only on repetitions satisfying both cells; that joint denominator is shown explicitly and is not a success-rate substitute.}",
        r"\label{tab:primary-c3-memory-adaptation}",
        r"\begin{tabular}{lrrrrrrrrr}",
        r"\toprule",
        r"Method & RAM MiB & Cases & Runs & Success $\uparrow$ & Decision correct & Direct$\mid$sat. & Changed vs 4096 & Joint $n$ & Peak/cap $\downarrow$ \\",
        r"\midrule",
    ]
    for cap in sorted({int(row["memory_cap_mib"]) for row in memory}):
        for arm, label in labels.items():
            arm_rows = [
                row
                for row in memory
                if int(row["memory_cap_mib"]) == cap and row.get("arm_id") == arm
            ]
            if not arm_rows:
                continue
            accepted = [row for row in arm_rows if _as_bool(row.get("satisfied"))]
            transitions = [
                row
                for row in adaptation_rows
                if int(row["memory_cap_mib"]) == cap
                and row.get("arm_id") == arm
                and _as_bool(row.get("jointly_satisfying_with_reference_cap"))
            ]
            lines.append(
                "{} & {} & {} & {} & {} & {} & {} & {} & {} & {} \\\\".format(
                    label,
                    cap,
                    len({row["anonymous_mechanism_case"] for row in arm_rows}),
                    len(arm_rows),
                    _latex_rate(_mean_boolean(arm_rows, "satisfied")),
                    _latex_rate(_mean_boolean(arm_rows, "resource_decision_correct")),
                    _latex_rate(
                        float(
                            np.mean(
                                [row.get("selected_setup_class") == "direct" for row in accepted]
                            )
                        )
                        if accepted
                        else None
                    ),
                    _latex_rate(
                        _mean_boolean(transitions, "setup_class_changed_vs_reference_cap")
                    ),
                    len(transitions),
                    _latex_number(_mean(arm_rows, "peak_rss_fraction_of_budget")),
                )
            )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\vspace{0.35em}",
            r"\begin{tabular}{lrrrr}",
            r"\toprule",
            r"Full $-$ fixed expert by cap & Workloads & Repetitions & $\Delta$ success (pp) & 95\% cluster bootstrap CI (pp) \\",
            r"\midrule",
        ]
    )
    effects = _effects_for_arms(
        effect_rows,
        {"fixed_expert", "full"},
        estimand="coverage_at_budget",
    )
    for effect in sorted(effects, key=_effect_memory_cap):
        lines.append(
            "{} MiB & {} & {} & {} & {} \\\\".format(
                _effect_memory_cap(effect),
                effect.get("assigned_workload_count", "--"),
                effect.get("assigned_repetition_count", "--"),
                _latex_number(100.0 * float(effect["mean_delta_b_minus_a"]), digits=1),
                _latex_interval(effect, scale=100.0, digits=1),
            )
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])
    return "\n".join(lines)


def _render_primary_c4_table(
    rows: list[dict[str, Any]], *, effect_rows: list[dict[str, Any]]
) -> str:
    """Render the C4 wasted-slot endpoint and both length controls."""

    labels = {
        "no_rag": "No retrieval",
        "knowledge": r"\textbf{Knowledge}",
        "knowledge_experience": "Knowledge + experience",
        "static_text": "Static-text control",
        "knowledge_static_experience_control": "Knowledge + static increment",
    }
    lines = [
        "% Generated by evidence_bundle.py; do not edit measured values manually.",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{C4 knowledge and experience comparison on all evaluation workloads. Wasted slots count every charged proposal before the first verifier acceptance; an unsatisfied run is right-censored at its declared proposal budget and remains in the mean. Knowledge versus static text is exactly 4096-byte matched. Knowledge+experience versus knowledge+static increment is matched in total card count and canonical context bytes.}",
        r"\label{tab:primary-c4-retrieval}",
        r"\begin{tabular}{lrrrrrrrr}",
        r"\toprule",
        r"Context & Workloads & Runs & Wasted $\downarrow$ & Censored & Success $\uparrow$ & Invalid $\downarrow$ & Context bytes & Tokens \\",
        r"\midrule",
    ]
    for arm, label in labels.items():
        arm_rows = [row for row in rows if row.get("arm_id") == arm]
        if not arm_rows:
            continue
        lines.append(
            "{} & {} & {} & {} & {} & {} & {} & {} & {} \\\\".format(
                label,
                len({row["anonymous_workload"] for row in arm_rows}),
                len(arm_rows),
                _latex_number(
                    _mean(
                        arm_rows,
                        "unsuccessful_proposal_slots_before_first_acceptance",
                    )
                ),
                sum(
                    _as_bool(row.get("first_acceptance_censored_at_proposal_budget"))
                    for row in arm_rows
                ),
                _latex_rate(_mean_boolean(arm_rows, "satisfied")),
                _latex_rate(_mean(arm_rows, "invalid_proposal_rate")),
                _latex_number(_mean(arm_rows, "canonical_context_bytes"), digits=0),
                _latex_number(_mean_token_total(arm_rows), digits=0),
            )
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\vspace{0.35em}",
            r"\begin{tabular}{lrrrrr}",
            r"\toprule",
            r"Paired wasted-slot contrast & Role & Workloads & Repetitions & $\Delta$ slots & 95\% cluster bootstrap CI \\",
            r"\midrule",
        ]
    )
    c4_arms = set(labels)
    for effect in _effects_for_arms(
        effect_rows,
        c4_arms,
        estimand="unsuccessful_proposal_slots_before_first_acceptance",
    ):
        lines.append(
            "{} $-$ {} & {} & {} & {} & {} & {} \\\\".format(
                str(effect["arm_b"]).replace("_", r"\_"),
                str(effect["arm_a"]).replace("_", r"\_"),
                str(effect.get("contrast_role") or "").replace("_", r"\_"),
                effect.get("assigned_workload_count", "--"),
                effect.get("assigned_repetition_count", "--"),
                _latex_number(float(effect["mean_delta_b_minus_a"])),
                _latex_interval(effect),
            )
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])
    return "\n".join(lines)


def _effects_for_arms(
    rows: list[dict[str, Any]], arms: set[str], *, estimand: str
) -> list[dict[str, Any]]:
    return [
        row
        for row in rows
        if row.get("estimand") == estimand
        and str(row.get("arm_a")) in arms
        and str(row.get("arm_b")) in arms
    ]


def _find_effect(
    rows: list[dict[str, Any]], *, arm_a: str, arm_b: str, estimand: str
) -> dict[str, Any] | None:
    matches = [
        row
        for row in rows
        if row.get("arm_a") == arm_a
        and row.get("arm_b") == arm_b
        and row.get("estimand") == estimand
    ]
    if len(matches) > 1:
        raise ValueError(
            f"ambiguous effect row for {arm_a}/{arm_b}/{estimand}: {len(matches)}"
        )
    return matches[0] if matches else None


def _latex_interval(
    row: dict[str, Any], *, scale: float = 1.0, digits: int = 2
) -> str:
    low = _float_or_none(row.get("bootstrap_ci_low"))
    high = _float_or_none(row.get("bootstrap_ci_high"))
    if low is None or high is None:
        return "--"
    return f"[{scale * low:.{digits}f}, {scale * high:.{digits}f}]"


def _effect_memory_cap(row: dict[str, Any]) -> int:
    match = re.search(r"memory=[^:|]+:(\d+)", str(row.get("analysis_stratum") or ""))
    return int(match.group(1)) // 1024**2 if match else -1


def _mean(rows: list[dict[str, Any]], field: str) -> float | None:
    values = [
        float(row[field])
        for row in rows
        if row.get(field) not in (None, "")
    ]
    return float(np.mean(values)) if values else None


def _mean_boolean(rows: list[dict[str, Any]], field: str) -> float | None:
    values = [
        float(_as_bool(row[field]))
        for row in rows
        if row.get(field) not in (None, "")
    ]
    return float(np.mean(values)) if values else None


def _mean_token_total(rows: list[dict[str, Any]]) -> float | None:
    if not rows:
        return None
    return float(
        np.mean(
            [
                int(row.get("input_tokens") or 0)
                + int(row.get("output_tokens") or 0)
                for row in rows
            ]
        )
    )


def _render_rq3q_sequence_table(metrics: list[dict[str, Any]]) -> str:
    """Render the Q lifecycle endpoints named in Appendix D.3.

    Q is the one regime whose cost is cumulative over positions, so a single
    satisfaction rate hides where a policy paid: whether it rebuilt setup at
    every operator change, reused a verified predecessor, or lost committed
    state. Those events are the mechanism the sequence claim rests on.
    """

    rows = [
        row
        for row in metrics
        if str(row.get("regime")) == "Q" and _as_bool(row.get("applicable", True))
    ]
    lines = [
        "% Generated by evidence_bundle.py; do not edit measured values manually.",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Regime-Q sequence transitions. Satisfaction requires complete "
        r"weighted sequence coverage; only a verifier-accepted position may commit "
        r"state. Setup build/reuse/rebuild, warm starts and state invalidations are "
        r"counted events, not rates. Cumulative cost and retained memory are medians "
        r"over satisfying sequences. Denominator: applicable Q workloads per arm.}",
        r"\label{tab:rq3q-sequence-transitions}",
        r"\begin{tabular}{lrrrrrrrr}",
        r"\toprule",
        r"Arm & Seq. sat. $\uparrow$ & Actions & Build & Reuse & Rebuild & "
        r"Warm start & Invalid. $\downarrow$ & Retained GiB $\downarrow$ \\",
        r"\midrule",
    ]
    for arm in sorted({str(row["arm_id"]) for row in rows}):
        arm_rows = [row for row in rows if row["arm_id"] == arm]
        satisfying = [row for row in arm_rows if _as_bool(row.get("satisfied"))]
        retained = [
            float(row["retained_rss_bytes"]) / (1024.0**3)
            for row in satisfying
            if row.get("retained_rss_bytes") not in (None, "")
        ]
        lines.append(
            "{} & {} & {} & {} & {} & {} & {} & {} & {} \\\\".format(
                arm.replace("_", r"\_"),
                _latex_rate(
                    float(np.mean([_as_bool(row.get("satisfied")) for row in arm_rows]))
                    if arm_rows
                    else None
                ),
                _latex_number(_mean(arm_rows, "selected_action_sequence_length")),
                _latex_number(_mean(arm_rows, "setup_build_event_count")),
                _latex_number(_mean(arm_rows, "setup_reuse_event_count")),
                _latex_number(_mean(arm_rows, "setup_rebuild_event_count")),
                _latex_number(_mean(arm_rows, "warm_start_event_count")),
                _latex_number(_mean(arm_rows, "state_invalidation_count")),
                _latex_number(float(np.median(retained)) if retained else None),
            )
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])
    return "\n".join(lines)


def _render_rq4_retrieval_table(metrics: list[dict[str, Any]]) -> str:
    """Render the two matched retrieval arms named in Appendix L.

    Appendix L forbids claiming adaptation or memory benefit from component
    availability alone, so the table pairs contract satisfaction with what
    retrieval actually cost and how relevant the served cards were.
    """

    labels = {"rq4_off": "Retrieval off", "rq4_compatible": r"\textbf{Compatible frozen RAG}"}
    rows = [row for row in metrics if str(row.get("arm_id")) in labels]
    lines = [
        "% Generated by evidence_bundle.py; do not edit measured values manually.",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Matched frozen-retrieval comparison on the prespecified query "
        r"subset. Both arms share the workload contract, action domain, budgets and "
        r"verifier; only the read-only experience channel differs. Retrieval cannot "
        r"enlarge the legal action set or authorize acceptance, so a benefit must "
        r"appear as contract satisfaction rather than as served-card volume.}",
        r"\label{tab:rq4-compatible-retrieval}",
        r"\begin{tabular}{lrrrrrrr}",
        r"\toprule",
        r"Arm & Contract sat. $\uparrow$ & Cards & Match score & Legal $\uparrow$ & "
        r"Tokens & Latency (s) & Cost (USD) \\",
        r"\midrule",
    ]
    for arm, label in labels.items():
        arm_rows = [row for row in rows if row["arm_id"] == arm]
        if not arm_rows:
            continue
        lines.append(
            "{} & {} & {} & {} & {} & {} & {} & {} \\\\".format(
                label,
                _latex_rate(
                    float(np.mean([_as_bool(row.get("satisfied")) for row in arm_rows]))
                ),
                _latex_number(_mean(arm_rows, "retrieved_experience_count")),
                _latex_number(_mean(arm_rows, "retrieval_mean_match_score")),
                _latex_rate(
                    1.0 - (_mean(arm_rows, "invalid_proposal_rate") or 0.0)
                ),
                _latex_number(_mean_token_total(arm_rows), digits=0),
                _latex_number(_mean(arm_rows, "provider_latency_sec")),
                _latex_number(_mean(arm_rows, "provider_cost_usd"), digits=4),
            )
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])
    return "\n".join(lines)


def _render_provider_accounting_table(metrics: list[dict[str, Any]]) -> str:
    """Render the separate provider ledger required by Section 4.4.

    Provider latency, tokens and dollars are never added to trusted numerical
    seconds. Reporting them beside contract satisfaction is what shows whether a
    policy bought its numerical gain with orchestration overhead.
    """

    rows = [row for row in metrics if _as_bool(row.get("applicable", True))]
    lines = [
        "% Generated by evidence_bundle.py; do not edit measured values manually.",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Provider accounting, reported in its own units and never added to "
        r"trusted numerical time. Failed and retried transport attempts are included: "
        r"a call that was refused still consumed latency and, once retried, still "
        r"charged exactly one proposal slot. Denominator: applicable workloads.}",
        r"\label{tab:provider-accounting}",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"Method & Contract sat. $\uparrow$ & Calls & Failures $\downarrow$ & "
        r"Tokens & Latency (s) & Cost (USD) \\",
        r"\midrule",
    ]
    for arm in sorted({str(row["arm_id"]) for row in rows}):
        arm_rows = [row for row in rows if row["arm_id"] == arm]
        if not any(
            float(row.get("provider_call_count") or 0.0) for row in arm_rows
        ):
            continue
        lines.append(
            "{} & {} & {} & {} & {} & {} & {} \\\\".format(
                arm.replace("_", r"\_"),
                _latex_rate(
                    float(np.mean([_as_bool(row.get("satisfied")) for row in arm_rows]))
                ),
                _latex_number(_mean(arm_rows, "provider_call_count")),
                _latex_number(_mean(arm_rows, "provider_failure_count")),
                _latex_number(_mean_token_total(arm_rows), digits=0),
                _latex_number(_mean(arm_rows, "provider_latency_sec")),
                _latex_number(_mean(arm_rows, "provider_cost_usd"), digits=4),
            )
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])
    return "\n".join(lines)


def _render_failure_class_table(metrics: list[dict[str, Any]]) -> str:
    """Render the evidence-bounded attribution required by Appendix D.6.

    The mechanism campaigns carry the primary claims but are not covered by the
    seven-system ``failure_attribution_ledger``, so their unsuccessful workloads
    would otherwise be reported only as a mechanism taxonomy -- which cannot
    separate "this policy missed a reachable solution" from "nobody proved the
    contract reachable at all". The class vocabulary matches that ledger exactly.
    """

    lines = [
        "% Generated by evidence_bundle.py; do not edit measured values manually.",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Evidence-bounded attribution of unsuccessful workloads. A confirmed "
        r"search failure requires a matched verifier-accepted witness on the same "
        r"contract; an unproven cell is deliberately not attributed to the policy. "
        r"Infrastructure incidents are reported separately and are never relabelled "
        r"as solver failures. Denominator: applicable workloads per arm.}",
        r"\label{tab:failure-evidence-classes}",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"Method & Applicable & Satisfied $\uparrow$ & Cert. infeas. & Unproven & "
        r"Search fail. $\downarrow$ & Infra. \\",
        r"\midrule",
    ]
    applicable = [row for row in metrics if _as_bool(row.get("applicable", True))]
    for arm in sorted({str(row["arm_id"]) for row in applicable}):
        arm_rows = [row for row in applicable if row["arm_id"] == arm]
        counts = Counter(str(row.get("workload_failure_class") or "") for row in arm_rows)
        lines.append(
            "{} & {} & {} & {} & {} & {} & {} \\\\".format(
                arm.replace("_", r"\_"),
                len(arm_rows),
                counts.get("SATISFIED", 0),
                counts.get("MATHEMATICAL_OR_CONTRACT_INFEASIBLE", 0),
                counts.get("ACTION_SPACE_FEASIBILITY_UNPROVEN", 0),
                counts.get("CONFIRMED_MODEL_SEARCH_FAILURE", 0),
                counts.get("INFRASTRUCTURE_INCIDENT", 0),
            )
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])
    return "\n".join(lines)


def _latex_rate(value: float | None) -> str:
    return "--" if value is None else f"{100.0 * value:.1f}"


def _latex_number(value: float | None, *, digits: int = 2) -> str:
    return "--" if value is None else f"{value:.{digits}f}"


def _extended_effects(
    metrics: list[dict[str, Any]],
    comparisons: list[dict[str, Any]],
    *,
    bootstrap_samples: int,
    seed: int,
) -> list[dict[str, Any]]:
    positive_cost_estimands = {
        "selected_policy_deployment_time_sec",
        "charged_search_numerical_lifecycle_sec",
        "trusted_search_execution_time_sec",
        "end_to_end_time_to_verified_solution_sec",
        "full_online_search_wall_time_sec",
        "amortized_total_time_per_deployment_sec",
    }
    fields = {
        "coverage_at_budget": "satisfied",
        "restricted_mean_trusted_work_to_first_acceptance_sec": (
            "restricted_trusted_work_to_first_acceptance_sec"
        ),
        "selected_policy_deployment_time_sec": "best_verified_execution_time_sec",
        "charged_search_numerical_lifecycle_sec": "charged_search_numerical_cost_sec",
        "trusted_search_execution_time_sec": "trusted_execution_time_sec",
        "end_to_end_time_to_verified_solution_sec": "time_to_first_verified_solution_sec",
        "full_online_search_wall_time_sec": "workload_wall_time_sec",
        "amortized_total_time_per_deployment_sec": "amortized_total_time_per_deployment_sec",
        "peak_rss_fraction_of_budget": "peak_rss_fraction_of_budget",
        "unsuccessful_proposal_slots_before_first_acceptance": (
            "unsuccessful_proposal_slots_before_first_acceptance"
        ),
    }
    by_key = {
        (
            row["research_question"],
            row["arm_id"],
            f"{row['campaign_id']}::{row['workload_id']}::rep{int(row['repetition'])}",
        ): row
        for row in metrics
    }
    output = []
    for index, comparison in enumerate(comparisons):
        rq = comparison["research_question"]
        arm_a = comparison["arm_a"]
        arm_b = comparison["arm_b"]
        estimand = comparison["estimand"]
        field = fields[estimand]
        units = sorted(
            {key[2] for key in by_key if key[0] == rq and key[1] in {arm_a, arm_b}}
        )
        log_ratios_by_workload: dict[str, list[float]] = defaultdict(list)
        provenance_by_workload: dict[str, str] = {}
        satisfaction_a_by_workload: dict[str, list[float]] = defaultdict(list)
        satisfaction_b_by_workload: dict[str, list[float]] = defaultdict(list)
        relative: list[float] = []
        coverage_delta = []
        assigned_repetitions = 0
        for unit in units:
            a = by_key.get((rq, arm_a, unit))
            b = by_key.get((rq, arm_b, unit))
            if a is None or b is None:
                continue
            assigned_repetitions += 1
            workload = str(a["workload_id"])
            provenance_by_workload[workload] = str(a["provenance_block_id"])
            satisfaction_a_by_workload[workload].append(float(_as_bool(a.get("satisfied"))))
            satisfaction_b_by_workload[workload].append(float(_as_bool(b.get("satisfied"))))
            if estimand == "coverage_at_budget":
                coverage_delta.append(float(_as_bool(b[field])) - float(_as_bool(a[field])))
                continue
            if estimand == "restricted_mean_trusted_work_to_first_acceptance_sec":
                # Both values already contain the common-horizon right-censoring
                # projection. Keep every applicable paired workload.
                continue
            a_value = _float_or_none(a.get(field))
            b_value = _float_or_none(b.get(field))
            if estimand not in positive_cost_estimands:
                continue
            if not (_as_bool(a.get("satisfied")) and _as_bool(b.get("satisfied"))):
                continue
            if a_value is None or b_value is None or a_value <= 0.0 or b_value <= 0.0:
                continue
            relative.append((a_value - b_value) / a_value)
            log_ratios_by_workload[workload].append(math.log(b_value / a_value))
        log_ci = hierarchical_bootstrap_mean_ci(
            log_ratios_by_workload,
            provenance_by_workload={
                workload: provenance_by_workload[workload]
                for workload in log_ratios_by_workload
            },
            bootstrap_samples=bootstrap_samples,
            seed=seed + index,
        ) if log_ratios_by_workload else (None, None)
        workload_log_means = [
            float(np.mean(values)) for values in log_ratios_by_workload.values()
        ]
        mean_log_ratio = (
            float(np.mean(workload_log_means)) if workload_log_means else None
        )
        assigned_workloads = sorted(
            set(satisfaction_a_by_workload) | set(satisfaction_b_by_workload)
        )
        satisfaction_a = [
            float(np.mean(satisfaction_a_by_workload[workload]))
            for workload in assigned_workloads
        ]
        satisfaction_b = [
            float(np.mean(satisfaction_b_by_workload[workload]))
            for workload in assigned_workloads
        ]
        output.append(
            {
                **comparison,
                "assigned_n": len(assigned_workloads),
                "assigned_workload_count": len(assigned_workloads),
                "assigned_repetition_count": assigned_repetitions,
                "eligible_ratio_n": sum(
                    len(values) for values in log_ratios_by_workload.values()
                ),
                "jointly_satisfying_workload_count": len(log_ratios_by_workload),
                "penalized_n": comparison.get("missing_penalized", 0),
                "arm_a_unconditional_satisfaction_rate": (
                    float(np.mean(satisfaction_a)) if satisfaction_a else None
                ),
                "arm_b_unconditional_satisfaction_rate": (
                    float(np.mean(satisfaction_b)) if satisfaction_b else None
                ),
                "coverage_percentage_point_gain_b_minus_a": (
                    100.0 * float(np.mean(coverage_delta)) if coverage_delta else None
                ),
                "median_relative_reduction_a_to_b": (
                    float(np.median(relative)) if relative else None
                ),
                "mean_log_cost_ratio_b_over_a": mean_log_ratio,
                "mean_log_cost_ratio_ci_low": log_ci[0],
                "mean_log_cost_ratio_ci_high": log_ci[1],
                "geometric_mean_cost_ratio_b_over_a": (
                    math.exp(mean_log_ratio) if mean_log_ratio is not None else None
                ),
                "geometric_mean_cost_ratio_ci_low": (
                    math.exp(log_ci[0]) if log_ci[0] is not None else None
                ),
                "geometric_mean_cost_ratio_ci_high": (
                    math.exp(log_ci[1]) if log_ci[1] is not None else None
                ),
                "geometric_mean_speedup_a_over_b": (
                    math.exp(-mean_log_ratio) if mean_log_ratio is not None else None
                ),
                "geometric_mean_speedup_ci_low": (
                    math.exp(-log_ci[1]) if log_ci[1] is not None else None
                ),
                "geometric_mean_speedup_ci_high": (
                    math.exp(-log_ci[0]) if log_ci[0] is not None else None
                ),
                "cost_conditioning": (
                    "jointly_satisfying_workloads_only"
                    if estimand in positive_cost_estimands
                    else "not_a_positive_cost_ratio_estimand"
                ),
                "inferential_unit": "workload",
                "bootstrap_hierarchy": "provenance_group->workload->repetition",
            }
        )
    return output


def _write_figures(
    *,
    figures_dir: Path,
    metrics: list[dict[str, Any]],
    success_rows: list[dict[str, Any]],
    f2_rows: list[dict[str, Any]],
    rq3m_rows: list[dict[str, Any]],
    rq3m_primary_rows: list[dict[str, Any]],
    rq3q_rows: list[dict[str, Any]],
    rq4_rows: list[dict[str, Any]],
    convergence_rows: list[dict[str, Any]],
    tuning_summary: list[dict[str, Any]],
    c2_rows: list[dict[str, Any]],
    c3_rows: list[dict[str, Any]],
    c3_adaptation_rows: list[dict[str, Any]],
    c4_rows: list[dict[str, Any]],
) -> list[str]:
    figures: list[str] = []
    figures.extend(_success_curve_figure(figures_dir, success_rows))
    figures.extend(_f2_figure(figures_dir, f2_rows))
    figures.extend(_rq3m_figure(figures_dir, rq3m_rows))
    figures.extend(_rq3m_primary_figure(figures_dir, rq3m_primary_rows))
    figures.extend(_rq3q_figure(figures_dir, rq3q_rows))
    figures.extend(_rq4_figure(figures_dir, rq4_rows))
    figures.extend(_convergence_figure(figures_dir, convergence_rows))
    figures.extend(_tuning_figure(figures_dir, tuning_summary))
    figures.extend(_provider_figure(figures_dir, metrics))
    figures.extend(_coverage_at_budget_figure(figures_dir, metrics))
    figures.extend(_memory_figure(figures_dir, metrics))
    figures.extend(_q_time_indexed_acceptance_figure(figures_dir, metrics))
    figures.extend(_c2_multimodal_figure(figures_dir, c2_rows))
    figures.extend(
        _c3_resource_adaptation_figure(
            figures_dir,
            c3_rows,
            c3_adaptation_rows,
        )
    )
    figures.extend(_c4_retrieval_figure(figures_dir, c4_rows))
    return figures


def _success_curve_figure(path: Path, rows: list[dict[str, Any]]) -> list[str]:
    rq1 = [row for row in rows if row["research_question"] == "RQ1"]
    if not rq1:
        return []
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for arm in sorted({row["arm_id"] for row in rq1}):
        arm_rows = [row for row in rq1 if row["arm_id"] == arm]
        ax.plot([row["k"] for row in arm_rows], [row["success_rate"] for row in arm_rows], marker="o", label=arm)
    ax.set(xlabel="Charged proposal slot k", ylabel="Verified Success@k", ylim=(0, 1.02))
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    return _save_figure(
        fig,
        path / "rq1_success_at_k",
        denominator="all applicable RQ1 workloads",
        failure_handling="counted as unsuccessful in every k-prefix",
        direction="higher is better",
    )


def _f2_figure(path: Path, rows: list[dict[str, Any]]) -> list[str]:
    eligible = [row for row in rows if _as_bool(row["eligible"])]
    if not eligible:
        return []
    arms = sorted({row["arm_id"] for row in eligible})
    values = [np.mean([_as_bool(row["child_accepted"]) for row in eligible if row["arm_id"] == arm]) for arm in arms]
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    ax.bar(arms, values, color="#d97706")
    ax.set(ylabel="Fixed-parent recovery rate", ylim=(0, 1.02))
    ax.tick_params(axis="x", rotation=25)
    ax.grid(axis="y", alpha=0.25)
    return _save_figure(
        fig,
        path / "f2_feedback_recovery",
        denominator="eligible fixed-parent interventions only",
        failure_handling="counted as a non-recovered child",
        direction="higher is better",
    )


def _rq3m_figure(path: Path, rows: list[dict[str, Any]]) -> list[str]:
    if not rows:
        return []
    fig, ax = plt.subplots(figsize=(9, 5.5))
    grouped: dict[tuple[str, int], list[float]] = defaultdict(list)
    for row in rows:
        grouped[(row["arm_id"], int(row["rhs_index"]) + 1)].append(
            float(
                row.get(
                    "cumulative_deployment_cost_sec",
                    row["cumulative_lifecycle_cost_sec"],
                )
            )
        )
    for arm in sorted({key[0] for key in grouped}):
        points = sorted((rhs, np.median(grouped[(arm, rhs)])) for rhs in {key[1] for key in grouped if key[0] == arm})
        ax.plot([p[0] for p in points], [p[1] for p in points], marker="o", label=arm)
    ax.set(xlabel="RHS solved", ylabel="Cumulative deployment time (s)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7)
    return _save_figure(
        fig,
        path / "rq3m_setup_amortization",
        denominator="accepted complete RHS batches",
        failure_handling="excluded from timing; satisfaction reported separately",
        direction="lower is better",
    )


def _rq3m_primary_figure(path: Path, rows: list[dict[str, Any]]) -> list[str]:
    primary = [
        row
        for row in rows
        if row["arm_id"]
        in {
            "package_default",
            "frozen_expert_break_even",
            "supervised_ranker",
            "model_based_search",
            "one_shot_lifecycle_aware",
            "atsolver",
        }
    ]
    if not primary:
        return []
    arms = sorted({str(row["arm_id"]) for row in primary})
    rhs_counts = sorted({int(row["rhs_count"]) for row in primary})
    setup_classes = ["none", "ilu", "fsai", "amg", "direct", "none_selected"]
    setup_index = {value: index for index, value in enumerate(setup_classes)}
    dominant = np.full((len(arms), len(rhs_counts)), np.nan)
    for arm_index, arm in enumerate(arms):
        for rhs_index, rhs_count in enumerate(rhs_counts):
            labels = [
                str(row.get("selected_setup_class") or "none_selected")
                for row in primary
                if row["arm_id"] == arm
                and int(row["rhs_count"]) == rhs_count
                and _as_bool(row["complete_batch_satisfied"])
            ]
            if labels:
                dominant[arm_index, rhs_index] = setup_index[
                    Counter(labels).most_common(1)[0][0]
                ]

    fig, (ax_class, ax_cost) = plt.subplots(
        1,
        2,
        figsize=(13.5, 5.6),
        gridspec_kw={"width_ratios": [1.05, 1.35]},
    )
    cmap = ListedColormap(
        ["#d9e8f5", "#f4d7a1", "#cfe8d0", "#98c9c8", "#d8c8e8", "#eeeeee"]
    )
    masked = np.ma.masked_invalid(dominant)
    image = ax_class.imshow(masked, cmap=cmap, vmin=-0.5, vmax=len(setup_classes) - 0.5)
    ax_class.set_xticks(range(len(rhs_counts)), labels=rhs_counts)
    ax_class.set_yticks(range(len(arms)), labels=arms)
    ax_class.set_xlabel("Number of right-hand sides K")
    ax_class.set_title("Dominant selected setup class")
    colorbar = fig.colorbar(image, ax=ax_class, fraction=0.046, pad=0.04)
    colorbar.set_ticks(range(len(setup_classes)), labels=setup_classes)

    grouped: dict[tuple[str, int], list[float]] = defaultdict(list)
    for row in primary:
        if (
            _as_bool(row["complete_batch_satisfied"])
            and row.get("selected_deployment_time_sec") not in (None, "")
        ):
            grouped[(str(row["arm_id"]), int(row["rhs_count"]))].append(
                float(row["selected_deployment_time_sec"])
            )
    for arm in arms:
        points = [
            (rhs_count, float(np.median(grouped[(arm, rhs_count)])))
            for rhs_count in rhs_counts
            if grouped.get((arm, rhs_count))
        ]
        if points:
            ax_cost.plot(
                [point[0] for point in points],
                [point[1] for point in points],
                marker="o",
                label=arm,
            )
    ax_cost.set_xlabel("Number of right-hand sides K")
    ax_cost.set_ylabel("Selected batch deployment time (s)")
    ax_cost.set_title("Verified deployment cost by batch size")
    ax_cost.grid(alpha=0.25)
    ax_cost.legend(fontsize=7)
    fig.tight_layout()
    return _save_figure(
        fig,
        path / "rq3m_setup_class_and_break_even",
        denominator="accepted complete RHS batches per K",
        failure_handling="excluded from timing; satisfaction reported separately",
        direction="lower marginal cost is better",
    )


def _rq3q_figure(path: Path, rows: list[dict[str, Any]]) -> list[str]:
    if not rows:
        return []
    fig, ax = plt.subplots(figsize=(9, 5.5))
    grouped: dict[tuple[str, int], list[float]] = defaultdict(list)
    for row in rows:
        grouped[(row["arm_id"], int(row["system_index"]) + 1)].append(
            float(
                row.get(
                    "cumulative_deployment_cost_sec",
                    row["cumulative_lifecycle_cost_sec"],
                )
            )
        )
    for arm in sorted({key[0] for key in grouped}):
        points = sorted((step, np.median(grouped[(arm, step)])) for step in {key[1] for key in grouped if key[0] == arm})
        ax.plot([p[0] for p in points], [p[1] for p in points], marker="o", label=arm)
    ax.set(xlabel="Sequence step", ylabel="Cumulative deployment time (s)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7)
    return _save_figure(
        fig,
        path / "c5_q_sequence_cumulative_cost",
        denominator="committed Q positions",
        failure_handling="sequence truncated at the first uncommitted position",
        direction="lower is better",
    )


def _rq4_figure(path: Path, rows: list[dict[str, Any]]) -> list[str]:
    if not rows:
        return []
    arms = sorted({row["arm_id"] for row in rows})
    values = [np.mean([_as_bool(row["satisfied"]) for row in rows if row["arm_id"] == arm]) for arm in arms]
    fig, ax = plt.subplots(figsize=(8, 5.2))
    ax.bar(arms, values, color="#0f766e")
    ax.set(ylabel="Verified coverage", ylim=(0, 1.02))
    ax.tick_params(axis="x", rotation=20)
    ax.grid(axis="y", alpha=0.25)
    return _save_figure(
        fig,
        path / "rq4_compatible_retrieval",
        denominator="prespecified RQ4 query workloads",
        failure_handling="counted as unsatisfied",
        direction="higher satisfaction is better",
    )


def _c2_multimodal_figure(
    path: Path, rows: list[dict[str, Any]]
) -> list[str]:
    """Show verified channel outcomes and the selected setup-class mechanism."""

    order = ["channel_C", "channel_D", "channel_E", "channel_G"]
    active = [arm for arm in order if any(row.get("arm_id") == arm for row in rows)]
    if not active:
        return []
    fig, (ax_success, ax_class) = plt.subplots(1, 2, figsize=(12.5, 5.4))
    labels = [arm.removeprefix("channel_") for arm in active]
    success = [
        float(np.mean([_as_bool(row.get("satisfied")) for row in rows if row.get("arm_id") == arm]))
        for arm in active
    ]
    ax_success.bar(labels, success, color=["#94a3b8", "#60a5fa", "#f59e0b", "#0f766e"][: len(active)])
    ax_success.set(
        xlabel="Evidence channel",
        ylabel="Verified contract satisfaction",
        title="(a) Pixel-channel outcome",
        ylim=(0.0, 1.02),
    )
    ax_success.grid(axis="y", alpha=0.25)

    setup_classes = ["none", "ilu", "fsai", "amg", "direct", "other"]
    colors = ["#cbd5e1", "#f4c78a", "#8dd3c7", "#80b1d3", "#bebada", "#9ca3af"]
    bottoms = np.zeros(len(active), dtype=float)
    for setup_class, color in zip(setup_classes, colors, strict=True):
        values = []
        for arm in active:
            arm_rows = [row for row in rows if row.get("arm_id") == arm]
            count = sum(
                (
                    str(row.get("selected_setup_class") or "none") == setup_class
                    if setup_class != "other"
                    else str(row.get("selected_setup_class") or "none")
                    not in set(setup_classes[:-1])
                )
                for row in arm_rows
            )
            values.append(count / len(arm_rows))
        ax_class.bar(labels, values, bottom=bottoms, label=setup_class, color=color)
        bottoms += np.asarray(values)
    ax_class.set(
        xlabel="Evidence channel",
        ylabel="Fraction of assigned runs",
        title="(b) Selected setup class (failures retained as none)",
        ylim=(0.0, 1.02),
    )
    ax_class.grid(axis="y", alpha=0.25)
    ax_class.legend(fontsize=7, ncol=2)
    return _save_figure(
        fig,
        path / "c2_multimodal_channel_outcomes",
        denominator="all assigned C2 workload/repetition units per channel",
        failure_handling="counted as unsuccessful and as no selected setup class",
        direction="higher satisfaction is better; setup-class mix is descriptive",
    )


def _c3_resource_adaptation_figure(
    path: Path,
    rows: list[dict[str, Any]],
    adaptation_rows: list[dict[str, Any]],
) -> list[str]:
    """Show cap-conditioned success and configuration change without pooling caps."""

    memory_rows = [row for row in rows if row.get("sweep_axis") == "memory"]
    if not memory_rows:
        return []
    arms = [
        arm
        for arm in ("fixed_expert", "single_call", "full")
        if any(row.get("arm_id") == arm for row in memory_rows)
    ]
    caps = sorted({int(row["memory_cap_mib"]) for row in memory_rows})
    fig, (ax_success, ax_change) = plt.subplots(1, 2, figsize=(13.0, 5.4))
    for arm in arms:
        success = []
        correct = []
        for cap in caps:
            cells = [
                row
                for row in memory_rows
                if row.get("arm_id") == arm and int(row["memory_cap_mib"]) == cap
            ]
            success.append(float(np.mean([_as_bool(row.get("satisfied")) for row in cells])))
            correct.append(
                float(np.mean([_as_bool(row.get("resource_decision_correct")) for row in cells]))
            )
        line = ax_success.plot(caps, success, marker="o", label=f"{arm}: satisfaction")[0]
        ax_success.plot(
            caps,
            correct,
            marker="x",
            linestyle="--",
            color=line.get_color(),
            label=f"{arm}: decision correct",
        )
    ax_success.set(
        xscale="log",
        xlabel="Kernel-enforced RAM cap (MiB, log scale)",
        ylabel="Rate",
        title="(a) Contract outcome by cap",
        ylim=(0.0, 1.02),
    )
    ax_success.set_xticks(caps, labels=[str(cap) for cap in caps])
    ax_success.grid(alpha=0.25)
    ax_success.legend(fontsize=7, ncol=2)

    width = 0.8 / max(len(arms), 1)
    x = np.arange(len(caps), dtype=float)
    for index, arm in enumerate(arms):
        values = []
        denominators = []
        for cap in caps:
            cells = [
                row
                for row in adaptation_rows
                if row.get("arm_id") == arm
                and int(row["memory_cap_mib"]) == cap
                and _as_bool(row.get("jointly_satisfying_with_reference_cap"))
            ]
            denominators.append(len(cells))
            values.append(
                float(np.mean([_as_bool(row.get("setup_class_changed_vs_reference_cap")) for row in cells]))
                if cells
                else 0.0
            )
        offsets = x - 0.4 + width / 2 + index * width
        bars = ax_change.bar(offsets, values, width=width, label=arm)
        for bar, denominator in zip(bars, denominators, strict=True):
            ax_change.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.025,
                f"n={denominator}",
                ha="center",
                va="bottom",
                fontsize=6,
            )
    ax_change.set(
        xlabel="RAM cap (MiB)",
        ylabel="Setup-class change vs 4096 MiB",
        title="(b) Adaptation among joint successes",
        ylim=(0.0, 1.12),
    )
    ax_change.set_xticks(x, labels=[str(cap) for cap in caps])
    ax_change.grid(axis="y", alpha=0.25)
    ax_change.legend(fontsize=7)
    return _save_figure(
        fig,
        path / "c3_ram_conditioned_adaptation",
        denominator="all assigned units for rates; joint cap/4096-MiB successes for class change",
        failure_handling="failures stay zero for satisfaction and are excluded only from the labelled joint-change denominator",
        direction="higher satisfaction/decision correctness is better; change rate is mechanism evidence",
    )


def _c4_retrieval_figure(
    path: Path, rows: list[dict[str, Any]]
) -> list[str]:
    """Show the censored wasted-slot primary endpoint beside satisfaction."""

    order = [
        "no_rag",
        "static_text",
        "knowledge",
        "knowledge_static_experience_control",
        "knowledge_experience",
    ]
    active = [arm for arm in order if any(row.get("arm_id") == arm for row in rows)]
    if not active:
        return []
    labels = {
        "no_rag": "No RAG",
        "static_text": "Static text",
        "knowledge": "Knowledge",
        "knowledge_static_experience_control": "Knowledge +\nstatic increment",
        "knowledge_experience": "Knowledge +\nexperience",
    }
    fig, (ax_wasted, ax_success) = plt.subplots(1, 2, figsize=(13.5, 5.4))
    wasted = [
        float(
            np.mean(
                [
                    float(row["unsuccessful_proposal_slots_before_first_acceptance"])
                    for row in rows
                    if row.get("arm_id") == arm
                ]
            )
        )
        for arm in active
    ]
    satisfaction = [
        float(np.mean([_as_bool(row.get("satisfied")) for row in rows if row.get("arm_id") == arm]))
        for arm in active
    ]
    colors = ["#94a3b8", "#64748b", "#0f766e", "#60a5fa", "#1d4ed8"][: len(active)]
    xlabels = [labels[arm] for arm in active]
    ax_wasted.bar(xlabels, wasted, color=colors)
    ax_wasted.set(
        ylabel="Mean unsuccessful proposal slots",
        title="(a) Wasted trials before acceptance",
    )
    ax_wasted.tick_params(axis="x", labelsize=7)
    ax_wasted.grid(axis="y", alpha=0.25)
    ax_success.bar(xlabels, satisfaction, color=colors)
    ax_success.set(
        ylabel="Verified contract satisfaction",
        title="(b) End-of-budget outcome",
        ylim=(0.0, 1.02),
    )
    ax_success.tick_params(axis="x", labelsize=7)
    ax_success.grid(axis="y", alpha=0.25)
    return _save_figure(
        fig,
        path / "c4_retrieval_wasted_trials",
        denominator="all assigned C4 workload/repetition units per arm",
        failure_handling="no acceptance is retained at the declared B=3 censoring horizon",
        direction="lower wasted slots and higher satisfaction are better",
    )


def _convergence_figure(path: Path, rows: list[dict[str, Any]]) -> list[str]:
    """Plot a diagnostic median curve; raw per-member histories remain in the ledger."""

    if not rows:
        return []
    grid = np.linspace(0.0, 1.0, 51)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for arm in sorted({str(row["arm_id"]) for row in rows}):
        curves = []
        for row in rows:
            if row["arm_id"] != arm:
                continue
            history = np.asarray(json.loads(str(row["residual_history_json"])), dtype=float)
            if history.size < 2 or not np.isfinite(history).all() or history[0] <= 0.0:
                continue
            normalized_x = np.linspace(0.0, 1.0, history.size)
            curves.append(np.interp(grid, normalized_x, np.log10(np.maximum(history / history[0], np.finfo(float).tiny))))
        if curves:
            ax.plot(grid, np.median(np.vstack(curves), axis=0), label=arm)
    if not ax.lines:
        plt.close(fig)
        return []
    ax.set(
        xlabel="Normalized iteration progress",
        ylabel="Median log10(true residual / initial residual)",
        title="Diagnostic convergence trajectories",
    )
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7, ncol=2)
    return _save_figure(
        fig,
        path / "convergence_trajectory_by_arm",
        denominator="trusted executions with a finite residual history",
        failure_handling="omitted; the ledger retains their typed failure",
        direction="lower residual is better",
    )


def _tuning_figure(path: Path, rows: list[dict[str, Any]]) -> list[str]:
    if not rows:
        return []
    labels = ["solver", "preconditioner", "parameter-only", "lifecycle", "recovery", "cost refinement"]
    values = [
        sum(int(row[field]) for row in rows)
        for field in (
            "solver_change_count",
            "preconditioner_change_count",
            "parameter_only_revision_count",
            "lifecycle_revision_count",
            "repair_recovery_count",
            "accepted_cost_refinement_count",
        )
    ]
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    ax.bar(labels, values, color="#1d4ed8")
    ax.set(ylabel="Execution-grounded transition count")
    ax.tick_params(axis="x", rotation=22)
    ax.grid(axis="y", alpha=0.25)
    return _save_figure(
        fig,
        path / "typed_policy_revision_taxonomy",
        denominator="charged proposals per arm",
        failure_handling="retained as their own typed revision class",
        direction="fewer invalid revisions is better",
    )


def _provider_figure(path: Path, rows: list[dict[str, Any]]) -> list[str]:
    if not rows:
        return []
    arms = sorted({row["arm_id"] for row in rows})
    tokens = [sum(int(row.get("input_tokens") or 0) + int(row.get("output_tokens") or 0) for row in rows if row["arm_id"] == arm) for arm in arms]
    fig, ax = plt.subplots(figsize=(max(9, len(arms) * 0.62), 5.5))
    ax.bar(arms, tokens, color="#7c3aed")
    ax.set(ylabel="Provider tokens")
    ax.tick_params(axis="x", rotation=55, labelsize=8)
    ax.grid(axis="y", alpha=0.25)
    return _save_figure(
        fig,
        path / "provider_token_accounting",
        denominator="applicable workloads per arm",
        failure_handling="retained, including refused and retried transport attempts",
        direction="lower cost is better",
    )


def _representative_traces(
    campaigns: list[FormalCampaignResult],
    metrics: list[dict[str, Any]],
    aliases: dict[str, str],
    *,
    per_class: int = 2,
) -> list[dict[str, Any]]:
    """Export the public decision sequence for a few representative failures.

    Appendix E.5 asks for traces a reader can follow: what was proposed, what
    the gate and verifier said, and what the policy did next. Aggregates cannot
    show that a policy kept resubmitting the same rejected branch. Selection is
    deterministic over the anonymous alias rather than over any measured
    outcome, so widening ``per_class`` can never turn this into cherry-picking.

    Only the already-public proposal and execution charges are emitted: they
    carry no matrix identity, no solution vector, and no verifier-private state.
    """

    class_by_run = {
        (str(row["campaign_id"]), str(row["arm_id"]), int(row["repetition"])): str(
            row.get("workload_failure_class") or ""
        )
        for row in metrics
    }
    selected: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for campaign in campaigns:
        workload = campaign.private_workloads[0]
        alias = aliases[workload.workload_id]
        for arm_id, isolated_rows in sorted(campaign.arm_results.items()):
            for repetition, isolated in enumerate(isolated_rows):
                result = isolated.result
                if result is None:
                    continue
                failure_class = class_by_run.get(
                    (campaign.campaign_id, arm_id, repetition), ""
                )
                if failure_class in {"", "SATISFIED", "NOT_APPLICABLE"}:
                    continue
                research_question = str(
                    next(
                        (
                            summary.research_question
                            for summary in campaign.summaries
                            if summary.arm_id == arm_id
                        ),
                        "unknown",
                    )
                )
                executions_by_source = defaultdict(list)
                for execution in result.run.executions:
                    executions_by_source[execution.source_proposal_index].append(
                        execution
                    )
                steps = []
                for proposal in result.run.proposals:
                    steps.append(
                        {
                            "proposal_index": proposal.proposal_index,
                            "parse_status": proposal.parse_status,
                            "legality_status": proposal.legality_status,
                            "legality_reason": proposal.legality_reason,
                            "duplicate": proposal.duplicate,
                            "affordable": proposal.affordable,
                            "terminal_outcome": proposal.terminal_outcome,
                            "failure_category": proposal.failure_category,
                            "executions": [
                                {
                                    "execution_index": execution.execution_index,
                                    "accepted": execution.accepted,
                                    "true_relative_residual": execution.true_relative_residual,
                                    "achieved_coverage": execution.achieved_coverage,
                                    "required_coverage": execution.required_coverage,
                                    "failure_label": execution.failure_label,
                                    "failure_stage": execution.failure_stage,
                                    "failure_category": execution.failure_category,
                                    "iteration_count": execution.iteration_count,
                                }
                                for execution in executions_by_source[
                                    proposal.proposal_index
                                ]
                            ],
                        }
                    )
                selected[(research_question, failure_class)].append(
                    {
                        "research_question": research_question,
                        "workload_failure_class": failure_class,
                        "anonymous_workload": alias,
                        "regime": workload.contract.regime,
                        "arm_id": arm_id,
                        "repetition": repetition,
                        "declared_proposal_budget": workload.contract.proposal_budget,
                        "declared_trusted_execution_budget": (
                            workload.contract.trusted_execution_budget
                        ),
                        "terminal_outcome": result.run.terminal_outcome,
                        "steps": steps,
                    }
                )
    traces = []
    for key in sorted(selected):
        candidates = sorted(
            selected[key], key=lambda item: (item["anonymous_workload"], item["arm_id"])
        )
        traces.extend(candidates[:per_class])
    return traces


def _coverage_at_budget_figure(path: Path, metrics: list[dict[str, Any]]) -> list[str]:
    """Plot achieved coverage against the charged proposal budget.

    Success@k answers whether the contract was met; this answers how much of it
    was met when it was not. A policy that reaches 0.9 coverage and one that
    reaches 0.1 both score zero on satisfaction, and only this panel separates
    them.
    """

    rows = [
        row
        for row in metrics
        if _as_bool(row.get("applicable", True))
        and row.get("best_achieved_coverage") not in (None, "")
    ]
    if not rows:
        return []
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for arm in sorted({str(row["arm_id"]) for row in rows}):
        arm_rows = [row for row in rows if row["arm_id"] == arm]
        budgets = sorted({int(float(row["declared_proposal_budget"])) for row in arm_rows})
        means = [
            float(
                np.mean(
                    [
                        float(row["best_achieved_coverage"])
                        for row in arm_rows
                        if int(float(row["declared_proposal_budget"])) == budget
                    ]
                )
            )
            for budget in budgets
        ]
        ax.plot(budgets, means, marker="o", label=arm)
    if not ax.lines:
        plt.close(fig)
        return []
    ax.set(
        xlabel="Declared proposal budget",
        ylabel="Mean best achieved weighted coverage",
        title="Coverage at budget",
        ylim=(0.0, 1.02),
    )
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7, ncol=2)
    return _save_figure(
        fig,
        path / "coverage_at_budget",
        denominator="applicable workloads per arm and declared budget",
        failure_handling="retained at their achieved coverage, not dropped",
        direction="higher is better",
    )


def _memory_figure(path: Path, metrics: list[dict[str, Any]]) -> list[str]:
    """Plot observed peak memory as a fraction of each workload's own contract.

    Absolute bytes are not comparable across a grid whose limits span 0.5 to 8
    GiB, so the panel uses the fraction of the contract each run actually held.
    Anything at or above one is a resource-contract failure, not a slow run.
    """

    rows = [
        row
        for row in metrics
        if _as_bool(row.get("applicable", True))
        and row.get("peak_rss_fraction_of_budget") not in (None, "")
    ]
    if not rows:
        return []
    arms = sorted({str(row["arm_id"]) for row in rows})
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.boxplot(
        [
            [
                float(row["peak_rss_fraction_of_budget"])
                for row in rows
                if row["arm_id"] == arm
            ]
            for arm in arms
        ],
        showfliers=True,
    )
    # Set tick labels separately: matplotlib renamed the boxplot keyword from
    # `labels` to `tick_labels` in 3.9, and the artifact must build on both.
    ax.set_xticks(range(1, len(arms) + 1))
    ax.set_xticklabels([arm.replace("_", "\n") for arm in arms])
    ax.axhline(1.0, color="#b00020", linestyle="--", linewidth=1.0)
    ax.text(0.5, 1.02, "contract limit", color="#b00020", fontsize=7)
    ax.set(
        ylabel="Peak resident memory / contract limit",
        title="Memory pressure against the declared contract",
    )
    ax.tick_params(axis="x", labelsize=6)
    ax.grid(alpha=0.25, axis="y")
    return _save_figure(
        fig,
        path / "memory_pressure_by_arm",
        denominator="applicable workloads with a measured contract-scope reading",
        failure_handling="memory-terminated runs retained at their observed peak",
        direction="lower is better; at or above 1.0 violates the contract",
    )


def _q_time_indexed_acceptance_figure(
    path: Path, metrics: list[dict[str, Any]]
) -> list[str]:
    """Plot where along a Q sequence each arm stops committing positions.

    A sequence arm that commits three of six positions and one that commits
    none share a satisfaction rate of zero. Position-indexed acceptance is what
    shows whether carryover degrades gradually or collapses at the first
    operator change.
    """

    rows = [
        row
        for row in metrics
        if str(row.get("regime")) == "Q"
        and _as_bool(row.get("applicable", True))
        and row.get("time_indexed_acceptance") not in (None, "")
    ]
    if not rows:
        return []
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for arm in sorted({str(row["arm_id"]) for row in rows}):
        curves = []
        for row in rows:
            if row["arm_id"] != arm:
                continue
            try:
                sequence = [
                    1.0 if _as_bool(value) else 0.0
                    for value in json.loads(str(row["time_indexed_acceptance"]))
                ]
            except (TypeError, ValueError, json.JSONDecodeError):
                continue
            if sequence:
                curves.append(sequence)
        if not curves:
            continue
        width = max(len(curve) for curve in curves)
        padded = np.array(
            [curve + [0.0] * (width - len(curve)) for curve in curves], dtype=float
        )
        ax.plot(range(1, width + 1), padded.mean(axis=0), marker="o", label=arm)
    if not ax.lines:
        plt.close(fig)
        return []
    ax.set(
        xlabel="Sequence position",
        ylabel="Fraction of sequences with a committed position",
        title="Time-indexed acceptance across Q positions",
        ylim=(0.0, 1.02),
    )
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7, ncol=2)
    return _save_figure(
        fig,
        path / "rq3q_time_indexed_acceptance",
        denominator="applicable Q workloads per arm",
        failure_handling="uncommitted and unreached positions counted as zero",
        direction="higher and flatter is better",
    )


def _save_figure(
    fig: plt.Figure,
    stem: Path,
    *,
    denominator: str,
    failure_handling: str,
    direction: str,
) -> list[str]:
    """Write one panel in three formats with its reading rules stamped on it.

    Appendix E.6 requires every panel to state its denominator, how unsuccessful
    runs were handled, and which direction is better. Carrying that in the
    caption alone loses it the moment a figure is lifted into slides or a rebuttal,
    so it is rendered into the artwork itself.
    """

    fig.text(
        0.0,
        -0.045,
        f"Denominator: {denominator}  |  Unsuccessful runs: {failure_handling}  "
        f"|  {direction}",
        fontsize=6.5,
        color="#444444",
        transform=fig.transFigure,
    )
    fig.tight_layout()
    paths = []
    for suffix in (".pdf", ".svg", ".png"):
        target = stem.with_suffix(suffix)
        fig.savefig(target, bbox_inches="tight", dpi=300)
        paths.append(str(target))
    plt.close(fig)
    return paths


def _claim_evidence_matrix(
    *, effect_rows: list[dict[str, Any]], summary: dict[str, Any], evidence_tier: str
) -> list[dict[str, Any]]:
    # C2--C4 intentionally reuse the mature RQ1 execution engine, so the
    # research-question label alone cannot identify a paper claim. Bind every
    # claim to its exact arm pair and primary estimand instead. C5 has distinct
    # M and Q protocol records, both of which are formal claim-bearing jobs.
    claims = [
        {
            "claim_id": "C1-RQ1",
            "research_question": "RQ1",
            "claim": "Structured execution feedback improves budget-matched adaptive search over independent Best-of-3.",
            "arm_pairs": {("independent_best_of_n", "structured_free_parent")},
            "estimand": "coverage_at_budget",
            "evidence_artifacts": [
                "public/extended_effect_sizes.csv",
                "public/rq1_run_metrics.csv",
                "public/primary_rq1_matched_feedback_table.tex",
            ],
        },
        {
            "claim_id": "C1-RQ2",
            "research_question": "RQ2_F2",
            "claim": "Correct structured outcome feedback improves fixed-parent recovery over scalar feedback.",
            "arm_pairs": {("f2_scalar", "f2_structured")},
            "estimand": "coverage_at_budget",
            "evidence_artifacts": [
                "public/extended_effect_sizes.csv",
                "public/rq2_f2_run_metrics.csv",
                "public/f2_parent_child_ledger.csv",
                "public/primary_rq2_fixed_parent_feedback_table.tex",
            ],
        },
        {
            "claim_id": "C2",
            "research_question": "RQ1",
            "claim": "Combined matrix pixels improve verified selection over the text-and-statistics-only channel.",
            "arm_pairs": {("channel_C", "channel_G")},
            "estimand": "coverage_at_budget",
            "evidence_artifacts": [
                "public/extended_effect_sizes.csv",
                "public/c2_channel_ledger.csv",
                "public/primary_c2_multimodal_channel_table.tex",
            ],
        },
        {
            "claim_id": "C3",
            "research_question": "RQ1",
            "claim": "Full ATSolver responds to RAM contracts with verified resource-conditioned configurations beyond a fixed expert policy.",
            "arm_pairs": {("fixed_expert", "full")},
            "estimand": "coverage_at_budget",
            "evidence_artifacts": [
                "public/extended_effect_sizes.csv",
                "public/c3_resource_condition_ledger.csv",
                "public/c3_cap_conditioned_adaptation_ledger.csv",
                "public/primary_c3_memory_adaptation_table.tex",
            ],
            "limitations": (
                "Coverage evidence must be interpreted jointly with the frozen "
                "route map and cap-conditioned configuration ledger; coverage "
                "alone does not establish adaptation."
            ),
        },
        {
            "claim_id": "C4",
            "research_question": "RQ1",
            "claim": "Retrieved numerical knowledge reduces wasted proposal slots beyond both no retrieval and same-length static text.",
            "arm_pairs": {
                ("no_rag", "knowledge"),
                ("static_text", "knowledge"),
            },
            "estimand": "unsuccessful_proposal_slots_before_first_acceptance",
            "evidence_artifacts": [
                "public/extended_effect_sizes.csv",
                "public/c4_retrieval_channel_ledger.csv",
                "public/primary_c4_retrieval_table.tex",
            ],
            "limitations": (
                "The incremental experience claim remains secondary and also "
                "requires the exact-byte/card-count supporting control."
            ),
        },
        {
            "claim_id": "C5-M",
            "research_question": "RQ3_M",
            "claim": "Lifecycle-aware ATSolver improves multi-RHS selection relative to the frozen development-only expert across prespecified K strata.",
            "arm_pairs": {("frozen_expert_break_even", "atsolver")},
            "estimand": "coverage_at_budget",
            "evidence_artifacts": [
                "public/extended_effect_sizes.csv",
                "public/rq3m_primary_amortization.csv",
                "public/rq3m_setup_class_by_k.csv",
                "public/primary_rq3m_setup_amortization_table.tex",
            ],
        },
        {
            "claim_id": "C5-Q",
            "research_question": "RQ3_Q",
            "claim": "Joint structured lifecycle control improves the frozen related-system sequence protocol over prespecified safe rebuild.",
            "arm_pairs": {("carryover_prespecified_rebuild", "joint_structured")},
            "estimand": "coverage_at_budget",
            "evidence_artifacts": [
                "public/extended_effect_sizes.csv",
                "public/rq3q_sequence_steps.csv",
                "public/primary_c5q_sequence_lifecycle_table.tex",
            ],
        },
    ]
    output = []
    for specification in claims:
        rq = str(specification["research_question"])
        arm_pairs = set(specification["arm_pairs"])
        primary = [
            row
            for row in effect_rows
            if row["research_question"] == rq
            and row["contrast_role"] == "prespecified_primary"
            and row.get("estimand") == specification["estimand"]
            and (str(row.get("arm_a")), str(row.get("arm_b"))) in arm_pairs
        ]
        supported_rows = [row for row in primary if _comparison_supports(row)]
        if evidence_tier != "formal_evaluation":
            status = "development_only"
        elif primary and len(supported_rows) == len(primary):
            status = "supported"
        elif supported_rows:
            status = "mixed"
        elif primary:
            status = "unsupported_or_directional"
        else:
            status = "missing_evidence"
        output.append(
            {
                "claim_id": specification["claim_id"],
                "research_question": rq,
                "claim": specification["claim"],
                "status": status,
                "primary_comparison_ids": [row["comparison_id"] for row in primary],
                "required_arm_pairs": [list(pair) for pair in sorted(arm_pairs)],
                "primary_estimand": specification["estimand"],
                "evidence_artifacts": specification["evidence_artifacts"],
                "limitations": (
                    "Development artifacts cannot support paper claims."
                    if evidence_tier != "formal_evaluation"
                    else specification.get(
                        "limitations",
                        "Interpret jointly with coverage, penalties, integrity audit, and selected deployment timing.",
                    )
                ),
                "aggregate_run_count": summary.get("run_count"),
            }
        )
    return output


def _comparison_supports(row: dict[str, Any]) -> bool:
    low = _float_or_none(row.get("bootstrap_ci_low"))
    high = _float_or_none(row.get("bootstrap_ci_high"))
    if low is None or high is None:
        return False
    if _as_bool(row.get("higher_is_better")):
        return low > 0.0
    return high < 0.0


def _write_html_report(
    *,
    path: Path,
    language: str,
    summary: dict[str, Any],
    claims: list[dict[str, Any]],
    effects: list[dict[str, Any]],
    figures: list[str],
) -> None:
    zh = language == "zh"
    title = "V3_final 正式实验报告" if zh else "V3_final Formal Evaluation Report"
    subtitle = "可审计、预算匹配、执行验证的证据包" if zh else "Auditable, budget-matched, execution-grounded evidence bundle"
    claim_rows = "".join(
        f"<tr><td>{html.escape(row['claim_id'])}</td><td>{html.escape(row['research_question'])}</td>"
        f"<td>{html.escape(row['claim'])}</td><td><span class='pill'>{html.escape(row['status'])}</span></td></tr>"
        for row in claims
    )
    effect_rows = "".join(
        f"<tr><td>{html.escape(str(row['comparison_id']))}</td><td>{html.escape(str(row['estimand']))}</td>"
        f"<td>{_fmt(row.get('mean_delta_b_minus_a'))}</td><td>{_fmt(row.get('bootstrap_ci_low'))}, {_fmt(row.get('bootstrap_ci_high'))}</td>"
        f"<td>{_fmt(row.get('geometric_mean_speedup_a_over_b'))}</td></tr>"
        for row in effects
        if row.get("contrast_role") == "prespecified_primary"
    )
    figure_cards = "".join(
        f"<figure><img src='../figures/{html.escape(Path(item).name)}'><figcaption>{html.escape(Path(item).stem)}</figcaption></figure>"
        for item in figures
        if item.endswith(".svg")
    )
    labels = {
        "overview": "概览" if zh else "Overview",
        "claims": "主张-证据矩阵" if zh else "Claim-evidence matrix",
        "effects": "预注册主比较" if zh else "Prespecified primary contrasts",
        "figures": "正式图表" if zh else "Formal figures",
    }
    document = f"""<!doctype html><html lang='{language}'><head><meta charset='utf-8'>
<meta name='viewport' content='width=device-width,initial-scale=1'><title>{title}</title>
<style>:root{{--ink:#13241f;--muted:#5d6b65;--paper:#f7f4ec;--card:#fffdfa;--teal:#0f766e;--gold:#c88719}}
*{{box-sizing:border-box}}body{{margin:0;background:linear-gradient(135deg,#eef5f1,#f8f1e4);color:var(--ink);font-family:Georgia,'Noto Serif SC',serif}}
header{{padding:64px max(6vw,40px);background:#143d35;color:white;border-bottom:8px solid var(--gold)}}h1{{font-size:clamp(36px,6vw,72px);margin:0 0 12px}}header p{{font-size:20px;color:#d7e7e1}}
main{{max-width:1320px;margin:auto;padding:36px}}section{{background:var(--card);border:1px solid #d9d1c2;border-radius:18px;padding:28px;margin:24px 0;box-shadow:0 14px 35px #183f3520}}
h2{{color:var(--teal);font-size:30px}}.kpis{{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:16px}}.kpi{{padding:20px;border-left:5px solid var(--gold);background:#f2f6f3}}.kpi b{{display:block;font-size:30px}}
table{{border-collapse:collapse;width:100%;font-family:ui-sans-serif,system-ui,sans-serif;font-size:14px}}th,td{{padding:10px;border-bottom:1px solid #ddd;text-align:left}}th{{background:#e7f0ec}}.pill{{background:#e6efe9;padding:5px 9px;border-radius:999px}}
.figures{{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:18px}}figure{{margin:0;padding:14px;border:1px solid #ddd;border-radius:12px}}img{{width:100%;height:auto}}figcaption{{color:var(--muted);margin-top:8px}}
@media(max-width:700px){{main{{padding:14px}}.figures{{grid-template-columns:1fr}}section{{padding:18px}}}}</style></head><body>
<header><h1>{title}</h1><p>{subtitle}</p><p>Protocol: {html.escape(summary['protocol_sha256'][:20])}...</p></header><main>
<section><h2>{labels['overview']}</h2><div class='kpis'><div class='kpi'><b>{summary['campaign_count']}</b>campaigns</div><div class='kpi'><b>{summary['run_count']}</b>runs</div><div class='kpi'><b>{summary['anonymous_workload_count']}</b>workloads</div><div class='kpi'><b>{summary['failure_ledger_count']}</b>audited failures</div></div></section>
<section><h2>{labels['claims']}</h2><table><thead><tr><th>ID</th><th>RQ</th><th>Claim</th><th>Status</th></tr></thead><tbody>{claim_rows}</tbody></table></section>
<section><h2>{labels['effects']}</h2><table><thead><tr><th>Comparison</th><th>Estimand</th><th>Mean delta</th><th>95% CI</th><th>Speedup</th></tr></thead><tbody>{effect_rows}</tbody></table></section>
<section><h2>{labels['figures']}</h2><div class='figures'>{figure_cards}</div></section>
</main></body></html>"""
    path.write_text(document, encoding="utf-8")


def _workload_aliases(campaigns: list[FormalCampaignResult]) -> dict[str, str]:
    ids = sorted({workload.workload_id for campaign in campaigns for workload in campaign.private_workloads})
    return {value: f"workload_{index:04d}" for index, value in enumerate(ids)}


def _matrix_aliases(metrics: list[dict[str, Any]]) -> dict[str, str]:
    ids = sorted({str(row["matrix_group_id"]) for row in metrics})
    return {value: f"matrix_group_{index:04d}" for index, value in enumerate(ids)}


def _public_case_row(row: dict[str, Any]) -> dict[str, Any]:
    payload = dict(row)
    payload.pop("campaign_id", None)
    payload.pop("workload_id", None)
    payload.pop("worker_error", None)
    return payload


def _public_metric_row(row: dict[str, Any]) -> dict[str, Any]:
    payload = dict(row)
    for key in ("campaign_id", "workload_id", "worker_error", "provenance_block_id", "matrix_group_id"):
        payload.pop(key, None)
    return payload


def _run_execution_cost(result: Any) -> float | None:
    if result is None:
        return None
    return float(result.run.physical_cost.trusted_execution_wall_time_sec)


def _read_csv(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise ValueError(f"required aggregate artifact is missing: {path}")
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys: list[str] = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _one(values: set[str], label: str) -> str:
    if len(values) != 1:
        raise ValueError(f"expected exactly one {label}, found {sorted(values)}")
    return next(iter(values))


def _float_or_none(value: Any) -> float | None:
    if value in (None, ""):
        return None
    return float(value)


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes"}


def _fmt(value: Any) -> str:
    number = _float_or_none(value)
    return "-" if number is None else f"{number:.4g}"


def _hash_tree(root: Path, *, exclude: set[Path]) -> dict[str, str]:
    return {
        str(path.relative_to(root)): _file_sha256(path)
        for path in sorted(root.rglob("*"))
        if path.is_file() and path not in exclude and path.name != "evidence_bundle_manifest.json"
    }


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()

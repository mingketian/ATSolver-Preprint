"""Aggregate formal campaign artifacts into case-level metrics and paired evidence."""

from __future__ import annotations

import csv
import json
import math
import re
from collections import Counter, defaultdict
from itertools import pairwise
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from agentic_solver.formal_protocol.analysis import holm_adjust, paired_comparison
from agentic_solver.formal_protocol.advisor_population import (
    advisor_family_sha256,
    advisor_plan_split,
    advisor_population_identity_sha256,
    advisor_population_violations,
    is_advisor_population,
)
from agentic_solver.formal_protocol.frozen_memory import canonical_context_bytes
from agentic_solver.formal_protocol.failure_taxonomy import (
    UNSUCCESSFUL_FAILURE_CLASSES,
    terminal_failure_category,
    workload_failure_class,
)
from agentic_solver.formal_protocol.native_actions import (
    NativeSolverConfigurationAction,
    native_preconditioner_name,
    native_solver_name,
)
from agentic_solver.formal_protocol.campaign_plan import load_campaign_plan
from agentic_solver.formal_protocol.legacy_compatibility import (
    build_legacy_artifact_metric_catalog,
    legacy_compatible_summary,
    legacy_metric_crosswalk,
)
from agentic_solver.formal_protocol.metric_registry import (
    formal_metric_registry,
    paper320_metric_crosswalk,
    unified_metric_registry,
)
from agentic_solver.formal_protocol.population import (
    formal_population_identity_sha256,
    formal_population_violations,
)
from agentic_solver.formal_protocol.reporting import load_completed_campaign_path
from agentic_solver.formal_protocol.schemas import FormalCampaignResult


def _sum_observed_execution_component(executions, field: str) -> float | None:
    """Preserve missing native-crash breakdowns instead of reporting fake zeros."""
    values = [getattr(item, field) for item in executions]
    if any(value is None for value in values):
        return None
    return sum(float(value) for value in values)


def _failure_event_counts(proposals, executions, *, infrastructure_failure: bool) -> Counter:
    """Count charged failure events without discarding their fine-grained labels."""

    counts = Counter(
        item.failure_category for item in proposals if item.failure_category is not None
    )
    counts.update(
        item.failure_category for item in executions if item.failure_category is not None
    )
    if infrastructure_failure:
        counts["infrastructure"] += 1
    return counts


def _failure_stage_counts(executions) -> Counter:
    return Counter(
        str(item.failure_stage)
        for item in executions
        if not item.accepted and item.failure_stage not in {None, "", "none"}
    )


def _sum_json_counters(rows: list[dict[str, Any]], field: str) -> dict[str, int]:
    counts: Counter = Counter()
    for row in rows:
        payload = json.loads(str(row.get(field) or "{}"))
        counts.update({str(key): int(value) for key, value in payload.items()})
    return dict(sorted(counts.items()))


def _mean_optional_numbers(values: Any) -> float | None:
    if not isinstance(values, list) or not values:
        return None
    parsed = [float(value) for value in values if value is not None]
    return float(np.mean(parsed)) if parsed else None


def _result_coverage_value(result, executions, field: str) -> float | None:
    """Prefer workload-level Q coverage; otherwise use the best action-level value."""
    if result is not None and result.regime == "Q":
        value = result.terminal_feedback.get(field)
        if value is not None:
            return float(value)
    return max(
        (
            float(getattr(item, field))
            for item in executions
            if getattr(item, field) is not None
        ),
        default=None,
    )


def _seeded_search_run_metrics(*, result, contract, proposals, executions) -> dict[str, Any]:
    """Decompose seeded search without changing the canonical estimand registry."""
    seed = [item for item in proposals if item.search_phase == "independent_seed"]
    repair = [
        item
        for item in proposals
        if item.search_phase in {"branch_repair", "seeded_continuation"}
    ]
    seed_indices = {item.proposal_index for item in seed}
    repair_indices = {item.proposal_index for item in repair}
    proposal_positions = {
        item.proposal_index: item.sequence_position for item in proposals
    }
    seed_executions = [
        item for item in executions if item.source_proposal_index in seed_indices
    ]
    repair_executions = [
        item for item in executions if item.source_proposal_index in repair_indices
    ]
    if contract is not None and contract.regime == "Q":
        accepted_positions = {
            proposal_positions[item.source_proposal_index]
            for item in seed_executions
            if item.accepted
            and proposal_positions.get(item.source_proposal_index) is not None
        }
        required_units = contract.system_count
        seed_completed = len(accepted_positions) == required_units
        seed_coverage = len(accepted_positions) / required_units if required_units else 0.0
    else:
        seed_completed = any(item.accepted for item in seed_executions)
        seed_coverage = float(seed_completed)
    return {
        "seeded_search_protocol_present": bool(seed or repair),
        "seed_proposal_count": len(seed),
        "repair_proposal_count": len(repair),
        "seed_trusted_execution_count": len(seed_executions),
        "repair_trusted_execution_count": len(repair_executions),
        "seed_accepted_execution_count": sum(item.accepted for item in seed_executions),
        "repair_accepted_execution_count": sum(item.accepted for item in repair_executions),
        "seed_contract_satisfied": seed_completed,
        "seed_unit_coverage_fraction": seed_coverage,
        "repair_rescue": bool(result and result.satisfied and not seed_completed and repair),
        "seed_input_tokens": sum(item.input_tokens for item in seed),
        "seed_output_tokens": sum(item.output_tokens for item in seed),
        "repair_input_tokens": sum(item.input_tokens for item in repair),
        "repair_output_tokens": sum(item.output_tokens for item in repair),
        "seed_provider_latency_sec": sum(item.provider_latency_sec for item in seed),
        "repair_provider_latency_sec": sum(item.provider_latency_sec for item in repair),
        "seed_provider_cost_usd": sum(item.provider_cost_usd for item in seed),
        "repair_provider_cost_usd": sum(item.provider_cost_usd for item in repair),
    }


def aggregate_campaign_tree(
    *,
    input_dir: Path,
    output_dir: Path,
    population_manifest: Path,
    campaign_plan: Path | None = None,
    allow_development_artifacts: bool,
    failure_penalty_sec: float,
    bootstrap_samples: int,
    seed: int,
    legacy_artifact_dir: Path | None = None,
) -> dict[str, Any]:
    campaign_paths = sorted(input_dir.glob("**/private/campaign.json"))
    if not campaign_paths:
        raise ValueError(f"no private/campaign.json artifacts found under {input_dir}")
    block_by_provenance, matrix_by_provenance, split_by_provenance, population_payload = _population_maps(
        population_manifest,
        require_frozen=not allow_development_artifacts,
    )
    plan = (
        load_campaign_plan(campaign_plan, require_frozen=not allow_development_artifacts)
        if campaign_plan is not None
        else None
    )
    rows: list[dict[str, Any]] = []
    campaign_ids: list[str] = []
    protocol_hashes: set[str] = set()
    for path in campaign_paths:
        campaign, _artifacts = load_completed_campaign_path(path)
        if campaign.integrity_violations:
            raise ValueError(
                f"campaign integrity violations reject aggregation: {path}: {campaign.integrity_violations}"
            )
        if campaign.evidence_tier != "formal_evaluation" and not allow_development_artifacts:
            raise ValueError(
                f"non-formal campaign artifact rejected: {path} has evidence_tier={campaign.evidence_tier}"
            )
        campaign_ids.append(campaign.campaign_id)
        protocol_hashes.add(campaign.protocol_sha256)
        if campaign.evidence_tier == "formal_evaluation":
            provenance = {
                value for workload in campaign.private_workloads for value in workload.provenance_sha256s
            }
            missing = sorted(provenance - set(split_by_provenance))
            if missing:
                raise ValueError(f"formal campaign provenance missing from population manifest: {missing}")
            wrong_split = sorted(
                value for value in provenance if split_by_provenance[value] != "formal_evaluation"
            )
            if wrong_split:
                raise ValueError(f"formal campaign provenance is not in evaluation split: {wrong_split}")
        rows.extend(
            _campaign_rows(
                campaign,
                block_by_provenance=block_by_provenance,
                matrix_by_provenance=matrix_by_provenance,
                restricted_work_horizon_sec=failure_penalty_sec,
            )
        )
    if len(campaign_ids) != len(set(campaign_ids)):
        raise ValueError("duplicate campaign_id artifacts found in aggregation tree")
    if len(protocol_hashes) != 1:
        raise ValueError(f"mixed protocol hashes in aggregation tree: {sorted(protocol_hashes)}")
    if not allow_development_artifacts:
        if plan is None:
            raise ValueError("formal aggregation requires --campaign-plan for completeness verification")
        if plan.purpose != "formal_evaluation":
            raise ValueError("formal aggregation requires a formal_evaluation campaign plan")
        if protocol_hashes != {plan.protocol_sha256}:
            raise ValueError("campaign protocol hash does not match frozen campaign plan")
        if plan.artifact_bindings is None or (
            population_payload.get("artifact_sha256")
            != plan.artifact_bindings.population_manifest_sha256
        ):
            raise ValueError("population manifest does not match frozen campaign plan binding")
        expected_campaign_ids = {
            f"{plan.plan_id}:{item.workload.workload_id}:{rq}:seed{seed}"
            for item in plan.workloads
            for seed in plan.seeds
            for rq in item.research_questions
        }
        actual_campaign_ids = set(campaign_ids)
        missing_campaigns = sorted(expected_campaign_ids - actual_campaign_ids)
        extra_campaigns = sorted(actual_campaign_ids - expected_campaign_ids)
        if missing_campaigns or extra_campaigns:
            raise ValueError(
                "formal campaign set is incomplete or unexpected: "
                f"missing={missing_campaigns[:10]} extra={extra_campaigns[:10]}"
            )
    _initialize_online_deployment_fields(rows)
    _derive_deployment_horizon_costs(rows)
    legacy_compatibility = legacy_compatible_summary(rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    assert_registry_fields_emitted(rows)
    _write_csv(output_dir / "private_run_metrics.csv", rows)
    anonymous = _anonymous_rows(rows)
    _write_csv(output_dir / "public_run_metrics.csv", anonymous)
    (output_dir / "legacy_compatible_metrics.json").write_text(
        json.dumps(legacy_compatibility, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (output_dir / "legacy_metric_crosswalk.json").write_text(
        json.dumps(legacy_metric_crosswalk(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (output_dir / "formal_metric_registry.json").write_text(
        json.dumps(formal_metric_registry(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (output_dir / "unified_metric_registry.json").write_text(
        json.dumps(unified_metric_registry(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (output_dir / "paper320_metric_crosswalk.json").write_text(
        json.dumps(paper320_metric_crosswalk(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    if legacy_artifact_dir is not None:
        (output_dir / "legacy_artifact_metric_catalog.json").write_text(
            json.dumps(
                build_legacy_artifact_metric_catalog(
                    legacy_artifact_dir=legacy_artifact_dir
                ),
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
    pooled_diagnostic_comparisons = _paired_comparisons(
        rows,
        failure_penalty_sec=failure_penalty_sec,
        bootstrap_samples=bootstrap_samples,
        seed=seed,
        allow_unmatched_primary_diagnostics=allow_development_artifacts,
    )
    (output_dir / "paired_comparisons_pooled_diagnostic.json").write_text(
        json.dumps(pooled_diagnostic_comparisons, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    comparisons = _stratified_paired_comparisons(
        rows,
        failure_penalty_sec=failure_penalty_sec,
        bootstrap_samples=bootstrap_samples,
        seed=seed,
        allow_unmatched_primary_diagnostics=allow_development_artifacts,
    )
    (output_dir / "paired_comparisons.json").write_text(
        json.dumps(comparisons, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    rq2_primary = _rq2_primary_estimands(comparisons)
    (output_dir / "rq2_primary_paired_risk_differences.json").write_text(
        json.dumps(rq2_primary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    summary = _summary(rows, comparisons=comparisons, failure_penalty_sec=failure_penalty_sec)
    summary["analysis_semantics"] = {
        "primary_comparisons": "contract-stratified matched comparisons",
        "pooled_comparisons": "diagnostic only; never used for a confirmatory claim",
        "online_success": "the selected incumbent passed the frozen verifier during the online run",
        "legacy_offline_search": "candidate-set oracle/appendix only; excluded from live-agent statistics",
    }
    summary["stratified_arm_summary"] = _stratified_arm_summary(rows)
    summary["seeded_search_diagnostics"] = _seeded_search_diagnostics(rows)
    (output_dir / "formal_evaluation_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    figures = _write_figures(rows=rows, output_dir=output_dir, failure_penalty_sec=failure_penalty_sec)
    return {
        "campaign_count": len(campaign_paths),
        "run_count": len(rows),
        "summary": summary,
        "figures": figures,
    }


def _seeded_search_diagnostics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    seeded_rows = [row for row in rows if row.get("seeded_search_protocol_present")]
    by_regime: dict[str, dict[str, Any]] = {}
    for regime in ("S", "M", "Q"):
        selected = [row for row in seeded_rows if row.get("regime") == regime]
        by_regime[regime] = {
            "run_count": len(selected),
            "seed_contract_satisfied_count": sum(
                bool(row.get("seed_contract_satisfied")) for row in selected
            ),
            "final_contract_satisfied_count": sum(
                bool(row.get("satisfied")) for row in selected
            ),
            "repair_rescue_count": sum(bool(row.get("repair_rescue")) for row in selected),
            "mean_seed_unit_coverage_fraction": (
                float(
                    np.mean(
                        [float(row["seed_unit_coverage_fraction"]) for row in selected]
                    )
                )
                if selected
                else None
            ),
            "seed_proposal_count": sum(int(row.get("seed_proposal_count") or 0) for row in selected),
            "repair_proposal_count": sum(
                int(row.get("repair_proposal_count") or 0) for row in selected
            ),
            "seed_total_tokens": sum(
                int(row.get("seed_input_tokens") or 0)
                + int(row.get("seed_output_tokens") or 0)
                for row in selected
            ),
            "repair_total_tokens": sum(
                int(row.get("repair_input_tokens") or 0)
                + int(row.get("repair_output_tokens") or 0)
                for row in selected
            ),
            "seed_provider_latency_sec": sum(
                float(row.get("seed_provider_latency_sec") or 0.0) for row in selected
            ),
            "repair_provider_latency_sec": sum(
                float(row.get("repair_provider_latency_sec") or 0.0) for row in selected
            ),
            "seed_provider_cost_usd": sum(
                float(row.get("seed_provider_cost_usd") or 0.0) for row in selected
            ),
            "repair_provider_cost_usd": sum(
                float(row.get("repair_provider_cost_usd") or 0.0) for row in selected
            ),
        }
    return {
        "scope": "diagnostic_decomposition_not_additional_canonical_estimands",
        "interpretation": (
            "Seed metrics use only independent Best-of-N roots. Repair rescue means the full "
            "contract failed after roots alone but succeeded during trusted full-history ATSolver continuation."
        ),
        "by_regime": by_regime,
    }


def _campaign_rows(
    campaign: FormalCampaignResult,
    *,
    block_by_provenance: dict[str, str],
    matrix_by_provenance: dict[str, str],
    restricted_work_horizon_sec: float | None = None,
) -> list[dict[str, Any]]:
    rows = []
    rq_by_arm = {summary.arm_id: summary.research_question for summary in campaign.summaries}
    design_by_arm = {summary.arm_id: summary for summary in campaign.summaries}
    provenance = sorted(
        {
            value
            for workload in campaign.private_workloads
            for value in workload.provenance_sha256s
        }
    )
    provenance_blocks = sorted({block_by_provenance[value] for value in provenance if value in block_by_provenance})
    matrix_groups = sorted({matrix_by_provenance[value] for value in provenance if value in matrix_by_provenance})
    block_id = "::".join(provenance_blocks) or "unmapped_provenance"
    matrix_group_id = "::".join(matrix_groups) or "unmapped_matrix"
    peak_memory_budgets = {
        workload.contract.peak_memory_bytes
        for workload in campaign.private_workloads
        if workload.contract.peak_memory_bytes is not None
    }
    peak_memory_budget = next(iter(peak_memory_budgets)) if len(peak_memory_budgets) == 1 else None
    contracts = [workload.contract for workload in campaign.private_workloads]
    contract = contracts[0] if len(contracts) == 1 else None
    matched_witness_available = _matched_verifier_accepted_witness(campaign)
    for arm_id, isolated_rows in campaign.arm_results.items():
        arm_design = design_by_arm.get(arm_id)
        for repetition, isolated in enumerate(isolated_rows):
            result = isolated.result
            run = result.run if result else None
            proposals = run.proposals if run else []
            executions = run.executions if run else []
            accepted = [item for item in executions if item.accepted]
            first_execution = min(executions, key=lambda item: item.execution_index, default=None)
            first_accept_proposal_index = min(
                (item.source_proposal_index for item in accepted), default=None
            )
            trusted_work_to_first_acceptance = _trusted_work_to_first_acceptance(
                run=run,
                executions=executions,
                first_accept_proposal_index=first_accept_proposal_index,
            )
            restricted_horizon = float(
                restricted_work_horizon_sec
                if restricted_work_horizon_sec is not None
                else contract.workload_deadline_sec
                if contract is not None and contract.workload_deadline_sec is not None
                else 180.0
            )
            selected_proposal_index = _selected_proposal_index(result, accepted)
            selected_executions = _selected_executions(result, executions)
            first_action_label, selected_action_label = _action_labels(result)
            selected_action_metadata = _selected_action_metadata(result)
            provider_attempt_traces = [
                dict(item.provider_trace)
                for item in (result.private_provider_attempts if result else [])
            ]
            image_token_values = [
                int(trace["image_input_tokens"])
                for trace in provider_attempt_traces
                if trace.get("image_input_tokens") is not None
            ]
            image_panel_ids = sorted(
                {
                    panel_id
                    for trace in provider_attempt_traces
                    for panel_id in str(trace.get("image_panel_ids") or "").split(",")
                    if panel_id
                }
            )
            worker_failure_details = _worker_failure_details(result, executions)
            convergence = _execution_convergence_summary(executions)
            rhs_compatibility_status = _rhs_compatibility_status(result)
            terminal_outcome = run.terminal_outcome if run else "worker_error"
            applicable = terminal_outcome != "not_applicable"
            correct_fail_closed = bool(
                rhs_compatibility_status == "inconsistent"
                and not accepted
                and terminal_outcome in {"stopped", "proposal_illegal"}
            )
            task_correct = bool(result and result.satisfied) or correct_fail_closed
            execution_recovery_triggered = bool(
                first_execution is not None
                and not first_execution.accepted
                and any(
                    item.source_proposal_index > first_execution.source_proposal_index
                    for item in executions
                )
            )
            execution_recovery_success = bool(
                first_execution is not None
                and not first_execution.accepted
                and any(
                    item.accepted
                    and item.source_proposal_index > first_execution.source_proposal_index
                    for item in executions
                )
            )
            contract_memory_observed = _contract_memory_observed_bytes(
                contract=contract,
                run=run,
                executions=executions,
            )
            provider_failures = sum(item.terminal_outcome == "provider_failed" for item in proposals)
            provider_calls = sum(item.provider_trace_present for item in proposals)
            retrieved_experience = [
                item
                for card in (result.public_cards if result else [])
                for item in card.retrieval_context.cards
                if isinstance(item, dict)
            ]
            contribution_retrieval_audit = dict(campaign.retrieval_audit or {})
            knowledge_selection = dict(
                contribution_retrieval_audit.get("knowledge") or {}
            )
            experience_selection = dict(
                contribution_retrieval_audit.get("experience") or {}
            )
            contribution_context_bytes = dict(
                contribution_retrieval_audit.get("canonical_context_bytes") or {}
            )
            run_record_available = run is not None
            infrastructure_failure = bool(isolated.worker_error) or not run_record_available
            physical_accounting_complete = run_record_available and not infrastructure_failure
            proposal_failure_counts = Counter(
                item.failure_category
                for item in proposals
                if item.failure_category is not None
            )
            execution_failure_counts = Counter(
                item.failure_category
                for item in executions
                if item.failure_category is not None
            )
            failure_event_counts = _failure_event_counts(
                proposals,
                executions,
                infrastructure_failure=infrastructure_failure,
            )
            failure_stage_counts = _failure_stage_counts(executions)
            seeded_search_metrics = _seeded_search_run_metrics(
                result=result,
                contract=contract,
                proposals=proposals,
                executions=executions,
            )
            rows.append(
                {
                    "campaign_id": campaign.campaign_id,
                    "provider_repetition_label": _provider_repetition_label(
                        campaign.campaign_id
                    ),
                    "protocol_sha256": campaign.protocol_sha256,
                    "projection_schema_sha256": (
                        run.projection_schema_sha256 if run else None
                    ),
                    "evidence_tier": campaign.evidence_tier,
                    "campaign_eligibility_status": campaign.eligibility_status,
                    "campaign_eligibility_reason": campaign.eligibility_reason or "",
                    "research_question": rq_by_arm.get(arm_id, _infer_rq(arm_id)),
                    "workload_id": (
                        run.workload_id
                        if run
                        else _workload_from_bound_campaign(campaign)
                    ),
                    "contract_id": contract.contract_id if contract else "mixed",
                    "regime": contract.regime if contract else "mixed",
                    "system_count": contract.system_count if contract else None,
                    "rhs_count": contract.rhs_count if contract else None,
                    "target_tolerance": contract.target_tolerance if contract else None,
                    "coverage_threshold": contract.coverage_threshold if contract else None,
                    "best_achieved_coverage": _result_coverage_value(
                        result,
                        executions,
                        "achieved_coverage",
                    ),
                    "coverage_denominator_weight": _result_coverage_value(
                        result,
                        executions,
                        "coverage_denominator_weight",
                    ),
                    "coverage_excluded_weight_max": _result_coverage_value(
                        result,
                        executions,
                        "coverage_excluded_weight",
                    ),
                    "per_action_timeout_sec": contract.per_action_timeout_sec if contract else None,
                    "workload_deadline_sec": contract.workload_deadline_sec if contract else None,
                    "provider_cost_budget_usd": contract.provider_cost_budget_usd if contract else None,
                    "contract_allow_direct": contract.allow_direct if contract else None,
                    "allow_direct": (
                        result.public_cards[0].allow_direct
                        if result is not None and result.public_cards
                        else contract.allow_direct
                        if contract
                        else None
                    ),
                    "provenance_block_id": block_id,
                    "matrix_group_id": matrix_group_id,
                    "arm_id": arm_id,
                    "declared_proposal_budget": (
                        arm_design.declared_proposal_budget if arm_design is not None else None
                    ),
                    "declared_trusted_execution_budget": (
                        arm_design.declared_trusted_execution_budget if arm_design is not None else None
                    ),
                    "comparison_budget_class": (
                        arm_design.comparison_budget_class if arm_design is not None else "unspecified"
                    ),
                    "repetition": repetition,
                    "applicable": applicable,
                    "not_applicable_reason": (
                        str(result.terminal_feedback.get("policy_violation") or "")
                        if result is not None and not applicable
                        else ""
                    ),
                    "satisfied": bool(result and result.satisfied),
                    "task_correct": task_correct,
                    "rhs_compatibility_status": rhs_compatibility_status,
                    "correct_fail_closed": correct_fail_closed,
                    "matched_verifier_accepted_witness": matched_witness_available,
                    "workload_failure_class": workload_failure_class(
                        satisfied=bool(result and result.satisfied),
                        applicable=applicable,
                        infrastructure_failure=infrastructure_failure,
                        certified_infeasible=(
                            rhs_compatibility_status == "inconsistent"
                        ),
                        matched_witness_available=matched_witness_available,
                    ),
                    "clean_provider_success": (
                        bool(result and result.satisfied and provider_failures == 0) if provider_calls else None
                    ),
                    "clean_provider_task_correct": (
                        bool(task_correct and provider_failures == 0) if provider_calls else None
                    ),
                    "terminal_outcome": terminal_outcome,
                    "terminal_failure_category": terminal_failure_category(
                        terminal_outcome,
                        infrastructure_failure=infrastructure_failure,
                    ),
                    "worker_error": isolated.worker_error or "",
                    "run_record_available": run_record_available,
                    "infrastructure_failure": infrastructure_failure,
                    "physical_accounting_complete": physical_accounting_complete,
                    "physical_accounting_status": (
                        "complete" if physical_accounting_complete else "worker_result_missing"
                    ),
                    "proposal_count": len(proposals),
                    "stop_proposal_count": sum(
                        item.terminal_outcome == "stop" for item in proposals
                    ),
                    "trusted_execution_count": len(executions),
                    "accepted_execution_count": len(accepted),
                    # Authorized executions the verifier refused. Derivable from
                    # the two counts above, but the metric registry declares it
                    # as its own primary estimand and the advisor's logging
                    # requirement lists rejected work separately from attempted
                    # work, so it is emitted rather than left to the reader.
                    "rejected_execution_count": len(executions) - len(accepted),
                    "provider_failure_count": provider_failures,
                    "provider_call_count": provider_calls,
                    "provider_names": ";".join(
                        sorted({str(item.provider_name) for item in proposals if item.provider_name})
                    ),
                    "provider_models": ";".join(
                        sorted({str(item.provider_model) for item in proposals if item.provider_model})
                    ),
                    "deterministic_anchor_count": sum(
                        item.proposal_origin == "deterministic_anchor" for item in proposals
                    ),
                    "deterministic_control_proposal_count": sum(
                        item.proposal_origin == "deterministic_control" for item in proposals
                    ),
                    "proposal_not_received_count": sum(
                        item.parse_status == "not_received" for item in proposals
                    ),
                    "malformed_proposal_count": sum(item.parse_status == "malformed" for item in proposals),
                    "illegal_proposal_count": sum(item.legality_status == "illegal" for item in proposals),
                    "duplicate_proposal_count": sum(item.duplicate for item in proposals),
                    "invalid_proposal_rate": (
                        sum(
                            item.parse_status != "valid"
                            or item.legality_status == "illegal"
                            or item.duplicate
                            or item.affordable is False
                            for item in proposals
                        )
                        / len(proposals)
                        if proposals
                        else 0.0
                    ),
                    "first_execution_accepted": bool(first_execution and first_execution.accepted),
                    "top1_success": bool(
                        first_accept_proposal_index is not None and first_accept_proposal_index <= 0
                    ),
                    "top3_success": bool(
                        first_accept_proposal_index is not None and first_accept_proposal_index <= 2
                    ),
                    "top4_success": bool(
                        first_accept_proposal_index is not None and first_accept_proposal_index <= 3
                    ),
                    "success_at_budget": bool(result and result.satisfied),
                    "execution_recovery_triggered": execution_recovery_triggered,
                    "execution_recovery_success": execution_recovery_success,
                    "selected_proposal_index": selected_proposal_index,
                    "selected_after_first_accept": bool(
                        selected_proposal_index is not None
                        and first_accept_proposal_index is not None
                        and selected_proposal_index > first_accept_proposal_index
                    ),
                    "selected_action_sequence_length": (
                        len(result.accepted_action_sha256s) if result else 0
                    ),
                    "lifecycle_event_count": len(result.lifecycle_events) if result else 0,
                    "setup_build_event_count": sum(
                        item.setup_operation == "build" for item in result.lifecycle_events
                    )
                    if result
                    else 0,
                    "setup_reuse_event_count": sum(
                        item.setup_operation == "reuse_same_matrix"
                        for item in result.lifecycle_events
                    )
                    if result
                    else 0,
                    "setup_rebuild_event_count": sum(
                        item.setup_operation == "rebuild" for item in result.lifecycle_events
                    )
                    if result
                    else 0,
                    "warm_start_event_count": sum(
                        item.initial_guess_used for item in result.lifecycle_events
                    )
                    if result
                    else 0,
                    "time_indexed_acceptance": json.dumps(
                        _time_indexed_acceptance(
                            result.lifecycle_events,
                            rhs_count=contract.rhs_count if contract else 1,
                            system_count=contract.system_count if contract else 1,
                            regime=contract.regime if contract else "S",
                        )
                    )
                    if result
                    else "[]",
                    "state_invalidation_count": _state_invalidation_count(
                        result.lifecycle_events,
                        rhs_count=contract.rhs_count if contract else 1,
                        regime=contract.regime if contract else "S",
                    )
                    if result
                    else 0,
                    "verified_warm_start_source_count": sum(
                        item.source_previous_member_verified for item in result.lifecycle_events
                    )
                    if result
                    else 0,
                    "first_action_label": first_action_label,
                    "selected_action_label": selected_action_label,
                    **selected_action_metadata,
                    "public_history_event_count": max(
                        (len(card.public_history) for card in result.public_cards), default=0
                    )
                    if result
                    else 0,
                    "retrieved_experience_count": max(
                        (len(card.retrieval_context.cards) for card in result.public_cards), default=0
                    )
                    if result
                    else 0,
                    "retrieval_condition": (
                        arm_id.removeprefix("rq4_")
                        if arm_id.startswith("rq4_")
                        else "not_applicable"
                    ),
                    "retrieval_mean_match_score": (
                        float(
                            np.mean(
                                [
                                    float(item["match_score"])
                                    for item in retrieved_experience
                                    if item.get("match_score") is not None
                                ]
                            )
                        )
                        if any(
                            item.get("match_score") is not None
                            for item in retrieved_experience
                        )
                        else None
                    ),
                    "retrieval_context_bytes": max(
                        (
                            canonical_context_bytes(card.retrieval_context.cards)
                            for card in result.public_cards
                        ),
                        default=0,
                    )
                    if result
                    else 0,
                    "retrieval_context_declared_bytes": contribution_context_bytes.get(
                        arm_id
                    ),
                    "retrieval_knowledge_mean_score": _mean_optional_numbers(
                        knowledge_selection.get("selected_scores")
                    ),
                    "retrieval_experience_mean_score": _mean_optional_numbers(
                        experience_selection.get("selected_match_scores")
                    ),
                    "retrieval_family_overlap_count": contribution_retrieval_audit.get(
                        "family_level_overlap_count"
                    ),
                    "retrieval_knowledge_static_exact_byte_match": (
                        contribution_retrieval_audit.get(
                            "knowledge_static_exact_byte_match"
                        )
                    ),
                    "input_tokens": sum(item.input_tokens for item in proposals),
                    "output_tokens": sum(item.output_tokens for item in proposals),
                    "provider_latency_sec": sum(item.provider_latency_sec for item in proposals),
                    "provider_cost_usd": sum(item.provider_cost_usd for item in proposals),
                    "provider_pricing_complete": bool(proposals) and all(item.provider_cost_known for item in proposals),
                    "image_input_tokens": (
                        sum(image_token_values) if image_token_values else None
                    ),
                    "image_token_accounting_complete": all(
                        int(trace.get("image_panel_count") or 0) == 0
                        or trace.get("image_input_tokens") is not None
                        for trace in provider_attempt_traces
                    ),
                    "image_panel_count": max(
                        (
                            int(trace.get("image_panel_count") or 0)
                            for trace in provider_attempt_traces
                        ),
                        default=0,
                    ),
                    "image_panel_ids": ";".join(image_panel_ids),
                    "render_time_sec": max(
                        (
                            float(trace.get("render_time_sec") or 0.0)
                            for trace in provider_attempt_traces
                        ),
                        default=0.0,
                    ),
                    **seeded_search_metrics,
                    "preprocess_time_sec": _sum_observed_execution_component(executions, "preprocess_time_sec"),
                    "setup_time_sec": _sum_observed_execution_component(executions, "setup_time_sec"),
                    "solve_time_sec": _sum_observed_execution_component(executions, "solve_time_sec"),
                    "verify_time_sec": _sum_observed_execution_component(executions, "verify_time_sec"),
                    "action_worker_wall_time_sec": sum(
                        float(item.action_worker_wall_time_sec or 0.0) for item in executions
                    ),
                    "action_worker_startup_time_sec": sum(
                        float(item.action_worker_startup_time_sec or 0.0) for item in executions
                    ),
                    "action_worker_numerical_time_sec": sum(
                        float(item.action_worker_numerical_time_sec or 0.0) for item in executions
                    ),
                    "native_action_crash_count": sum(
                        item.failure_label == "native_action_crash" for item in executions
                    ),
                    "action_worker_abnormal_exit_count": sum(
                        item.action_worker_exitcode not in {None, 0} for item in executions
                    ),
                    "action_worker_failure_details": ";".join(worker_failure_details),
                    "action_worker_timeout_count": sum(item.action_worker_timed_out for item in executions),
                    "iteration_count": sum(int(item.iteration_count or 0) for item in executions),
                    "selected_incumbent_iteration_count": (
                        sum(int(item.iteration_count or 0) for item in selected_executions)
                        if selected_executions
                        else None
                    ),
                    "matvec_count": sum(int(item.matvec_count or 0) for item in executions),
                    "preconditioner_apply_count": sum(
                        int(item.preconditioner_apply_count or 0) for item in executions
                    ),
                    "factor_nnz_max": max((int(item.factor_nnz or 0) for item in executions), default=0),
                    "fill_ratio_max": max((float(item.fill_ratio or 0.0) for item in executions), default=0.0),
                    "memory_estimate_bytes_max": max(
                        (int(item.memory_estimate_bytes or 0) for item in executions), default=0
                    ),
                    "incremental_peak_rss_bytes_max": max(
                        (int(item.incremental_peak_rss_bytes or 0) for item in executions), default=0
                    ),
                    **convergence,
                    "memory_contract_scope": contract.memory_contract_scope if contract else "mixed",
                    "time_contract_scope": contract.time_contract_scope if contract else "mixed",
                    "deployment_repetitions": contract.deployment_repetitions if contract else None,
                    "search_stopping_rule": contract.search_stopping_rule if contract else "mixed",
                    "trusted_execution_time_sec": (
                        run.physical_cost.trusted_execution_wall_time_sec if run else None
                    ),
                    "charged_search_numerical_cost_sec": (
                        result.cost_summary.charged_search_numerical_cost_sec
                        if result
                        else None
                    ),
                    "charged_search_deployment_time_sec": (
                        result.cost_summary.charged_search_deployment_time_sec
                        if result
                        else None
                    ),
                    "charged_search_verification_time_sec": (
                        result.cost_summary.charged_search_verification_time_sec
                        if result
                        else None
                    ),
                    "best_verified_execution_time_sec": (
                        result.cost_summary.online_selected_deployment_time_sec
                        if result
                        else None
                    ),
                    "selected_incumbent_verification_time_sec": (
                        result.cost_summary.online_selected_verification_time_sec
                        if result
                        else None
                    ),
                    "oracle_best_verified_execution_time_sec": min(
                        (
                            item.preprocess_time_sec
                            + item.setup_time_sec
                            + item.solve_time_sec
                            for item in accepted
                        ),
                        default=None,
                    ),
                    "deployment_timing_source": "in_search_selected_incumbent",
                    "time_to_first_verified_solution_sec": (
                        run.physical_cost.time_to_first_verified_solution_sec if run else None
                    ),
                    "trusted_work_to_first_acceptance_sec": (
                        trusted_work_to_first_acceptance
                    ),
                    "first_acceptance_observed": (
                        first_accept_proposal_index is not None
                    ),
                    "first_acceptance_cost_complete": (
                        trusted_work_to_first_acceptance is not None
                    ),
                    "restricted_trusted_work_to_first_acceptance_sec": (
                        min(trusted_work_to_first_acceptance, restricted_horizon)
                        if trusted_work_to_first_acceptance is not None
                        else restricted_horizon
                    ),
                    "restricted_trusted_work_horizon_sec": restricted_horizon,
                    "workload_wall_time_sec": run.physical_cost.workload_wall_time_sec if run else isolated.worker_audit.wall_time_sec,
                    "analysis_time_sec": run.physical_cost.analysis_time_sec if run else None,
                    "controller_overhead_sec": run.physical_cost.controller_overhead_sec if run else None,
                    "peak_rss_bytes": isolated.worker_audit.peak_rss_bytes,
                    "contract_memory_observed_bytes": contract_memory_observed,
                    "peak_rss_budget_bytes": peak_memory_budget,
                    "peak_rss_fraction_of_budget": (
                        contract_memory_observed / peak_memory_budget
                        if contract_memory_observed is not None and peak_memory_budget
                        else None
                    ),
                    "retained_rss_bytes": isolated.worker_audit.retained_rss_bytes,
                    "worst_true_relative_residual": max(
                        (
                            item.true_relative_residual
                            for item in selected_executions
                            if item.true_relative_residual is not None
                        ),
                        default=None,
                    ),
                    "worst_attempted_true_relative_residual": max(
                        (
                            item.true_relative_residual
                            for item in executions
                            if item.true_relative_residual is not None
                        ),
                        default=None,
                    ),
                    "failure_labels": ";".join(sorted({item.failure_label for item in executions if item.failure_label})),
                    "failure_stages": ";".join(sorted(failure_stage_counts)),
                    "proposal_failure_category_counts": json.dumps(
                        dict(sorted(proposal_failure_counts.items())), sort_keys=True
                    ),
                    "execution_failure_category_counts": json.dumps(
                        dict(sorted(execution_failure_counts.items())), sort_keys=True
                    ),
                    "failure_category_counts": json.dumps(
                        dict(sorted(failure_event_counts.items())), sort_keys=True
                    ),
                    "failure_stage_counts": json.dumps(
                        dict(sorted(failure_stage_counts.items())), sort_keys=True
                    ),
                    # The backend's own labels, counted rather than joined. The
                    # category axis says which stage failed; only the raw label
                    # distinguishes, say, a breakdown from a stagnation inside
                    # the same category.
                    "failure_label_counts": json.dumps(
                        dict(
                            sorted(
                                Counter(
                                    str(item.failure_label)
                                    for item in executions
                                    if item.failure_label
                                    and str(item.failure_label)
                                    not in {"none", "not_applicable"}
                                ).items()
                            )
                        ),
                        sort_keys=True,
                    ),
                    "first_accept_proposal_index": first_accept_proposal_index,
                    "unsuccessful_proposal_slots_before_first_acceptance": (
                        int(first_accept_proposal_index)
                        if first_accept_proposal_index is not None
                        else int(
                            arm_design.declared_proposal_budget
                            if arm_design is not None
                            else contract.proposal_budget
                            if contract is not None
                            else len(proposals)
                        )
                    ),
                    "first_acceptance_censored_at_proposal_budget": (
                        first_accept_proposal_index is None
                    ),
                }
            )
    return rows


def _matched_verifier_accepted_witness(campaign) -> bool:
    """Return whether any arm of this campaign satisfied the shared contract.

    A campaign carries exactly one private workload, and its arms differ only in
    their proposal/execution budgets, so every arm is matched on the same
    numerical problem, tolerance, coverage rule, and resource limits. One
    verifier-accepted result anywhere in that set therefore proves the contract
    is reachable inside the frozen action domain, which is what separates a
    policy search failure from an unproven-feasibility outcome.

    The lookup is deliberately scoped to a single campaign. Pooling witnesses
    across campaigns would compare against a different contract or a different
    evidence tier, and would let a development or diagnostic run silently
    upgrade a confirmatory failure label.
    """

    return any(
        isolated.result is not None and bool(isolated.result.satisfied)
        for isolated_rows in campaign.arm_results.values()
        for isolated in isolated_rows
    )


def _trusted_work_to_first_acceptance(
    *,
    run,
    executions,
    first_accept_proposal_index: int | None,
) -> float | None:
    """Return C_card plus admitted numerical work through first acceptance."""

    if run is None or first_accept_proposal_index is None:
        return None
    prefix = [
        execution
        for execution in executions
        if execution.source_proposal_index <= first_accept_proposal_index
    ]
    component_values = [
        getattr(execution, field)
        for execution in prefix
        for field in (
            "preprocess_time_sec",
            "setup_time_sec",
            "solve_time_sec",
            "verify_time_sec",
        )
    ]
    if any(value is None for value in component_values):
        return None
    return float(run.physical_cost.analysis_time_sec) + sum(
        float(value) for value in component_values
    )


def _provider_repetition_label(campaign_id: str) -> int | None:
    """Extract the prespecified independent-provider repetition from a campaign ID."""

    match = re.search(r":seed(-?\d+)$", campaign_id)
    return int(match.group(1)) if match is not None else None


def _execution_convergence_summary(executions) -> dict[str, Any]:
    histories = [
        [float(value) for value in history if math.isfinite(float(value)) and value >= 0.0]
        for execution in executions
        for history in execution.member_residual_histories
        if history
    ]
    if not histories:
        return {
            "residual_history_count": 0,
            "residual_history_point_count": 0,
            "initial_true_residual_max": None,
            "residual_history_final_max": None,
            "residual_reduction_factor_min": None,
            "convergence_pattern_counts": "",
        }
    tiny = np.finfo(float).tiny
    reductions = [history[0] / max(history[-1], tiny) for history in histories if history[0] > 0.0]
    patterns = Counter(_history_pattern(history) for history in histories)
    return {
        "residual_history_count": len(histories),
        "residual_history_point_count": sum(len(history) for history in histories),
        "initial_true_residual_max": max(history[0] for history in histories),
        "residual_history_final_max": max(history[-1] for history in histories),
        "residual_reduction_factor_min": min(reductions) if reductions else None,
        "convergence_pattern_counts": ";".join(
            f"{label}:{count}" for label, count in sorted(patterns.items())
        ),
    }


def _history_pattern(history: list[float]) -> str:
    if len(history) < 2:
        return "insufficient_history"
    tiny = np.finfo(float).tiny
    tail = history[max(0, len(history) // 2) :]
    slope = (
        math.log10(max(tail[-1], tiny)) - math.log10(max(tail[0], tiny))
    ) / max(1, len(tail) - 1)
    monotone_fraction = sum(right <= left for left, right in pairwise(history)) / (
        len(history) - 1
    )
    if slope >= -1e-3:
        return "stagnating"
    if monotone_fraction < 0.6:
        return "erratic"
    if slope > -0.05:
        return "slow_progress"
    return "progressing"


def _rhs_compatibility_status(result) -> str:
    if result is None or not result.public_cards:
        return "unknown"
    if any(
        "structural_rhs_inconsistent"
        in (card.action_capabilities.get("pre_execution_blockers") or [])
        for card in result.public_cards
    ):
        return "inconsistent"
    statuses = {card.rhs_compatibility_status for card in result.public_cards}
    if statuses == {"inconsistent"}:
        return "inconsistent"
    if "inconsistent" in statuses:
        return "mixed"
    if statuses == {"compatible"}:
        return "compatible"
    return "unknown"


def _selected_proposal_index(result, accepted) -> int | None:
    if result is None or not result.accepted_action_sha256:
        return None
    return min(
        (
            item.source_proposal_index
            for item in accepted
            if item.action_sha256 == result.accepted_action_sha256
        ),
        default=None,
    )


def _selected_executions(result, executions) -> list[Any]:
    """Resolve only the execution(s) committed by the online controller."""

    if result is None:
        return []
    selected_hashes = list(result.accepted_action_sha256s or [])
    if not selected_hashes and result.accepted_action_sha256:
        selected_hashes = [result.accepted_action_sha256]
    selected = []
    cursor = 0
    for action_hash in selected_hashes:
        match_index = next(
            (
                index
                for index in range(cursor, len(executions))
                if executions[index].accepted
                and executions[index].action_sha256 == action_hash
            ),
            None,
        )
        if match_index is None:
            return []
        selected.append(executions[match_index])
        cursor = match_index + 1
    return selected


def _action_labels(result) -> tuple[str | None, str | None]:
    if result is None:
        return None, None
    proposals = sorted(result.private_proposals, key=lambda item: item.proposal_index)
    action_records = [item for item in proposals if item.proposal.kind == "action"]
    first = _action_label(action_records[0].proposal) if action_records else None
    selected = next(
        (
            _action_label(item.proposal)
            for item in action_records
            if item.proposal_sha256 == result.accepted_action_sha256
        ),
        None,
    )
    return first, selected


def _selected_action_metadata(result) -> dict[str, Any]:
    """Expose typed selected-policy fields needed by resource adaptation tables."""

    empty = {
        "selected_execution_platform": None,
        "selected_backend": None,
        "selected_solver": None,
        "selected_preconditioner": None,
        "selected_setup_class": None,
        "selected_ilu_fill_level": None,
    }
    if result is None or not result.accepted_action_sha256:
        return empty
    proposal = next(
        (
            item.proposal
            for item in result.private_proposals
            if item.proposal_sha256 == result.accepted_action_sha256
        ),
        None,
    )
    if proposal is None or proposal.action is None:
        return empty
    action = proposal.action
    lifecycle = proposal.lifecycle
    if isinstance(action, NativeSolverConfigurationAction):
        solver = native_solver_name(action)
        preconditioner = native_preconditioner_name(action)
        fill_level = None
        if action.backend == "hypre_native_session" and preconditioner == "ilu":
            preconditioner_config = dict(
                action.configuration.get("preconditioner") or {}
            )
            ilu = dict(preconditioner_config.get("ilu") or {})
            if ilu.get("fill_level") is not None:
                fill_level = int(ilu["fill_level"])
        return {
            "selected_execution_platform": action.execution_platform,
            "selected_backend": action.backend,
            "selected_solver": solver,
            "selected_preconditioner": preconditioner,
            "selected_setup_class": (
                "direct" if action.backend == "superlu_serial_session" else preconditioner
            ),
            "selected_ilu_fill_level": fill_level,
        }
    solver = getattr(action, "solver", None)
    preconditioner = getattr(action, "preconditioner", None)
    return {
        "selected_execution_platform": getattr(action, "execution_platform", None),
        "selected_backend": getattr(action, "backend", None),
        "selected_solver": str(solver) if solver is not None else None,
        "selected_preconditioner": (
            str(preconditioner) if preconditioner is not None else None
        ),
        "selected_setup_class": (
            str(preconditioner)
            if preconditioner is not None
            else str(getattr(lifecycle, "setup_operation", "unspecified"))
        ),
        "selected_ilu_fill_level": None,
    }


def _action_label(proposal) -> str | None:
    action = proposal.action
    if action is None:
        return None
    lifecycle = proposal.lifecycle
    setup = lifecycle.setup_operation if lifecycle is not None else "unspecified"
    from agentic_solver.formal_protocol.action_identity import action_display_name

    return action_display_name(action, setup_operation=setup)


def _worker_failure_details(result, executions) -> list[str]:
    """Bind every worker failure to its execution, action/backend, and native status."""

    if result is None:
        return []
    proposal_by_index = {
        item.proposal_index: item.proposal for item in result.private_proposals
    }
    details = []
    for execution in executions:
        if (
            not execution.failure_label
            and execution.action_worker_exitcode in {None, 0}
            and not execution.action_worker_error_type
            and not execution.action_worker_timed_out
        ):
            continue
        proposal = proposal_by_index.get(execution.source_proposal_index)
        action_label = _action_label(proposal) if proposal is not None else "unknown_action"
        details.append(
            "|".join(
                (
                    f"execution={execution.execution_index}",
                    f"action={action_label}",
                    f"failure={execution.failure_label or 'none'}",
                    f"exitcode={execution.action_worker_exitcode}",
                    f"error_type={execution.action_worker_error_type or 'none'}",
                    f"timed_out={str(bool(execution.action_worker_timed_out)).lower()}",
                )
            )
        )
    return details


def _contract_memory_observed_bytes(*, contract, run, executions) -> int | None:
    """Select only the measurement declared by the workload memory contract."""

    if contract is None:
        return None
    if contract.memory_contract_scope == "process_peak_rss":
        return run.physical_cost.peak_rss_bytes if run is not None else None
    field = (
        "incremental_peak_rss_bytes"
        if contract.memory_contract_scope == "incremental_numerical_rss"
        else "memory_estimate_bytes"
    )
    values = [getattr(item, field) for item in executions]
    if not values or any(value is None for value in values):
        return None
    return max(int(value) for value in values)


def _state_invalidation_count(
    lifecycle_events: list[Any], *, rhs_count: int, regime: str
) -> int:
    """Count Q matrix transitions that invalidate prior same-matrix setup state."""

    if regime != "Q" or rhs_count < 1:
        return 0
    previous_by_rhs: dict[int, str] = {}
    invalidations = 0
    committed = [event for event in lifecycle_events if event.committed_to_sequence]
    for event in sorted(committed, key=lambda item: item.member_index):
        rhs_index = int(event.member_index) % rhs_count
        previous = previous_by_rhs.get(rhs_index)
        current = str(event.matrix_fingerprint_sha256)
        if previous is not None and previous != current:
            invalidations += 1
        previous_by_rhs[rhs_index] = current
    return invalidations


def _time_indexed_acceptance(
    lifecycle_events: list[Any], *, rhs_count: int, system_count: int, regime: str
) -> list[bool]:
    """Return committed Q acceptance by system index, excluding failed trials."""

    if regime != "Q" or rhs_count < 1 or system_count < 1:
        return [bool(event.accepted) for event in lifecycle_events]
    committed_members = {
        int(event.member_index)
        for event in lifecycle_events
        if event.committed_to_sequence and event.accepted
    }
    return [
        all(system * rhs_count + rhs in committed_members for rhs in range(rhs_count))
        for system in range(system_count)
    ]


def _paired_comparisons(
    rows: list[dict[str, Any]],
    *,
    failure_penalty_sec: float,
    bootstrap_samples: int,
    seed: int,
    allow_unmatched_primary_diagnostics: bool = False,
) -> list[dict[str, Any]]:
    estimands = {
        "coverage_at_budget": {
            "field": "satisfied",
            "failure_penalty": 0.0,
            "higher_is_better": True,
            "requires_success": False,
            "pairing_scope": "all_applicable_workloads",
        },
        "restricted_mean_trusted_work_to_first_acceptance_sec": {
            "field": "restricted_trusted_work_to_first_acceptance_sec",
            "failure_penalty": failure_penalty_sec,
            "higher_is_better": False,
            "requires_success": False,
            "pairing_scope": "all_applicable_workloads_right_censored",
        },
        "selected_policy_deployment_time_sec": {
            "field": "best_verified_execution_time_sec",
            "failure_penalty": 0.0,
            "higher_is_better": False,
            "requires_success": True,
            "pairing_scope": "jointly_satisfying_workloads",
        },
        "trusted_search_execution_time_sec": {
            "field": "trusted_execution_time_sec",
            "failure_penalty": 0.0,
            "higher_is_better": False,
            "requires_success": True,
            "pairing_scope": "jointly_satisfying_workloads",
        },
        "charged_search_numerical_lifecycle_sec": {
            "field": "charged_search_numerical_cost_sec",
            "failure_penalty": 0.0,
            "higher_is_better": False,
            "requires_success": True,
            "pairing_scope": "jointly_satisfying_workloads",
        },
        "end_to_end_time_to_verified_solution_sec": {
            "field": "time_to_first_verified_solution_sec",
            "failure_penalty": 0.0,
            "higher_is_better": False,
            "requires_success": True,
            "pairing_scope": "jointly_satisfying_workloads",
        },
        "full_online_search_wall_time_sec": {
            "field": "workload_wall_time_sec",
            "failure_penalty": 0.0,
            "higher_is_better": False,
            "requires_success": True,
            "pairing_scope": "jointly_satisfying_workloads",
        },
        "amortized_total_time_per_deployment_sec": {
            "field": "amortized_total_time_per_deployment_sec",
            "failure_penalty": 0.0,
            "higher_is_better": False,
            "requires_success": True,
            "pairing_scope": "jointly_satisfying_workloads",
        },
        "peak_rss_fraction_of_budget": {
            "field": "peak_rss_fraction_of_budget",
            "failure_penalty": 1.0,
            "higher_is_better": False,
            "requires_success": False,
            "pairing_scope": "all_applicable_workloads",
        },
        "unsuccessful_proposal_slots_before_first_acceptance": {
            "field": "unsuccessful_proposal_slots_before_first_acceptance",
            "failure_penalty": 0.0,
            "higher_is_better": False,
            "requires_success": False,
            "pairing_scope": "all_applicable_workloads_right_censored_at_budget",
        },
    }
    by_rq: dict[str, dict[str, dict[str, dict[str, float | None]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(dict))
    )
    cluster_by_rq_unit: dict[str, dict[str, str]] = defaultdict(dict)
    workload_by_rq_unit: dict[str, dict[str, str]] = defaultdict(dict)
    provenance_by_rq_workload: dict[str, dict[str, str]] = defaultdict(dict)
    success_by_rq_arm_unit: dict[str, dict[str, dict[str, bool]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    budgets_by_rq_arm_unit: dict[
        str, dict[str, dict[str, tuple[int | None, int | None]]]
    ] = defaultdict(lambda: defaultdict(dict))
    not_applicable_by_rq_arm: dict[str, dict[str, set[str]]] = defaultdict(
        lambda: defaultdict(set)
    )
    for row in rows:
        if row["research_question"] == "RQ2_F2" and row["arm_id"] == "fixed_parent":
            # The parent is a shared audited intervention anchor, not a fifth
            # child-feedback treatment arm.
            continue
        # A campaign is one prespecified workload x repetition block containing
        # all matched arms. Including it prevents independent provider
        # replicates/control seeds from overwriting one another while preserving
        # within-repetition pairing.
        unit = f"{row['campaign_id']}::{row['workload_id']}::rep{row['repetition']}"
        rq = str(row["research_question"])
        arm = str(row["arm_id"])
        if not bool(row.get("applicable", True)):
            not_applicable_by_rq_arm[rq][arm].add(unit)
            continue
        declared_budget = (
            int(row["declared_proposal_budget"]) if row.get("declared_proposal_budget") is not None else None,
            int(row["declared_trusted_execution_budget"])
            if row.get("declared_trusted_execution_budget") is not None
            else None,
        )
        previous_budget = budgets_by_rq_arm_unit[rq][arm].get(unit)
        if previous_budget is not None and previous_budget != declared_budget:
            raise ValueError(
                f"inconsistent declared budgets for {rq}/{arm}/{unit}: "
                f"{previous_budget} vs {declared_budget}"
            )
        budgets_by_rq_arm_unit[rq][arm][unit] = declared_budget
        for estimand, spec in estimands.items():
            value = row.get(str(spec["field"]))
            if spec["requires_success"] and not bool(row["satisfied"]):
                value = None
            elif estimand == "coverage_at_budget":
                value = float(bool(value))
            by_rq[rq][estimand][arm][unit] = float(value) if value is not None else None
        cluster_by_rq_unit[rq][unit] = str(row["provenance_block_id"])
        workload = str(row["workload_id"])
        workload_by_rq_unit[rq][unit] = workload
        provenance_by_rq_workload[rq][workload] = str(row["provenance_block_id"])
        success_by_rq_arm_unit[rq][arm][unit] = bool(row["satisfied"])
    comparisons = []
    for rq, by_estimand in sorted(by_rq.items()):
        raw_pvalues: dict[str, float] = {}
        rq_rows = []
        for estimand, arms in sorted(by_estimand.items()):
            if not any(value is not None for values in arms.values() for value in values.values()):
                continue
            reference = _reference_arm(rq, set(arms))
            if reference is None:
                continue
            spec = estimands[estimand]
            for arm_a, arm_b, contrast_role in _contrast_pairs(rq, set(arms), reference):
                excluded_units = (
                    not_applicable_by_rq_arm[rq].get(arm_a, set())
                    | not_applicable_by_rq_arm[rq].get(arm_b, set())
                )
                values_a = {
                    unit: value for unit, value in arms[arm_a].items() if unit not in excluded_units
                }
                values_b = {
                    unit: value for unit, value in arms[arm_b].items() if unit not in excluded_units
                }
                if spec["pairing_scope"] == "jointly_satisfying_workloads":
                    jointly_satisfying = {
                        unit
                        for unit in set(values_a) | set(values_b)
                        if success_by_rq_arm_unit[rq][arm_a].get(unit, False)
                        and success_by_rq_arm_unit[rq][arm_b].get(unit, False)
                    }
                    values_a = {
                        unit: value
                        for unit, value in values_a.items()
                        if unit in jointly_satisfying and value is not None
                    }
                    values_b = {
                        unit: value
                        for unit, value in values_b.items()
                        if unit in jointly_satisfying and value is not None
                    }
                if not (set(values_a) | set(values_b)):
                    continue
                comparison_units = set(values_a) | set(values_b)
                arm_a_budgets = {
                    unit: budgets_by_rq_arm_unit[rq].get(arm_a, {}).get(
                        unit, (None, None)
                    )
                    for unit in comparison_units
                }
                arm_b_budgets = {
                    unit: budgets_by_rq_arm_unit[rq].get(arm_b, {}).get(
                        unit, (None, None)
                    )
                    for unit in comparison_units
                }
                budget_matched = all(
                    arm_a_budgets[unit] == arm_b_budgets[unit]
                    and None not in arm_a_budgets[unit]
                    for unit in comparison_units
                )
                if contrast_role == "prespecified_primary" and not budget_matched:
                    if not allow_unmatched_primary_diagnostics:
                        raise ValueError(
                            "prespecified primary contrast is not budget matched: "
                            f"{rq}/{arm_a}/{arm_b}"
                        )
                    contrast_role = "resource_curve_reference"
                elif not budget_matched:
                    contrast_role = "resource_curve_reference"
                if contrast_role == "reference_baseline":
                    contrast_role = (
                        "budget_matched_reference"
                        if budget_matched
                        else "resource_curve_reference"
                    )

                unique_budgets_a = sorted(set(arm_a_budgets.values()))
                unique_budgets_b = sorted(set(arm_b_budgets.values()))
                budget_a = unique_budgets_a[0] if len(unique_budgets_a) == 1 else (None, None)
                budget_b = unique_budgets_b[0] if len(unique_budgets_b) == 1 else (None, None)
                result = paired_comparison(
                    arm_a=arm_a,
                    arm_b=arm_b,
                    values_a=values_a,
                    values_b=values_b,
                    failure_penalty=float(spec["failure_penalty"]),
                    bootstrap_samples=bootstrap_samples,
                    seed=seed,
                    cluster_by_unit=cluster_by_rq_unit[rq],
                    workload_by_unit=workload_by_rq_unit[rq],
                    provenance_by_workload=provenance_by_rq_workload[rq],
                    missing_policy=(
                        "drop_pair"
                        if spec["pairing_scope"] == "jointly_satisfying_workloads"
                        else "penalize"
                    ),
                )
                payload = {
                    "research_question": rq,
                    "estimand": estimand,
                    "higher_is_better": bool(spec["higher_is_better"]),
                    "failure_penalty": (
                        None
                        if spec["pairing_scope"] == "jointly_satisfying_workloads"
                        else float(spec["failure_penalty"])
                    ),
                    "pairing_scope": spec["pairing_scope"],
                    "contrast_role": contrast_role,
                    "budget_matched": budget_matched,
                    "arm_a_declared_proposal_budget": budget_a[0],
                    "arm_a_declared_trusted_execution_budget": budget_a[1],
                    "arm_b_declared_proposal_budget": budget_b[0],
                    "arm_b_declared_trusted_execution_budget": budget_b[1],
                    "arm_a_declared_budget_values": [list(item) for item in unique_budgets_a],
                    "arm_b_declared_budget_values": [list(item) for item in unique_budgets_b],
                    "budget_match_scope": "matched_unit",
                    "not_applicable_pair_excluded_count": len(excluded_units),
                    "delta_interpretation": (
                        "positive_favors_arm_b"
                        if bool(spec["higher_is_better"])
                        else "negative_favors_arm_b"
                    ),
                    **result.__dict__,
                }
                if estimand == "coverage_at_budget":
                    payload["effect_measure"] = "paired_risk_difference"
                    payload["risk_difference_b_minus_a"] = result.mean_delta_b_minus_a
                elif estimand == "restricted_mean_trusted_work_to_first_acceptance_sec":
                    payload["effect_measure"] = "restricted_mean_difference"
                    payload["right_censoring_horizon_sec"] = failure_penalty_sec
                else:
                    payload["effect_measure"] = "paired_mean_difference"
                key = f"{rq}:{estimand}:{arm_a}:{arm_b}"
                if contrast_role == "prespecified_secondary":
                    raw_pvalues[key] = result.sign_test_pvalue
                payload["comparison_id"] = key
                rq_rows.append(payload)
        adjusted = holm_adjust(raw_pvalues)
        for payload in rq_rows:
            payload["holm_adjusted_sign_pvalue"] = adjusted.get(payload["comparison_id"])
            payload["multiplicity_family"] = (
                f"{rq}:secondary_contrasts"
                if payload["contrast_role"] == "prespecified_secondary"
                else "not_in_secondary_multiplicity_family"
            )
            comparisons.append(payload)
    return comparisons


def _rq2_primary_estimands(
    comparisons: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Name the RQ2 causal endpoint without substituting residual improvement."""

    rows = []
    for comparison in comparisons:
        if (
            comparison.get("research_question") != "RQ2_F2"
            or comparison.get("estimand") != "coverage_at_budget"
            or comparison.get("contrast_role") != "prespecified_primary"
        ):
            continue
        rows.append(
            {
                **comparison,
                "primary_endpoint": "child_trusted_acceptance",
                "effect_measure": "paired_risk_difference",
                "risk_difference_b_minus_a": comparison[
                    "mean_delta_b_minus_a"
                ],
                "endpoint_semantics": (
                    "one only when the child action satisfies the full frozen "
                    "contract under the trusted verifier"
                ),
                "residual_reduction_is_primary": False,
            }
        )
    return rows


def _reference_arm(rq: str, arms: set[str]) -> str | None:
    if rq == "RQ1" and {"channel_C", "channel_D", "channel_E", "channel_G"} <= arms:
        return "channel_C"
    if rq == "RQ1" and {"fixed_expert", "single_call", "full"} <= arms:
        return "fixed_expert"
    if rq == "RQ1" and {"no_rag", "knowledge", "knowledge_experience", "static_text"} <= arms:
        return "no_rag"
    preferences = {
        "RQ1": [
            "one_shot",
            "fixed_gmres_no_pc",
            "package_default",
            "scipy_sparse_direct_default",
        ],
        "RQ2_F2": ["f2_none"],
        "RQ3_M": [
            "frozen_expert_break_even",
            "package_default",
            "rebuild_every_rhs",
        ],
        "RQ3_Q": ["cold_static"],
        "RQ4": ["rq4_off"],
    }.get(rq, [])
    return next((item for item in preferences if item in arms), None)


def _contrast_pairs(rq: str, arms: set[str], reference: str) -> list[tuple[str, str, str]]:
    if rq == "RQ1" and {"channel_C", "channel_D", "channel_E", "channel_G"} <= arms:
        return [
            ("channel_C", "channel_G", "prespecified_primary"),
            ("channel_C", "channel_D", "prespecified_secondary"),
            ("channel_C", "channel_E", "prespecified_secondary"),
            ("channel_D", "channel_G", "prespecified_secondary"),
            ("channel_E", "channel_G", "prespecified_secondary"),
        ]
    if rq == "RQ1" and {"fixed_expert", "single_call", "full"} <= arms:
        return [
            ("fixed_expert", "full", "prespecified_primary"),
            ("fixed_expert", "single_call", "prespecified_secondary"),
            ("single_call", "full", "prespecified_secondary"),
        ]
    if rq == "RQ1" and {"no_rag", "knowledge", "knowledge_experience", "static_text"} <= arms:
        pairs = [
            ("no_rag", "knowledge", "prespecified_primary"),
            ("static_text", "knowledge", "prespecified_primary"),
            ("knowledge", "knowledge_experience", "prespecified_secondary"),
            ("no_rag", "static_text", "prespecified_secondary"),
        ]
        if "knowledge_static_experience_control" in arms:
            pairs.extend(
                [
                    (
                        "knowledge_static_experience_control",
                        "knowledge_experience",
                        "prespecified_secondary",
                    ),
                    (
                        "knowledge",
                        "knowledge_static_experience_control",
                        "prespecified_secondary",
                    ),
                ]
            )
        return pairs
    pairs: dict[tuple[str, str], str] = {
        (reference, arm): "reference_baseline"
        for arm in sorted(arms)
        if arm != reference
    }
    fixed_reference = next(
        (
            item
            for item in (
                "fixed_gmres_no_pc",
                "package_default",
                "scipy_sparse_direct_default",
            )
            if item in arms
        ),
        None,
    )
    if rq == "RQ1" and fixed_reference is not None:
        for method_arm in {
            "independent_best_of_n",
            "state_only_sequential",
            "scalar_sequential",
            "structured_free_parent",
            "best_of_n_seeded_atsolver",
            "anchored_independent_best_of_n",
            "anchored_state_only_sequential",
            "anchored_structured",
        } & arms:
            pairs[(fixed_reference, method_arm)] = "reference_baseline"
    primary = {
        "RQ1": [
            ("independent_best_of_n", "structured_free_parent"),
        ],
        "RQ2_F2": [
            ("f2_scalar", "f2_structured"),
        ],
        "RQ3_M": [
            ("frozen_expert_break_even", "atsolver"),
        ],
        # C5-Q freezes this lifecycle contrast before any formal outcomes are
        # observed.  Older Q panels do not contain both arms, so their legacy
        # secondary-only interpretation is preserved.
        "RQ3_Q": [
            ("carryover_prespecified_rebuild", "joint_structured"),
        ],
    }.get(rq, [])
    for arm_a, arm_b in primary:
        if arm_a in arms and arm_b in arms:
            pairs[(arm_a, arm_b)] = "prespecified_primary"
    secondary = {
        "RQ1": [
            ("independent_best_of_n", "state_only_sequential"),
            ("independent_best_of_n", "scalar_sequential"),
            ("state_only_sequential", "scalar_sequential"),
            ("state_only_sequential", "structured_free_parent"),
            ("scalar_sequential", "structured_free_parent"),
            ("independent_best_of_n", "best_of_n_seeded_atsolver"),
            ("structured_free_parent", "best_of_n_seeded_atsolver"),
            ("anchored_independent_best_of_n", "anchored_state_only_sequential"),
            ("anchored_independent_best_of_n", "anchored_structured"),
            ("anchored_state_only_sequential", "anchored_structured"),
        ],
        "RQ3_M": [
            ("package_default", "frozen_expert_break_even"),
            ("frozen_expert_break_even", "supervised_ranker"),
            ("frozen_expert_break_even", "model_based_search"),
            ("frozen_expert_break_even", "one_shot_lifecycle_aware"),
            ("model_based_search", "atsolver"),
            ("library_default_reuse", "validated_setup_reuse"),
            ("validated_setup_reuse", "lifecycle_aware"),
            ("joint_independent_best_of_n", "joint_structured"),
            ("joint_independent_best_of_n", "joint_seeded_atsolver"),
            ("joint_structured", "joint_seeded_atsolver"),
        ],
        "RQ2_F2": [
            ("f2_none", "f2_structured"),
            ("f2_placebo_structured", "f2_structured"),
        ],
        "RQ3_Q": [
            ("warm_start", "carryover_prespecified_rebuild"),
            ("policy_carryover", "carryover_prespecified_rebuild"),
            ("joint_independent_best_of_n", "joint_structured"),
            ("joint_independent_best_of_n", "joint_seeded_atsolver"),
            ("joint_structured", "joint_seeded_atsolver"),
        ],
        "RQ4": [("rq4_off", "rq4_compatible")],
    }.get(rq, [])
    for arm_a, arm_b in secondary:
        if (
            arm_a in arms
            and arm_b in arms
            and pairs.get((arm_a, arm_b)) != "prespecified_primary"
        ):
            pairs[(arm_a, arm_b)] = "prespecified_secondary"
    return [(arm_a, arm_b, role) for (arm_a, arm_b), role in sorted(pairs.items())]


def _summary(rows: list[dict[str, Any]], *, comparisons: list[dict[str, Any]], failure_penalty_sec: float) -> dict:
    by_arm: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_arm[str(row["arm_id"])].append(row)
    arm_summary = {}
    for arm, all_arm_rows in sorted(by_arm.items()):
        arm_rows = [row for row in all_arm_rows if bool(row.get("applicable", True))]

        def observed(
            field: str,
            *,
            satisfying_only: bool,
            rows: list[dict[str, Any]] = arm_rows,
        ) -> list[float]:
            return [
                float(row[field])
                for row in rows
                if row.get(field) is not None
                and (not satisfying_only or bool(row["satisfied"]))
            ]

        deployment_costs = observed(
            "best_verified_execution_time_sec", satisfying_only=True
        )
        trusted_search_costs = observed(
            "trusted_execution_time_sec", satisfying_only=False
        )
        end_to_end_costs = observed(
            "time_to_first_verified_solution_sec", satisfying_only=True
        )
        restricted_first_acceptance = observed(
            "restricted_trusted_work_to_first_acceptance_sec",
            satisfying_only=False,
        )
        full_search_lifecycle_costs = [float(row["workload_wall_time_sec"]) for row in arm_rows]
        amortized_total_costs = observed(
            "amortized_total_time_per_deployment_sec", satisfying_only=True
        )
        arm_summary[arm] = {
            "run_count": len(all_arm_rows),
            "applicable_run_count": len(arm_rows),
            "not_applicable_run_count": len(all_arm_rows) - len(arm_rows),
            "success_count": sum(bool(row["satisfied"]) for row in arm_rows),
            "success_rate": (
                sum(bool(row["satisfied"]) for row in arm_rows) / len(arm_rows)
                if arm_rows
                else None
            ),
            "clean_provider_success_count": sum(row["clean_provider_success"] is True for row in arm_rows),
            "non_provider_run_count": sum(row["clean_provider_success"] is None for row in arm_rows),
            "provider_failure_count": sum(int(row["provider_failure_count"]) for row in arm_rows),
            "median_selected_deployment_time_sec_among_satisfying": (
                float(np.median(deployment_costs)) if deployment_costs else None
            ),
            "median_trusted_search_execution_time_sec": (
                float(np.median(trusted_search_costs)) if trusted_search_costs else None
            ),
            "median_end_to_end_time_to_verified_solution_sec_among_satisfying": (
                float(np.median(end_to_end_costs)) if end_to_end_costs else None
            ),
            "restricted_mean_trusted_work_to_first_acceptance_sec": (
                float(np.mean(restricted_first_acceptance))
                if restricted_first_acceptance
                else None
            ),
            "median_full_search_lifecycle_wall_time_sec": (
                float(np.median(full_search_lifecycle_costs))
                if full_search_lifecycle_costs
                else None
            ),
            "median_amortized_total_time_per_deployment_sec_among_satisfying": (
                float(np.median(amortized_total_costs)) if amortized_total_costs else None
            ),
            "cost_effect_conditioning": (
                "positive selected-deployment and amortized costs are compared only among "
                "jointly satisfying matched workloads; satisfaction is reported unconditionally"
            ),
            "total_tokens": sum(int(row["input_tokens"]) + int(row["output_tokens"]) for row in arm_rows),
            "total_provider_latency_sec": sum(float(row["provider_latency_sec"]) for row in arm_rows),
            "total_provider_cost_usd_known_component": sum(float(row["provider_cost_usd"]) for row in arm_rows),
            "all_provider_prices_known": all(bool(row["provider_pricing_complete"]) for row in arm_rows),
            "peak_rss_bytes_max": max((int(row["peak_rss_bytes"] or 0) for row in arm_rows), default=0),
            "median_peak_rss_fraction_of_budget": float(
                np.median(
                    [
                        float(row["peak_rss_fraction_of_budget"])
                        for row in arm_rows
                        if row["peak_rss_fraction_of_budget"] is not None
                    ]
                )
            )
            if any(row["peak_rss_fraction_of_budget"] is not None for row in arm_rows)
            else None,
        }
    f2_parent_rows = [
        row
        for row in rows
        if row["research_question"] == "RQ2_F2" and row["arm_id"] == "fixed_parent"
    ]
    f2_eligible = sum(row["campaign_eligibility_status"] == "eligible" for row in f2_parent_rows)
    return {
        "run_count": len(rows),
        "applicable_run_count": sum(bool(row.get("applicable", True)) for row in rows),
        "not_applicable_run_count": sum(
            not bool(row.get("applicable", True)) for row in rows
        ),
        "run_record_available_count": sum(bool(row["run_record_available"]) for row in rows),
        "infrastructure_failure_count": sum(bool(row["infrastructure_failure"]) for row in rows),
        "physical_accounting_incomplete_count": sum(
            not bool(row["physical_accounting_complete"]) for row in rows
        ),
        "physical_accounting_missingness_semantics": (
            "Worker timeout/crash remains an intent-to-treat failure; unavailable in-worker cost fields are null, "
            "never interpreted as measured zero cost."
        ),
        "workload_count": len({row["workload_id"] for row in rows}),
        "unique_matrix_group_count": len({row["matrix_group_id"] for row in rows}),
        "provenance_block_count": len({row["provenance_block_id"] for row in rows}),
        "restricted_first_acceptance_horizon_sec": failure_penalty_sec,
        "deployment_timing_source_counts": dict(
            sorted(Counter(str(row["deployment_timing_source"]) for row in rows).items())
        ),
        "arm_summary": arm_summary,
        "f2_parent_eligibility": {
            "prespecified_parent_count": len(f2_parent_rows),
            "parent_failure_eligible_count": f2_eligible,
            "parent_success_ineligible_count": sum(
                row["campaign_eligibility_status"] == "ineligible" for row in f2_parent_rows
            ),
            "parent_failure_rate": f2_eligible / len(f2_parent_rows) if f2_parent_rows else None,
            "estimand_scope": "prespecified workloads where the fixed parent failed the frozen contract",
        },
        "terminal_outcome_counts": dict(sorted(Counter(str(row["terminal_outcome"]) for row in rows).items())),
        "failure_label_counts": dict(
            sorted(
                Counter(
                    label
                    for row in rows
                    for label in str(row["failure_labels"]).split(";")
                    if label and label not in {"none", "not_applicable"}
                ).items()
            )
        ),
        "failure_category_counts": _sum_json_counters(rows, "failure_category_counts"),
        "failure_stage_counts": _sum_json_counters(rows, "failure_stage_counts"),
        "paired_comparison_count": len(comparisons),
    }


def _derive_deployment_horizon_costs(rows: list[dict[str, Any]]) -> None:
    """Separate online adaptation cost from future deployment cost.

    ``deployment_repetitions`` is a workload contract, not permission to run an
    online search that many times. The online controller runs once; the selected
    incumbent is then charged for D future deployments.
    """

    for row in rows:
        repetitions = int(row.get("deployment_repetitions") or 1)
        deployment_time = row.get("best_verified_execution_time_sec")
        online_wall = row.get("workload_wall_time_sec")
        provider_cost = float(row.get("provider_cost_usd") or 0.0)
        token_count = int(row.get("input_tokens") or 0) + int(row.get("output_tokens") or 0)
        row["selected_policy_deployment_total_sec"] = (
            repetitions * float(deployment_time)
            if bool(row.get("satisfied")) and deployment_time is not None
            else None
        )
        row["adaptation_plus_deployment_total_sec"] = (
            float(online_wall) + repetitions * float(deployment_time)
            if bool(row.get("satisfied")) and online_wall is not None and deployment_time is not None
            else None
        )
        row["amortized_total_time_per_deployment_sec"] = (
            row["adaptation_plus_deployment_total_sec"] / repetitions
            if row["adaptation_plus_deployment_total_sec"] is not None
            else None
        )
        row["provider_cost_usd_per_deployment"] = provider_cost / repetitions
        row["provider_tokens_per_deployment"] = token_count / repetitions
        row["analysis_stratum"] = _analysis_stratum(row)


def _analysis_stratum(row: dict[str, Any]) -> str:
    """Return the prespecified contract cell used for confirmatory comparisons."""

    tolerance = row.get("target_tolerance")
    tolerance_label = f"{float(tolerance):.0e}" if tolerance is not None else "mixed"
    memory_budget = row.get("peak_rss_budget_bytes")
    return "|".join(
        [
            str(row.get("research_question") or "unknown"),
            f"regime={row.get('regime', 'mixed')}",
            f"systems={row.get('system_count', 'mixed')}",
            f"rhs={row.get('rhs_count', 'mixed')}",
            f"tau={tolerance_label}",
            f"memory={row.get('memory_contract_scope', 'mixed')}:{memory_budget}",
            (
                f"time={row.get('time_contract_scope', 'mixed')}:"
                f"{row.get('per_action_timeout_sec')}:{row.get('workload_deadline_sec')}"
            ),
            f"direct={row.get('allow_direct')}",
            f"D={int(row.get('deployment_repetitions') or 1)}",
        ]
    )


def _stratified_paired_comparisons(
    rows: list[dict[str, Any]],
    *,
    failure_penalty_sec: float,
    bootstrap_samples: int,
    seed: int,
    allow_unmatched_primary_diagnostics: bool = False,
) -> list[dict[str, Any]]:
    """Compare matched arms only inside identical scientific/resource contracts."""

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        stratum = str(row.get("analysis_stratum") or _analysis_stratum(row))
        grouped[stratum].append(row)
    output: list[dict[str, Any]] = []
    for index, (stratum, stratum_rows) in enumerate(sorted(grouped.items())):
        comparisons = _paired_comparisons(
            stratum_rows,
            failure_penalty_sec=failure_penalty_sec,
            bootstrap_samples=bootstrap_samples,
            seed=seed + index,
            allow_unmatched_primary_diagnostics=allow_unmatched_primary_diagnostics,
        )
        for comparison in comparisons:
            comparison["analysis_stratum"] = stratum
            comparison["comparison_id"] = f"{stratum}:{comparison['comparison_id']}"
            output.append(comparison)
    return output


def _stratified_arm_summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row.get("analysis_stratum") or _analysis_stratum(row)), str(row["arm_id"]))].append(row)
    output = []
    for (stratum, arm), all_arm_rows in sorted(grouped.items()):
        arm_rows = [row for row in all_arm_rows if bool(row.get("applicable", True))]
        output.append(
            {
                "analysis_stratum": stratum,
                "arm_id": arm,
                "run_count": len(all_arm_rows),
                "applicable_run_count": len(arm_rows),
                "not_applicable_run_count": len(all_arm_rows) - len(arm_rows),
                "online_success_count": sum(bool(row.get("satisfied")) for row in arm_rows),
                "online_success_rate": (
                    float(np.mean([bool(row.get("satisfied")) for row in arm_rows]))
                    if arm_rows
                    else None
                ),
                "median_online_wall_time_sec": float(
                    np.median([float(row["workload_wall_time_sec"]) for row in arm_rows])
                )
                if arm_rows
                else None,
                "median_amortized_total_time_per_deployment_sec": float(
                    np.median(
                        [
                            float(row["amortized_total_time_per_deployment_sec"])
                            for row in arm_rows
                            if row.get("amortized_total_time_per_deployment_sec") is not None
                        ]
                    )
                )
                if any(row.get("amortized_total_time_per_deployment_sec") is not None for row in arm_rows)
                else None,
                # Composition over the evidence-bounded classes, so an arm's
                # unsuccessful workloads can be read as "provably infeasible",
                # "this policy missed a demonstrably reachable solution", or
                # "nobody proved anything either way" instead of one opaque
                # failure count. Absent classes are emitted as zero so the
                # composition stays legible across arms. Both counts run over
                # the applicable rows, so they share the applicable_run_count
                # denominator with online_success_count above; a structurally
                # inapplicable workload is not an outcome of this policy.
                **{
                    f"{failure_class.lower()}_count": sum(
                        row.get("workload_failure_class") == failure_class
                        for row in arm_rows
                    )
                    for failure_class in UNSUCCESSFUL_FAILURE_CLASSES
                },
                "matched_verifier_accepted_witness_count": sum(
                    bool(row.get("matched_verifier_accepted_witness"))
                    for row in arm_rows
                ),
            }
        )
    return output


def _write_figures(*, rows: list[dict[str, Any]], output_dir: Path, failure_penalty_sec: float) -> list[str]:
    figures: list[str] = []
    arms = sorted({str(row["arm_id"]) for row in rows})
    if arms:
        plotted_arms = []
        success = []
        for arm in arms:
            arm_rows = [
                row
                for row in rows
                if row["arm_id"] == arm and bool(row.get("applicable", True))
            ]
            if arm_rows:
                plotted_arms.append(arm)
                success.append(np.mean([bool(row["satisfied"]) for row in arm_rows]))
        path = output_dir / "success_rate_by_arm.png"
        _bar(path, plotted_arms, success, "Verified success rate", "Success rate")
        figures.append(str(path))

        for field, filename, xlabel, satisfying_only in (
            (
                "restricted_trusted_work_to_first_acceptance_sec",
                "restricted_trusted_work_to_first_acceptance_ecdf.png",
                "Restricted trusted work to first acceptance (s)",
                False,
            ),
            (
                "best_verified_execution_time_sec",
                "selected_policy_deployment_time_ecdf.png",
                "Selected-policy deployment time among satisfying workloads (s)",
                True,
            ),
        ):
            path = output_dir / filename
            fig, ax = plt.subplots(figsize=(10, 6))
            for arm in arms:
                values = sorted(
                    float(row[field])
                    for row in rows
                    if row["arm_id"] == arm
                    and bool(row.get("applicable", True))
                    and row.get(field) is not None
                    and (not satisfying_only or bool(row["satisfied"]))
                )
                if values:
                    ax.step(values, np.arange(1, len(values) + 1) / len(values), where="post", label=arm)
            ax.set_xscale("log")
            ax.set_xlabel(xlabel)
            ax.set_ylabel("Empirical CDF")
            ax.grid(alpha=0.25)
            ax.legend(fontsize=7, ncol=2)
            fig.tight_layout()
            fig.savefig(path, dpi=220)
            plt.close(fig)
            figures.append(str(path))

    failure_counts = Counter(
        label
        for row in rows
        for label in str(row["failure_labels"]).split(";")
        if label and label not in {"none", "not_applicable"}
    )
    if failure_counts:
        path = output_dir / "failure_taxonomy.png"
        _bar(path, list(failure_counts), list(failure_counts.values()), "Failure taxonomy", "Count")
        figures.append(str(path))

    return figures


def _bar(path: Path, labels: list[str], values: list[float], title: str, ylabel: str) -> None:
    fig, ax = plt.subplots(figsize=(max(8, len(labels) * 0.65), 5.5))
    ax.bar(range(len(labels)), values, color="#167d8d")
    ax.set_xticks(range(len(labels)), labels, rotation=55, ha="right", fontsize=8)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


# Registry fields that legitimately live in a companion artifact rather than in
# a run-metric row, each named with the file that carries it.
REGISTRY_FIELDS_IN_COMPANION_ARTIFACTS: dict[str, str] = {
    # Prefix curve: one row per (arm, k), so it cannot be a run-metric column.
    "success_at_k.csv:k": "success_at_k.csv",
    "success_at_k.csv:success_rate": "success_at_k.csv",
    # Fixed-parent intervention: one row per parent-child pair.
    "f2_parent_child_ledger.csv:child_accepted": "f2_parent_child_ledger.csv",
    "secondary_proposal_valid": "f2_parent_child_ledger.csv",
    "secondary_proposal_legal": "f2_parent_child_ledger.csv",
    "secondary_proposal_affordable": "f2_parent_child_ledger.csv",
    "secondary_proposal_nonduplicate": "f2_parent_child_ledger.csv",
    "secondary_branch_changed": "f2_parent_child_ledger.csv",
    "secondary_diagnosis_relevant_change": "f2_parent_child_ledger.csv",
    "secondary_residual_reduction": "f2_parent_child_ledger.csv",
    "secondary_child_numerical_cost_sec": "f2_parent_child_ledger.csv",
    # Setup amortization: one row per (workload, arm) selected batch candidate.
    "complete_batch_satisfied": "rq3m_primary_amortization.csv",
    "selected_setup_class": "rq3m_primary_amortization.csv",
    "selected_setup_time_sec": "rq3m_primary_amortization.csv",
    "selected_marginal_solve_time_sec_per_rhs": "rq3m_primary_amortization.csv",
    "selected_deployment_time_sec": "rq3m_primary_amortization.csv",
    # Campaign-level composition, not a per-run value.
    "terminal_outcome_counts": "formal_evaluation_summary.json",
}


def registry_declared_fields() -> dict[str, str]:
    """Return every field the metric registry declares, mapped to its metric."""

    declared: dict[str, str] = {}
    for metric in formal_metric_registry()["metrics"]:
        fields = metric["fields"]
        for field in [fields] if isinstance(fields, str) else fields:
            declared[str(field)] = str(metric["metric_id"])
    return declared


def assert_registry_fields_emitted(rows: list[dict[str, Any]]) -> None:
    """Fail closed when the registry promises a field the rows do not carry.

    The registry ships beside the data as the authoritative semantics for every
    estimand, so a declared-but-absent field is a silent hole in the evidence:
    a reader checking the registry against the CSV finds nothing and cannot tell
    whether the metric was unmeasurable or simply forgotten. Checking at write
    time rather than in review means a new metric cannot be added without also
    being emitted.
    """

    if not rows:
        return
    emitted = set(rows[0])
    missing = {
        field: metric
        for field, metric in registry_declared_fields().items()
        if field not in emitted
        and field not in REGISTRY_FIELDS_IN_COMPANION_ARTIFACTS
    }
    if missing:
        raise ValueError(
            "metric registry declares fields that no run-metric row carries: "
            f"{sorted(missing.items())}"
        )


def _anonymous_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    workload_ids = {value: f"workload_{index:04d}" for index, value in enumerate(sorted({str(row['workload_id']) for row in rows}))}
    public = []
    for row in rows:
        payload = dict(row)
        payload.pop("campaign_id", None)
        payload.pop("worker_error", None)
        payload.pop("provenance_block_id", None)
        payload.pop("matrix_group_id", None)
        payload["anonymous_workload"] = workload_ids[str(row["workload_id"])]
        payload.pop("workload_id", None)
        public.append(payload)
    return public


def _initialize_online_deployment_fields(rows: list[dict[str, Any]]) -> None:
    """Bind deployment metrics to the selected verifier-accepted online action."""
    for row in rows:
        applicable = bool(row.get("applicable", True))
        satisfied = bool(row["satisfied"])
        row["online_satisfied"] = satisfied
        row["search_satisfied"] = satisfied
        row["deployment_satisfied"] = satisfied
        row["deployment_failure_labels"] = ""
        row["conditional_success_deployment_time_sec"] = (
            row["best_verified_execution_time_sec"] if satisfied else None
        )
        row["in_search_best_verified_execution_time_sec"] = row[
            "best_verified_execution_time_sec"
        ]
        if not applicable:
            row["deployment_timing_source"] = "not_applicable"
        elif not satisfied:
            row["deployment_timing_source"] = (
                "search_unsatisfied_no_deployment_cost"
            )
        else:
            row["deployment_timing_source"] = "in_search_selected_incumbent"


def _population_maps(
    path: Path, *, require_frozen: bool
) -> tuple[dict[str, str], dict[str, str], dict[str, str], dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if is_advisor_population(payload):
        allowed_statuses = (
            {"frozen"}
            if require_frozen
            else {"candidate", "ready_for_review", "frozen"}
        )
        violations = advisor_population_violations(
            payload,
            allowed_statuses=allowed_statuses,
        )
        if violations:
            raise ValueError(
                "advisor population manifest violates the formal aggregation schema: "
                + "; ".join(violations[:20])
            )
        advisor_population_identity_sha256(payload)
        rows = payload.get("rows") or []
        provenance = [advisor_family_sha256(row) for row in rows]
        block_by_provenance = {value: value for value in provenance}
        matrix_by_provenance = {value: value for value in provenance}
        split_by_provenance = {
            advisor_family_sha256(row): advisor_plan_split(
                row,
                purpose="formal_evaluation",
            )
            for row in rows
        }
        return (
            block_by_provenance,
            matrix_by_provenance,
            split_by_provenance,
            payload,
        )
    allowed_statuses = {"frozen"} if require_frozen else {"frozen", "ready_for_review"}
    if not require_frozen:
        allowed_statuses.add("pass")
    violations = formal_population_violations(
        payload,
        allowed_statuses=allowed_statuses,
    )
    if violations:
        raise ValueError(
            "population manifest violates the formal aggregation schema: "
            + "; ".join(violations[:20])
        )
    formal_population_identity_sha256(payload)
    rows = payload.get("rows") or []
    block_by_provenance = {
        str(row["benchmark_spec_sha256"]): str(row["split_group"])
        for row in rows
    }
    matrix_by_provenance = {
        str(row["benchmark_spec_sha256"]): str(row["matrix_sha256"])
        for row in rows
    }
    split_by_provenance = {
        str(row["benchmark_spec_sha256"]): str(row["split"])
        for row in rows
        if "split" in row
    }
    return block_by_provenance, matrix_by_provenance, split_by_provenance, payload


def _infer_rq(arm_id: str) -> str:
    if arm_id.startswith("f2_"):
        return "RQ2_F2"
    if arm_id in {"rebuild_every_rhs", "library_default_reuse", "validated_setup_reuse", "lifecycle_aware"}:
        return "RQ3_M"
    if arm_id in {
        "cold_static",
        "warm_start",
        "policy_carryover",
        "carryover_prespecified_rebuild",
        "cross_matrix_setup_reuse",
        "setup_reuse_krylov_recycling",
    }:
        return "RQ3_Q"
    if arm_id.startswith("rq4_"):
        return "RQ4"
    return "RQ1"


def _workload_from_bound_campaign(campaign: FormalCampaignResult) -> str:
    """Recover identity from the bound workload, never by parsing campaign IDs."""
    workload_ids = {workload.workload_id for workload in campaign.private_workloads}
    if len(workload_ids) != 1:
        raise ValueError(
            "campaign without a run record must bind exactly one workload identity: "
            f"campaign={campaign.campaign_id} workloads={sorted(workload_ids)}"
        )
    return next(iter(workload_ids))

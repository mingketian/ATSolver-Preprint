"""Claim-evidence audit for V3 cost/parameter-aware AutoPreconditioner artifacts.

This module does not run solvers or call providers.  It reads existing public
artifacts and decides which teacher-facing V3 claims are supported by evidence,
which are only directional, and which are still missing.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from agentic_solver.schemas import StrictModel, utc_now
from agentic_solver.tracing.redaction import redact_value

V3ClaimStatus = Literal["supported", "directional", "weak", "missing"]


class V3ClaimAuditRow(StrictModel):
    """One V3 research claim with artifact-backed status and limitations."""

    claim_id: str
    claim_summary: str
    status: V3ClaimStatus
    evidence_paths: list[str] = Field(default_factory=list)
    metrics: dict[str, Any] = Field(default_factory=dict)
    interpretation: str
    limitation: str
    next_step: str


class V3ClaimAuditManifest(StrictModel):
    """Manifest emitted by a V3 claim-evidence audit."""

    audit_id: str
    created_at: str
    output_dir: str
    rows_json: str
    rows_csv: str
    rows_markdown: str
    manifest_json: str
    status_counts: dict[str, int]
    input_paths: dict[str, list[str] | str | None]


def write_v3_claim_audit(
    *,
    audit_id: str,
    output_dir: Path,
    cost_aware_run: Path | None = None,
    parameter_frontier_dirs: list[Path] | None = None,
    parameter_baseline_comparison_dir: Path | None = None,
    parameter_retiming_dir: Path | None = None,
    parameter_memory_dir: Path | None = None,
    workload_memory_ablation_dirs: list[Path] | None = None,
    amortization_run: Path | None = None,
) -> V3ClaimAuditManifest:
    """Write a V3 claim-evidence audit from existing artifact directories."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = build_v3_claim_audit_rows(
        cost_aware_run=cost_aware_run,
        parameter_frontier_dirs=parameter_frontier_dirs or [],
        parameter_baseline_comparison_dir=parameter_baseline_comparison_dir,
        parameter_retiming_dir=parameter_retiming_dir,
        parameter_memory_dir=parameter_memory_dir,
        workload_memory_ablation_dirs=workload_memory_ablation_dirs or [],
        amortization_run=amortization_run,
    )

    rows_json = output_dir / "v3_claim_audit_rows.json"
    rows_csv = output_dir / "v3_claim_audit_rows.csv"
    rows_markdown = output_dir / "v3_claim_audit.md"
    manifest_json = output_dir / "v3_claim_audit_manifest.json"

    payload = [row.model_dump(mode="json") for row in rows]
    rows_json.write_text(json.dumps(redact_value(payload), indent=2, sort_keys=True), encoding="utf-8")
    _write_csv(rows_csv, payload)
    rows_markdown.write_text(_markdown(rows), encoding="utf-8")

    status_counts: dict[str, int] = {}
    for row in rows:
        status_counts[row.status] = status_counts.get(row.status, 0) + 1

    manifest = V3ClaimAuditManifest(
        audit_id=audit_id,
        created_at=utc_now().isoformat(),
        output_dir=str(output_dir),
        rows_json=str(rows_json),
        rows_csv=str(rows_csv),
        rows_markdown=str(rows_markdown),
        manifest_json=str(manifest_json),
        status_counts=dict(sorted(status_counts.items())),
        input_paths={
            "cost_aware_run": str(cost_aware_run) if cost_aware_run else None,
            "parameter_frontier_dirs": [str(path) for path in parameter_frontier_dirs or []],
            "parameter_baseline_comparison_dir": str(parameter_baseline_comparison_dir) if parameter_baseline_comparison_dir else None,
            "parameter_retiming_dir": str(parameter_retiming_dir) if parameter_retiming_dir else None,
            "parameter_memory_dir": str(parameter_memory_dir) if parameter_memory_dir else None,
            "workload_memory_ablation_dirs": [str(path) for path in workload_memory_ablation_dirs or []],
            "amortization_run": str(amortization_run) if amortization_run else None,
        },
    )
    manifest_json.write_text(
        json.dumps(redact_value(manifest.model_dump(mode="json")), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return manifest


def build_v3_claim_audit_rows(
    *,
    cost_aware_run: Path | None = None,
    parameter_frontier_dirs: list[Path] | None = None,
    parameter_baseline_comparison_dir: Path | None = None,
    parameter_retiming_dir: Path | None = None,
    parameter_memory_dir: Path | None = None,
    workload_memory_ablation_dirs: list[Path] | None = None,
    amortization_run: Path | None = None,
) -> list[V3ClaimAuditRow]:
    """Build V3 claim rows from artifact directories."""
    cost_summary, cost_rows = _load_cost_aware(cost_aware_run)
    frontier_summaries, frontier_rows = _load_frontiers(parameter_frontier_dirs or [])
    baseline_summary = _load_json(parameter_baseline_comparison_dir / "parameter_baseline_comparison_summary.json") if parameter_baseline_comparison_dir else None
    baseline_rows = _load_json_list(parameter_baseline_comparison_dir / "parameter_baseline_comparison_rows.json") if parameter_baseline_comparison_dir else []
    retiming_summary = _load_json(parameter_retiming_dir / "parameter_retiming_aggregate_summary.json") if parameter_retiming_dir else None
    retiming_rows = _load_json_list(parameter_retiming_dir / "parameter_retiming_comparison_rows.json") if parameter_retiming_dir else []
    memory_summary = _load_json(parameter_memory_dir / "parameter_frontier_memory_summary.json") if parameter_memory_dir else None
    workload_memory_summaries = _load_workload_memory_ablation_summaries(workload_memory_ablation_dirs or [])
    amortization_summary, amortization_pairs = _load_amortization(amortization_run)

    return [
        _dynamic_policy_row(cost_aware_run, cost_summary),
        _time_token_row(cost_aware_run, cost_summary),
        _booster_row(cost_aware_run, cost_summary),
        _parameter_tuning_row(parameter_frontier_dirs or [], frontier_summaries, parameter_baseline_comparison_dir, baseline_summary, parameter_retiming_dir, retiming_summary),
        _ram_time_pareto_row(parameter_frontier_dirs or [], frontier_summaries, frontier_rows, parameter_baseline_comparison_dir, baseline_summary, baseline_rows, parameter_retiming_dir, retiming_summary, retiming_rows),
        _parameter_memory_row(parameter_memory_dir, memory_summary, workload_memory_ablation_dirs or [], workload_memory_summaries),
        _multi_rhs_row(amortization_run, amortization_summary, amortization_pairs),
        _claim_boundary_row(cost_summary, frontier_summaries, amortization_pairs),
    ]


def _dynamic_policy_row(cost_aware_run: Path | None, summary: dict[str, Any] | None) -> V3ClaimAuditRow:
    if not summary:
        return _row(
            "V3-CLAIM-01",
            "V3 executes provider-materialized typed SolverPolicy actions before deterministic fallback/baselines.",
            "missing",
            [],
            {},
            "No cost-aware run artifact was provided, so typed provider execution cannot be evidenced here.",
            "Code support alone is not empirical evidence.",
            "Run a provider-policy-map cost-aware benchmark and attach its aggregate summary.",
        )
    provider_candidates = int(summary.get("total_provider_policy_candidate_count") or 0)
    provider_accepted = int(summary.get("total_provider_policy_accepted_trial_count") or 0)
    status: V3ClaimStatus
    if provider_candidates > 0 and provider_accepted > 0:
        status = "supported"
    elif provider_candidates > 0:
        status = "directional"
    else:
        status = "weak"
    return _row(
        "V3-CLAIM-01",
        "V3 uses typed dynamic SolverPolicy as the primary action representation.",
        status,
        _existing_paths(cost_aware_run, ["cost_aware_search_aggregate_summary.json", "cost_aware_search_case_rows.json"]),
        {
            "provider_policy_candidates": provider_candidates,
            "provider_policy_accepted_trials": provider_accepted,
            "provider_accounting_counts": summary.get("provider_accounting_counts") or {},
        },
        "Provider actions are counted separately from deterministic seeds and fallback.",
        "If provider accepted count is low, the report must not call every success a clean LLM success.",
        "Increase valid per-case typed provider policies and report provider accounting separately.",
    )


def _time_token_row(cost_aware_run: Path | None, summary: dict[str, Any] | None) -> V3ClaimAuditRow:
    if not summary:
        return _row(
            "V3-CLAIM-02",
            "V3 reports time-to-solution, solver-search cost, provider latency, and token cost.",
            "missing",
            [],
            {},
            "No cost-aware aggregate summary was provided.",
            "Cannot support the teacher's time/computation-cost request without aggregate fields.",
            "Run cost-aware search with provider metrics or token-cost weighting.",
        )
    has_fields = all(
        key in summary
        for key in [
            "mean_online_time_to_solution_sec",
            "mean_solver_search_evaluation_sec",
            "total_llm_latency_sec",
            "total_llm_tokens",
            "total_token_cost_equivalent_sec",
        ]
    )
    live_signal = float(summary.get("total_llm_latency_sec") or 0.0) > 0.0 or int(summary.get("total_llm_tokens") or 0) > 0
    status: V3ClaimStatus = "supported" if has_fields and live_signal else "directional" if has_fields else "weak"
    return _row(
        "V3-CLAIM-02",
        "V3 separates online time-to-solution from deployment solver time and token/API overhead.",
        status,
        _existing_paths(cost_aware_run, ["cost_aware_search_aggregate_summary.json", "time_to_solution_breakdown.png"]),
        {
            "mean_online_time_to_solution_sec": summary.get("mean_online_time_to_solution_sec"),
            "mean_best_verified_deployment_time_sec": summary.get("mean_best_verified_deployment_time_sec"),
            "mean_solver_search_evaluation_sec": summary.get("mean_solver_search_evaluation_sec"),
            "total_llm_latency_sec": summary.get("total_llm_latency_sec"),
            "total_llm_tokens": summary.get("total_llm_tokens"),
            "total_token_cost_equivalent_sec": summary.get("total_token_cost_equivalent_sec"),
        },
        "This directly answers the teacher's request to stop reporting only solver success.",
        "Timing remains local-machine timing unless formal retiming/repeats are attached.",
        "Run larger repeated benchmarks and report confidence intervals for strong performance claims.",
    )


def _booster_row(cost_aware_run: Path | None, summary: dict[str, Any] | None) -> V3ClaimAuditRow:
    if not summary:
        return _row(
            "V3-CLAIM-03",
            "V3 performs booster/tree-search-style policy refinement from execution feedback.",
            "missing",
            [],
            {},
            "No search-tree aggregate was provided.",
            "Cannot distinguish first-hit success from refinement improvement.",
            "Run cost-aware search with refinement budget > 0.",
        )
    child_count = int(summary.get("total_booster_child_count") or 0)
    accepted_child_count = int(summary.get("total_booster_accepted_child_count") or 0)
    best_from_booster = int(summary.get("best_from_booster_count") or 0)
    if child_count > 0 and best_from_booster > 0:
        status: V3ClaimStatus = "supported"
    elif accepted_child_count > 0:
        status = "directional"
    elif child_count > 0:
        status = "weak"
    else:
        status = "missing"
    return _row(
        "V3-CLAIM-03",
        "V3 can continue search after an initial action and find lower-cost validated policies.",
        status,
        _existing_paths(cost_aware_run, ["cost_aware_search_aggregate_summary.json", "booster_search_tree_summary.png"]),
        {
            "booster_child_count": child_count,
            "booster_accepted_child_count": accepted_child_count,
            "best_from_booster_count": best_from_booster,
            "mean_best_improvement_vs_first_accepted_fraction": summary.get("mean_best_improvement_vs_first_accepted_fraction"),
        },
        "Best-from-booster is the cleanest evidence that the agent did more than stop at first success.",
        "A shallow booster is not yet a full optimizer; report it as policy refinement, not guaranteed global optimum.",
        "Expand to budgeted search over ILU/AMG parameter neighborhoods and compare against random/grid/BO baselines.",
    )


def _parameter_tuning_row(
    frontier_dirs: list[Path],
    summaries: list[dict[str, Any]],
    baseline_dir: Path | None,
    baseline_summary: dict[str, Any] | None,
    retiming_dir: Path | None,
    retiming_summary: dict[str, Any] | None,
) -> V3ClaimAuditRow:
    if not summaries:
        return _row(
            "V3-CLAIM-04",
            "V3 tunes solver/preconditioner parameters instead of only selecting a solver family.",
            "missing",
            [],
            {},
            "No parameter frontier artifact was provided.",
            "The parameter-tuning claim needs executed action rows.",
            "Run ILU, ILU(k), and AMG frontiers on representative cases.",
        )
    modes = sorted({str(summary.get("mode")) for summary in summaries if summary.get("mode")})
    total_actions = sum(int(summary.get("action_count") or 0) for summary in summaries)
    accepted = sum(int(summary.get("accepted_count") or 0) for summary in summaries)
    status: V3ClaimStatus = "supported" if {"ilu", "amg"}.issubset(set(modes)) and accepted > 0 else "directional"
    time_improved_count = int(baseline_summary.get("time_improved_count") or 0) if baseline_summary else 0
    return _row(
        "V3-CLAIM-04",
        "V3 evaluates parameterized ILU/ILUT/ILU(k)/AMG actions through the trusted executor.",
        status,
        (
            _frontier_paths(frontier_dirs, ["parameter_frontier_summary.json", "parameter_frontier_rows.json"])
            + _existing_paths(baseline_dir, ["parameter_baseline_comparison_summary.json", "parameter_baseline_comparison_rows.json", "parameter_baseline_comparison_report.md"])
            + _existing_paths(retiming_dir, ["parameter_retiming_aggregate_summary.json", "parameter_retiming_comparison_rows.json", "parameter_retiming_report.md"])
        ),
        {
            "modes": modes,
            "total_actions": total_actions,
            "accepted_actions": accepted,
            "summaries": summaries,
            "default_vs_tuned_time_improved_count": time_improved_count,
            "default_vs_tuned_row_count": int(baseline_summary.get("row_count") or 0) if baseline_summary else 0,
            "default_vs_tuned_mean_time_saved_fraction": baseline_summary.get("mean_time_saved_fraction") if baseline_summary else None,
            "default_vs_tuned_mean_time_saved_sec": baseline_summary.get("mean_time_saved_sec") if baseline_summary else None,
            "retimed_time_supported_count": int(retiming_summary.get("time_supported_count") or 0) if retiming_summary else 0,
            "retimed_timing_noise_warning_count": int(retiming_summary.get("timing_noise_warning_count") or 0) if retiming_summary else 0,
            "retimed_mean_time_saved_fraction": retiming_summary.get("mean_time_saved_fraction") if retiming_summary else None,
        },
        "Each frontier row is a typed action executed by SciPy/PyAMG and accepted only by true-residual validation.",
        "Targeted frontiers are not yet a full global parameter optimizer, and not every parameter family improves over its default.",
        "Run the same default-vs-tuned protocol across more cases and compare against random/grid/BO baselines.",
    )


def _ram_time_pareto_row(
    frontier_dirs: list[Path],
    summaries: list[dict[str, Any]],
    rows: list[dict[str, Any]],
    baseline_dir: Path | None,
    baseline_summary: dict[str, Any] | None,
    baseline_rows: list[dict[str, Any]],
    retiming_dir: Path | None,
    retiming_summary: dict[str, Any] | None,
    retiming_rows: list[dict[str, Any]],
) -> V3ClaimAuditRow:
    pareto_count = sum(int(summary.get("pareto_count") or 0) for summary in summaries)
    rows_with_time_memory = [
        row
        for row in rows
        if row.get("accepted") and row.get("verified_deployment_time_sec") is not None and row.get("memory_estimate_bytes") is not None
    ]
    if pareto_count > 0 and rows_with_time_memory:
        status: V3ClaimStatus = "supported"
    elif rows_with_time_memory:
        status = "directional"
    elif summaries:
        status = "weak"
    else:
        status = "missing"
    return _row(
        "V3-CLAIM-05",
        "V3 reports RAM-vs-time Pareto frontiers for preconditioner parameter choices.",
        status,
        (
            _frontier_paths(frontier_dirs, ["parameter_frontier_report.md", "parameter_frontier_time_memory.png"])
            + _existing_paths(baseline_dir, ["parameter_baseline_comparison_summary.json", "parameter_baseline_comparison_rows.json", "parameter_baseline_comparison_report.md"])
            + _existing_paths(retiming_dir, ["parameter_retiming_aggregate_summary.json", "parameter_retiming_comparison_rows.json", "parameter_retiming_report.md"])
        ),
        {
            "pareto_count": pareto_count,
            "rows_with_time_memory": len(rows_with_time_memory),
            "best_time_sec_values": [summary.get("best_time_sec") for summary in summaries],
            "lowest_memory_bytes_values": [summary.get("lowest_memory_bytes") for summary in summaries],
            "default_vs_tuned_memory_reduced_count": int(baseline_summary.get("memory_reduced_count") or 0) if baseline_summary else 0,
            "default_vs_tuned_mean_memory_saved_fraction": baseline_summary.get("mean_memory_saved_fraction") if baseline_summary else None,
            "default_vs_tuned_rows": baseline_rows,
            "retimed_memory_supported_count": int(retiming_summary.get("memory_supported_count") or 0) if retiming_summary else 0,
            "retimed_mean_memory_saved_fraction": retiming_summary.get("mean_memory_saved_fraction") if retiming_summary else None,
            "retimed_rows": retiming_rows,
        },
        "This is the evidence layer for RAM/time tradeoff, especially ILU fill and AMG hierarchy choices.",
        "Pareto frontiers are case-specific; do not generalize one case to all matrices.",
        "Add larger matrices and retiming before paper-level RAM/time claims.",
    )


def _parameter_memory_row(
    memory_dir: Path | None,
    summary: dict[str, Any] | None,
    workload_memory_ablation_dirs: list[Path],
    workload_memory_summaries: list[dict[str, Any]],
) -> V3ClaimAuditRow:
    if not summary:
        return _row(
            "V3-CLAIM-06",
            "V3 can convert validated Pareto parameter choices into local memory seeds.",
            "missing",
            [],
            {},
            "No parameter-memory artifact was provided.",
            "Memory claims require public verifier-backed cards, not informal notes.",
            "Build memory artifacts from accepted Pareto frontier rows.",
        )
    memory_entries = int(summary.get("memory_entry_count") or 0)
    provider_policies = int(summary.get("provider_policy_count") or 0)
    ablation_row_count = sum(int(item.get("row_count") or 0) for item in workload_memory_summaries)
    ablation_changed = sum(int(item.get("memory_changed_count") or 0) for item in workload_memory_summaries)
    ablation_improved = sum(int(item.get("improved_count") or 0) for item in workload_memory_summaries)
    ablation_hurt = sum(int(item.get("hurt_count") or 0) for item in workload_memory_summaries)
    ablation_both_success = sum(int(item.get("both_success_count") or 0) for item in workload_memory_summaries)
    mean_deployment_saved = _mean_present(
        [item.get("mean_deployment_time_saved_sec") for item in workload_memory_summaries]
    )
    mean_amortized_saved = _mean_present(
        [item.get("mean_amortized_time_saved_per_rhs_sec") for item in workload_memory_summaries]
    )
    if memory_entries > 0 and provider_policies > 0 and ablation_improved > 0 and ablation_hurt == 0:
        status: V3ClaimStatus = "supported"
        interpretation = (
            "Verifier-backed memory can both seed future typed policies and improve held-out related workloads "
            "under a no-memory versus with-memory protocol."
        )
        limitation = (
            "The held-out ablation is still case-family scoped; it supports memory transfer on the tested "
            "PDE-like sequence, not universal transfer across all sparse matrices."
        )
        next_step = "Run broader with-memory/no-memory ablations across heterogeneous PDE and SuiteSparse-like families."
    elif memory_entries > 0 and provider_policies > 0:
        status = "supported"
        interpretation = "Only accepted Pareto rows from real execution enter memory and can seed typed policies."
        limitation = "A memory card is a seed, not proof of future success; every reuse still needs execution and validation."
        next_step = "Run with-memory vs no-memory ablations on held-out related workloads."
    else:
        status = "weak"
        interpretation = "Memory artifacts exist but do not yet contain enough policy seeds for a strong claim."
        limitation = "Memory claims require both evidence cards and downstream reuse/validation evidence."
        next_step = "Build memory artifacts from accepted Pareto frontier rows and run held-out ablations."
    return _row(
        "V3-CLAIM-06",
        "V3 local memory is verifier-backed and can seed future typed policies.",
        status,
        _existing_paths(memory_dir, ["parameter_frontier_memory_summary.json", "parameter_frontier_memory.json", "parameter_frontier_provider_policies.json"])
        + _cross_case_memory_paths(workload_memory_ablation_dirs),
        {
            "memory_entry_count": memory_entries,
            "provider_policy_count": provider_policies,
            "case_ids": summary.get("case_ids") or [],
            "solvers": summary.get("solvers") or {},
            "preconditioners": summary.get("preconditioners") or {},
            "held_out_ablation_row_count": ablation_row_count,
            "held_out_memory_changed_count": ablation_changed,
            "held_out_improved_count": ablation_improved,
            "held_out_hurt_count": ablation_hurt,
            "held_out_both_success_count": ablation_both_success,
            "held_out_mean_deployment_time_saved_sec": mean_deployment_saved,
            "held_out_mean_amortized_time_saved_per_rhs_sec": mean_amortized_saved,
        },
        interpretation,
        limitation,
        next_step,
    )


def _multi_rhs_row(
    amortization_run: Path | None,
    summary_rows: list[dict[str, Any]],
    paired_rows: list[dict[str, Any]],
) -> V3ClaimAuditRow:
    if not summary_rows and not paired_rows:
        return _row(
            "V3-CLAIM-07",
            "V3 evaluates multi-RHS setup reuse and amortized solve cost.",
            "missing",
            [],
            {},
            "No amortization artifact was provided.",
            "The setup-reuse claim needs paired shared-setup vs rebuild evidence.",
            "Run multi-RHS amortization with multiple RHS counts and repeats.",
        )
    shared_supported = sum(1 for row in paired_rows if row.get("interpretation_label") == "shared_setup_supported")
    timing_noise = sum(1 for row in paired_rows if row.get("timing_noise_warning"))
    status: V3ClaimStatus = "supported" if shared_supported > 0 else "directional" if paired_rows else "weak"
    return _row(
        "V3-CLAIM-07",
        "V3 measures shared preconditioner setup versus rebuild-each-RHS for multi-RHS workloads.",
        status,
        _existing_paths(amortization_run, ["amortization_summary.json", "amortization_paired_deltas.json", "amortization_curve.png"]),
        {
            "summary_row_count": len(summary_rows),
            "paired_delta_count": len(paired_rows),
            "shared_setup_supported_count": shared_supported,
            "timing_noise_warning_count": timing_noise,
            "break_even_rhs_counts": [row.get("break_even_rhs_count") for row in paired_rows if row.get("break_even_rhs_count") is not None],
        },
        "The mechanism is present and paired evidence separates setup, solve, verify, and amortized per-RHS cost.",
        "Timing-noise warnings mean small-matrix evidence should not be overclaimed.",
        "Scale to larger PDE-like systems and more RHS counts for stronger speedup claims.",
    )


def _claim_boundary_row(
    cost_summary: dict[str, Any] | None,
    frontier_summaries: list[dict[str, Any]],
    amortization_pairs: list[dict[str, Any]],
) -> V3ClaimAuditRow:
    unsupported = []
    if not cost_summary:
        unsupported.append("full cost-aware benchmark")
    if not frontier_summaries:
        unsupported.append("parameter frontier")
    if not amortization_pairs:
        unsupported.append("multi-RHS amortization")
    status: V3ClaimStatus = "supported" if not unsupported else "directional"
    return _row(
        "V3-CLAIM-08",
        "V3 report boundaries are explicit: supported claims are separated from directional or missing evidence.",
        status,
        [],
        {"unsupported_or_missing_artifact_groups": unsupported},
        "This audit prevents accidental overclaiming such as 'V3 is globally faster' without retiming evidence.",
        "The audit is only as complete as the artifact directories passed into it.",
        "Run this audit after each formal benchmark and include it in teacher-facing reports.",
    )


def _load_cost_aware(run_dir: Path | None) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    if run_dir is None:
        return None, []
    return _load_json(run_dir / "cost_aware_search_aggregate_summary.json"), _load_json_list(
        run_dir / "cost_aware_search_case_rows.json"
    )


def _load_frontiers(frontier_dirs: list[Path]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    summaries: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    for directory in frontier_dirs:
        summary = _load_json(directory / "parameter_frontier_summary.json")
        if summary:
            summaries.append(summary)
        rows.extend(_load_json_list(directory / "parameter_frontier_rows.json"))
    return summaries, rows


def _load_amortization(run_dir: Path | None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if run_dir is None:
        return [], []
    return _load_json_list(run_dir / "amortization_summary.json"), _load_json_list(run_dir / "amortization_paired_deltas.json")


def _load_workload_memory_ablation_summaries(dirs: list[Path]) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    for directory in dirs:
        summary = _load_json(directory / "cross_case_memory_summary.json")
        if summary:
            summaries.append(summary)
    return summaries


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload if isinstance(payload, dict) else None


def _load_json_list(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        return []
    return [row for row in payload if isinstance(row, dict)]


def _row(
    claim_id: str,
    claim_summary: str,
    status: V3ClaimStatus,
    evidence_paths: list[str],
    metrics: dict[str, Any],
    interpretation: str,
    limitation: str,
    next_step: str,
) -> V3ClaimAuditRow:
    return V3ClaimAuditRow(
        claim_id=claim_id,
        claim_summary=claim_summary,
        status=status,
        evidence_paths=evidence_paths,
        metrics=metrics,
        interpretation=interpretation,
        limitation=limitation,
        next_step=next_step,
    )


def _existing_paths(base: Path | None, names: list[str]) -> list[str]:
    if base is None:
        return []
    return [str(base / name) for name in names if (base / name).exists()]


def _frontier_paths(dirs: list[Path], names: list[str]) -> list[str]:
    paths: list[str] = []
    for directory in dirs:
        paths.extend(_existing_paths(directory, names))
    return paths


def _cross_case_memory_paths(dirs: list[Path]) -> list[str]:
    paths: list[str] = []
    for directory in dirs:
        paths.extend(_existing_paths(directory, ["cross_case_memory_summary.json", "cross_case_memory_rows.json", "cross_case_memory_report.md"]))
    return paths


def _mean_present(values: list[Any]) -> float | None:
    present = [float(value) for value in values if value is not None]
    return sum(present) / len(present) if present else None


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _markdown(rows: list[V3ClaimAuditRow]) -> str:
    lines = [
        "# V3 Claim-Evidence Audit",
        "",
        "This audit is generated only from existing public artifacts. It does not call live APIs or run new solvers.",
        "",
        "| claim | status | interpretation | limitation | next step |",
        "|---|---|---|---|---|",
    ]
    for row in rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    f"`{row.claim_id}` {row.claim_summary}",
                    f"`{row.status}`",
                    _escape_md(row.interpretation),
                    _escape_md(row.limitation),
                    _escape_md(row.next_step),
                ]
            )
            + " |"
        )
    lines.extend(["", "## Evidence Paths", ""])
    for row in rows:
        lines.append(f"### {row.claim_id}")
        if row.evidence_paths:
            lines.extend(f"- `{path}`" for path in row.evidence_paths)
        else:
            lines.append("- No artifact path attached.")
        lines.append("")
    return "\n".join(lines) + "\n"


def _escape_md(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")

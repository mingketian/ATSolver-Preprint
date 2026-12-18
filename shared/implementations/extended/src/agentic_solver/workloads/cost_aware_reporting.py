"""Aggregate reports and plots for V3 cost-aware policy search."""

from __future__ import annotations

import csv
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Any

from pydantic import Field

from agentic_solver.schemas import StrictModel
from agentic_solver.workloads.cost_aware_search import CostAwarePolicySearchResult


class CostAwareSearchCaseRow(StrictModel):
    """One compact row for suite-level cost-aware search reporting."""

    search_id: str
    case_id: str
    profile_status: str
    trial_count: int
    executed_trial_count: int
    accepted_trial_count: int
    provider_policy_candidate_count: int = 0
    provider_policy_accepted_trial_count: int = 0
    seed_candidate_count: int = 0
    booster_refinement_candidate_count: int = 0
    root_candidate_count: int = 0
    provider_root_count: int = 0
    seed_root_count: int = 0
    booster_child_count: int = 0
    booster_accepted_child_count: int = 0
    best_candidate_depth: int | None = None
    best_candidate_lineage_json: str = "[]"
    best_from_booster: bool = False
    first_accepted_candidate_source: str | None = None
    best_candidate_source: str | None = None
    provider_accounting_label: str = "no_provider_policy"
    best_workflow_id: str | None = None
    best_solver: str | None = None
    best_preconditioner: str | None = None
    best_options_json: str = "{}"
    best_verified_deployment_time_sec: float | None = None
    first_accepted_workflow_id: str | None = None
    first_accepted_verified_deployment_time_sec: float | None = None
    best_improvement_vs_first_accepted_sec: float | None = None
    best_improvement_vs_first_accepted_fraction: float | None = None
    online_time_to_solution_sec: float | None = None
    observed_search_time_sec: float
    offline_tuning_plus_deploy_score_sec: float | None = None
    search_overhead_ratio_vs_deploy: float | None = None
    fail_closed_reason: str | None = None
    llm_latency_sec: float = 0.0
    llm_total_tokens: int = 0
    token_cost_equivalent_sec: float = 0.0
    solver_search_evaluation_sec: float = 0.0


class CostAwareSearchAggregateSummary(StrictModel):
    """Aggregate summary for a cost-aware search suite run."""

    search_id: str
    suite: str
    case_count: int
    searched_case_count: int
    early_fail_closed_count: int
    accepted_case_count: int
    no_accepted_case_count: int
    total_provider_policy_candidate_count: int = 0
    total_provider_policy_accepted_trial_count: int = 0
    total_seed_candidate_count: int = 0
    total_booster_refinement_candidate_count: int = 0
    total_root_candidate_count: int = 0
    total_booster_child_count: int = 0
    total_booster_accepted_child_count: int = 0
    best_from_booster_count: int = 0
    mean_best_candidate_depth: float | None = None
    booster_acceptance_rate: float | None = None
    mean_best_verified_deployment_time_sec: float | None = None
    median_best_verified_deployment_time_sec: float | None = None
    mean_online_time_to_solution_sec: float | None = None
    mean_observed_search_time_sec: float | None = None
    mean_search_overhead_ratio_vs_deploy: float | None = None
    mean_best_improvement_vs_first_accepted_sec: float | None = None
    mean_best_improvement_vs_first_accepted_fraction: float | None = None
    total_llm_latency_sec: float = 0.0
    total_llm_tokens: int = 0
    total_token_cost_equivalent_sec: float = 0.0
    mean_solver_search_evaluation_sec: float | None = None
    best_solver_counts: dict[str, int] = Field(default_factory=dict)
    best_preconditioner_counts: dict[str, int] = Field(default_factory=dict)
    fail_closed_reason_counts: dict[str, int] = Field(default_factory=dict)
    provider_accounting_counts: dict[str, int] = Field(default_factory=dict)


class CostAwareSearchAggregateArtifacts(StrictModel):
    """Paths emitted by cost-aware search suite reporting."""

    search_id: str
    suite: str
    output_dir: str
    rows_csv: str
    rows_json: str
    aggregate_json: str
    report_md: str
    best_cost_plot_png: str | None = None
    solver_counts_plot_png: str | None = None
    search_vs_deploy_plot_png: str | None = None
    provider_accounting_plot_png: str | None = None
    booster_search_plot_png: str | None = None
    time_breakdown_plot_png: str | None = None


def write_cost_aware_search_aggregate_report(
    *,
    search_id: str,
    suite: str,
    results: list[CostAwarePolicySearchResult],
    output_dir: Path,
) -> CostAwareSearchAggregateArtifacts:
    """Write suite-level rows, summary, markdown, and plots."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = [_row_from_result(result) for result in results]
    summary = _summarize(search_id=search_id, suite=suite, rows=rows)
    rows_csv = output_dir / "cost_aware_search_case_rows.csv"
    rows_json = output_dir / "cost_aware_search_case_rows.json"
    aggregate_json = output_dir / "cost_aware_search_aggregate_summary.json"
    report_md = output_dir / "cost_aware_search_suite_report.md"
    _write_csv(rows_csv, [row.model_dump(mode="json") for row in rows])
    rows_json.write_text(json.dumps([row.model_dump(mode="json") for row in rows], indent=2, sort_keys=True), encoding="utf-8")
    aggregate_json.write_text(json.dumps(summary.model_dump(mode="json"), indent=2, sort_keys=True), encoding="utf-8")
    _write_markdown(report_md, rows, summary)
    plot_paths = _write_plots(output_dir, rows, summary)
    return CostAwareSearchAggregateArtifacts(
        search_id=search_id,
        suite=suite,
        output_dir=str(output_dir),
        rows_csv=str(rows_csv),
        rows_json=str(rows_json),
        aggregate_json=str(aggregate_json),
        report_md=str(report_md),
        best_cost_plot_png=str(plot_paths.get("best_cost_plot_png")) if plot_paths.get("best_cost_plot_png") else None,
        solver_counts_plot_png=(
            str(plot_paths.get("solver_counts_plot_png")) if plot_paths.get("solver_counts_plot_png") else None
        ),
        search_vs_deploy_plot_png=(
            str(plot_paths.get("search_vs_deploy_plot_png")) if plot_paths.get("search_vs_deploy_plot_png") else None
        ),
        provider_accounting_plot_png=(
            str(plot_paths.get("provider_accounting_plot_png"))
            if plot_paths.get("provider_accounting_plot_png")
            else None
        ),
        booster_search_plot_png=(
            str(plot_paths.get("booster_search_plot_png")) if plot_paths.get("booster_search_plot_png") else None
        ),
        time_breakdown_plot_png=(
            str(plot_paths.get("time_breakdown_plot_png")) if plot_paths.get("time_breakdown_plot_png") else None
        ),
    )


def _row_from_result(result: CostAwarePolicySearchResult) -> CostAwareSearchCaseRow:
    summary = result.summary
    deploy = summary.best_verified_deployment_time_sec
    search_overhead_ratio = None
    if deploy is not None and deploy > 0.0:
        search_overhead_ratio = summary.observed_search_time_sec / deploy
    provider_accepted_count = sum(
        1 for trial in result.trials if trial.accepted and trial.candidate.source == "provider_policy"
    )
    first_accepted_source = _source_for_candidate_id(result, summary.first_accepted_candidate_id)
    best_source = _source_for_candidate_id(result, summary.best_candidate_id)
    tree_stats = _tree_stats_from_result(result)
    token_cost = summary.token_cost_equivalent_sec
    solver_search_evaluation_sec = max(summary.observed_search_time_sec - summary.llm_latency_sec - token_cost, 0.0)
    return CostAwareSearchCaseRow(
        search_id=result.search_id,
        case_id=result.case_id,
        profile_status=summary.profile_status,
        trial_count=summary.trial_count,
        executed_trial_count=summary.executed_trial_count,
        accepted_trial_count=summary.accepted_trial_count,
        provider_policy_candidate_count=summary.provider_policy_candidate_count,
        provider_policy_accepted_trial_count=provider_accepted_count,
        seed_candidate_count=summary.seed_candidate_count,
        booster_refinement_candidate_count=summary.booster_refinement_candidate_count,
        root_candidate_count=tree_stats["root_candidate_count"],
        provider_root_count=tree_stats["provider_root_count"],
        seed_root_count=tree_stats["seed_root_count"],
        booster_child_count=tree_stats["booster_child_count"],
        booster_accepted_child_count=tree_stats["booster_accepted_child_count"],
        best_candidate_depth=tree_stats["best_candidate_depth"],
        best_candidate_lineage_json=json.dumps(tree_stats["best_candidate_lineage"]),
        best_from_booster=tree_stats["best_from_booster"],
        first_accepted_candidate_source=first_accepted_source,
        best_candidate_source=best_source,
        provider_accounting_label=_provider_accounting_label(
            provider_policy_candidate_count=summary.provider_policy_candidate_count,
            provider_policy_accepted_trial_count=provider_accepted_count,
            accepted_trial_count=summary.accepted_trial_count,
            best_candidate_source=best_source,
        ),
        best_workflow_id=summary.best_workflow_id,
        best_solver=summary.best_solver,
        best_preconditioner=summary.best_preconditioner,
        best_options_json=json.dumps(summary.best_options, sort_keys=True),
        best_verified_deployment_time_sec=deploy,
        first_accepted_workflow_id=summary.first_accepted_workflow_id,
        first_accepted_verified_deployment_time_sec=summary.first_accepted_verified_deployment_time_sec,
        best_improvement_vs_first_accepted_sec=summary.best_improvement_vs_first_accepted_sec,
        best_improvement_vs_first_accepted_fraction=summary.best_improvement_vs_first_accepted_fraction,
        online_time_to_solution_sec=summary.online_time_to_solution_sec,
        observed_search_time_sec=summary.observed_search_time_sec,
        offline_tuning_plus_deploy_score_sec=summary.offline_tuning_plus_deploy_score_sec,
        search_overhead_ratio_vs_deploy=search_overhead_ratio,
        fail_closed_reason=summary.fail_closed_reason,
        llm_latency_sec=summary.llm_latency_sec,
        llm_total_tokens=summary.llm_total_tokens,
        token_cost_equivalent_sec=token_cost,
        solver_search_evaluation_sec=solver_search_evaluation_sec,
    )


def _summarize(
    *,
    search_id: str,
    suite: str,
    rows: list[CostAwareSearchCaseRow],
) -> CostAwareSearchAggregateSummary:
    best_costs = [row.best_verified_deployment_time_sec for row in rows if row.best_verified_deployment_time_sec is not None]
    online_times = [row.online_time_to_solution_sec for row in rows if row.online_time_to_solution_sec is not None]
    overhead_ratios = [
        row.search_overhead_ratio_vs_deploy for row in rows if row.search_overhead_ratio_vs_deploy is not None
    ]
    improvement_secs = [
        row.best_improvement_vs_first_accepted_sec
        for row in rows
        if row.best_improvement_vs_first_accepted_sec is not None
    ]
    improvement_fractions = [
        row.best_improvement_vs_first_accepted_fraction
        for row in rows
        if row.best_improvement_vs_first_accepted_fraction is not None
    ]
    best_depths = [row.best_candidate_depth for row in rows if row.best_candidate_depth is not None]
    total_booster_children = sum(row.booster_child_count for row in rows)
    total_booster_accepted_children = sum(row.booster_accepted_child_count for row in rows)
    solver_counts = Counter(row.best_solver for row in rows if row.best_solver)
    preconditioner_counts = Counter(row.best_preconditioner for row in rows if row.best_preconditioner)
    fail_closed_counts = Counter(row.fail_closed_reason for row in rows if row.fail_closed_reason)
    provider_accounting_counts = Counter(row.provider_accounting_label for row in rows)
    return CostAwareSearchAggregateSummary(
        search_id=search_id,
        suite=suite,
        case_count=len(rows),
        searched_case_count=sum(1 for row in rows if row.profile_status == "searched"),
        early_fail_closed_count=sum(1 for row in rows if row.profile_status == "early_fail_closed"),
        accepted_case_count=sum(1 for row in rows if row.accepted_trial_count > 0),
        no_accepted_case_count=sum(1 for row in rows if row.accepted_trial_count == 0 and row.profile_status != "early_fail_closed"),
        total_provider_policy_candidate_count=sum(row.provider_policy_candidate_count for row in rows),
        total_provider_policy_accepted_trial_count=sum(row.provider_policy_accepted_trial_count for row in rows),
        total_seed_candidate_count=sum(row.seed_candidate_count for row in rows),
        total_booster_refinement_candidate_count=sum(row.booster_refinement_candidate_count for row in rows),
        total_root_candidate_count=sum(row.root_candidate_count for row in rows),
        total_booster_child_count=total_booster_children,
        total_booster_accepted_child_count=total_booster_accepted_children,
        best_from_booster_count=sum(1 for row in rows if row.best_from_booster),
        mean_best_candidate_depth=_safe_mean(best_depths),
        booster_acceptance_rate=(
            total_booster_accepted_children / total_booster_children if total_booster_children > 0 else None
        ),
        mean_best_verified_deployment_time_sec=_safe_mean(best_costs),
        median_best_verified_deployment_time_sec=_safe_median(best_costs),
        mean_online_time_to_solution_sec=_safe_mean(online_times),
        mean_observed_search_time_sec=_safe_mean([row.observed_search_time_sec for row in rows]),
        mean_search_overhead_ratio_vs_deploy=_safe_mean(overhead_ratios),
        mean_best_improvement_vs_first_accepted_sec=_safe_mean(improvement_secs),
        mean_best_improvement_vs_first_accepted_fraction=_safe_mean(improvement_fractions),
        total_llm_latency_sec=sum(row.llm_latency_sec for row in rows),
        total_llm_tokens=sum(row.llm_total_tokens for row in rows),
        total_token_cost_equivalent_sec=sum(row.token_cost_equivalent_sec for row in rows),
        mean_solver_search_evaluation_sec=_safe_mean([row.solver_search_evaluation_sec for row in rows]),
        best_solver_counts=dict(sorted(solver_counts.items())),
        best_preconditioner_counts=dict(sorted(preconditioner_counts.items())),
        fail_closed_reason_counts=dict(sorted(fail_closed_counts.items())),
        provider_accounting_counts=dict(sorted(provider_accounting_counts.items())),
    )


def _write_markdown(
    path: Path,
    rows: list[CostAwareSearchCaseRow],
    summary: CostAwareSearchAggregateSummary,
) -> None:
    lines = [
        "# V3 Cost-Aware Policy Search Suite Report",
        "",
        f"- Search id: `{summary.search_id}`",
        f"- Suite: `{summary.suite}`",
        f"- Cases: {summary.case_count}",
        f"- Searched cases: {summary.searched_case_count}",
        f"- Early fail-closed cases: {summary.early_fail_closed_count}",
        f"- Accepted cases: {summary.accepted_case_count}",
        f"- No accepted searched cases: {summary.no_accepted_case_count}",
        f"- Provider policy candidates: {summary.total_provider_policy_candidate_count}",
        f"- Provider policy accepted trials: {summary.total_provider_policy_accepted_trial_count}",
        f"- Deterministic seed candidates: {summary.total_seed_candidate_count}",
        f"- Booster refinement candidates: {summary.total_booster_refinement_candidate_count}",
        f"- Root search-tree candidates: {summary.total_root_candidate_count}",
        f"- Booster search-tree children: {summary.total_booster_child_count}",
        f"- Booster accepted children: {summary.total_booster_accepted_child_count}",
        f"- Cases where best policy came from booster: {summary.best_from_booster_count}",
        f"- Mean best candidate search-tree depth: {summary.mean_best_candidate_depth}",
        f"- Booster acceptance rate: {summary.booster_acceptance_rate}",
        f"- Mean best verified deployment sec: {summary.mean_best_verified_deployment_time_sec}",
        f"- Mean online time-to-solution sec: {summary.mean_online_time_to_solution_sec}",
        f"- Mean observed search sec: {summary.mean_observed_search_time_sec}",
        f"- Mean search/deploy overhead ratio: {summary.mean_search_overhead_ratio_vs_deploy}",
        f"- Mean best improvement vs first accepted sec: {summary.mean_best_improvement_vs_first_accepted_sec}",
        f"- Mean best improvement vs first accepted fraction: {summary.mean_best_improvement_vs_first_accepted_fraction}",
        f"- Total LLM latency sec: {summary.total_llm_latency_sec}",
        f"- Total LLM tokens: {summary.total_llm_tokens}",
        f"- Total token-cost equivalent sec: {summary.total_token_cost_equivalent_sec}",
        f"- Mean solver search/evaluation sec: {summary.mean_solver_search_evaluation_sec}",
        "",
        "## Best Solver Counts",
        "",
    ]
    lines.extend(f"- `{solver}`: {count}" for solver, count in summary.best_solver_counts.items())
    lines.extend(["", "## Best Preconditioner Counts", ""])
    lines.extend(f"- `{preconditioner}`: {count}" for preconditioner, count in summary.best_preconditioner_counts.items())
    if summary.fail_closed_reason_counts:
        lines.extend(["", "## Early Fail-Closed Reasons", ""])
        lines.extend(f"- `{reason}`: {count}" for reason, count in summary.fail_closed_reason_counts.items())
    if summary.provider_accounting_counts:
        lines.extend(["", "## Provider Accounting", ""])
        lines.extend(f"- `{label}`: {count}" for label, count in summary.provider_accounting_counts.items())
    lines.extend(
        [
            "",
            "## Time-To-Solution Breakdown",
            "",
            f"- Total provider latency sec: {summary.total_llm_latency_sec}",
            f"- Total token-cost equivalent sec: {summary.total_token_cost_equivalent_sec}",
            f"- Mean solver search/evaluation sec: {summary.mean_solver_search_evaluation_sec}",
            f"- Mean online time-to-solution sec: {summary.mean_online_time_to_solution_sec}",
            f"- Mean observed full search sec: {summary.mean_observed_search_time_sec}",
        ]
    )
    lines.extend(
        [
            "",
            "## Booster / Search Tree Summary",
            "",
            f"- Total root candidates: {summary.total_root_candidate_count}",
            f"- Total booster children: {summary.total_booster_child_count}",
            f"- Total accepted booster children: {summary.total_booster_accepted_child_count}",
            f"- Best-from-booster cases: {summary.best_from_booster_count}",
            f"- Mean best depth: {summary.mean_best_candidate_depth}",
            f"- Booster acceptance rate: {summary.booster_acceptance_rate}",
        ]
    )
    lines.extend(
        [
            "",
            "## Case Rows",
            "",
            "| case | status | provider label | provider accepted | best source | best depth | booster children | booster accepted | best from booster | best solver | best prec | first accepted deploy | best deploy | saved vs first | online TTS | search sec | llm sec | token sec | solver eval sec | accepted trials | fail closed |",
            "|---|---|---|---:|---|---:|---:|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for row in rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    f"`{row.case_id}`",
                    row.profile_status,
                    row.provider_accounting_label,
                    str(row.provider_policy_accepted_trial_count),
                    row.best_candidate_source or "",
                    "" if row.best_candidate_depth is None else str(row.best_candidate_depth),
                    str(row.booster_child_count),
                    str(row.booster_accepted_child_count),
                    str(row.best_from_booster),
                    f"`{row.best_solver}`" if row.best_solver else "",
                    f"`{row.best_preconditioner}`" if row.best_preconditioner else "",
                    _fmt(row.first_accepted_verified_deployment_time_sec),
                    _fmt(row.best_verified_deployment_time_sec),
                    _fmt(row.best_improvement_vs_first_accepted_sec),
                    _fmt(row.online_time_to_solution_sec),
                    _fmt(row.observed_search_time_sec),
                    _fmt(row.llm_latency_sec),
                    _fmt(row.token_cost_equivalent_sec),
                    _fmt(row.solver_search_evaluation_sec),
                    str(row.accepted_trial_count),
                    row.fail_closed_reason or "",
                ]
            )
            + " |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_plots(
    output_dir: Path,
    rows: list[CostAwareSearchCaseRow],
    summary: CostAwareSearchAggregateSummary,
) -> dict[str, Path]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return {}

    paths: dict[str, Path] = {}
    accepted_rows = [row for row in rows if row.best_verified_deployment_time_sec is not None]
    if accepted_rows:
        accepted_rows = sorted(accepted_rows, key=lambda row: row.best_verified_deployment_time_sec or math.inf)
        labels = [row.case_id[:32] for row in accepted_rows]
        values = [row.best_verified_deployment_time_sec or 0.0 for row in accepted_rows]
        width = max(8, min(20, len(values) * 0.35))
        fig, ax = plt.subplots(figsize=(width, 4.8))
        ax.bar(range(len(values)), values, color="#2f6f73")
        ax.set_title("Best validated deployment time by case")
        ax.set_ylabel("seconds")
        ax.set_xticks(range(len(values)))
        ax.set_xticklabels(labels, rotation=70, ha="right", fontsize=7)
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        path = output_dir / "best_validated_deployment_time_by_case.png"
        fig.savefig(path, dpi=180)
        plt.close(fig)
        paths["best_cost_plot_png"] = path

        x = [row.best_verified_deployment_time_sec or 0.0 for row in accepted_rows]
        y = [row.observed_search_time_sec for row in accepted_rows]
        fig, ax = plt.subplots(figsize=(6, 4.8))
        ax.scatter(x, y, color="#b36a1b", alpha=0.8)
        ax.set_title("Search cost vs selected deployment cost")
        ax.set_xlabel("best verified deployment seconds")
        ax.set_ylabel("observed search seconds")
        ax.grid(alpha=0.25)
        fig.tight_layout()
        path = output_dir / "search_vs_deployment_cost.png"
        fig.savefig(path, dpi=180)
        plt.close(fig)
        paths["search_vs_deploy_plot_png"] = path

        time_rows = sorted(accepted_rows, key=lambda row: row.observed_search_time_sec)
        labels = [row.case_id[:28] for row in time_rows]
        llm_values = [row.llm_latency_sec for row in time_rows]
        token_values = [row.token_cost_equivalent_sec for row in time_rows]
        solver_values = [row.solver_search_evaluation_sec for row in time_rows]
        width = max(8, min(24, len(time_rows) * 0.38))
        fig, ax = plt.subplots(figsize=(width, 5.2))
        x_positions = list(range(len(time_rows)))
        ax.bar(x_positions, llm_values, label="provider latency", color="#7b4f8f")
        bottom_token = llm_values
        ax.bar(x_positions, token_values, bottom=bottom_token, label="token equivalent", color="#b36a1b")
        bottom_solver = [
            latency + token
            for latency, token in zip(llm_values, token_values, strict=True)
        ]
        ax.bar(x_positions, solver_values, bottom=bottom_solver, label="solver/search execution", color="#2f6f73")
        ax.set_title("Observed time-to-solution breakdown by case")
        ax.set_ylabel("seconds")
        ax.set_xticks(x_positions)
        ax.set_xticklabels(labels, rotation=70, ha="right", fontsize=7)
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        path = output_dir / "time_to_solution_breakdown.png"
        fig.savefig(path, dpi=180)
        plt.close(fig)
        paths["time_breakdown_plot_png"] = path

    if summary.best_solver_counts:
        labels = list(summary.best_solver_counts)
        values = [summary.best_solver_counts[label] for label in labels]
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar(labels, values, color="#385f8f")
        ax.set_title("Selected best solver counts")
        ax.set_ylabel("case count")
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        path = output_dir / "best_solver_counts.png"
        fig.savefig(path, dpi=180)
        plt.close(fig)
        paths["solver_counts_plot_png"] = path
    if summary.provider_accounting_counts:
        labels = list(summary.provider_accounting_counts)
        values = [summary.provider_accounting_counts[label] for label in labels]
        fig, ax = plt.subplots(figsize=(max(6, len(labels) * 1.6), 4.2))
        ax.bar(range(len(labels)), values, color="#7b4f8f")
        ax.set_title("Provider accounting labels")
        ax.set_ylabel("case count")
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        path = output_dir / "provider_accounting_counts.png"
        fig.savefig(path, dpi=180)
        plt.close(fig)
        paths["provider_accounting_plot_png"] = path
    if summary.total_root_candidate_count or summary.total_booster_child_count:
        labels = ["root candidates", "booster children", "accepted booster children", "best-from-booster cases"]
        values = [
            summary.total_root_candidate_count,
            summary.total_booster_child_count,
            summary.total_booster_accepted_child_count,
            summary.best_from_booster_count,
        ]
        fig, ax = plt.subplots(figsize=(7.2, 4.2))
        ax.bar(range(len(labels)), values, color=["#536b78", "#b36a1b", "#2f6f73", "#7b4f8f"])
        ax.set_title("Suite-level booster / search-tree accounting")
        ax.set_ylabel("count")
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=18, ha="right", fontsize=8)
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        path = output_dir / "booster_search_tree_summary.png"
        fig.savefig(path, dpi=180)
        plt.close(fig)
        paths["booster_search_plot_png"] = path
    return paths


def _tree_stats_from_result(result: CostAwarePolicySearchResult) -> dict[str, Any]:
    trial_by_id = {trial.candidate.candidate_id: trial for trial in result.trials}
    roots = [trial for trial in result.trials if trial.candidate.parent_candidate_id is None]
    booster_children = [trial for trial in result.trials if trial.candidate.source == "booster_refinement"]
    best_candidate_id = result.summary.best_candidate_id
    best_source = _source_for_candidate_id(result, best_candidate_id)
    return {
        "root_candidate_count": len(roots),
        "provider_root_count": sum(1 for trial in roots if trial.candidate.source == "provider_policy"),
        "seed_root_count": sum(1 for trial in roots if trial.candidate.source == "seed"),
        "booster_child_count": len(booster_children),
        "booster_accepted_child_count": sum(1 for trial in booster_children if trial.accepted),
        "best_candidate_depth": _candidate_depth(best_candidate_id, trial_by_id),
        "best_candidate_lineage": _candidate_lineage(best_candidate_id, trial_by_id),
        "best_from_booster": best_source == "booster_refinement",
    }


def _source_for_candidate_id(result: CostAwarePolicySearchResult, candidate_id: str | None) -> str | None:
    if candidate_id is None:
        return None
    for trial in result.trials:
        if trial.candidate.candidate_id == candidate_id:
            return trial.candidate.source
    for candidate in result.candidates:
        if candidate.candidate_id == candidate_id:
            return candidate.source
    return None


def _candidate_depth(candidate_id: str | None, trial_by_id: dict[str, Any]) -> int | None:
    if candidate_id is None or candidate_id not in trial_by_id:
        return None
    depth = 0
    current = trial_by_id[candidate_id]
    seen = {candidate_id}
    while current.candidate.parent_candidate_id is not None:
        parent_id = current.candidate.parent_candidate_id
        if parent_id in seen or parent_id not in trial_by_id:
            break
        seen.add(parent_id)
        depth += 1
        current = trial_by_id[parent_id]
    return depth


def _candidate_lineage(candidate_id: str | None, trial_by_id: dict[str, Any]) -> list[str]:
    if candidate_id is None or candidate_id not in trial_by_id:
        return []
    lineage = [candidate_id]
    current = trial_by_id[candidate_id]
    seen = {candidate_id}
    while current.candidate.parent_candidate_id is not None:
        parent_id = current.candidate.parent_candidate_id
        if parent_id in seen or parent_id not in trial_by_id:
            break
        lineage.append(parent_id)
        seen.add(parent_id)
        current = trial_by_id[parent_id]
    return list(reversed(lineage))


def _provider_accounting_label(
    *,
    provider_policy_candidate_count: int,
    provider_policy_accepted_trial_count: int,
    accepted_trial_count: int,
    best_candidate_source: str | None,
) -> str:
    """Classify whether a case is a clean provider success or a fallback success."""
    if provider_policy_candidate_count <= 0:
        return "no_provider_policy"
    if accepted_trial_count <= 0:
        return "provider_policy_present_no_validated_success"
    if provider_policy_accepted_trial_count <= 0:
        return "deterministic_fallback_validated_success_after_provider"
    if best_candidate_source == "provider_policy":
        return "clean_provider_policy_best_validated_success"
    return "provider_policy_validated_but_not_best_cost"


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _safe_mean(values: list[float | None]) -> float | None:
    clean = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    return mean(clean) if clean else None


def _safe_median(values: list[float | None]) -> float | None:
    clean = sorted(float(value) for value in values if value is not None and math.isfinite(float(value)))
    if not clean:
        return None
    middle = len(clean) // 2
    if len(clean) % 2 == 1:
        return clean[middle]
    return (clean[middle - 1] + clean[middle]) / 2.0


def _fmt(value: float | None) -> str:
    if value is None:
        return ""
    return f"{value:.6g}"

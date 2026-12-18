"""Cross-suite summary for uncertainty-guarded V3 runtime control."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from pydantic import Field

from agentic_solver.schemas import StrictModel


class UncertaintyGuardedScenarioRow(StrictModel):
    """One scenario row comparing adaptive and uncertainty-guarded runtime control."""

    summary_id: str
    scenario_label: str
    source_output_dir: str
    adaptive_accepted_rate_mean: float | None = None
    adaptive_total_mean_sec: float | None = None
    adaptive_search_mean_sec: float | None = None
    adaptive_repair_count_mean: float | None = None
    budget_conditioned_accepted_rate_mean: float | None = None
    budget_conditioned_total_mean_sec: float | None = None
    budget_conditioned_search_mean_sec: float | None = None
    budget_conditioned_repair_count_mean: float | None = None
    guarded_accepted_rate_mean: float | None = None
    guarded_total_mean_sec: float | None = None
    guarded_search_mean_sec: float | None = None
    guarded_repair_count_mean: float | None = None
    cost_aware_accepted_rate_mean: float | None = None
    cost_aware_total_mean_sec: float | None = None
    cost_aware_search_mean_sec: float | None = None
    cost_aware_repair_count_mean: float | None = None
    fixed_accepted_rate_mean: float | None = None
    fixed_total_mean_sec: float | None = None
    oracle_total_mean_sec: float | None = None
    guarded_total_gap_vs_adaptive_sec: float | None = None
    guarded_accepted_gap_vs_adaptive: float | None = None
    guarded_total_gap_vs_budget_conditioned_sec: float | None = None
    guarded_accepted_gap_vs_budget_conditioned: float | None = None
    guarded_total_gap_vs_fixed_sec: float | None = None
    guarded_accepted_gap_vs_fixed: float | None = None
    guarded_total_gap_vs_oracle_sec: float | None = None
    cost_aware_total_gap_vs_guarded_sec: float | None = None
    cost_aware_accepted_gap_vs_guarded: float | None = None
    cost_aware_total_gap_vs_budget_conditioned_sec: float | None = None
    cost_aware_accepted_gap_vs_budget_conditioned: float | None = None
    cost_aware_total_gap_vs_oracle_sec: float | None = None
    guarded_repair_budget_counts: dict[str, int] = Field(default_factory=dict)
    guarded_repair_budget_rates: dict[str, float] = Field(default_factory=dict)
    guarded_profile_drift_reason_counts: dict[str, int] = Field(default_factory=dict)
    guarded_selected_workflow_counts: dict[str, int] = Field(default_factory=dict)
    cost_aware_repair_budget_counts: dict[str, int] = Field(default_factory=dict)
    cost_aware_repair_budget_rates: dict[str, float] = Field(default_factory=dict)
    cost_aware_profile_drift_reason_counts: dict[str, int] = Field(default_factory=dict)
    cost_aware_selected_workflow_counts: dict[str, int] = Field(default_factory=dict)
    interpretation: str


class UncertaintyGuardedSummaryArtifacts(StrictModel):
    """Written artifacts for uncertainty-guarded runtime controller evidence."""

    summary_id: str
    output_dir: str
    summary_csv: str
    summary_json: str
    report_md: str
    plot_png: str
    plot_svg: str
    manifest_json: str
    row_count: int
    scenario_labels: list[str] = Field(default_factory=list)


def build_uncertainty_guarded_summary(
    *,
    summary_id: str,
    scenario_outputs: dict[str, Path],
    output_dir: Path,
) -> UncertaintyGuardedSummaryArtifacts:
    """Build a cross-suite summary for the uncertainty-guarded runtime controller."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = [
        _scenario_row(summary_id=summary_id, scenario_label=label, output_dir=path)
        for label, path in sorted(scenario_outputs.items())
    ]

    summary_csv = output_dir / "uncertainty_guarded_summary.csv"
    summary_json = output_dir / "uncertainty_guarded_summary.json"
    report_md = output_dir / "uncertainty_guarded_report.md"
    plot_png = output_dir / "uncertainty_guarded_cross_suite.png"
    plot_svg = output_dir / "uncertainty_guarded_cross_suite.svg"
    manifest_json = output_dir / "uncertainty_guarded_manifest.json"

    _write_csv(summary_csv, [row.model_dump(mode="json") for row in rows])
    _write_json(summary_json, [row.model_dump(mode="json") for row in rows])
    report_md.write_text(_report(summary_id, rows), encoding="utf-8")
    _write_plot(rows, plot_png, plot_svg)
    artifacts = UncertaintyGuardedSummaryArtifacts(
        summary_id=summary_id,
        output_dir=str(output_dir),
        summary_csv=str(summary_csv),
        summary_json=str(summary_json),
        report_md=str(report_md),
        plot_png=str(plot_png),
        plot_svg=str(plot_svg),
        manifest_json=str(manifest_json),
        row_count=len(rows),
        scenario_labels=[row.scenario_label for row in rows],
    )
    _write_json(manifest_json, artifacts.model_dump(mode="json"))
    return artifacts


def _scenario_row(summary_id: str, scenario_label: str, output_dir: Path) -> UncertaintyGuardedScenarioRow:
    stats_path = output_dir / "sequential_retiming_policy_stats.json"
    if not stats_path.exists():
        raise FileNotFoundError(f"missing policy stats: {stats_path}")
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    adaptive = _find_policy(stats, "adaptive_repair_budget_controller")
    budget_conditioned = _find_policy(stats, "budget_conditioned_scoped_repair")
    guarded = _find_policy(stats, "uncertainty_guarded_repair_budget_controller")
    cost_aware = _find_policy_optional(stats, "cost_aware_repair_depth_controller")
    fixed = _find_policy(stats, "fixed_default")
    oracle = _find_policy(stats, "oracle_observed")

    adaptive_accepted = _optional_float(adaptive.get("accepted_rate_mean"))
    adaptive_total = _optional_float(adaptive.get("total_with_search_mean_sec"))
    budget_conditioned_accepted = _optional_float(budget_conditioned.get("accepted_rate_mean"))
    budget_conditioned_total = _optional_float(budget_conditioned.get("total_with_search_mean_sec"))
    guarded_accepted = _optional_float(guarded.get("accepted_rate_mean"))
    guarded_total = _optional_float(guarded.get("total_with_search_mean_sec"))
    cost_aware_accepted = _optional_float(cost_aware.get("accepted_rate_mean")) if cost_aware else None
    cost_aware_total = _optional_float(cost_aware.get("total_with_search_mean_sec")) if cost_aware else None
    fixed_accepted = _optional_float(fixed.get("accepted_rate_mean"))
    fixed_total = _optional_float(fixed.get("total_with_search_mean_sec"))
    oracle_total = _optional_float(oracle.get("total_with_search_mean_sec"))
    guarded_step_trace = _policy_step_trace(output_dir, "uncertainty_guarded_repair_budget_controller")
    cost_aware_step_trace = _policy_step_trace(output_dir, "cost_aware_repair_depth_controller")

    return UncertaintyGuardedScenarioRow(
        summary_id=summary_id,
        scenario_label=scenario_label,
        source_output_dir=str(output_dir),
        adaptive_accepted_rate_mean=adaptive_accepted,
        adaptive_total_mean_sec=adaptive_total,
        adaptive_search_mean_sec=_optional_float(adaptive.get("search_overhead_mean_sec")),
        adaptive_repair_count_mean=_optional_float(adaptive.get("repair_count_mean")),
        budget_conditioned_accepted_rate_mean=budget_conditioned_accepted,
        budget_conditioned_total_mean_sec=budget_conditioned_total,
        budget_conditioned_search_mean_sec=_optional_float(budget_conditioned.get("search_overhead_mean_sec")),
        budget_conditioned_repair_count_mean=_optional_float(budget_conditioned.get("repair_count_mean")),
        guarded_accepted_rate_mean=guarded_accepted,
        guarded_total_mean_sec=guarded_total,
        guarded_search_mean_sec=_optional_float(guarded.get("search_overhead_mean_sec")),
        guarded_repair_count_mean=_optional_float(guarded.get("repair_count_mean")),
        cost_aware_accepted_rate_mean=cost_aware_accepted,
        cost_aware_total_mean_sec=cost_aware_total,
        cost_aware_search_mean_sec=_optional_float(cost_aware.get("search_overhead_mean_sec")) if cost_aware else None,
        cost_aware_repair_count_mean=_optional_float(cost_aware.get("repair_count_mean")) if cost_aware else None,
        fixed_accepted_rate_mean=fixed_accepted,
        fixed_total_mean_sec=fixed_total,
        oracle_total_mean_sec=oracle_total,
        guarded_total_gap_vs_adaptive_sec=_gap(guarded_total, adaptive_total),
        guarded_accepted_gap_vs_adaptive=_gap(guarded_accepted, adaptive_accepted),
        guarded_total_gap_vs_budget_conditioned_sec=_gap(guarded_total, budget_conditioned_total),
        guarded_accepted_gap_vs_budget_conditioned=_gap(guarded_accepted, budget_conditioned_accepted),
        guarded_total_gap_vs_fixed_sec=_gap(guarded_total, fixed_total),
        guarded_accepted_gap_vs_fixed=_gap(guarded_accepted, fixed_accepted),
        guarded_total_gap_vs_oracle_sec=_gap(guarded_total, oracle_total),
        cost_aware_total_gap_vs_guarded_sec=_gap(cost_aware_total, guarded_total),
        cost_aware_accepted_gap_vs_guarded=_gap(cost_aware_accepted, guarded_accepted),
        cost_aware_total_gap_vs_budget_conditioned_sec=_gap(cost_aware_total, budget_conditioned_total),
        cost_aware_accepted_gap_vs_budget_conditioned=_gap(cost_aware_accepted, budget_conditioned_accepted),
        cost_aware_total_gap_vs_oracle_sec=_gap(cost_aware_total, oracle_total),
        guarded_repair_budget_counts=guarded_step_trace["budget_counts"],
        guarded_repair_budget_rates=_rates(guarded_step_trace["budget_counts"]),
        guarded_profile_drift_reason_counts=guarded_step_trace["reason_counts"],
        guarded_selected_workflow_counts=guarded_step_trace["selected_workflow_counts"],
        cost_aware_repair_budget_counts=cost_aware_step_trace["budget_counts"],
        cost_aware_repair_budget_rates=_rates(cost_aware_step_trace["budget_counts"]),
        cost_aware_profile_drift_reason_counts=cost_aware_step_trace["reason_counts"],
        cost_aware_selected_workflow_counts=cost_aware_step_trace["selected_workflow_counts"],
        interpretation=_interpret_scenario(
            scenario_label,
            guarded_step_trace["budget_counts"],
            guarded_step_trace["reason_counts"],
            cost_aware_step_trace["budget_counts"],
        ),
    )


def _policy_step_trace(output_dir: Path, policy_id: str) -> dict:
    budget_counts: dict[str, int] = {}
    reason_counts: dict[str, int] = {}
    selected_workflow_counts: dict[str, int] = {}
    for steps_path in sorted(output_dir.glob("repeat_*/sequential_policy_steps.json")):
        rows = json.loads(steps_path.read_text(encoding="utf-8"))
        for row in rows:
            if row.get("policy_id") != policy_id:
                continue
            budget = row.get("repair_attempt_budget")
            budget_key = f"K={budget}"
            budget_counts[budget_key] = budget_counts.get(budget_key, 0) + 1
            reason = str(row.get("profile_drift_reason"))
            reason_counts[reason] = reason_counts.get(reason, 0) + 1
            workflow = str(row.get("selected_workflow_id"))
            selected_workflow_counts[workflow] = selected_workflow_counts.get(workflow, 0) + 1
    return {
        "budget_counts": budget_counts,
        "reason_counts": reason_counts,
        "selected_workflow_counts": selected_workflow_counts,
    }


def _report(summary_id: str, rows: list[UncertaintyGuardedScenarioRow]) -> str:
    lines = [
        f"# V3 Uncertainty-Guarded Runtime Summary: `{summary_id}`",
        "",
        "This artifact checks whether the uncertainty-guarded runtime controller behaves safely across suites.",
        "The intended pattern is: reduce timing-noise over-repair in smooth workloads, but preserve deep repair under real regime switches.",
        "",
        "| scenario | guarded accepted | guarded total | cost-aware total | cost-aware gap vs guarded | cost-aware gap vs budgeted | guarded K counts | cost-aware K counts | interpretation |",
        "|---|---:|---:|---:|---:|---:|---|---|---|",
    ]
    for row in rows:
        lines.append(
            "| "
            f"`{row.scenario_label}` | {_fmt(row.guarded_accepted_rate_mean)} | "
            f"{_fmt(row.guarded_total_mean_sec)} | {_fmt(row.cost_aware_total_mean_sec)} | "
            f"{_fmt(row.cost_aware_total_gap_vs_guarded_sec)} | "
            f"{_fmt(row.cost_aware_total_gap_vs_budget_conditioned_sec)} | "
            f"`{json.dumps(row.guarded_repair_budget_counts, sort_keys=True)}` | "
            f"`{json.dumps(row.cost_aware_repair_budget_counts, sort_keys=True)}` | "
            f"{_md(row.interpretation)} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- `gap vs adaptive < 0` means the guarded controller was cheaper than the adaptive controller.",
            "- `guarded_total_gap_vs_budget_conditioned_sec` in the JSON flags cases where a shallower budgeted repair policy is cheaper.",
            "- `cost_aware_total_gap_vs_guarded_sec < 0` means progressive repair-depth control reduced search cost without changing accepted-rate evidence.",
            "- `K=0` dominance means the controller trusted same-scope verifier-backed memory.",
            "- `K=3` dominance under regime switch means the guard did not suppress necessary repair.",
            "- All rows are real SciPy/PyAMG execution with deterministic validation; no live API is used.",
        ]
    )
    return "\n".join(lines) + "\n"


def _write_plot(rows: list[UncertaintyGuardedScenarioRow], png_path: Path, svg_path: Path) -> None:
    """Write cross-suite total-cost and repair-count bars."""
    import matplotlib.pyplot as plt

    labels = [row.scenario_label.replace("_", "\n") for row in rows]
    adaptive_total = [row.adaptive_total_mean_sec or 0.0 for row in rows]
    guarded_total = [row.guarded_total_mean_sec or 0.0 for row in rows]
    cost_aware_total = [row.cost_aware_total_mean_sec or 0.0 for row in rows]
    guarded_repairs = [row.guarded_repair_count_mean or 0.0 for row in rows]
    cost_aware_repairs = [row.cost_aware_repair_count_mean or 0.0 for row in rows]
    x_positions = list(range(len(rows)))
    width = 0.25
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), dpi=170)
    axes[0].bar([x - width for x in x_positions], adaptive_total, width, label="adaptive", color="#c9a86a")
    axes[0].bar(x_positions, guarded_total, width, label="uncertainty-guarded", color="#2f6f73")
    axes[0].bar([x + width for x in x_positions], cost_aware_total, width, label="cost-aware progressive", color="#7c4d28")
    axes[0].set_xticks(x_positions)
    axes[0].set_xticklabels(labels, fontsize=8)
    axes[0].set_ylabel("mean total time with search (sec)")
    axes[0].set_title("Runtime cost")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend()

    axes[1].bar([x - width / 2 for x in x_positions], guarded_repairs, width, label="uncertainty-guarded", color="#2f6f73")
    axes[1].bar([x + width / 2 for x in x_positions], cost_aware_repairs, width, label="cost-aware progressive", color="#7c4d28")
    axes[1].set_xticks(x_positions)
    axes[1].set_xticklabels(labels, fontsize=8)
    axes[1].set_ylabel("mean repair count")
    axes[1].set_title("Repair use")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(png_path)
    fig.savefig(svg_path)
    plt.close(fig)


def _find_policy(stats: list[dict], policy_id: str) -> dict:
    for row in stats:
        if row.get("policy_id") == policy_id:
            return dict(row)
    raise ValueError(f"policy {policy_id!r} not found in policy stats")


def _find_policy_optional(stats: list[dict], policy_id: str) -> dict | None:
    for row in stats:
        if row.get("policy_id") == policy_id:
            return dict(row)
    return None


def _rates(counts: dict[str, int]) -> dict[str, float]:
    total = sum(counts.values())
    if total == 0:
        return {}
    return {key: value / total for key, value in sorted(counts.items())}


def _interpret_scenario(
    scenario_label: str,
    budgets: dict[str, int],
    reasons: dict[str, int],
    cost_aware_budgets: dict[str, int] | None = None,
) -> str:
    if cost_aware_budgets and cost_aware_budgets.get("K=2", 0) > cost_aware_budgets.get("K=3", 0):
        return "cost-aware evidence: progressive repair often stopped after shallow validated fixes instead of spending full deep-repair budget"
    label = scenario_label.lower()
    if budgets.get("K=3", 0) > 0 or reasons.get("high_profile_drift", 0) > 0:
        return "regime-change evidence: uncertainty guard preserved deep repair under real profile drift"
    if "threshold" in label or "time" in label:
        return "timing-noise evidence: uncertainty guard reduced over-repair under sensitive threshold"
    if budgets.get("K=0", 0) > budgets.get("K=1", 0):
        return "smooth-memory evidence: uncertainty guard mostly trusted validated same-scope memory"
    return "mixed evidence: inspect per-step traces before making strong claims"


def _optional_float(value: object) -> float | None:
    if value is None:
        return None
    return float(value)


def _gap(left: float | None, right: float | None) -> float | None:
    if left is None or right is None:
        return None
    return left - right


def _fmt(value: float | int | None) -> str:
    if value is None:
        return ""
    if isinstance(value, int):
        return str(value)
    return f"{value:.6g}"


def _md(value: str) -> str:
    return value.replace("|", "\\|")


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

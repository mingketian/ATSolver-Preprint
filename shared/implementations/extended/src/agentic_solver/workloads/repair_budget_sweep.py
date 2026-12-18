"""Aggregate V3 repair-budget retiming outputs into a success-cost Pareto view."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from pydantic import Field

from agentic_solver.schemas import StrictModel
from agentic_solver.tracing.redaction import redact_value


class RepairBudgetSweepRow(StrictModel):
    """One repair-attempt budget point extracted from a retiming output."""

    sweep_id: str
    repair_attempt_budget: int
    source_output_dir: str
    accepted_rate_mean: float | None = None
    total_with_search_mean_sec: float | None = None
    total_with_search_ci95_low_sec: float | None = None
    total_with_search_ci95_high_sec: float | None = None
    deployment_mean_sec: float | None = None
    search_overhead_mean_sec: float | None = None
    repair_count_mean: float | None = None
    memory_used_count_mean: float | None = None
    scoped_baseline_accepted_rate_mean: float | None = None
    scoped_baseline_total_mean_sec: float | None = None
    accepted_rate_gap_vs_scoped: float | None = None
    total_gap_vs_scoped_sec: float | None = None
    pareto_efficient: bool = False


class RepairBudgetSweepArtifacts(StrictModel):
    """Written artifacts for a repair-budget sweep."""

    sweep_id: str
    output_dir: str
    summary_csv: str
    summary_json: str
    report_md: str
    pareto_plot_png: str
    pareto_plot_svg: str
    manifest_json: str
    row_count: int
    budgets: list[int] = Field(default_factory=list)


def build_repair_budget_sweep(
    *,
    sweep_id: str,
    budget_outputs: dict[int, Path],
    output_dir: Path,
) -> RepairBudgetSweepArtifacts:
    """Build a success-cost Pareto artifact from repeated repair-budget retiming outputs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = [_row_from_retiming_output(sweep_id, budget, path) for budget, path in sorted(budget_outputs.items())]
    rows = _mark_pareto(rows)

    summary_csv = output_dir / "repair_budget_sweep_summary.csv"
    summary_json = output_dir / "repair_budget_sweep_summary.json"
    report_md = output_dir / "repair_budget_sweep_report.md"
    plot_png = output_dir / "repair_budget_sweep_pareto.png"
    plot_svg = output_dir / "repair_budget_sweep_pareto.svg"
    manifest_json = output_dir / "repair_budget_sweep_manifest.json"

    _write_csv(summary_csv, [row.model_dump(mode="json") for row in rows])
    _write_json(summary_json, [row.model_dump(mode="json") for row in rows])
    report_md.write_text(_sweep_report(sweep_id, rows), encoding="utf-8")
    _write_pareto_plot(rows, plot_png, plot_svg)

    artifacts = RepairBudgetSweepArtifacts(
        sweep_id=sweep_id,
        output_dir=str(output_dir),
        summary_csv=str(summary_csv),
        summary_json=str(summary_json),
        report_md=str(report_md),
        pareto_plot_png=str(plot_png),
        pareto_plot_svg=str(plot_svg),
        manifest_json=str(manifest_json),
        row_count=len(rows),
        budgets=[row.repair_attempt_budget for row in rows],
    )
    _write_json(manifest_json, artifacts.model_dump(mode="json"))
    return artifacts


def _row_from_retiming_output(sweep_id: str, repair_attempt_budget: int, output_dir: Path) -> RepairBudgetSweepRow:
    """Extract one budget-conditioned policy row and scoped baseline row from a retiming output."""
    stats_path = output_dir / "sequential_retiming_policy_stats.json"
    if not stats_path.exists():
        raise FileNotFoundError(f"missing retiming policy stats: {stats_path}")
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    target = _find_policy(stats, "budget_conditioned_scoped_repair")
    scoped = _find_policy(stats, "scoped_memory_bounded_repair")
    accepted = _optional_float(target.get("accepted_rate_mean"))
    total = _optional_float(target.get("total_with_search_mean_sec"))
    scoped_accepted = _optional_float(scoped.get("accepted_rate_mean"))
    scoped_total = _optional_float(scoped.get("total_with_search_mean_sec"))
    return RepairBudgetSweepRow(
        sweep_id=sweep_id,
        repair_attempt_budget=repair_attempt_budget,
        source_output_dir=str(output_dir),
        accepted_rate_mean=accepted,
        total_with_search_mean_sec=total,
        total_with_search_ci95_low_sec=_optional_float(target.get("total_with_search_ci95_low_sec")),
        total_with_search_ci95_high_sec=_optional_float(target.get("total_with_search_ci95_high_sec")),
        deployment_mean_sec=_optional_float(target.get("deployment_mean_sec")),
        search_overhead_mean_sec=_optional_float(target.get("search_overhead_mean_sec")),
        repair_count_mean=_optional_float(target.get("repair_count_mean")),
        memory_used_count_mean=_optional_float(target.get("memory_used_count_mean")),
        scoped_baseline_accepted_rate_mean=scoped_accepted,
        scoped_baseline_total_mean_sec=scoped_total,
        accepted_rate_gap_vs_scoped=(accepted - scoped_accepted)
        if accepted is not None and scoped_accepted is not None
        else None,
        total_gap_vs_scoped_sec=(total - scoped_total) if total is not None and scoped_total is not None else None,
    )


def _find_policy(stats: list[dict], policy_id: str) -> dict:
    for row in stats:
        if row.get("policy_id") == policy_id:
            return dict(row)
    raise ValueError(f"policy {policy_id!r} not found in retiming stats")


def _mark_pareto(rows: list[RepairBudgetSweepRow]) -> list[RepairBudgetSweepRow]:
    """Mark success-cost Pareto efficient points where higher accepted rate and lower total cost are better."""
    output: list[RepairBudgetSweepRow] = []
    for row in rows:
        dominated = False
        for other in rows:
            if other is row:
                continue
            if None in {
                row.accepted_rate_mean,
                row.total_with_search_mean_sec,
                other.accepted_rate_mean,
                other.total_with_search_mean_sec,
            }:
                continue
            no_worse = (
                other.accepted_rate_mean >= row.accepted_rate_mean
                and other.total_with_search_mean_sec <= row.total_with_search_mean_sec
            )
            strictly_better = (
                other.accepted_rate_mean > row.accepted_rate_mean
                or other.total_with_search_mean_sec < row.total_with_search_mean_sec
            )
            if no_worse and strictly_better:
                dominated = True
                break
        output.append(row.model_copy(update={"pareto_efficient": not dominated}))
    return output


def _sweep_report(sweep_id: str, rows: list[RepairBudgetSweepRow]) -> str:
    lines = [
        f"# V3 Repair-Budget Sweep: `{sweep_id}`",
        "",
        "This artifact compares strict and wider repair-attempt budgets for `budget_conditioned_scoped_repair`.",
        "All source rows come from repeated SciPy/PyAMG execution and deterministic validation.",
        "",
        "| K | accepted mean | total mean | total 95% CI | search mean | gap vs scoped accepted | gap vs scoped total | Pareto |",
        "|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            "| "
            f"{row.repair_attempt_budget} | {_fmt(row.accepted_rate_mean)} | "
            f"{_fmt(row.total_with_search_mean_sec)} | "
            f"[{_fmt(row.total_with_search_ci95_low_sec)}, {_fmt(row.total_with_search_ci95_high_sec)}] | "
            f"{_fmt(row.search_overhead_mean_sec)} | {_fmt(row.accepted_rate_gap_vs_scoped)} | "
            f"{_fmt(row.total_gap_vs_scoped_sec)} | {row.pareto_efficient} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- Smaller K means tighter repair budget and lower search overhead.",
            "- Larger K can recover more regime-switch failures but spends more search cost.",
            "- Pareto-efficient rows are not dominated by another K in both accepted rate and total cost.",
            "- This is a policy-control result: budget changes the agent's repair breadth, not only the report text.",
        ]
    )
    return "\n".join(lines) + "\n"


def _write_pareto_plot(rows: list[RepairBudgetSweepRow], png_path: Path, svg_path: Path) -> None:
    """Write a success-cost Pareto plot for repair-attempt budget choices."""
    import matplotlib.pyplot as plt

    x = [row.total_with_search_mean_sec or 0.0 for row in rows]
    y = [row.accepted_rate_mean or 0.0 for row in rows]
    labels = [f"K={row.repair_attempt_budget}" for row in rows]
    colors = ["#2f6f73" if row.pareto_efficient else "#c9a86a" for row in rows]

    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    ax.scatter(x, y, s=110, c=colors, edgecolor="#1f2933", linewidth=0.8)
    for x_value, y_value, label in zip(x, y, labels, strict=True):
        ax.annotate(label, (x_value, y_value), xytext=(7, 6), textcoords="offset points")
    ax.set_xlabel("mean total cost with search (sec)")
    ax.set_ylabel("accepted-rate mean")
    ax.set_title("Repair-attempt budget success-cost frontier")
    ax.set_ylim(-0.05, 1.05)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(png_path, dpi=180)
    fig.savefig(svg_path)
    plt.close(fig)


def _write_json(path: Path, payload) -> None:
    path.write_text(json.dumps(redact_value(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _csv_value(row.get(key)) for key in fieldnames})


def _csv_value(value) -> str | int | float | bool | None:
    if isinstance(value, (dict, list)):
        return json.dumps(value, sort_keys=True)
    return value


def _optional_float(value) -> float | None:
    if value is None:
        return None
    return float(value)


def _fmt(value: float | None) -> str:
    if value is None:
        return "NA"
    return f"{value:.6g}"

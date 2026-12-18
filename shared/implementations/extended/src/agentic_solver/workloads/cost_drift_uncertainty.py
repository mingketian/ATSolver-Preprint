"""Uncertainty-aware cost-drift audit for repeated V3 adaptive traces."""

from __future__ import annotations

import csv
import json
import math
import statistics
from pathlib import Path

from pydantic import Field

from agentic_solver.schemas import StrictModel


class CostDriftUncertaintyStepRow(StrictModel):
    """One repeated step-level cost-drift uncertainty estimate."""

    audit_id: str
    scenario_label: str
    step_index: int
    case_id: str
    repeat_count: int
    ratio_mean: float | None = None
    ratio_std: float | None = None
    ratio_ci95_low: float | None = None
    ratio_ci95_high: float | None = None
    bounded_log_mean: float | None = None
    bounded_log_ci95_low: float | None = None
    bounded_log_ci95_high: float | None = None
    uncertainty_adjusted_cost_drift: float | None = None
    raw_any_regression_confident: bool = False
    stale_regression_confident: bool = False
    observed_repair_budget_counts: dict[str, int] = Field(default_factory=dict)
    observed_reason_counts: dict[str, int] = Field(default_factory=dict)


class CostDriftUncertaintyScenarioRow(StrictModel):
    """Scenario-level uncertainty-aware cost-drift summary."""

    audit_id: str
    scenario_label: str
    source_output_dir: str
    step_count: int
    ratio_step_count: int
    mean_ratio_mean: float | None = None
    mean_bounded_log: float | None = None
    mean_uncertainty_adjusted_cost_drift: float | None = None
    any_regression_confident_rate: float | None = None
    stale_regression_confident_rate: float | None = None
    interpretation: str


class CostDriftUncertaintyArtifacts(StrictModel):
    """Written artifacts for uncertainty-aware cost-drift evidence."""

    audit_id: str
    output_dir: str
    step_rows_csv: str
    step_rows_json: str
    scenario_rows_csv: str
    scenario_rows_json: str
    report_md: str
    plot_png: str
    plot_svg: str
    manifest_json: str
    step_row_count: int
    scenario_row_count: int
    scenario_labels: list[str] = Field(default_factory=list)


def build_cost_drift_uncertainty_audit(
    *,
    audit_id: str,
    scenario_outputs: dict[str, Path],
    output_dir: Path,
    stale_cost_multiplier: float = 2.0,
) -> CostDriftUncertaintyArtifacts:
    """Build uncertainty-aware cost-drift artifacts from repeated adaptive traces."""
    output_dir.mkdir(parents=True, exist_ok=True)
    step_rows: list[CostDriftUncertaintyStepRow] = []
    for label, path in sorted(scenario_outputs.items()):
        step_rows.extend(
            _scenario_step_rows(
                audit_id=audit_id,
                scenario_label=label,
                output_dir=path,
                stale_cost_multiplier=stale_cost_multiplier,
            )
        )
    scenario_rows = [
        _scenario_summary(
            audit_id=audit_id,
            scenario_label=label,
            output_dir=path,
            step_rows=[row for row in step_rows if row.scenario_label == label],
        )
        for label, path in sorted(scenario_outputs.items())
    ]

    step_rows_csv = output_dir / "cost_drift_uncertainty_step_rows.csv"
    step_rows_json = output_dir / "cost_drift_uncertainty_step_rows.json"
    scenario_rows_csv = output_dir / "cost_drift_uncertainty_scenario_rows.csv"
    scenario_rows_json = output_dir / "cost_drift_uncertainty_scenario_rows.json"
    report_md = output_dir / "cost_drift_uncertainty_report.md"
    plot_png = output_dir / "cost_drift_uncertainty_plot.png"
    plot_svg = output_dir / "cost_drift_uncertainty_plot.svg"
    manifest_json = output_dir / "cost_drift_uncertainty_manifest.json"

    _write_csv(step_rows_csv, [row.model_dump(mode="json") for row in step_rows])
    _write_json(step_rows_json, [row.model_dump(mode="json") for row in step_rows])
    _write_csv(scenario_rows_csv, [row.model_dump(mode="json") for row in scenario_rows])
    _write_json(scenario_rows_json, [row.model_dump(mode="json") for row in scenario_rows])
    report_md.write_text(_report(audit_id, scenario_rows, stale_cost_multiplier), encoding="utf-8")
    _write_plot(scenario_rows, plot_png, plot_svg)

    artifacts = CostDriftUncertaintyArtifacts(
        audit_id=audit_id,
        output_dir=str(output_dir),
        step_rows_csv=str(step_rows_csv),
        step_rows_json=str(step_rows_json),
        scenario_rows_csv=str(scenario_rows_csv),
        scenario_rows_json=str(scenario_rows_json),
        report_md=str(report_md),
        plot_png=str(plot_png),
        plot_svg=str(plot_svg),
        manifest_json=str(manifest_json),
        step_row_count=len(step_rows),
        scenario_row_count=len(scenario_rows),
        scenario_labels=[row.scenario_label for row in scenario_rows],
    )
    _write_json(manifest_json, artifacts.model_dump(mode="json"))
    return artifacts


def _scenario_step_rows(
    *,
    audit_id: str,
    scenario_label: str,
    output_dir: Path,
    stale_cost_multiplier: float,
) -> list[CostDriftUncertaintyStepRow]:
    """Aggregate adaptive-controller cost ratios by sequence step across repeats."""
    grouped: dict[tuple[int, str], list[dict]] = {}
    for steps_path in sorted(output_dir.glob("repeat_*/sequential_policy_steps.json")):
        rows = json.loads(steps_path.read_text(encoding="utf-8"))
        for row in rows:
            if row.get("policy_id") != "adaptive_repair_budget_controller":
                continue
            if row.get("profile_cost_ratio") is None:
                continue
            key = (int(row["step_index"]), str(row["case_id"]))
            grouped.setdefault(key, []).append(row)

    step_rows: list[CostDriftUncertaintyStepRow] = []
    for (step_index, case_id), rows in sorted(grouped.items()):
        ratios = [float(row["profile_cost_ratio"]) for row in rows]
        bounded = [_bounded_log(ratio, stale_cost_multiplier) for ratio in ratios]
        ratio_ci = _ci95(ratios)
        bounded_ci = _ci95(bounded)
        conservative_ratio = max(1.0, ratio_ci[0]) if ratio_ci[0] is not None else None
        uncertainty_component = (
            _bounded_log(conservative_ratio, stale_cost_multiplier)
            if conservative_ratio is not None
            else None
        )
        budget_counts: dict[str, int] = {}
        reason_counts: dict[str, int] = {}
        for row in rows:
            budget_key = f"K={row.get('repair_attempt_budget')}"
            budget_counts[budget_key] = budget_counts.get(budget_key, 0) + 1
            reason = row.get("profile_drift_reason")
            if reason:
                reason_counts[str(reason)] = reason_counts.get(str(reason), 0) + 1
        step_rows.append(
            CostDriftUncertaintyStepRow(
                audit_id=audit_id,
                scenario_label=scenario_label,
                step_index=step_index,
                case_id=case_id,
                repeat_count=len(rows),
                ratio_mean=_mean(ratios),
                ratio_std=_std(ratios),
                ratio_ci95_low=ratio_ci[0],
                ratio_ci95_high=ratio_ci[1],
                bounded_log_mean=_mean(bounded),
                bounded_log_ci95_low=bounded_ci[0],
                bounded_log_ci95_high=bounded_ci[1],
                uncertainty_adjusted_cost_drift=uncertainty_component,
                raw_any_regression_confident=(ratio_ci[0] is not None and ratio_ci[0] > 1.0),
                stale_regression_confident=(ratio_ci[0] is not None and ratio_ci[0] >= stale_cost_multiplier),
                observed_repair_budget_counts=budget_counts,
                observed_reason_counts=reason_counts,
            )
        )
    return step_rows


def _scenario_summary(
    *,
    audit_id: str,
    scenario_label: str,
    output_dir: Path,
    step_rows: list[CostDriftUncertaintyStepRow],
) -> CostDriftUncertaintyScenarioRow:
    """Summarize uncertainty-aware drift evidence across one scenario."""
    ratio_steps = [row for row in step_rows if row.ratio_mean is not None]
    uncertainty_values = [
        row.uncertainty_adjusted_cost_drift
        for row in ratio_steps
        if row.uncertainty_adjusted_cost_drift is not None
    ]
    any_flags = [1.0 if row.raw_any_regression_confident else 0.0 for row in ratio_steps]
    stale_flags = [1.0 if row.stale_regression_confident else 0.0 for row in ratio_steps]
    return CostDriftUncertaintyScenarioRow(
        audit_id=audit_id,
        scenario_label=scenario_label,
        source_output_dir=str(output_dir),
        step_count=len(step_rows),
        ratio_step_count=len(ratio_steps),
        mean_ratio_mean=_mean([row.ratio_mean for row in ratio_steps if row.ratio_mean is not None]),
        mean_bounded_log=_mean([row.bounded_log_mean for row in ratio_steps if row.bounded_log_mean is not None]),
        mean_uncertainty_adjusted_cost_drift=_mean(uncertainty_values),
        any_regression_confident_rate=_mean(any_flags),
        stale_regression_confident_rate=_mean(stale_flags),
        interpretation=_interpret(ratio_steps, uncertainty_values),
    )


def _bounded_log(ratio: float, stale_cost_multiplier: float) -> float:
    if ratio <= 1.0:
        return 0.0
    denominator = max(math.log(max(stale_cost_multiplier, 1.0 + 1e-9)), 1e-9)
    return min(1.0, max(0.0, math.log(ratio) / denominator))


def _ci95(values: list[float]) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    mean = _mean(values)
    if mean is None:
        return None, None
    if len(values) < 2:
        return mean, mean
    half_width = 1.96 * statistics.stdev(values) / math.sqrt(len(values))
    return mean - half_width, mean + half_width


def _std(values: list[float]) -> float | None:
    if len(values) < 2:
        return 0.0 if values else None
    return statistics.stdev(values)


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def _interpret(
    step_rows: list[CostDriftUncertaintyStepRow],
    uncertainty_values: list[float],
) -> str:
    if not step_rows:
        return "no repeated reusable-memory cost ratios were available"
    confident_stale = sum(1 for row in step_rows if row.stale_regression_confident)
    confident_any = sum(1 for row in step_rows if row.raw_any_regression_confident)
    mean_uncertainty = _mean(uncertainty_values) or 0.0
    if confident_stale:
        return "cost regression remains above stale threshold even after timing uncertainty"
    if confident_any and mean_uncertainty > 0.05:
        return "some cost regression remains after uncertainty adjustment but is below stale threshold"
    return "cost drift is not statistically separable from timing noise at this repeat count"


def _report(
    audit_id: str,
    rows: list[CostDriftUncertaintyScenarioRow],
    stale_cost_multiplier: float,
) -> str:
    lines = [
        f"# V3 Uncertainty-Aware Cost-Drift Audit: `{audit_id}`",
        "",
        "This artifact uses repeated adaptive-controller traces to separate cost drift from timing noise.",
        f"The stale-cost multiplier is `{stale_cost_multiplier}`.",
        "",
        "| scenario | ratio steps | ratio mean | bounded log | uncertainty-adjusted drift | any regression confident | stale confident | interpretation |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            "| "
            f"`{row.scenario_label}` | {row.ratio_step_count} | {_fmt(row.mean_ratio_mean)} | "
            f"{_fmt(row.mean_bounded_log)} | {_fmt(row.mean_uncertainty_adjusted_cost_drift)} | "
            f"{_fmt(row.any_regression_confident_rate)} | {_fmt(row.stale_regression_confident_rate)} | "
            f"{_md(row.interpretation)} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- The uncertainty-adjusted component uses the lower 95% confidence bound of the cost ratio.",
            "- If the lower bound is not above 1.0, cost drift is treated as timing-noise-compatible.",
            "- This audit does not change solver outcomes; it evaluates whether cost-triggered repair evidence is statistically stable.",
        ]
    )
    return "\n".join(lines) + "\n"


def _write_plot(
    rows: list[CostDriftUncertaintyScenarioRow],
    png_path: Path,
    svg_path: Path,
) -> None:
    """Write a scenario-level uncertainty calibration plot."""
    import matplotlib.pyplot as plt

    labels = [row.scenario_label for row in rows]
    bounded = [row.mean_bounded_log or 0.0 for row in rows]
    adjusted = [row.mean_uncertainty_adjusted_cost_drift or 0.0 for row in rows]
    x_positions = list(range(len(labels)))
    width = 0.32

    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    ax.bar([x - width / 2 for x in x_positions], bounded, width, label="mean bounded log", color="#c9a86a")
    ax.bar([x + width / 2 for x in x_positions], adjusted, width, label="uncertainty-adjusted", color="#2f6f73")
    ax.set_xticks(x_positions)
    ax.set_xticklabels(labels, rotation=12, ha="right")
    ax.set_ylabel("cost-drift signal")
    ax.set_title("V3 uncertainty-aware cost-drift audit")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(png_path, dpi=180)
    fig.savefig(svg_path)
    plt.close(fig)


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _fmt(value: float | int | None) -> str:
    if value is None:
        return ""
    if isinstance(value, int):
        return str(value)
    return f"{value:.6g}"


def _md(value: str) -> str:
    return value.replace("|", "\\|")

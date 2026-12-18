"""Cost-drift calibration audit for V3 adaptive repair-budget traces."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

from pydantic import Field

from agentic_solver.schemas import StrictModel


class CostDriftCalibrationRow(StrictModel):
    """One scenario-level comparison of candidate cost-drift calibrations."""

    audit_id: str
    scenario_label: str
    source_output_dir: str
    adaptive_step_count: int
    ratio_count: int
    raw_ratio_mean: float | None = None
    raw_ratio_max: float | None = None
    raw_excess_mean: float | None = None
    bounded_linear_mean: float | None = None
    bounded_linear_saturation_rate: float | None = None
    bounded_log_mean: float | None = None
    bounded_log_saturation_rate: float | None = None
    binary_stale_rate: float | None = None
    chosen_component_mean: float | None = None
    chosen_component_max_abs_gap_vs_bounded_log: float | None = None
    interpretation: str


class CostDriftCalibrationArtifacts(StrictModel):
    """Written artifacts for a cost-drift calibration audit."""

    audit_id: str
    output_dir: str
    calibration_csv: str
    calibration_json: str
    report_md: str
    plot_png: str
    plot_svg: str
    manifest_json: str
    row_count: int
    scenario_labels: list[str] = Field(default_factory=list)


def build_cost_drift_calibration_audit(
    *,
    audit_id: str,
    scenario_outputs: dict[str, Path],
    output_dir: Path,
    stale_cost_multiplier: float = 2.0,
) -> CostDriftCalibrationArtifacts:
    """Compare cost-drift calibration choices from adaptive-controller traces."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = [
        _scenario_row(
            audit_id=audit_id,
            scenario_label=label,
            output_dir=path,
            stale_cost_multiplier=stale_cost_multiplier,
        )
        for label, path in sorted(scenario_outputs.items())
    ]

    calibration_csv = output_dir / "cost_drift_calibration_rows.csv"
    calibration_json = output_dir / "cost_drift_calibration_rows.json"
    report_md = output_dir / "cost_drift_calibration_report.md"
    plot_png = output_dir / "cost_drift_calibration_plot.png"
    plot_svg = output_dir / "cost_drift_calibration_plot.svg"
    manifest_json = output_dir / "cost_drift_calibration_manifest.json"

    _write_csv(calibration_csv, [row.model_dump(mode="json") for row in rows])
    _write_json(calibration_json, [row.model_dump(mode="json") for row in rows])
    report_md.write_text(_report(audit_id, rows, stale_cost_multiplier), encoding="utf-8")
    _write_plot(rows, plot_png, plot_svg)

    artifacts = CostDriftCalibrationArtifacts(
        audit_id=audit_id,
        output_dir=str(output_dir),
        calibration_csv=str(calibration_csv),
        calibration_json=str(calibration_json),
        report_md=str(report_md),
        plot_png=str(plot_png),
        plot_svg=str(plot_svg),
        manifest_json=str(manifest_json),
        row_count=len(rows),
        scenario_labels=[row.scenario_label for row in rows],
    )
    _write_json(manifest_json, artifacts.model_dump(mode="json"))
    return artifacts


def _scenario_row(
    *,
    audit_id: str,
    scenario_label: str,
    output_dir: Path,
    stale_cost_multiplier: float,
) -> CostDriftCalibrationRow:
    """Read adaptive traces and compute calibration statistics for one scenario."""
    ratios: list[float] = []
    chosen_components: list[float] = []
    chosen_gaps: list[float] = []
    adaptive_steps = 0
    for steps_path in sorted(output_dir.glob("repeat_*/sequential_policy_steps.json")):
        rows = json.loads(steps_path.read_text(encoding="utf-8"))
        for row in rows:
            if row.get("policy_id") != "adaptive_repair_budget_controller":
                continue
            adaptive_steps += 1
            ratio = row.get("profile_cost_ratio")
            if ratio is not None:
                ratios.append(float(ratio))
            chosen = row.get("profile_cost_drift_component")
            if chosen is not None:
                chosen_components.append(float(chosen))
            if ratio is not None and chosen is not None:
                chosen_gaps.append(
                    abs(
                        float(chosen)
                        - _bounded_log(float(ratio), stale_cost_multiplier)
                    )
                )

    raw_excess = [_raw_excess(ratio) for ratio in ratios]
    bounded_linear = [_bounded_linear(ratio, stale_cost_multiplier) for ratio in ratios]
    bounded_log = [_bounded_log(ratio, stale_cost_multiplier) for ratio in ratios]
    binary_stale = [1.0 if ratio >= stale_cost_multiplier else 0.0 for ratio in ratios]
    return CostDriftCalibrationRow(
        audit_id=audit_id,
        scenario_label=scenario_label,
        source_output_dir=str(output_dir),
        adaptive_step_count=adaptive_steps,
        ratio_count=len(ratios),
        raw_ratio_mean=_mean(ratios),
        raw_ratio_max=max(ratios) if ratios else None,
        raw_excess_mean=_mean(raw_excess),
        bounded_linear_mean=_mean(bounded_linear),
        bounded_linear_saturation_rate=_saturation_rate(bounded_linear),
        bounded_log_mean=_mean(bounded_log),
        bounded_log_saturation_rate=_saturation_rate(bounded_log),
        binary_stale_rate=_mean(binary_stale),
        chosen_component_mean=_mean(chosen_components),
        chosen_component_max_abs_gap_vs_bounded_log=(
            max(chosen_gaps) if chosen_gaps else None
        ),
        interpretation=_interpret(ratios, bounded_log),
    )


def _raw_excess(ratio: float) -> float:
    return max(0.0, ratio - 1.0)


def _bounded_linear(ratio: float, stale_cost_multiplier: float) -> float:
    if ratio <= 1.0:
        return 0.0
    denominator = max(stale_cost_multiplier - 1.0, 1e-9)
    return min(1.0, max(0.0, (ratio - 1.0) / denominator))


def _bounded_log(ratio: float, stale_cost_multiplier: float) -> float:
    if ratio <= 1.0:
        return 0.0
    denominator = max(math.log(max(stale_cost_multiplier, 1.0 + 1e-9)), 1e-9)
    return min(1.0, max(0.0, math.log(ratio) / denominator))


def _saturation_rate(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(1 for value in values if value >= 1.0) / len(values)


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def _interpret(ratios: list[float], bounded_log: list[float]) -> str:
    if not ratios:
        return "no reusable-memory cost ratios were observed"
    raw_max = max(ratios)
    log_mean = _mean(bounded_log) or 0.0
    if raw_max > 10.0 and log_mean >= 0.5:
        return "large raw ratios are saturated into bounded stale-cost evidence"
    if log_mean < 0.05:
        return "cost evidence is stable; bounded calibration prevents timing noise from driving repair"
    return "mixed cost evidence; inspect per-step traces before making performance claims"


def _report(audit_id: str, rows: list[CostDriftCalibrationRow], stale_cost_multiplier: float) -> str:
    lines = [
        f"# V3 Cost-Drift Calibration Audit: `{audit_id}`",
        "",
        "This artifact compares raw and bounded cost-drift calibrations from adaptive-controller traces.",
        f"The stale-cost multiplier is `{stale_cost_multiplier}`.",
        "",
        "| scenario | ratios | raw ratio mean | raw ratio max | raw excess mean | bounded linear | bounded log | binary stale | chosen mean | max gap vs bounded log | interpretation |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            "| "
            f"`{row.scenario_label}` | {row.ratio_count} | {_fmt(row.raw_ratio_mean)} | "
            f"{_fmt(row.raw_ratio_max)} | {_fmt(row.raw_excess_mean)} | "
            f"{_fmt(row.bounded_linear_mean)} | {_fmt(row.bounded_log_mean)} | "
            f"{_fmt(row.binary_stale_rate)} | {_fmt(row.chosen_component_mean)} | "
            f"{_fmt(row.chosen_component_max_abs_gap_vs_bounded_log)} | "
            f"{_md(row.interpretation)} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- Raw ratios remain useful for debugging, but they can explode when expected cost is tiny.",
            "- Bounded linear and bounded log components are safer public decision signals.",
            "- The current controller uses bounded log scaling; this audit checks that the emitted trace matches that calibration.",
        ]
    )
    return "\n".join(lines) + "\n"


def _write_plot(rows: list[CostDriftCalibrationRow], png_path: Path, svg_path: Path) -> None:
    """Write a comparison plot for calibration means."""
    import matplotlib.pyplot as plt

    labels = [row.scenario_label for row in rows]
    raw_excess = [row.raw_excess_mean or 0.0 for row in rows]
    bounded_linear = [row.bounded_linear_mean or 0.0 for row in rows]
    bounded_log = [row.bounded_log_mean or 0.0 for row in rows]
    x_positions = list(range(len(labels)))
    width = 0.24

    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    ax.bar([x - width for x in x_positions], raw_excess, width, label="raw excess", color="#b65f48")
    ax.bar(x_positions, bounded_linear, width, label="bounded linear", color="#c9a86a")
    ax.bar([x + width for x in x_positions], bounded_log, width, label="bounded log", color="#2f6f73")
    ax.set_xticks(x_positions)
    ax.set_xticklabels(labels, rotation=12, ha="right")
    ax.set_ylabel("mean cost-drift signal")
    ax.set_title("V3 cost-drift calibration audit")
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

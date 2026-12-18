"""Threshold-sensitivity ablation for V3 adaptive repair-budget control."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from pydantic import Field

from agentic_solver.schemas import StrictModel


class ThresholdSensitivityAblationRow(StrictModel):
    """One threshold-sensitivity ablation row."""

    ablation_id: str
    row_id: str
    threshold_label: str
    stale_cost_multiplier: float
    evidence_source: str
    source_output_dir: str
    accepted_rate_mean: float | None = None
    total_with_search_mean_sec: float | None = None
    search_overhead_mean_sec: float | None = None
    repair_count_mean: float | None = None
    repair_rate: float | None = None
    mean_repair_budget: float | None = None
    mean_ratio_mean: float | None = None
    mean_bounded_log: float | None = None
    mean_uncertainty_adjusted_cost_drift: float | None = None
    changed_count: int = 0
    changed_rate: float = 0.0
    reduced_budget_count: int = 0
    increased_budget_count: int = 0
    interpretation: str


class ThresholdSensitivityAblationArtifacts(StrictModel):
    """Written artifacts for threshold sensitivity ablation."""

    ablation_id: str
    output_dir: str
    rows_csv: str
    rows_json: str
    report_md: str
    plot_png: str
    plot_svg: str
    manifest_json: str
    row_count: int
    row_ids: list[str] = Field(default_factory=list)


def build_threshold_sensitivity_ablation(
    *,
    ablation_id: str,
    default_policy_stats_path: Path,
    default_uncertainty_rows_path: Path,
    default_controller_replay_rows_path: Path,
    sensitive_policy_stats_path: Path,
    sensitive_uncertainty_rows_path: Path,
    sensitive_controller_replay_rows_path: Path,
    runtime_guarded_policy_stats_path: Path | None = None,
    output_dir: Path,
    default_threshold: float = 2.0,
    sensitive_threshold: float = 1.01,
) -> ThresholdSensitivityAblationArtifacts:
    """Build a threshold-sensitivity ablation table and figure."""
    output_dir.mkdir(parents=True, exist_ok=True)
    default_stats = _policy_stats(default_policy_stats_path, "adaptive_repair_budget_controller")
    sensitive_stats = _policy_stats(sensitive_policy_stats_path, "adaptive_repair_budget_controller")
    default_uncertainty = _first_row(default_uncertainty_rows_path, preferred_label="time_drift")
    sensitive_uncertainty = _first_row(sensitive_uncertainty_rows_path, preferred_label="low_threshold_time_drift")
    default_replay = _first_row(default_controller_replay_rows_path, preferred_label="time_drift")
    sensitive_replay = _first_row(sensitive_controller_replay_rows_path, preferred_label="low_threshold_time_drift")

    rows = [
        ThresholdSensitivityAblationRow(
            ablation_id=ablation_id,
            row_id="default_threshold_bounded_log_controller",
            threshold_label="default",
            stale_cost_multiplier=default_threshold,
            evidence_source="real_retiming",
            source_output_dir=str(default_policy_stats_path.parent),
            accepted_rate_mean=_optional_float(default_stats.get("accepted_rate_mean")),
            total_with_search_mean_sec=_optional_float(default_stats.get("total_with_search_mean_sec")),
            search_overhead_mean_sec=_optional_float(default_stats.get("search_overhead_mean_sec")),
            repair_count_mean=_optional_float(default_stats.get("repair_count_mean")),
            repair_rate=_repair_rate(default_stats),
            mean_repair_budget=_optional_float(default_replay.get("mean_original_repair_budget")),
            mean_ratio_mean=_optional_float(default_uncertainty.get("mean_ratio_mean")),
            mean_bounded_log=_optional_float(default_uncertainty.get("mean_bounded_log")),
            mean_uncertainty_adjusted_cost_drift=_optional_float(
                default_uncertainty.get("mean_uncertainty_adjusted_cost_drift")
            ),
            interpretation=(
                "Default threshold uses real retiming evidence and avoids over-repair on smooth time drift."
            ),
        ),
        ThresholdSensitivityAblationRow(
            ablation_id=ablation_id,
            row_id="sensitive_threshold_bounded_log_controller",
            threshold_label="sensitive",
            stale_cost_multiplier=sensitive_threshold,
            evidence_source="real_retiming",
            source_output_dir=str(sensitive_policy_stats_path.parent),
            accepted_rate_mean=_optional_float(sensitive_stats.get("accepted_rate_mean")),
            total_with_search_mean_sec=_optional_float(sensitive_stats.get("total_with_search_mean_sec")),
            search_overhead_mean_sec=_optional_float(sensitive_stats.get("search_overhead_mean_sec")),
            repair_count_mean=_optional_float(sensitive_stats.get("repair_count_mean")),
            repair_rate=_repair_rate(sensitive_stats),
            mean_repair_budget=_optional_float(sensitive_replay.get("mean_original_repair_budget")),
            mean_ratio_mean=_optional_float(sensitive_uncertainty.get("mean_ratio_mean")),
            mean_bounded_log=_optional_float(sensitive_uncertainty.get("mean_bounded_log")),
            mean_uncertainty_adjusted_cost_drift=_optional_float(
                sensitive_uncertainty.get("mean_uncertainty_adjusted_cost_drift")
            ),
            changed_count=int(sensitive_replay.get("changed_count") or 0),
            changed_rate=_optional_float(sensitive_replay.get("changed_rate")) or 0.0,
            reduced_budget_count=int(sensitive_replay.get("reduced_budget_count") or 0),
            increased_budget_count=int(sensitive_replay.get("increased_budget_count") or 0),
            interpretation=(
                "Sensitive threshold is real retiming evidence; bounded-log cost drift becomes over-sensitive "
                "to timing noise and triggers extra repair."
            ),
        ),
        ThresholdSensitivityAblationRow(
            ablation_id=ablation_id,
            row_id="sensitive_threshold_uncertainty_aware_replay",
            threshold_label="sensitive",
            stale_cost_multiplier=sensitive_threshold,
            evidence_source="decision_replay_not_runtime",
            source_output_dir=str(sensitive_controller_replay_rows_path.parent),
            accepted_rate_mean=None,
            total_with_search_mean_sec=None,
            search_overhead_mean_sec=None,
            repair_count_mean=None,
            repair_rate=_optional_float(sensitive_replay.get("replay_repair_rate")),
            mean_repair_budget=_optional_float(sensitive_replay.get("mean_replay_repair_budget")),
            mean_ratio_mean=_optional_float(sensitive_uncertainty.get("mean_ratio_mean")),
            mean_bounded_log=_optional_float(sensitive_uncertainty.get("mean_bounded_log")),
            mean_uncertainty_adjusted_cost_drift=_optional_float(
                sensitive_uncertainty.get("mean_uncertainty_adjusted_cost_drift")
            ),
            changed_count=int(sensitive_replay.get("changed_count") or 0),
            changed_rate=_optional_float(sensitive_replay.get("changed_rate")) or 0.0,
            reduced_budget_count=int(sensitive_replay.get("reduced_budget_count") or 0),
            increased_budget_count=int(sensitive_replay.get("increased_budget_count") or 0),
            interpretation=(
                "Uncertainty-aware replay is not a runtime claim; it shows that CI-filtered cost drift would "
                "reduce noise-induced repair breadth under the sensitive threshold."
            ),
        ),
    ]
    if runtime_guarded_policy_stats_path is not None:
        runtime_guarded_stats = _policy_stats(
            runtime_guarded_policy_stats_path,
            "uncertainty_guarded_repair_budget_controller",
        )
        rows.append(
            ThresholdSensitivityAblationRow(
                ablation_id=ablation_id,
                row_id="sensitive_threshold_uncertainty_guarded_runtime",
                threshold_label="sensitive",
                stale_cost_multiplier=sensitive_threshold,
                evidence_source="real_runtime_controller",
                source_output_dir=str(runtime_guarded_policy_stats_path.parent),
                accepted_rate_mean=_optional_float(runtime_guarded_stats.get("accepted_rate_mean")),
                total_with_search_mean_sec=_optional_float(runtime_guarded_stats.get("total_with_search_mean_sec")),
                search_overhead_mean_sec=_optional_float(runtime_guarded_stats.get("search_overhead_mean_sec")),
                repair_count_mean=_optional_float(runtime_guarded_stats.get("repair_count_mean")),
                repair_rate=_repair_rate(runtime_guarded_stats),
                mean_repair_budget=None,
                mean_ratio_mean=_optional_float(sensitive_uncertainty.get("mean_ratio_mean")),
                mean_bounded_log=_optional_float(sensitive_uncertainty.get("mean_bounded_log")),
                mean_uncertainty_adjusted_cost_drift=_optional_float(
                    sensitive_uncertainty.get("mean_uncertainty_adjusted_cost_drift")
                ),
                interpretation=(
                    "Uncertainty-guarded runtime controller is real retiming evidence; it filters small same-profile "
                    "timing noise with a deadband while preserving deterministic validation."
                ),
            )
        )

    rows_csv = output_dir / "threshold_sensitivity_ablation_rows.csv"
    rows_json = output_dir / "threshold_sensitivity_ablation_rows.json"
    report_md = output_dir / "threshold_sensitivity_ablation_report.md"
    plot_png = output_dir / "threshold_sensitivity_ablation_plot.png"
    plot_svg = output_dir / "threshold_sensitivity_ablation_plot.svg"
    manifest_json = output_dir / "threshold_sensitivity_ablation_manifest.json"
    _write_csv(rows_csv, [row.model_dump(mode="json") for row in rows])
    _write_json(rows_json, [row.model_dump(mode="json") for row in rows])
    report_md.write_text(_report(ablation_id, rows), encoding="utf-8")
    _write_plot(rows, plot_png, plot_svg)
    artifacts = ThresholdSensitivityAblationArtifacts(
        ablation_id=ablation_id,
        output_dir=str(output_dir),
        rows_csv=str(rows_csv),
        rows_json=str(rows_json),
        report_md=str(report_md),
        plot_png=str(plot_png),
        plot_svg=str(plot_svg),
        manifest_json=str(manifest_json),
        row_count=len(rows),
        row_ids=[row.row_id for row in rows],
    )
    _write_json(manifest_json, artifacts.model_dump(mode="json"))
    return artifacts


def _policy_stats(path: Path, policy_id: str) -> dict:
    rows = json.loads(path.read_text(encoding="utf-8"))
    for row in rows:
        if row.get("policy_id") == policy_id:
            return dict(row)
    raise ValueError(f"No {policy_id} row found in {path}")


def _first_row(path: Path, preferred_label: str | None = None) -> dict:
    rows = json.loads(path.read_text(encoding="utf-8"))
    if preferred_label is not None:
        for row in rows:
            if row.get("scenario_label") == preferred_label:
                return dict(row)
    if not rows:
        raise ValueError(f"No rows found in {path}")
    return dict(rows[0])


def _repair_rate(stats: dict) -> float | None:
    repair = _optional_float(stats.get("repair_count_mean"))
    steps = _optional_float(stats.get("step_count"))
    if repair is None or steps in (None, 0.0):
        return None
    return repair / steps


def _report(ablation_id: str, rows: list[ThresholdSensitivityAblationRow]) -> str:
    lines = [
        f"# V3 Threshold Sensitivity Ablation: `{ablation_id}`",
        "",
        "This artifact compares default threshold, sensitive threshold, uncertainty-aware replay, "
        "and optionally the deployed uncertainty-guarded runtime controller.",
        "Rows marked `decision_replay_not_runtime` do not claim actual runtime improvement.",
        "Rows marked `real_runtime_controller` are deployed controller evidence from real SciPy/PyAMG execution.",
        "",
        "| row | evidence | threshold | ratio mean | bounded log | uncertainty drift | repair rate | mean K | total sec | search sec | changed | reduced K | interpretation |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            "| "
            f"`{row.row_id}` | `{row.evidence_source}` | {row.stale_cost_multiplier:.6g} | "
            f"{_fmt(row.mean_ratio_mean)} | {_fmt(row.mean_bounded_log)} | "
            f"{_fmt(row.mean_uncertainty_adjusted_cost_drift)} | {_fmt(row.repair_rate)} | "
            f"{_fmt(row.mean_repair_budget)} | {_fmt(row.total_with_search_mean_sec)} | "
            f"{_fmt(row.search_overhead_mean_sec)} | {row.changed_count} | {row.reduced_budget_count} | "
            f"{_md(row.interpretation)} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- Default threshold is the normal operating evidence.",
            "- Sensitive threshold is a robustness stress test that makes timing noise more likely to trigger repair.",
            "- Uncertainty-aware replay shows whether confidence-interval-filtered cost drift would reduce over-repair.",
            "- Uncertainty-guarded runtime, when included, shows whether the same idea survives real controller execution.",
        ]
    )
    return "\n".join(lines) + "\n"


def _write_plot(rows: list[ThresholdSensitivityAblationRow], png_path: Path, svg_path: Path) -> None:
    """Write a compact repair-rate and mean-K ablation plot."""
    import matplotlib.pyplot as plt

    labels = [row.row_id.replace("_", "\n") for row in rows]
    repair_rates = [row.repair_rate or 0.0 for row in rows]
    mean_k = [float("nan") if row.mean_repair_budget is None else row.mean_repair_budget for row in rows]
    x_positions = list(range(len(rows)))
    width = 0.34
    fig, ax = plt.subplots(figsize=(10.5, 5.0))
    ax.bar([x - width / 2 for x in x_positions], repair_rates, width, label="repair rate", color="#c9a86a")
    ax.bar([x + width / 2 for x in x_positions], mean_k, width, label="mean repair budget K", color="#2f6f73")
    ax.set_xticks(x_positions)
    ax.set_xticklabels(labels, rotation=0, ha="center", fontsize=8)
    ax.set_ylabel("rate / mean K")
    ax.set_title("V3 threshold sensitivity ablation")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(png_path, dpi=180)
    fig.savefig(svg_path)
    plt.close(fig)


def _optional_float(value: object) -> float | None:
    if value is None:
        return None
    return float(value)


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
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

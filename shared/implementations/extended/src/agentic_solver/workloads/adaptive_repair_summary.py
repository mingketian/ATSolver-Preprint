"""Summarize adaptive repair-budget controller evidence across workload regimes."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from pydantic import Field

from agentic_solver.schemas import StrictModel
from agentic_solver.tracing.redaction import redact_value


class AdaptiveRepairScenarioRow(StrictModel):
    """One workload-regime summary row for the adaptive repair-budget controller."""

    summary_id: str
    scenario_label: str
    source_output_dir: str
    adaptive_accepted_rate_mean: float | None = None
    adaptive_total_mean_sec: float | None = None
    adaptive_total_ci95_low_sec: float | None = None
    adaptive_total_ci95_high_sec: float | None = None
    adaptive_search_mean_sec: float | None = None
    adaptive_deployment_mean_sec: float | None = None
    fixed_k1_accepted_rate_mean: float | None = None
    fixed_k1_total_mean_sec: float | None = None
    scoped_accepted_rate_mean: float | None = None
    scoped_total_mean_sec: float | None = None
    oracle_total_mean_sec: float | None = None
    adaptive_accepted_gap_vs_fixed_k1: float | None = None
    adaptive_total_gap_vs_fixed_k1_sec: float | None = None
    adaptive_accepted_gap_vs_scoped: float | None = None
    adaptive_total_gap_vs_scoped_sec: float | None = None
    adaptive_total_gap_vs_oracle_sec: float | None = None
    adaptive_repair_budget_counts: dict[str, int] = Field(default_factory=dict)
    adaptive_repair_budget_rates: dict[str, float] = Field(default_factory=dict)
    adaptive_profile_drift_reason_counts: dict[str, int] = Field(default_factory=dict)
    adaptive_profile_drift_score_min: float | None = None
    adaptive_profile_drift_score_mean: float | None = None
    adaptive_profile_drift_score_max: float | None = None
    adaptive_scope_distance_mean: float | None = None
    adaptive_matrix_feature_distance_mean: float | None = None
    adaptive_cost_ratio_mean: float | None = None
    adaptive_cost_drift_component_mean: float | None = None
    scenario_interpretation: str


class AdaptiveRepairSummaryArtifacts(StrictModel):
    """Written artifacts for adaptive repair-budget evidence."""

    summary_id: str
    output_dir: str
    summary_csv: str
    summary_json: str
    report_md: str
    controller_plot_png: str
    controller_plot_svg: str
    manifest_json: str
    row_count: int
    scenario_labels: list[str] = Field(default_factory=list)


def build_adaptive_repair_summary(
    *,
    summary_id: str,
    scenario_outputs: dict[str, Path],
    output_dir: Path,
) -> AdaptiveRepairSummaryArtifacts:
    """Build cross-scenario evidence for the adaptive repair-budget controller."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = [
        _scenario_row(summary_id=summary_id, scenario_label=label, output_dir=path)
        for label, path in sorted(scenario_outputs.items())
    ]

    summary_csv = output_dir / "adaptive_repair_controller_summary.csv"
    summary_json = output_dir / "adaptive_repair_controller_summary.json"
    report_md = output_dir / "adaptive_repair_controller_report.md"
    plot_png = output_dir / "adaptive_repair_controller_costs.png"
    plot_svg = output_dir / "adaptive_repair_controller_costs.svg"
    manifest_json = output_dir / "adaptive_repair_controller_manifest.json"

    _write_csv(summary_csv, [row.model_dump(mode="json") for row in rows])
    _write_json(summary_json, [row.model_dump(mode="json") for row in rows])
    report_md.write_text(_summary_report(summary_id, rows), encoding="utf-8")
    _write_controller_plot(rows, plot_png, plot_svg)

    artifacts = AdaptiveRepairSummaryArtifacts(
        summary_id=summary_id,
        output_dir=str(output_dir),
        summary_csv=str(summary_csv),
        summary_json=str(summary_json),
        report_md=str(report_md),
        controller_plot_png=str(plot_png),
        controller_plot_svg=str(plot_svg),
        manifest_json=str(manifest_json),
        row_count=len(rows),
        scenario_labels=[row.scenario_label for row in rows],
    )
    _write_json(manifest_json, artifacts.model_dump(mode="json"))
    return artifacts


def _scenario_row(summary_id: str, scenario_label: str, output_dir: Path) -> AdaptiveRepairScenarioRow:
    """Read one retiming output and summarize adaptive-controller behavior."""
    stats_path = output_dir / "sequential_retiming_policy_stats.json"
    if not stats_path.exists():
        raise FileNotFoundError(f"missing policy stats: {stats_path}")
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    adaptive = _find_policy(stats, "adaptive_repair_budget_controller")
    fixed_k1 = _find_policy(stats, "budget_conditioned_scoped_repair")
    scoped = _find_policy(stats, "scoped_memory_bounded_repair")
    oracle = _find_policy(stats, "oracle_observed")

    adaptive_accepted = _optional_float(adaptive.get("accepted_rate_mean"))
    adaptive_total = _optional_float(adaptive.get("total_with_search_mean_sec"))
    fixed_accepted = _optional_float(fixed_k1.get("accepted_rate_mean"))
    fixed_total = _optional_float(fixed_k1.get("total_with_search_mean_sec"))
    scoped_accepted = _optional_float(scoped.get("accepted_rate_mean"))
    scoped_total = _optional_float(scoped.get("total_with_search_mean_sec"))
    oracle_total = _optional_float(oracle.get("total_with_search_mean_sec"))
    budget_counts = _adaptive_budget_counts(output_dir)
    budget_rates = _rates(budget_counts)
    drift_summary = _adaptive_drift_summary(output_dir)

    return AdaptiveRepairScenarioRow(
        summary_id=summary_id,
        scenario_label=scenario_label,
        source_output_dir=str(output_dir),
        adaptive_accepted_rate_mean=adaptive_accepted,
        adaptive_total_mean_sec=adaptive_total,
        adaptive_total_ci95_low_sec=_optional_float(adaptive.get("total_with_search_ci95_low_sec")),
        adaptive_total_ci95_high_sec=_optional_float(adaptive.get("total_with_search_ci95_high_sec")),
        adaptive_search_mean_sec=_optional_float(adaptive.get("search_overhead_mean_sec")),
        adaptive_deployment_mean_sec=_optional_float(adaptive.get("deployment_mean_sec")),
        fixed_k1_accepted_rate_mean=fixed_accepted,
        fixed_k1_total_mean_sec=fixed_total,
        scoped_accepted_rate_mean=scoped_accepted,
        scoped_total_mean_sec=scoped_total,
        oracle_total_mean_sec=oracle_total,
        adaptive_accepted_gap_vs_fixed_k1=(adaptive_accepted - fixed_accepted)
        if adaptive_accepted is not None and fixed_accepted is not None
        else None,
        adaptive_total_gap_vs_fixed_k1_sec=(adaptive_total - fixed_total)
        if adaptive_total is not None and fixed_total is not None
        else None,
        adaptive_accepted_gap_vs_scoped=(adaptive_accepted - scoped_accepted)
        if adaptive_accepted is not None and scoped_accepted is not None
        else None,
        adaptive_total_gap_vs_scoped_sec=(adaptive_total - scoped_total)
        if adaptive_total is not None and scoped_total is not None
        else None,
        adaptive_total_gap_vs_oracle_sec=(adaptive_total - oracle_total)
        if adaptive_total is not None and oracle_total is not None
        else None,
        adaptive_repair_budget_counts=budget_counts,
        adaptive_repair_budget_rates=budget_rates,
        adaptive_profile_drift_reason_counts=drift_summary["reason_counts"],
        adaptive_profile_drift_score_min=drift_summary["score_min"],
        adaptive_profile_drift_score_mean=drift_summary["score_mean"],
        adaptive_profile_drift_score_max=drift_summary["score_max"],
        adaptive_scope_distance_mean=drift_summary["scope_distance_mean"],
        adaptive_matrix_feature_distance_mean=drift_summary["matrix_feature_distance_mean"],
        adaptive_cost_ratio_mean=drift_summary["cost_ratio_mean"],
        adaptive_cost_drift_component_mean=drift_summary["cost_drift_component_mean"],
        scenario_interpretation=_interpret_scenario(scenario_label, budget_counts),
    )


def _adaptive_budget_counts(output_dir: Path) -> dict[str, int]:
    """Count adaptive-controller K decisions across all repeat step traces."""
    counts: dict[str, int] = {}
    for steps_path in sorted(output_dir.glob("repeat_*/sequential_policy_steps.json")):
        rows = json.loads(steps_path.read_text(encoding="utf-8"))
        for row in rows:
            if row.get("policy_id") != "adaptive_repair_budget_controller":
                continue
            budget = row.get("repair_attempt_budget")
            key = f"K={budget}"
            counts[key] = counts.get(key, 0) + 1
    return counts


def _adaptive_drift_summary(output_dir: Path) -> dict:
    """Summarize adaptive-controller profile-drift trace fields."""
    reason_counts: dict[str, int] = {}
    scores: list[float] = []
    scope_distances: list[float] = []
    matrix_distances: list[float] = []
    cost_ratios: list[float] = []
    cost_components: list[float] = []
    for steps_path in sorted(output_dir.glob("repeat_*/sequential_policy_steps.json")):
        rows = json.loads(steps_path.read_text(encoding="utf-8"))
        for row in rows:
            if row.get("policy_id") != "adaptive_repair_budget_controller":
                continue
            reason = row.get("profile_drift_reason")
            if reason:
                reason_counts[str(reason)] = reason_counts.get(str(reason), 0) + 1
            score = row.get("profile_drift_score")
            if score is not None:
                scores.append(float(score))
            scope_distance = row.get("profile_scope_distance")
            if scope_distance is not None:
                scope_distances.append(float(scope_distance))
            matrix_distance = row.get("matrix_feature_distance")
            if matrix_distance is not None:
                matrix_distances.append(float(matrix_distance))
            cost_ratio = row.get("profile_cost_ratio")
            if cost_ratio is not None:
                cost_ratios.append(float(cost_ratio))
            cost_component = row.get("profile_cost_drift_component")
            if cost_component is not None:
                cost_components.append(float(cost_component))
    return {
        "reason_counts": reason_counts,
        "score_min": min(scores) if scores else None,
        "score_mean": (sum(scores) / len(scores)) if scores else None,
        "score_max": max(scores) if scores else None,
        "scope_distance_mean": _mean(scope_distances),
        "matrix_feature_distance_mean": _mean(matrix_distances),
        "cost_ratio_mean": _mean(cost_ratios),
        "cost_drift_component_mean": _mean(cost_components),
    }


def _rates(counts: dict[str, int]) -> dict[str, float]:
    total = sum(counts.values())
    if total == 0:
        return {}
    return {key: value / total for key, value in sorted(counts.items())}


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def _interpret_scenario(scenario_label: str, counts: dict[str, int]) -> str:
    """Return a concise scenario-level interpretation from K distribution."""
    label = scenario_label.lower()
    if counts.get("K=3", 0) > counts.get("K=1", 0):
        return "profile-drift/regime-switch behavior: controller spends deeper repair when scope changes"
    if counts.get("K=0", 0) >= max(1, counts.get("K=1", 0)):
        return "smooth-memory behavior: controller mostly trusts same-scope verifier-backed memory"
    if "time" in label or "drift" in label:
        return "smooth-drift behavior: shallow repair is sufficient"
    return "mixed behavior: inspect K distribution and per-step traces"


def _find_policy(stats: list[dict], policy_id: str) -> dict:
    for row in stats:
        if row.get("policy_id") == policy_id:
            return dict(row)
    raise ValueError(f"policy {policy_id!r} not found in policy stats")


def _summary_report(summary_id: str, rows: list[AdaptiveRepairScenarioRow]) -> str:
    lines = [
        f"# V3 Adaptive Repair-Budget Controller Summary: `{summary_id}`",
        "",
        "This artifact aggregates adaptive repair-budget retiming outputs across workload regimes.",
        "All rows are execution-grounded with SciPy/PyAMG and deterministic validation.",
        "",
        "| scenario | adaptive accepted | adaptive total | fixed-K1 accepted | fixed-K1 total | scoped total | gap vs fixed K1 | gap vs scoped | K distribution | drift score | scope dist | matrix dist | cost drift | raw cost ratio | drift reasons | interpretation |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for row in rows:
        lines.append(
            "| "
            f"`{row.scenario_label}` | {_fmt(row.adaptive_accepted_rate_mean)} | "
            f"{_fmt(row.adaptive_total_mean_sec)} | {_fmt(row.fixed_k1_accepted_rate_mean)} | "
            f"{_fmt(row.fixed_k1_total_mean_sec)} | {_fmt(row.scoped_total_mean_sec)} | "
            f"{_fmt(row.adaptive_total_gap_vs_fixed_k1_sec)} | "
            f"{_fmt(row.adaptive_total_gap_vs_scoped_sec)} | "
            f"`{json.dumps(row.adaptive_repair_budget_counts, sort_keys=True)}` | "
            f"{_fmt(row.adaptive_profile_drift_score_mean)} | "
            f"{_fmt(row.adaptive_scope_distance_mean)} | "
            f"{_fmt(row.adaptive_matrix_feature_distance_mean)} | "
            f"{_fmt(row.adaptive_cost_drift_component_mean)} | "
            f"{_fmt(row.adaptive_cost_ratio_mean)} | "
            f"`{json.dumps(row.adaptive_profile_drift_reason_counts, sort_keys=True)}` | "
            f"{_md(row.scenario_interpretation)} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- Fixed K=1 is a strict-budget baseline; it can fail under regime switches.",
            "- Scoped bounded repair is a robust but more expensive baseline.",
            "- Adaptive repair-budget control should spend deeper search only when public state indicates risk.",
            "- This development audit is not part of the formal typed-action controller or its submission claims.",
        ]
    )
    return "\n".join(lines) + "\n"


def _write_controller_plot(rows: list[AdaptiveRepairScenarioRow], png_path: Path, svg_path: Path) -> None:
    """Write a scenario-level cost comparison plot."""
    import matplotlib.pyplot as plt

    labels = [row.scenario_label for row in rows]
    adaptive = [row.adaptive_total_mean_sec or 0.0 for row in rows]
    fixed = [row.fixed_k1_total_mean_sec or 0.0 for row in rows]
    scoped = [row.scoped_total_mean_sec or 0.0 for row in rows]
    x_positions = list(range(len(labels)))
    width = 0.24

    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    ax.bar([x - width for x in x_positions], adaptive, width, label="adaptive K", color="#2f6f73")
    ax.bar(x_positions, fixed, width, label="fixed K=1", color="#c9a86a")
    ax.bar([x + width for x in x_positions], scoped, width, label="scoped bounded", color="#d98c48")
    ax.set_xticks(x_positions)
    ax.set_xticklabels(labels, rotation=12, ha="right")
    ax.set_ylabel("mean total cost with search (sec)")
    ax.set_title("Adaptive repair-budget controller across workload regimes")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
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


def _md(value: str) -> str:
    return value.replace("|", "\\|")

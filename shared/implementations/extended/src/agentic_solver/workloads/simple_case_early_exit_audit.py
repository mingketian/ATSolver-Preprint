"""Audit simple-case early-exit safety across sequential workload suites."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from pydantic import Field

from agentic_solver.schemas import StrictModel


SIMPLE_POLICY_ID = "simple_case_early_exit_controller"
COST_AWARE_POLICY_ID = "cost_aware_repair_depth_controller"
FIXED_POLICY_ID = "fixed_default"
ORACLE_POLICY_ID = "oracle_observed"
EARLY_EXIT_SOURCE = "simple_case_default_validated_early_exit"
SUSPICIOUS_CASE_TOKENS = (
    "nonsym",
    "convection",
    "transport",
    "zero",
    "saddle",
    "indef",
    "singular",
    "badly_scaled",
    "regime",
)


class SimpleCaseEarlyExitAuditRow(StrictModel):
    """One cross-suite safety row for simple-case early-exit control."""

    audit_id: str
    scenario_label: str
    source_output_dir: str
    simple_accepted_rate_mean: float | None = None
    simple_total_mean_sec: float | None = None
    simple_search_mean_sec: float | None = None
    simple_repair_count_mean: float | None = None
    cost_aware_accepted_rate_mean: float | None = None
    cost_aware_total_mean_sec: float | None = None
    fixed_accepted_rate_mean: float | None = None
    fixed_total_mean_sec: float | None = None
    oracle_total_mean_sec: float | None = None
    accepted_gap_vs_cost_aware: float | None = None
    total_gap_vs_cost_aware_sec: float | None = None
    accepted_gap_vs_fixed: float | None = None
    total_gap_vs_fixed_sec: float | None = None
    total_gap_vs_oracle_sec: float | None = None
    early_exit_step_count: int = 0
    early_exit_step_rate: float | None = None
    suspicious_early_exit_count: int = 0
    suspicious_early_exit_case_ids: list[str] = Field(default_factory=list)
    selected_source_counts: dict[str, int] = Field(default_factory=dict)
    selected_workflow_counts: dict[str, int] = Field(default_factory=dict)
    interpretation: str


class SimpleCaseEarlyExitAuditArtifacts(StrictModel):
    """Written artifacts for simple-case early-exit safety auditing."""

    audit_id: str
    output_dir: str
    summary_csv: str
    summary_json: str
    report_md: str
    plot_png: str
    plot_svg: str
    manifest_json: str
    row_count: int
    scenario_labels: list[str] = Field(default_factory=list)


def build_simple_case_early_exit_audit(
    *,
    audit_id: str,
    scenario_outputs: dict[str, Path],
    output_dir: Path,
) -> SimpleCaseEarlyExitAuditArtifacts:
    """Build a cross-suite audit for early-exit benefit and false-trigger risk."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = [
        _audit_row(audit_id=audit_id, scenario_label=label, output_dir=path)
        for label, path in sorted(scenario_outputs.items())
    ]

    summary_csv = output_dir / "simple_case_early_exit_audit.csv"
    summary_json = output_dir / "simple_case_early_exit_audit.json"
    report_md = output_dir / "simple_case_early_exit_audit_report.md"
    plot_png = output_dir / "simple_case_early_exit_audit.png"
    plot_svg = output_dir / "simple_case_early_exit_audit.svg"
    manifest_json = output_dir / "simple_case_early_exit_audit_manifest.json"

    _write_csv(summary_csv, [row.model_dump(mode="json") for row in rows])
    _write_json(summary_json, [row.model_dump(mode="json") for row in rows])
    report_md.write_text(_report(audit_id, rows), encoding="utf-8")
    _write_plot(rows, plot_png, plot_svg)

    artifacts = SimpleCaseEarlyExitAuditArtifacts(
        audit_id=audit_id,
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


def _audit_row(audit_id: str, scenario_label: str, output_dir: Path) -> SimpleCaseEarlyExitAuditRow:
    stats_path = output_dir / "sequential_retiming_policy_stats.json"
    if not stats_path.exists():
        raise FileNotFoundError(f"missing policy stats: {stats_path}")
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    simple = _find_policy(stats, SIMPLE_POLICY_ID)
    cost_aware = _find_policy(stats, COST_AWARE_POLICY_ID)
    fixed = _find_policy(stats, FIXED_POLICY_ID)
    oracle = _find_policy(stats, ORACLE_POLICY_ID)
    trace = _policy_step_trace(output_dir)

    simple_accepted = _optional_float(simple.get("accepted_rate_mean"))
    simple_total = _optional_float(simple.get("total_with_search_mean_sec"))
    cost_aware_accepted = _optional_float(cost_aware.get("accepted_rate_mean"))
    cost_aware_total = _optional_float(cost_aware.get("total_with_search_mean_sec"))
    fixed_accepted = _optional_float(fixed.get("accepted_rate_mean"))
    fixed_total = _optional_float(fixed.get("total_with_search_mean_sec"))
    oracle_total = _optional_float(oracle.get("total_with_search_mean_sec"))
    early_exit_rate = (
        trace["early_exit_step_count"] / trace["simple_step_count"] if trace["simple_step_count"] else None
    )
    return SimpleCaseEarlyExitAuditRow(
        audit_id=audit_id,
        scenario_label=scenario_label,
        source_output_dir=str(output_dir),
        simple_accepted_rate_mean=simple_accepted,
        simple_total_mean_sec=simple_total,
        simple_search_mean_sec=_optional_float(simple.get("search_overhead_mean_sec")),
        simple_repair_count_mean=_optional_float(simple.get("repair_count_mean")),
        cost_aware_accepted_rate_mean=cost_aware_accepted,
        cost_aware_total_mean_sec=cost_aware_total,
        fixed_accepted_rate_mean=fixed_accepted,
        fixed_total_mean_sec=fixed_total,
        oracle_total_mean_sec=oracle_total,
        accepted_gap_vs_cost_aware=_gap(simple_accepted, cost_aware_accepted),
        total_gap_vs_cost_aware_sec=_gap(simple_total, cost_aware_total),
        accepted_gap_vs_fixed=_gap(simple_accepted, fixed_accepted),
        total_gap_vs_fixed_sec=_gap(simple_total, fixed_total),
        total_gap_vs_oracle_sec=_gap(simple_total, oracle_total),
        early_exit_step_count=trace["early_exit_step_count"],
        early_exit_step_rate=early_exit_rate,
        suspicious_early_exit_count=len(trace["suspicious_early_exit_case_ids"]),
        suspicious_early_exit_case_ids=trace["suspicious_early_exit_case_ids"],
        selected_source_counts=trace["selected_source_counts"],
        selected_workflow_counts=trace["selected_workflow_counts"],
        interpretation=_interpret(
            scenario_label=scenario_label,
            accepted_gap=_gap(simple_accepted, cost_aware_accepted),
            total_gap=_gap(simple_total, cost_aware_total),
            early_exit_count=trace["early_exit_step_count"],
            suspicious_count=len(trace["suspicious_early_exit_case_ids"]),
        ),
    )


def _policy_step_trace(output_dir: Path) -> dict:
    simple_step_count = 0
    early_exit_step_count = 0
    suspicious: set[str] = set()
    selected_source_counts: dict[str, int] = {}
    selected_workflow_counts: dict[str, int] = {}
    for path in sorted(output_dir.glob("repeat_*/sequential_policy_steps.json")):
        rows = json.loads(path.read_text(encoding="utf-8"))
        for row in rows:
            if row.get("policy_id") != SIMPLE_POLICY_ID:
                continue
            simple_step_count += 1
            source = str(row.get("selected_source") or "unknown")
            workflow = str(row.get("selected_workflow_id") or "unknown")
            selected_source_counts[source] = selected_source_counts.get(source, 0) + 1
            selected_workflow_counts[workflow] = selected_workflow_counts.get(workflow, 0) + 1
            if source == EARLY_EXIT_SOURCE:
                early_exit_step_count += 1
                case_id = str(row.get("case_id") or "")
                if _case_id_is_suspicious_for_early_exit(case_id):
                    suspicious.add(case_id)
    return {
        "simple_step_count": simple_step_count,
        "early_exit_step_count": early_exit_step_count,
        "suspicious_early_exit_case_ids": sorted(suspicious),
        "selected_source_counts": selected_source_counts,
        "selected_workflow_counts": selected_workflow_counts,
    }


def _case_id_is_suspicious_for_early_exit(case_id: str) -> bool:
    text = case_id.lower()
    return any(token in text for token in SUSPICIOUS_CASE_TOKENS)


def _interpret(
    *,
    scenario_label: str,
    accepted_gap: float | None,
    total_gap: float | None,
    early_exit_count: int,
    suspicious_count: int,
) -> str:
    if suspicious_count:
        return (
            "potential false-positive audit finding: early-exit triggered on case ids that contain risk tokens; "
            "inspect traces before using this policy as a default"
        )
    if early_exit_count and accepted_gap == 0 and total_gap is not None and total_gap <= 0:
        return "beneficial simple-case early exit: saves search overhead without accepted-rate loss"
    if early_exit_count and accepted_gap == 0:
        return "safe early exit: no accepted-rate loss, but timing benefit is not yet clear"
    if not early_exit_count:
        return "guard inactive: complex/risky scenario preserved cost-aware repair behavior"
    return f"audit required for {scenario_label}: early-exit changed acceptance or cost in a nontrivial way"


def _report(audit_id: str, rows: list[SimpleCaseEarlyExitAuditRow]) -> str:
    lines = [
        f"# V3 Simple-Case Early-Exit Audit: `{audit_id}`",
        "",
        "This artifact checks whether `simple_case_early_exit_controller` saves overhead only on simple validated cases and avoids false early-stop on risky workloads.",
        "",
        "| scenario | accepted | total sec | search sec | early-exit steps | suspicious early exits | gap vs cost-aware | gap vs fixed | interpretation |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            "| "
            f"`{row.scenario_label}` | {_fmt(row.simple_accepted_rate_mean)} | "
            f"{_fmt(row.simple_total_mean_sec)} | {_fmt(row.simple_search_mean_sec)} | "
            f"{row.early_exit_step_count} | {row.suspicious_early_exit_count} | "
            f"{_fmt(row.total_gap_vs_cost_aware_sec)} | {_fmt(row.total_gap_vs_fixed_sec)} | "
            f"{_md(row.interpretation)} |"
        )
    lines.extend(
        [
            "",
            "## Safety rule",
            "",
            "- Early-exit is allowed only after real solver execution and deterministic validation.",
            "- It should reduce orchestration/search overhead on high-confidence simple SPD cases.",
            "- It must not trigger on nonsymmetric, convection/transport, zero-diagonal, saddle-point, singular, badly-scaled, or regime-switch cases.",
            "- `suspicious early exits > 0` is treated as an audit finding, not as a success.",
            "- No live API result is used by this audit.",
        ]
    )
    return "\n".join(lines) + "\n"


def _write_plot(rows: list[SimpleCaseEarlyExitAuditRow], png_path: Path, svg_path: Path) -> None:
    """Write a compact early-exit audit figure."""
    import matplotlib.pyplot as plt

    labels = [row.scenario_label.replace("_", "\n") for row in rows]
    total_gaps = [row.total_gap_vs_cost_aware_sec or 0.0 for row in rows]
    early_counts = [row.early_exit_step_count for row in rows]
    suspicious_counts = [row.suspicious_early_exit_count for row in rows]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    axes[0].bar(labels, total_gaps, color="#2f6f73")
    axes[0].axhline(0.0, color="#1e1e1e", linewidth=0.8)
    axes[0].set_title("Total gap vs cost-aware")
    axes[0].set_ylabel("seconds")
    axes[1].bar(labels, early_counts, color="#b7791f")
    axes[1].set_title("Early-exit step count")
    axes[2].bar(labels, suspicious_counts, color="#b42318")
    axes[2].set_title("Suspicious early exits")
    for ax in axes:
        ax.tick_params(axis="x", rotation=30, labelsize=8)
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(png_path, dpi=180)
    fig.savefig(svg_path)
    plt.close(fig)


def _find_policy(rows: list[dict], policy_id: str) -> dict:
    for row in rows:
        if row.get("policy_id") == policy_id:
            return row
    raise ValueError(f"missing policy in sequential retiming stats: {policy_id}")


def _optional_float(value: object) -> float | None:
    if value is None or value == "":
        return None
    return float(value)


def _gap(target: float | None, baseline: float | None) -> float | None:
    if target is None or baseline is None:
        return None
    return target - baseline


def _fmt(value: float | None) -> str:
    if value is None:
        return "NA"
    return f"{value:.6f}"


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

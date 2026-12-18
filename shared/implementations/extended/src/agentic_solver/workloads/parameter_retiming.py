"""Repeated retiming for default-vs-tuned V3 parameter actions."""

from __future__ import annotations

import csv
import json
import math
import statistics
from pathlib import Path
from typing import Any, Literal

from agentic_solver.benchmark.cases import SUPPORTED_SUITE_NAMES, BenchmarkCaseSpec, list_suite, materialize_case
from agentic_solver.schemas import SolverActionSpec, SolverPolicy, StrictModel, utc_now
from agentic_solver.tracing.redaction import redact_value
from agentic_solver.workloads.cost_aware_search import CostAwareSearchConfig, run_cost_aware_policy_search

RetimedActionRole = Literal["default", "tuned_best_time", "tuned_lowest_memory"]


class ParameterRetimingRawRow(StrictModel):
    """One repeated execution of one parameter action."""

    retiming_id: str
    comparison_row_id: str
    source_dir: str
    case_id: str
    mode: str
    action_role: RetimedActionRole
    action_id: str
    repeat_id: int
    solver: str
    preconditioner: str
    options_json: str
    accepted: bool
    status: str | None = None
    failure_label: str | None = None
    true_relative_residual: float | None = None
    verified_deployment_time_sec: float | None = None
    setup_time_sec: float | None = None
    solve_time_sec: float | None = None
    verify_time_sec: float | None = None
    memory_estimate_bytes: int | None = None
    factor_nnz: int | None = None
    fill_ratio: float | None = None


class ParameterRetimingSummaryRow(StrictModel):
    """Summary for one action role in one parameter comparison."""

    retiming_id: str
    comparison_row_id: str
    case_id: str
    mode: str
    action_role: RetimedActionRole
    action_id: str
    repeat_count: int
    accepted_count: int
    success_rate: float
    mean_time_sec: float | None = None
    median_time_sec: float | None = None
    ci95_low_sec: float | None = None
    ci95_high_sec: float | None = None
    timing_noise_warning: bool = True
    mean_memory_estimate_bytes: float | None = None
    mean_fill_ratio: float | None = None


class ParameterRetimingComparisonRow(StrictModel):
    """Paired default-vs-tuned retiming comparison for one frontier."""

    retiming_id: str
    comparison_row_id: str
    case_id: str
    mode: str
    tuned_best_time_action_id: str | None = None
    default_action_id: str | None = None
    default_mean_time_sec: float | None = None
    tuned_best_mean_time_sec: float | None = None
    mean_time_saved_sec: float | None = None
    mean_time_saved_fraction: float | None = None
    tuned_time_supported: bool = False
    lowest_memory_action_id: str | None = None
    default_mean_memory_bytes: float | None = None
    lowest_memory_mean_bytes: float | None = None
    mean_memory_saved_bytes: float | None = None
    mean_memory_saved_fraction: float | None = None
    tuned_memory_supported: bool = False
    timing_noise_warning: bool = True
    interpretation_label: str


class ParameterRetimingAggregateSummary(StrictModel):
    """Aggregate summary for retimed parameter comparisons."""

    retiming_id: str
    comparison_count: int
    raw_row_count: int
    time_supported_count: int
    memory_supported_count: int
    timing_noise_warning_count: int
    mean_time_saved_fraction: float | None = None
    mean_memory_saved_fraction: float | None = None


class ParameterRetimingArtifacts(StrictModel):
    """Artifacts emitted by parameter retiming."""

    retiming_id: str
    output_dir: str
    raw_rows_csv: str
    raw_rows_json: str
    summary_rows_csv: str
    summary_rows_json: str
    comparison_rows_csv: str
    comparison_rows_json: str
    aggregate_summary_json: str
    report_md: str
    manifest_json: str


def run_parameter_retiming(
    *,
    retiming_id: str,
    baseline_comparison_dir: Path,
    repeats: int,
    output_dir: Path,
) -> ParameterRetimingArtifacts:
    """Retiming default/tuned actions from a default-vs-tuned comparison artifact."""
    if repeats < 1:
        raise ValueError("repeats must be >= 1")
    output_dir.mkdir(parents=True, exist_ok=True)
    comparison_rows = _load_json_list(baseline_comparison_dir / "parameter_baseline_comparison_rows.json")
    raw_rows: list[ParameterRetimingRawRow] = []
    for row_index, comparison in enumerate(comparison_rows):
        source_dir = Path(str(comparison.get("source_dir") or ""))
        frontier_rows = _load_json_list(source_dir / "parameter_frontier_rows.json")
        selected = _selected_frontier_rows(comparison, frontier_rows)
        if not selected:
            continue
        case_spec = _find_case_spec(str(comparison.get("case_id") or selected[0][1].get("case_id")))
        case = materialize_case(case_spec)
        comparison_row_id = f"{comparison.get('mode')}_{row_index:03d}_{case.case_id}"
        for role, frontier_row in selected:
            action = _action_from_frontier_row(frontier_row)
            policy = SolverPolicy(primary=action, rationale=f"retime {role} action {frontier_row.get('action_id')}")
            for repeat_id in range(repeats):
                result, _artifact = run_cost_aware_policy_search(
                    search_id=f"{retiming_id}_{comparison_row_id}_{role}_r{repeat_id}",
                    case=case,
                    config=CostAwareSearchConfig(candidate_budget=1, refinement_budget=0),
                    provider_policies=[policy],
                    output_dir=None,
                )
                trial = result.trials[0] if result.trials else None
                raw_rows.append(
                    _raw_row_from_trial(
                        retiming_id=retiming_id,
                        comparison_row_id=comparison_row_id,
                        source_dir=source_dir,
                        case_id=case.case_id,
                        mode=str(comparison.get("mode") or frontier_row.get("mode") or ""),
                        role=role,
                        frontier_row=frontier_row,
                        repeat_id=repeat_id,
                        trial=trial,
                    )
                )

    summary_rows = _summarize_raw_rows(raw_rows)
    retimed_comparisons = _comparison_rows(retiming_id, summary_rows)
    aggregate = _aggregate(retiming_id, raw_rows, retimed_comparisons)
    artifacts = _write_artifacts(output_dir, raw_rows, summary_rows, retimed_comparisons, aggregate)
    manifest = {
        **artifacts.model_dump(mode="json"),
        "created_at": utc_now().isoformat(),
        "baseline_comparison_dir": str(baseline_comparison_dir),
        "repeats": repeats,
    }
    Path(artifacts.manifest_json).write_text(json.dumps(redact_value(manifest), indent=2, sort_keys=True), encoding="utf-8")
    return artifacts


def _selected_frontier_rows(
    comparison: dict[str, Any],
    frontier_rows: list[dict[str, Any]],
) -> list[tuple[RetimedActionRole, dict[str, Any]]]:
    by_id = {str(row.get("action_id")): row for row in frontier_rows}
    selected: list[tuple[RetimedActionRole, dict[str, Any]]] = []
    seen_ids: set[str] = set()
    for role, key in [
        ("default", "default_action_id"),
        ("tuned_best_time", "tuned_best_time_action_id"),
        ("tuned_lowest_memory", "tuned_lowest_memory_action_id"),
    ]:
        action_id = comparison.get(key)
        if action_id is None or str(action_id) in seen_ids:
            continue
        row = by_id.get(str(action_id))
        if row is not None:
            selected.append((role, row))  # type: ignore[arg-type]
            seen_ids.add(str(action_id))
    return selected


def _find_case_spec(case_id: str) -> BenchmarkCaseSpec:
    for suite in SUPPORTED_SUITE_NAMES:
        for spec in list_suite(suite):
            if spec.case_id == case_id:
                return spec
    raise ValueError(f"Could not find benchmark case_id={case_id!r}")


def _action_from_frontier_row(row: dict[str, Any]) -> SolverActionSpec:
    options = _options(row)
    restart = row.get("restart")
    return SolverActionSpec(
        solver=str(row.get("solver")),
        preconditioner=str(row.get("preconditioner")),
        scaling=str(row.get("scaling") or "none"),
        restart=int(restart) if restart is not None else None,
        maxiter=int(row["maxiter"]) if row.get("maxiter") is not None else 1000,
        preconditioner_options=options,
    )


def _raw_row_from_trial(
    *,
    retiming_id: str,
    comparison_row_id: str,
    source_dir: Path,
    case_id: str,
    mode: str,
    role: RetimedActionRole,
    frontier_row: dict[str, Any],
    repeat_id: int,
    trial: Any,
) -> ParameterRetimingRawRow:
    action = _action_from_frontier_row(frontier_row)
    if trial is None:
        return ParameterRetimingRawRow(
            retiming_id=retiming_id,
            comparison_row_id=comparison_row_id,
            source_dir=str(source_dir),
            case_id=case_id,
            mode=mode,
            action_role=role,
            action_id=str(frontier_row.get("action_id")),
            repeat_id=repeat_id,
            solver=action.solver,
            preconditioner=action.preconditioner,
            options_json=json.dumps(action.preconditioner_options, sort_keys=True),
            accepted=False,
            status="not_executed",
        )
    return ParameterRetimingRawRow(
        retiming_id=retiming_id,
        comparison_row_id=comparison_row_id,
        source_dir=str(source_dir),
        case_id=case_id,
        mode=mode,
        action_role=role,
        action_id=str(frontier_row.get("action_id")),
        repeat_id=repeat_id,
        solver=trial.workflow.solver,
        preconditioner=trial.workflow.preconditioner,
        options_json=json.dumps(trial.workflow.options, sort_keys=True),
        accepted=bool(trial.accepted),
        status=trial.status,
        failure_label=trial.failure_label,
        true_relative_residual=trial.true_relative_residual,
        verified_deployment_time_sec=trial.cost.verified_deployment_time_sec,
        setup_time_sec=trial.cost.setup_time_sec,
        solve_time_sec=trial.cost.solve_time_sec,
        verify_time_sec=trial.cost.verify_time_sec,
        memory_estimate_bytes=trial.cost.memory_estimate_bytes,
        factor_nnz=trial.cost.factor_nnz,
        fill_ratio=trial.cost.fill_ratio,
    )


def _summarize_raw_rows(raw_rows: list[ParameterRetimingRawRow]) -> list[ParameterRetimingSummaryRow]:
    groups: dict[tuple[str, str, str], list[ParameterRetimingRawRow]] = {}
    for row in raw_rows:
        groups.setdefault((row.comparison_row_id, row.action_role, row.action_id), []).append(row)
    summaries: list[ParameterRetimingSummaryRow] = []
    for (_comparison_id, role, action_id), group in sorted(groups.items()):
        accepted = [row for row in group if row.accepted and row.verified_deployment_time_sec is not None]
        times = [float(row.verified_deployment_time_sec) for row in accepted]
        memory = [float(row.memory_estimate_bytes) for row in accepted if row.memory_estimate_bytes is not None]
        fill = [float(row.fill_ratio) for row in accepted if row.fill_ratio is not None]
        ci_low, ci_high = _ci95(times)
        summaries.append(
            ParameterRetimingSummaryRow(
                retiming_id=group[0].retiming_id,
                comparison_row_id=group[0].comparison_row_id,
                case_id=group[0].case_id,
                mode=group[0].mode,
                action_role=role,  # type: ignore[arg-type]
                action_id=action_id,
                repeat_count=len(group),
                accepted_count=len(accepted),
                success_rate=len(accepted) / len(group) if group else 0.0,
                mean_time_sec=statistics.fmean(times) if times else None,
                median_time_sec=statistics.median(times) if times else None,
                ci95_low_sec=ci_low,
                ci95_high_sec=ci_high,
                timing_noise_warning=_timing_noise(times),
                mean_memory_estimate_bytes=statistics.fmean(memory) if memory else None,
                mean_fill_ratio=statistics.fmean(fill) if fill else None,
            )
        )
    return summaries


def _comparison_rows(
    retiming_id: str,
    summaries: list[ParameterRetimingSummaryRow],
) -> list[ParameterRetimingComparisonRow]:
    by_comp: dict[str, dict[str, ParameterRetimingSummaryRow]] = {}
    for row in summaries:
        by_comp.setdefault(row.comparison_row_id, {})[row.action_role] = row
    rows: list[ParameterRetimingComparisonRow] = []
    for comparison_row_id, roles in sorted(by_comp.items()):
        default = roles.get("default")
        best = roles.get("tuned_best_time") or default
        lowest = roles.get("tuned_lowest_memory") or default
        time_saved = _subtract(default.mean_time_sec if default else None, best.mean_time_sec if best else None)
        memory_saved = _subtract(
            default.mean_memory_estimate_bytes if default else None,
            lowest.mean_memory_estimate_bytes if lowest else None,
        )
        default_time = default.mean_time_sec if default else None
        default_memory = default.mean_memory_estimate_bytes if default else None
        timing_noise = bool(
            (default.timing_noise_warning if default else True)
            or (best.timing_noise_warning if best else True)
        )
        time_fraction = time_saved / default_time if time_saved is not None and default_time and default_time > 0 else None
        memory_fraction = (
            memory_saved / default_memory if memory_saved is not None and default_memory and default_memory > 0 else None
        )
        tuned_time_supported = bool(
            time_saved is not None
            and time_saved > 0
            and not timing_noise
            and default is not None
            and best is not None
            and default.ci95_low_sec is not None
            and best.ci95_high_sec is not None
            and best.ci95_high_sec < default.ci95_low_sec
        )
        tuned_memory_supported = bool(memory_saved is not None and memory_saved > 0)
        rows.append(
            ParameterRetimingComparisonRow(
                retiming_id=retiming_id,
                comparison_row_id=comparison_row_id,
                case_id=(default or best or lowest).case_id if (default or best or lowest) else "",
                mode=(default or best or lowest).mode if (default or best or lowest) else "",
                tuned_best_time_action_id=best.action_id if best else None,
                default_action_id=default.action_id if default else None,
                default_mean_time_sec=default_time,
                tuned_best_mean_time_sec=best.mean_time_sec if best else None,
                mean_time_saved_sec=time_saved,
                mean_time_saved_fraction=time_fraction,
                tuned_time_supported=tuned_time_supported,
                lowest_memory_action_id=lowest.action_id if lowest else None,
                default_mean_memory_bytes=default_memory,
                lowest_memory_mean_bytes=lowest.mean_memory_estimate_bytes if lowest else None,
                mean_memory_saved_bytes=memory_saved,
                mean_memory_saved_fraction=memory_fraction,
                tuned_memory_supported=tuned_memory_supported,
                timing_noise_warning=timing_noise,
                interpretation_label=_label(tuned_time_supported, tuned_memory_supported, timing_noise),
            )
        )
    return rows


def _aggregate(
    retiming_id: str,
    raw_rows: list[ParameterRetimingRawRow],
    rows: list[ParameterRetimingComparisonRow],
) -> ParameterRetimingAggregateSummary:
    time_fractions = [row.mean_time_saved_fraction for row in rows if row.mean_time_saved_fraction is not None]
    memory_fractions = [row.mean_memory_saved_fraction for row in rows if row.mean_memory_saved_fraction is not None]
    return ParameterRetimingAggregateSummary(
        retiming_id=retiming_id,
        comparison_count=len(rows),
        raw_row_count=len(raw_rows),
        time_supported_count=sum(1 for row in rows if row.tuned_time_supported),
        memory_supported_count=sum(1 for row in rows if row.tuned_memory_supported),
        timing_noise_warning_count=sum(1 for row in rows if row.timing_noise_warning),
        mean_time_saved_fraction=_mean(time_fractions),
        mean_memory_saved_fraction=_mean(memory_fractions),
    )


def _write_artifacts(
    output_dir: Path,
    raw_rows: list[ParameterRetimingRawRow],
    summary_rows: list[ParameterRetimingSummaryRow],
    comparisons: list[ParameterRetimingComparisonRow],
    aggregate: ParameterRetimingAggregateSummary,
) -> ParameterRetimingArtifacts:
    raw_csv = output_dir / "parameter_retiming_raw_rows.csv"
    raw_json = output_dir / "parameter_retiming_raw_rows.json"
    summary_csv = output_dir / "parameter_retiming_summary_rows.csv"
    summary_json = output_dir / "parameter_retiming_summary_rows.json"
    comparisons_csv = output_dir / "parameter_retiming_comparison_rows.csv"
    comparisons_json = output_dir / "parameter_retiming_comparison_rows.json"
    aggregate_json = output_dir / "parameter_retiming_aggregate_summary.json"
    report_md = output_dir / "parameter_retiming_report.md"
    manifest_json = output_dir / "artifact_manifest.json"
    _write_csv(raw_csv, [row.model_dump(mode="json") for row in raw_rows])
    _write_csv(summary_csv, [row.model_dump(mode="json") for row in summary_rows])
    _write_csv(comparisons_csv, [row.model_dump(mode="json") for row in comparisons])
    raw_json.write_text(json.dumps(redact_value([row.model_dump(mode="json") for row in raw_rows]), indent=2, sort_keys=True), encoding="utf-8")
    summary_json.write_text(json.dumps(redact_value([row.model_dump(mode="json") for row in summary_rows]), indent=2, sort_keys=True), encoding="utf-8")
    comparisons_json.write_text(json.dumps(redact_value([row.model_dump(mode="json") for row in comparisons]), indent=2, sort_keys=True), encoding="utf-8")
    aggregate_json.write_text(json.dumps(redact_value(aggregate.model_dump(mode="json")), indent=2, sort_keys=True), encoding="utf-8")
    report_md.write_text(_report(aggregate, comparisons), encoding="utf-8")
    return ParameterRetimingArtifacts(
        retiming_id=aggregate.retiming_id,
        output_dir=str(output_dir),
        raw_rows_csv=str(raw_csv),
        raw_rows_json=str(raw_json),
        summary_rows_csv=str(summary_csv),
        summary_rows_json=str(summary_json),
        comparison_rows_csv=str(comparisons_csv),
        comparison_rows_json=str(comparisons_json),
        aggregate_summary_json=str(aggregate_json),
        report_md=str(report_md),
        manifest_json=str(manifest_json),
    )


def _report(aggregate: ParameterRetimingAggregateSummary, rows: list[ParameterRetimingComparisonRow]) -> str:
    lines = [
        f"# V3 Parameter Retiming Report: `{aggregate.retiming_id}`",
        "",
        "## Summary",
        "",
        f"- Comparisons: {aggregate.comparison_count}",
        f"- Raw repeated rows: {aggregate.raw_row_count}",
        f"- Time supported: {aggregate.time_supported_count}",
        f"- Memory supported: {aggregate.memory_supported_count}",
        f"- Timing-noise warnings: {aggregate.timing_noise_warning_count}",
        f"- Mean time saved fraction: {aggregate.mean_time_saved_fraction}",
        f"- Mean memory saved fraction: {aggregate.mean_memory_saved_fraction}",
        "",
        "## Rows",
        "",
    ]
    for row in rows:
        lines.append(
            "- "
            f"`{row.mode}` / `{row.case_id}`: label=`{row.interpretation_label}`, "
            f"default=`{row.default_action_id}`, best=`{row.tuned_best_time_action_id}`, "
            f"time_saved_fraction={row.mean_time_saved_fraction}, "
            f"lowest_memory=`{row.lowest_memory_action_id}`, memory_saved_fraction={row.mean_memory_saved_fraction}."
        )
    lines.extend(
        [
            "",
            "## Boundary",
            "",
            "This retiming uses the same trusted executor and deterministic validator as the V3 runtime.",
            "It strengthens parameter-tuning evidence where timing noise is low, but still remains local-machine timing.",
            "",
        ]
    )
    return "\n".join(lines)


def _ci95(values: list[float]) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    mean = statistics.fmean(values)
    if len(values) == 1:
        return mean, mean
    half_width = 1.96 * statistics.stdev(values) / math.sqrt(len(values))
    return mean - half_width, mean + half_width


def _timing_noise(values: list[float]) -> bool:
    if len(values) < 3:
        return True
    mean = statistics.fmean(values)
    if mean < 0.001:
        return True
    return statistics.pstdev(values) / max(mean, 1e-12) > 0.25


def _label(time_supported: bool, memory_supported: bool, timing_noise: bool) -> str:
    if time_supported and memory_supported:
        return "time_and_memory_supported"
    if time_supported:
        return "time_supported"
    if memory_supported:
        return "memory_supported"
    if timing_noise:
        return "timing_noise"
    return "no_tuned_improvement"


def _subtract(left: float | None, right: float | None) -> float | None:
    return left - right if left is not None and right is not None else None


def _options(row: dict[str, Any]) -> dict[str, Any]:
    try:
        payload = json.loads(str(row.get("options_json") or "{}"))
        return payload if isinstance(payload, dict) else {}
    except json.JSONDecodeError:
        return {}


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _load_json_list(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    return [item for item in payload if isinstance(item, dict)] if isinstance(payload, list) else []


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

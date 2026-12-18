"""Default-vs-tuned parameter comparison for V3 parameter frontiers."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from pydantic import Field

from agentic_solver.schemas import StrictModel, utc_now
from agentic_solver.tracing.redaction import redact_value
from agentic_solver.workloads.parameter_frontier import FrontierMode


class ParameterBaselineComparisonRow(StrictModel):
    """One frontier's default-parameter row compared with tuned alternatives."""

    comparison_id: str
    source_dir: str
    experiment_id: str
    case_id: str
    mode: FrontierMode
    accepted_count: int
    default_action_id: str | None = None
    default_distance: float | None = None
    default_time_sec: float | None = None
    default_memory_bytes: int | None = None
    tuned_best_time_action_id: str | None = None
    tuned_best_time_sec: float | None = None
    tuned_best_time_memory_bytes: int | None = None
    tuned_lowest_memory_action_id: str | None = None
    tuned_lowest_memory_bytes: int | None = None
    time_saved_sec: float | None = None
    time_saved_fraction: float | None = None
    memory_saved_vs_default_bytes: int | None = None
    memory_saved_vs_default_fraction: float | None = None
    tuning_improved_time: bool = False
    tuning_reduced_memory: bool = False
    default_options_json: str | None = None
    tuned_best_options_json: str | None = None
    tuned_lowest_memory_options_json: str | None = None


class ParameterBaselineComparisonSummary(StrictModel):
    """Aggregate summary for default-vs-tuned parameter evidence."""

    comparison_id: str
    row_count: int
    rows_with_default: int
    time_improved_count: int
    memory_reduced_count: int
    mean_time_saved_fraction: float | None = None
    mean_time_saved_sec: float | None = None
    mean_memory_saved_fraction: float | None = None
    modes: list[str] = Field(default_factory=list)
    case_ids: list[str] = Field(default_factory=list)


class ParameterBaselineComparisonArtifacts(StrictModel):
    """Artifacts written by a default-vs-tuned parameter comparison."""

    comparison_id: str
    output_dir: str
    rows_csv: str
    rows_json: str
    summary_json: str
    report_md: str
    manifest_json: str


def build_parameter_baseline_comparison(
    *,
    comparison_id: str,
    frontier_dirs: list[Path],
    output_dir: Path,
) -> ParameterBaselineComparisonArtifacts:
    """Compare canonical defaults against tuned best-time and lowest-memory rows."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = [_compare_frontier(comparison_id, directory) for directory in frontier_dirs]
    rows = [row for row in rows if row is not None]
    summary = _summarize(comparison_id, rows)

    rows_csv = output_dir / "parameter_baseline_comparison_rows.csv"
    rows_json = output_dir / "parameter_baseline_comparison_rows.json"
    summary_json = output_dir / "parameter_baseline_comparison_summary.json"
    report_md = output_dir / "parameter_baseline_comparison_report.md"
    manifest_json = output_dir / "artifact_manifest.json"

    payload = [row.model_dump(mode="json") for row in rows]
    _write_csv(rows_csv, payload)
    rows_json.write_text(json.dumps(redact_value(payload), indent=2, sort_keys=True), encoding="utf-8")
    summary_json.write_text(
        json.dumps(redact_value(summary.model_dump(mode="json")), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    report_md.write_text(_report(summary, rows), encoding="utf-8")

    artifacts = ParameterBaselineComparisonArtifacts(
        comparison_id=comparison_id,
        output_dir=str(output_dir),
        rows_csv=str(rows_csv),
        rows_json=str(rows_json),
        summary_json=str(summary_json),
        report_md=str(report_md),
        manifest_json=str(manifest_json),
    )
    manifest = {
        **artifacts.model_dump(mode="json"),
        "created_at": utc_now().isoformat(),
        "frontier_dirs": [str(path) for path in frontier_dirs],
    }
    manifest_json.write_text(json.dumps(redact_value(manifest), indent=2, sort_keys=True), encoding="utf-8")
    return artifacts


def _compare_frontier(comparison_id: str, directory: Path) -> ParameterBaselineComparisonRow | None:
    summary = _load_json(directory / "parameter_frontier_summary.json")
    raw_rows = _load_json_list(directory / "parameter_frontier_rows.json")
    if not summary or not raw_rows:
        return None
    accepted = [row for row in raw_rows if row.get("accepted") and row.get("verified_deployment_time_sec") is not None]
    if not accepted:
        return ParameterBaselineComparisonRow(
            comparison_id=comparison_id,
            source_dir=str(directory),
            experiment_id=str(summary.get("experiment_id") or directory.name),
            case_id=str(summary.get("case_id") or ""),
            mode=str(summary.get("mode") or "ilu"),  # type: ignore[arg-type]
            accepted_count=0,
        )
    default_row = min(accepted, key=_default_distance)
    best_time = min(accepted, key=lambda row: float(row["verified_deployment_time_sec"]))
    lowest_memory_candidates = [row for row in accepted if row.get("memory_estimate_bytes") is not None]
    lowest_memory = min(lowest_memory_candidates, key=lambda row: int(row["memory_estimate_bytes"])) if lowest_memory_candidates else None

    default_time = float(default_row["verified_deployment_time_sec"])
    best_time_sec = float(best_time["verified_deployment_time_sec"])
    default_memory = _optional_int(default_row.get("memory_estimate_bytes"))
    best_memory = _optional_int(best_time.get("memory_estimate_bytes"))
    lowest_memory_bytes = _optional_int(lowest_memory.get("memory_estimate_bytes")) if lowest_memory else None
    time_saved = default_time - best_time_sec
    memory_saved = default_memory - lowest_memory_bytes if default_memory is not None and lowest_memory_bytes is not None else None

    return ParameterBaselineComparisonRow(
        comparison_id=comparison_id,
        source_dir=str(directory),
        experiment_id=str(summary.get("experiment_id") or directory.name),
        case_id=str(summary.get("case_id") or best_time.get("case_id") or ""),
        mode=str(summary.get("mode") or best_time.get("mode") or "ilu"),  # type: ignore[arg-type]
        accepted_count=len(accepted),
        default_action_id=str(default_row.get("action_id")),
        default_distance=_default_distance(default_row),
        default_time_sec=default_time,
        default_memory_bytes=default_memory,
        tuned_best_time_action_id=str(best_time.get("action_id")),
        tuned_best_time_sec=best_time_sec,
        tuned_best_time_memory_bytes=best_memory,
        tuned_lowest_memory_action_id=str(lowest_memory.get("action_id")) if lowest_memory else None,
        tuned_lowest_memory_bytes=lowest_memory_bytes,
        time_saved_sec=time_saved,
        time_saved_fraction=time_saved / default_time if default_time > 0 else None,
        memory_saved_vs_default_bytes=memory_saved,
        memory_saved_vs_default_fraction=memory_saved / default_memory if default_memory and memory_saved is not None else None,
        tuning_improved_time=time_saved > 1e-12,
        tuning_reduced_memory=bool(memory_saved is not None and memory_saved > 0),
        default_options_json=str(default_row.get("options_json") or "{}"),
        tuned_best_options_json=str(best_time.get("options_json") or "{}"),
        tuned_lowest_memory_options_json=str(lowest_memory.get("options_json") or "{}") if lowest_memory else None,
    )


def _default_distance(row: dict[str, Any]) -> float:
    mode = str(row.get("mode") or "")
    opts = _options(row)
    solver = str(row.get("solver") or "")
    distance = 0.0
    if mode == "ilu_k":
        distance += abs(float(opts.get("level_of_fill", 1)) - 1.0) * 10.0
        distance += 0.0 if opts.get("permc_spec") == "NATURAL" else 1.0
        distance += _restart_distance(row, 50)
        return distance
    if mode == "amg":
        distance += 0.0 if solver == "cg" else 4.0
        distance += 0.0 if opts.get("amg_cycle") == "V" else 2.0
        distance += abs(float(opts.get("amg_max_levels", 20)) - 20.0) / 10.0
        distance += abs(float(opts.get("amg_max_coarse", 10)) - 10.0) / 10.0
        return distance
    distance += _log_distance(float(opts.get("drop_tol", 1e-4)), 1e-4)
    distance += abs(float(opts.get("fill_factor", 10.0)) - 10.0) / 10.0
    distance += 0.0 if opts.get("permc_spec") == "COLAMD" else 1.0
    distance += 0.0 if opts.get("drop_rule") == "basic,area" else 0.5
    distance += _restart_distance(row, 50)
    return distance


def _restart_distance(row: dict[str, Any], target: int) -> float:
    restart = row.get("restart")
    if restart is None:
        return 0.0
    return abs(float(restart) - float(target)) / float(target)


def _log_distance(value: float, target: float) -> float:
    if value <= 0 or target <= 0:
        return 100.0
    import math

    return abs(math.log10(value) - math.log10(target))


def _summarize(comparison_id: str, rows: list[ParameterBaselineComparisonRow]) -> ParameterBaselineComparisonSummary:
    time_fractions = [row.time_saved_fraction for row in rows if row.time_saved_fraction is not None]
    time_secs = [row.time_saved_sec for row in rows if row.time_saved_sec is not None]
    memory_fractions = [
        row.memory_saved_vs_default_fraction for row in rows if row.memory_saved_vs_default_fraction is not None
    ]
    return ParameterBaselineComparisonSummary(
        comparison_id=comparison_id,
        row_count=len(rows),
        rows_with_default=sum(1 for row in rows if row.default_action_id is not None),
        time_improved_count=sum(1 for row in rows if row.tuning_improved_time),
        memory_reduced_count=sum(1 for row in rows if row.tuning_reduced_memory),
        mean_time_saved_fraction=_mean(time_fractions),
        mean_time_saved_sec=_mean(time_secs),
        mean_memory_saved_fraction=_mean(memory_fractions),
        modes=sorted({row.mode for row in rows}),
        case_ids=sorted({row.case_id for row in rows}),
    )


def _report(summary: ParameterBaselineComparisonSummary, rows: list[ParameterBaselineComparisonRow]) -> str:
    lines = [
        f"# V3 Parameter Default-vs-Tuned Comparison: `{summary.comparison_id}`",
        "",
        "## Purpose",
        "",
        "This report answers whether preconditioner parameter tuning changed cost, not just whether every solver ran.",
        "Each row compares a canonical default parameter setting against the fastest accepted typed action and the lowest-memory accepted typed action from the same verified frontier.",
        "",
        "## Summary",
        "",
        f"- Rows: {summary.row_count}",
        f"- Rows with default: {summary.rows_with_default}",
        f"- Time improved: {summary.time_improved_count}",
        f"- Memory reduced: {summary.memory_reduced_count}",
        f"- Mean time saved fraction: {summary.mean_time_saved_fraction}",
        f"- Mean time saved sec: {summary.mean_time_saved_sec}",
        f"- Mean memory saved fraction: {summary.mean_memory_saved_fraction}",
        "",
        "## Rows",
        "",
    ]
    for row in rows:
        lines.append(
            "- "
            f"`{row.mode}` / `{row.case_id}`: default=`{row.default_action_id}` "
            f"({row.default_time_sec}s, {row.default_memory_bytes} bytes), "
            f"best_time=`{row.tuned_best_time_action_id}` ({row.tuned_best_time_sec}s), "
            f"lowest_memory=`{row.tuned_lowest_memory_action_id}` ({row.tuned_lowest_memory_bytes} bytes), "
            f"time_saved_fraction={row.time_saved_fraction}, "
            f"memory_saved_fraction={row.memory_saved_vs_default_fraction}."
        )
    lines.extend(
        [
            "",
            "## Reporting Boundary",
            "",
            "These comparisons are based on already executed and validator-accepted frontier rows.",
            "They support a parameter-tuning claim for these cases and modes, not a global optimum claim over all possible preconditioner parameters.",
            "",
        ]
    )
    return "\n".join(lines)


def _options(row: dict[str, Any]) -> dict[str, Any]:
    try:
        payload = json.loads(str(row.get("options_json") or "{}"))
        return payload if isinstance(payload, dict) else {}
    except json.JSONDecodeError:
        return {}


def _optional_int(value: Any) -> int | None:
    return int(value) if value is not None else None


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload if isinstance(payload, dict) else None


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

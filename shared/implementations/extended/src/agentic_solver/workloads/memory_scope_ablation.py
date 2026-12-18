from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any


def build_v3_memory_scope_ablation(
    *,
    ablation_id: str,
    retiming_outputs: list[Path],
    output_dir: Path,
) -> dict[str, Any]:
    """Build reusable memory-scope ablation artifacts from V3 policy retiming outputs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_rows = _load_retiming_rows(retiming_outputs)
    aggregate_rows = _aggregate_scope_rows(raw_rows)
    comparison_rows = _build_scope_comparisons(aggregate_rows)

    aggregate_json = output_dir / "memory_scope_ablation_rows.json"
    aggregate_csv = output_dir / "memory_scope_ablation_rows.csv"
    comparison_json = output_dir / "memory_scope_ablation_comparisons.json"
    comparison_csv = output_dir / "memory_scope_ablation_comparisons.csv"
    report_md = output_dir / "memory_scope_ablation_report.md"
    manifest_json = output_dir / "memory_scope_ablation_manifest.json"

    _write_json(aggregate_json, aggregate_rows)
    _write_csv(aggregate_csv, aggregate_rows)
    _write_json(comparison_json, comparison_rows)
    _write_csv(comparison_csv, comparison_rows)
    _write_report(report_md, ablation_id=ablation_id, aggregate_rows=aggregate_rows, comparison_rows=comparison_rows)

    manifest = {
        "ablation_id": ablation_id,
        "retiming_outputs": [str(path) for path in retiming_outputs],
        "raw_row_count": len(raw_rows),
        "aggregate_row_count": len(aggregate_rows),
        "comparison_row_count": len(comparison_rows),
        "aggregate_json": str(aggregate_json),
        "aggregate_csv": str(aggregate_csv),
        "comparison_json": str(comparison_json),
        "comparison_csv": str(comparison_csv),
        "report_md": str(report_md),
    }
    _write_json(manifest_json, manifest)
    return manifest


def _load_retiming_rows(retiming_outputs: list[Path]) -> list[dict[str, Any]]:
    """Load all retiming raw rows from one or more output directories."""
    rows: list[dict[str, Any]] = []
    for output in retiming_outputs:
        path = output / "retiming_raw_rows.json" if output.is_dir() else output
        if not path.exists():
            raise FileNotFoundError(f"missing retiming raw rows: {path}")
        loaded = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(loaded, list):
            raise ValueError(f"retiming raw rows must be a list: {path}")
        rows.extend(loaded)
    return rows


def _aggregate_scope_rows(raw_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate rows by retiming id, case, RHS count, baseline, and memory-scope protocol."""
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in raw_rows:
        scope = _memory_scope_from_protocol(str(row["protocol_id"]))
        key = (
            row.get("retiming_id", ""),
            row["case_id"],
            int(row["rhs_count"]),
            row["baseline_id"],
            scope,
        )
        groups[key].append(row)

    aggregate_rows: list[dict[str, Any]] = []
    for (retiming_id, case_id, rhs_count, baseline_id, memory_scope), rows in sorted(groups.items()):
        accepted_budget = [r for r in rows if r.get("all_rhs_accepted") and r.get("budget_satisfied")]
        aggregate_rows.append(
            {
                "retiming_id": retiming_id,
                "case_id": case_id,
                "rhs_count": rhs_count,
                "baseline_id": baseline_id,
                "memory_scope": memory_scope,
                "observation_count": len(rows),
                "accepted_budget_count": len(accepted_budget),
                "accepted_budget_rate": len(accepted_budget) / len(rows) if rows else 0.0,
                "mean_deployment_sec": _mean(rows, "deployment_solver_time_sec"),
                "mean_total_with_search_sec": _mean(rows, "total_with_search_time_sec"),
                "mean_max_total_memory_bytes": _mean(rows, "max_memory_estimate_bytes"),
                "mean_max_incremental_preconditioner_memory_bytes": _mean(
                    rows, "max_incremental_preconditioner_memory_estimate_bytes"
                ),
                "selected_workflows": _counts(rows, "selected_workflow_id"),
                "selected_reuse_modes": _counts(rows, "selected_reuse_mode"),
                "rejection_reasons": _reason_counts(rows),
            }
        )
    return aggregate_rows


def _build_scope_comparisons(aggregate_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compare total-memory and preconditioner-memory scopes for matched case/baseline/RHS groups."""
    groups: dict[tuple[Any, ...], dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in aggregate_rows:
        key = (row["retiming_id"], row["case_id"], row["rhs_count"], row["baseline_id"])
        groups[key][row["memory_scope"]] = row

    comparisons: list[dict[str, Any]] = []
    for (retiming_id, case_id, rhs_count, baseline_id), by_scope in sorted(groups.items()):
        total = by_scope.get("strict_memory")
        precond = by_scope.get("strict_preconditioner_memory")
        if not total or not precond:
            continue
        comparisons.append(
            {
                "retiming_id": retiming_id,
                "case_id": case_id,
                "rhs_count": rhs_count,
                "baseline_id": baseline_id,
                "total_scope_accepted_rate": total["accepted_budget_rate"],
                "preconditioner_scope_accepted_rate": precond["accepted_budget_rate"],
                "accepted_rate_delta_precond_minus_total": precond["accepted_budget_rate"]
                - total["accepted_budget_rate"],
                "total_scope_mean_total_with_search_sec": total["mean_total_with_search_sec"],
                "preconditioner_scope_mean_total_with_search_sec": precond["mean_total_with_search_sec"],
                "total_with_search_delta_precond_minus_total_sec": precond["mean_total_with_search_sec"]
                - total["mean_total_with_search_sec"],
                "total_scope_workflows": total["selected_workflows"],
                "preconditioner_scope_workflows": precond["selected_workflows"],
                "total_scope_rejections": total["rejection_reasons"],
                "preconditioner_scope_rejections": precond["rejection_reasons"],
            }
        )
    return comparisons


def _write_report(
    path: Path,
    *,
    ablation_id: str,
    aggregate_rows: list[dict[str, Any]],
    comparison_rows: list[dict[str, Any]],
) -> None:
    """Write a markdown report for teacher-facing and paper-facing memory-scope interpretation."""
    lines = [
        f"# V3 Memory-Scope Ablation: `{ablation_id}`",
        "",
        "This report is built from repeated real SciPy/PyAMG retiming rows. It does not use live API tokens and does not simulate solver outcomes.",
        "",
        f"- Aggregated groups: {len(aggregate_rows)}",
        f"- Matched total-vs-preconditioner comparisons: {len(comparison_rows)}",
        "",
        "## Key Comparisons",
        "",
        "| retiming | case | RHS | baseline | total-memory accepted | preconditioner-memory accepted | delta | interpretation |",
        "|---|---|---:|---|---:|---:|---:|---|",
    ]
    for row in comparison_rows:
        delta = row["accepted_rate_delta_precond_minus_total"]
        interpretation = (
            "preconditioner scope relaxes feasibility"
            if delta > 0
            else "same feasibility under both scopes"
            if delta == 0
            else "preconditioner scope is stricter in this run"
        )
        lines.append(
            "| "
            + " | ".join(
                [
                    f"`{row['retiming_id']}`",
                    f"`{row['case_id']}`",
                    str(row["rhs_count"]),
                    f"`{row['baseline_id']}`",
                    f"{row['total_scope_accepted_rate']:.3f}",
                    f"{row['preconditioner_scope_accepted_rate']:.3f}",
                    f"{delta:.3f}",
                    interpretation,
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- `strict_memory` measures the full numerical job memory footprint, including matrix/operator storage.",
            "- `strict_preconditioner_memory` measures only the incremental memory attributable to preconditioners/factors.",
            "- A solver can fail the first scope but pass the second if the matrix itself is unavoidable and the chosen workflow avoids heavy preconditioners.",
            "- This distinction is a user-constraint semantics issue, not a numerical correctness shortcut: deterministic residual validation is still required.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _memory_scope_from_protocol(protocol_id: str) -> str:
    """Extract the memory-scope suffix used by V3 scoped-memory protocols."""
    if protocol_id.endswith("::strict_preconditioner_memory"):
        return "strict_preconditioner_memory"
    if protocol_id.endswith("::strict_memory"):
        return "strict_memory"
    return protocol_id.rsplit("::", 1)[-1]


def _mean(rows: list[dict[str, Any]], key: str) -> float | None:
    """Compute a numeric mean while ignoring missing values."""
    values = [float(row[key]) for row in rows if row.get(key) is not None]
    return mean(values) if values else None


def _counts(rows: list[dict[str, Any]], key: str) -> dict[str, int]:
    """Count string values for a selected row field."""
    counts: dict[str, int] = defaultdict(int)
    for row in rows:
        value = row.get(key)
        if value is not None:
            counts[str(value)] += 1
    return dict(sorted(counts.items()))


def _reason_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    """Count rejection reasons across grouped retiming rows."""
    counts: dict[str, int] = defaultdict(int)
    for row in rows:
        for reason in row.get("rejection_reasons", []) or []:
            counts[str(reason)] += 1
    return dict(sorted(counts.items()))


def _write_json(path: Path, value: Any) -> None:
    """Write stable UTF-8 JSON artifacts."""
    path.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write a flat CSV artifact, JSON-encoding nested fields."""
    fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: json.dumps(value, sort_keys=True) if isinstance(value, (dict, list)) else value
                    for key, value in row.items()
                }
            )
